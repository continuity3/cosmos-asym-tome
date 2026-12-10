"""CPU-testable semantics for real Cosmos Policy LIBERO diagnostic captures.

This module installs no hooks, loads no models and produces no experiment data.
Callers supply observed tensors and simulator labels. Attention is recomputed
from the actual normalized, RoPE-applied Q/K, not read back from a fused kernel.
"""
from __future__ import annotations

import math

import numpy as np


ROLES = ("blank", "current_proprio", "current_wrist", "current_primary", "action",
         "future_proprio", "future_wrist", "future_primary", "value")
CURRENT_VISUAL = (2, 3)
FUTURE_VISUAL = (6, 7)
INDEX_FIELDS = {"current_proprio_latent_idx": 1, "current_wrist_image_latent_idx": 2,
                "current_image_latent_idx": 3, "action_latent_idx": 4,
                "future_proprio_latent_idx": 5, "future_wrist_image_latent_idx": 6,
                "future_image_latent_idx": 7, "value_latent_idx": 8}


def numpy_value(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        # NumPy has no native torch.bfloat16 representation.
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    return np.asarray(value)


def validate_layout(block_shape, data_batch=None):
    """Validate observed block [B,T,H,W,D]; never infer an arbitrary history T."""
    shape = tuple(int(i) for i in block_shape)
    if len(shape) != 5 or min(shape) < 1 or shape[1] != 9:
        raise ValueError("Require actual LIBERO block shape [B,9,H,W,D]")
    if data_batch is not None:
        for name, expected in INDEX_FIELDS.items():
            values = numpy_value(data_batch[name]).reshape(-1)
            if len(values) != shape[0] or not np.all(values == expected):
                raise ValueError("Unexpected semantic slot: " + name)
        if not np.all(numpy_value(data_batch["num_conditional_frames"]) == 4):
            raise ValueError("Require the official four conditioning slots")
    return shape


def _json_numbers(values):
    """Preserve infinite noise-embedding values explicitly; reject NaNs."""
    values = numpy_value(values).astype(np.float64)
    if np.isnan(values).any():
        raise ValueError("Observed noise metadata contains NaN")
    def scalar_or_list(value):
        if isinstance(value, list):
            return [scalar_or_list(item) for item in value]
        return ("+inf" if value > 0 else "-inf") if math.isinf(value) else value
    return scalar_or_list(values.tolist())


def capture_metadata(*, query_id, net_index, block_shape, timesteps_B_T,
                     sigma, condition_mask, use_video_condition, source_frame_id,
                     data_batch=None):
    """Use actual denoise sigma and net kwargs; neither is reconstructed from index.

    condition_mask is the real condition.condition_video_input_mask_B_C_T_H_W.
    ``timesteps_B_T`` is the net input c_noise, not the EDM sigma. The source
    frame ID is the actual post-settling policy observation ID, not evaluator t.
    """
    shape = validate_layout(block_shape, data_batch)
    if any(type(i) is not int or i < 0 for i in (query_id, net_index, source_frame_id)):
        raise ValueError("Actual query/net/frame IDs must be nonnegative integers")
    if type(use_video_condition) is not bool:
        raise ValueError("Record actual use_video_condition as an explicit bool")
    step = numpy_value(timesteps_B_T)
    if step.shape != (shape[0], 9):
        raise ValueError("Record actual per-slot net timesteps [B,9]")
    raw_sigma = numpy_value(sigma)
    if raw_sigma.shape not in ((shape[0],), (shape[0], 1), (shape[0], 9)):
        raise ValueError("Record actual raw denoise sigma [B], [B,1] or [B,9]")
    if not np.isfinite(raw_sigma).all() or (raw_sigma <= 0).any():
        raise ValueError("Sampling sigma must be finite and positive")
    mask = numpy_value(condition_mask)
    if mask.ndim != 5 or mask.shape[0] != shape[0] or mask.shape[2] != 9 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Require actual binary condition mask [B,C,9,H,W]")
    slot_state = []
    for slot in range(9):
        values = mask[:, :, slot]
        if np.all(values == 1):
            slot_state.append("observed_condition" if use_video_condition else "zeroed_condition")
        elif np.all(values == 0):
            slot_state.append("generated")
        else:
            slot_state.append("mixed_condition_mask")
    return {"query_id": query_id, "net_index": net_index, "source_frame_id": source_frame_id,
            "block_shape": list(shape), "roles": list(ROLES), "history_slots": [],
            "current_visual_slots": list(CURRENT_VISUAL), "future_visual_slots": list(FUTURE_VISUAL),
            "slot_state": slot_state, "use_video_condition": use_video_condition,
            "fixed_libero_condition_mask_verified": all(
                slot_state[i] == ("observed_condition" if use_video_condition else "zeroed_condition")
                for i in range(4)) and all(slot_state[i] == "generated" for i in range(4,9)),
            "future_visual_generated": all(slot_state[i] == "generated" for i in FUTURE_VISUAL),
            "raw_denoise_sigma": _json_numbers(raw_sigma),
            "net_c_noise_B_T": _json_numbers(step),
            "noise_metadata_source": "actual model.denoise sigma and net.forward timesteps_B_T",
            "future_ground_truth": "unavailable for generated image content",
            "formal_kpi": False, "clean_benchmark": False}


def extract_visual_keys(key, block_shape):
    """Preserve [B,2,H,W,heads,head_dim] for each actual visual role group."""
    b, t, h, w, _ = validate_layout(block_shape)
    if key.ndim != 4 or key.shape[0] != b or key.shape[1] != t * h * w:
        raise ValueError("Require compute_qkv key [B,9*H*W,heads,head_dim]")
    grid = key.detach().reshape(b, t, h, w, key.shape[2], key.shape[3])
    return {"current": grid[:, list(CURRENT_VISUAL)], "future": grid[:, list(FUTURE_VISUAL)]}


def extract_pre_norm_visual_keys(projected_key, block_shape, *, num_heads, head_dim):
    """Slice actual self_attn.k_proj output BEFORE RMSNorm and rotary position.

    Hook ``k_proj`` rather than undoing normalization/RoPE on compute_qkv's
    output. Nothing is normalized, cast, averaged, or synthesized here.
    """
    b, t, h, w, _ = validate_layout(block_shape)
    if (type(num_heads) is not int or type(head_dim) is not int or min(num_heads,head_dim)<1
            or tuple(projected_key.shape) != (b,t*h*w,num_heads*head_dim)):
        raise ValueError("Require actual k_proj [B,9*H*W,num_heads*head_dim] and matching head configuration")
    return extract_visual_keys(projected_key.reshape(b,t*h*w,num_heads,head_dim), block_shape)


def preprocessing_metadata(*, flip_images, use_jpeg_compression, trained_with_image_aug,
                           vae_spatial_stride, dit_patch_size, policy_image_shapes,
                           model_image_size=224):
    """Declare actual evaluator/model settings without applying a proxy mask.

    Supply inspected cfg/tokenizer/net values, not assumptions. Image shapes
    are policy observation H/W/C in wrist,primary order before JPEG/resize.
    """
    if not all(type(v) is bool for v in (flip_images,use_jpeg_compression,trained_with_image_aug)):
        raise ValueError("Require actual boolean evaluator preprocessing flags")
    if model_image_size != 224 or vae_spatial_stride != 8 or dit_patch_size != 2:
        raise ValueError("Unsupported nominal geometry; require verified official224/VAE8/DiT2")
    shapes = [list(s) for s in policy_image_shapes]
    if len(shapes)!=2 or any(len(s)!=3 or min(s)<1 or s[2]!=3 for s in shapes):
        raise ValueError("Require actual wrist/primary observation [H,W,3] shapes")
    crop = int(model_image_size*math.sqrt(.9)) if trained_with_image_aug else model_image_size
    offset = int(round((model_image_size-crop)/2.0))
    return {"camera_order": ["wrist", "primary"], "observation_shapes_HWC": shapes,
            "extraction_vertical_flip": flip_images,
            "jpeg_enabled": use_jpeg_compression, "jpeg_quality": 95 if use_jpeg_compression else None,
            "initial_resize": {"implementation": "PIL.Image.resize default RGB resampling", "size": [224,224]},
            "center_crop_enabled": trained_with_image_aug, "center_crop_size": [crop,crop],
            "center_crop_top_left": [offset,offset],
            "final_resize": {"enabled": trained_with_image_aug, "implementation": "torchvision tensor bilinear",
                             "size": [224,224], "antialias": True},
            "vae_spatial_stride": vae_spatial_stride, "dit_spatial_patch": dit_patch_size,
            "nominal_grid": [14,14], "generated_future_pixel_gt_available": False,
            "operation_order": ["observation extraction flip if enabled", "JPEG95 if enabled",
                                "PIL resize224", "center212 crop then bilinear resize224 if image_aug enabled"]}


def action_to_visual_attention(q, k, metadata, *, include_future=True, query_chunk=32, top_fraction=.15):
    """All-key softmax followed by action-query/head mean and visual selection.

    Default official LIBERO is dense no_mask attention with scale 1/sqrt(D).
    Caller must verify that backend/mask contract before calling this function.
    It does not claim fused-kernel bitwise equality. Saving maps permits later GT
    joins; current and generated-future maps must retain distinct role labels.
    """
    import torch

    b, t, h, w, _ = validate_layout(metadata["block_shape"])
    if b != 1 or q.ndim != 4 or q.shape != k.shape or q.shape[0] != 1 or q.shape[1] != t*h*w:
        raise ValueError("Require real single-sample self-attention Q/K [1,9*H*W,heads,D]")
    if type(query_chunk) is not int or query_chunk < 1 or not 0 < top_fraction <= 1:
        raise ValueError("Invalid bounded attention settings")
    if include_future and metadata.get("future_visual_generated") is not True:
        raise ValueError("Future visual slots are not verified as generated")
    per = h*w
    action = q[0, 4*per:5*per].detach().float().permute(1, 0, 2)
    keys = k[0].detach().float().permute(1, 2, 0)
    sums = torch.zeros(t*per, device=q.device, dtype=torch.float32)
    for start in range(0, per, query_chunk):
        probs = (action[:, start:start+query_chunk] @ keys / math.sqrt(q.shape[-1])).softmax(-1)
        sums += probs.sum(dim=(0, 1))
    all_key_mean = sums / (q.shape[2]*per)
    visual_slots = CURRENT_VISUAL + (FUTURE_VISUAL if include_future else ())
    maps = all_key_mean.reshape(t, h, w)[list(visual_slots)]
    mass = maps.sum()
    if not torch.isfinite(maps).all() or not bool(mass > 0):
        raise ValueError("Invalid or numerically zero visual attention mass")
    normalized = maps / mass
    top_count = max(1, math.ceil(normalized.numel()*top_fraction))
    return {"attention_all_key_denominator": maps,
            "attention_visual_normalized": normalized,
            "visual_slots": list(visual_slots), "heads": q.shape[2], "action_queries": per,
            "all_key_count": t*per, "attention_mass_on_visual_keys": float(mass.item()),
            "top_fraction": top_fraction, "top_count": top_count,
            "top_visual_normalized_mass": float(normalized.flatten().topk(top_count).values.sum().item()),
            "source": "recomputed float32 from actual normalized/RoPE compute_qkv QK; dense no_mask",
            "reduction": "mean over all action-slot queries and heads after all-key softmax"}


def nominal_gt_patch_mask(foreground_upright, *, image_size=224, trained_with_image_aug=True,
                          vae_stride=8, dit_patch=2, observed_grid=(14, 14)):
    """Project actual simulator geometry into nominal token cells, not VAE RF.

    Input is the real segmentation AFTER the official vertical flip. Geometric
    order is full-frame PIL resize to224, center crop int(224*sqrt(.9))=212,
    torchvision resize to224. JPEG95 precedes those transforms but has no
    geometric coordinate transform. We OR raw geometry pixel cells intersecting
    the inverse-projected token rectangle. This is explicitly nominal geometric
    occupancy, NOT interpolation/JPEG support or generated-image segmentation.
    """
    mask = numpy_value(foreground_upright)
    if mask.dtype != np.bool_ or mask.ndim != 2 or min(mask.shape) < 1:
        raise ValueError("Require actual upright boolean foreground [H,W]")
    if type(trained_with_image_aug) is not bool or image_size != 224 or vae_stride != 8 or dit_patch != 2 or tuple(observed_grid) != (14, 14):
        raise ValueError("Only the verified official 224 / VAE8 / DiT2 / 14x14 layout is supported")
    crop = int(image_size*math.sqrt(.9)) if trained_with_image_aug else image_size
    offset = int(round((image_size-crop)/2.0))
    edges = np.arange(15, dtype=np.float64) / 14 * crop + offset
    y = edges * mask.shape[0]/image_size
    x = edges * mask.shape[1]/image_size
    result = np.zeros((14,14), dtype=np.bool_)
    for iy in range(14):
        for ix in range(14):
            y0, y1 = max(0, int(math.floor(y[iy]))), min(mask.shape[0], int(math.ceil(y[iy+1])))
            x0, x1 = max(0, int(math.floor(x[ix]))), min(mask.shape[1], int(math.ceil(x[ix+1])))
            result[iy, ix] = mask[y0:y1, x0:x1].any()
    return result, {"source": "actual simulator geometry", "projection": "nominal geometric token-cell occupancy",
                    "input_orientation": "already official vertical flip; never flip twice",
                    "model_image_size": image_size, "crop_size": crop, "crop_top_left": [offset,offset],
                    "vae_stride": vae_stride, "dit_patch": dit_patch, "observed_grid": list(observed_grid),
                    "receptive_field_ground_truth": False, "generated_future_ground_truth": False,
                    "jpeg": "official JPEG95 before resize; no geometric coordinate change"}


def endpoint_reference(*, source_frame_id, executed_frame_ids, chunk_size=16):
    """Return only an actually executed full-chunk endpoint; never pad a tail."""
    if type(source_frame_id) is not int or source_frame_id < 0 or chunk_size != 16:
        raise ValueError("Require actual source frame and official chunk_size=16")
    ids = list(executed_frame_ids)
    expected = list(range(source_frame_id+1, source_frame_id+1+chunk_size))
    if ids != expected:
        return {"available": False, "endpoint_frame_id": None,
                "reason": "full contiguous actual16-action endpoint unavailable; no padding or relabeling"}
    return {"available": True, "endpoint_frame_id": ids[-1],
            "scope": "realized rollout endpoint reference for predicted future; not generated-image pixel GT",
            "future_fmr_available": False}
