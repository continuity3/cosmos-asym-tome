#!/usr/bin/env python3
"""Actual-input Cosmos stage profiling and full-asymmetric Oracle ABAB study.

Each measured pass owns 10 warmup and 100 unfiltered adjacent A/B pairs. Clean
wall-clock comparisons have no CUDA-event, diagnostic-hook or QK wrappers.
Stage/DiT CUDA profiling is a separate pass and is labelled as instrumented.
The model is already loaded by the official offline LIBERO evaluator.
"""
from __future__ import annotations

import copy
import ast
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time
import types
import textwrap
import uuid

from cosmos_oracle_benchmark import (
    RNGState, SLOT_NAMES, WARMUPS, SAMPLES, atomic_json, describe_result,
    gpu_audit, input_fingerprint, paired_statistics, sample_statistics,
    validate_audit,
)

PROFILE_REPORT = "cosmos_profile_breakdown.json"
BENCHMARK_REPORT = "cosmos_full_asym_oracle_benchmark.json"
PROFILE_ARMS = ("visual75", "full_asym")
COMPONENTS = (
    "preprocess_h2d", "vae_encode", "dit_5_steps",
    "vae_decode", "postprocess_other",
)


def future_decode_dependency_audit(original):
    """Validation-only source proof, supplemented by same-arm runtime equality.

    The optional helper receives a clone of the joint latent. Action extraction
    precedes the helper; value extraction follows it from the original latent.
    No source inspection executes inside any measured get_action.
    """
    module = importlib.import_module(original.__module__)
    if getattr(module, "get_action", None) is not original:
        raise RuntimeError("Cannot locate the actual original official get_action")
    helper = getattr(module, "get_future_images_from_generated_samples", None)
    if not callable(helper):
        raise RuntimeError("Official future-pixel helper is unavailable")
    source = textwrap.dedent(inspect.getsource(original))
    helper_source = textwrap.dedent(inspect.getsource(helper))
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    def named(name):
        return [node for node in calls if isinstance(node.func, ast.Name) and node.func.id == name]
    action, future, value = (named(name) for name in (
        "extract_action_chunk_from_latent_sequence", "get_future_images_from_generated_samples", "extract_value_from_latent_sequence"))
    if len(action) != 1 or len(future) != 1 or len(value) != 1:
        raise RuntimeError("Official extraction/decode call graph differs from the audited policy")
    clone = future[0].args[1] if len(future[0].args) > 1 else None
    clone_ok = (isinstance(clone, ast.Call) and isinstance(clone.func, ast.Attribute)
        and clone.func.attr == "clone" and isinstance(clone.func.value, ast.Name)
        and clone.func.value.id == "generated_latent_with_action")
    action_arg = action[0].args[0] if action[0].args else None
    value_arg = value[0].args[0] if value[0].args else None
    original_latent = all(isinstance(node, ast.Name) and node.id == "generated_latent_with_action"
                          for node in (action_arg, value_arg))
    if not (action[0].lineno < future[0].lineno < value[0].lineno and clone_ok and original_latent):
        raise RuntimeError("Future helper is not proven independent of action/value extraction")
    if "model.decode(sample)" not in helper_source:
        raise RuntimeError("Future helper no longer contains the audited full-latent VAE decode")
    return {"action_only_safe": True, "source_file": inspect.getsourcefile(original),
        "get_action_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "future_helper_source_sha256": hashlib.sha256(helper_source.encode()).hexdigest(),
        "source_order": ["extract actions from original latent", "decode clone for optional future pixels", "extract value from original latent"],
        "future_decode_receives_latent_clone": True, "action_and_value_use_original_joint_latent": True,
        "runtime_same_arm_bitwise_check_required": True,
        "claim_scope": "Batch-one LIBERO action/value inference; future pixel visualization is omitted"}, module


def abab_sequence(oracle_arm):
    if oracle_arm not in ("visual75", "full_asym", "full_asym_action_only"):
        raise ValueError("Unknown actual-study comparison arm")
    for pair_index in range(WARMUPS + SAMPLES):
        for arm in ("baseline", oracle_arm):
            yield pair_index, arm, pair_index >= WARMUPS


def nonnegative_statistics(values, *, expected=SAMPLES):
    if (len(values) != expected or any(type(x) not in (int, float) or
            not math.isfinite(x) or x < 0 for x in values)):
        raise ValueError("Require exactly 100 finite nonnegative component samples")
    return {"samples": len(values), "mean_ms": statistics.mean(values),
            "std_ms": statistics.pstdev(values), "std_definition": "population",
            "minimum_ms": min(values), "maximum_ms": max(values)}


def summarize_profile(rows):
    """Aggregate mutually exclusive CUDA ledger, retaining nested DiT separately."""
    if len(rows) != SAMPLES:
        raise ValueError("A complete profile requires all 100 formal samples")
    samples = [row["profile"] for row in rows]
    totals = [sample["total_cuda_ms"] for sample in samples]
    total = sample_statistics(totals)
    wall = sample_statistics([row["wall_ms"] for row in rows])
    components = {}
    for name in COMPONENTS:
        values = [sample["components"][name]["cuda_ms"] for sample in samples]
        result = nonnegative_statistics(values)
        result["share_of_cuda_total_percent"] = 100 * result["mean_ms"] / total["mean_ms"]
        result["host_submission"] = nonnegative_statistics([sample["components"][name]["host_ms"] for sample in samples])
        result["host_submission"]["share_of_synchronized_wall_percent"] = 100 * result["host_submission"]["mean_ms"] / wall["mean_ms"]
        components[name] = result
    for sample in samples:
        difference = abs(sum(item["cuda_ms"] for item in sample["components"].values()) - sample["total_cuda_ms"])
        if difference > max(.02, sample["total_cuda_ms"] * 1e-5):
            raise ValueError("CUDA component ledger is not mutually exclusive and exhaustive")
    selected = nonnegative_statistics([sample["selected_24_blocks"]["cuda_ms"] for sample in samples])
    selected["share_of_cuda_total_percent"] = 100 * selected["mean_ms"] / total["mean_ms"]
    selected["share_of_dit_percent"] = 100 * selected["mean_ms"] / components["dit_5_steps"]["mean_ms"]
    return {"cuda_total": total, "components": components,
            "selected_24_blocks_nested_in_dit": selected,
            "sampler_inclusive": nonnegative_statistics([sample["sampler_inclusive"]["cuda_ms"] for sample in samples]),
            "profile_wall_clock": wall,
            "component_total_share_percent": sum(row["share_of_cuda_total_percent"] for row in components.values()),
            "component_ledger_definition": "Five exclusive CUDA-event intervals sum to the total interval; selected blocks and sampler interval are nested, never added again"}


class CosmosFullAsymStudy:
    def __init__(self, model, out, *, seed=195, block_start=2, block_end=None,
                 lowdim_grid=1, allowed_resident_gpu_pids=(), validation_only=False,
                 emit=None, gpu_id="0", torch_module=None, audit_callback=None,
                 provenance=None):
        if type(block_start) is not int or block_start < 2:
            raise ValueError("Protect at least the first two blocks")
        if type(lowdim_grid) is not int or lowdim_grid not in (1, 2):
            raise ValueError("Low-dimensional slots must use a 1x1 or 2x2 grid")
        if any(type(pid) is not int or pid <= 0 for pid in allowed_resident_gpu_pids):
            raise ValueError("Allowed resident GPU PIDs must be explicit positive integers")
        self.model, self.net = model, model.net
        self.out = Path(out)
        for name in (PROFILE_REPORT, BENCHMARK_REPORT):
            if (self.out / name).exists():
                raise FileExistsError("Preserving an existing report; select a new run directory")
        self.seed, self.block_start, self.block_end = seed, block_start, block_end
        self.lowdim_grid = lowdim_grid
        self.allowed_resident_gpu_pids = tuple(allowed_resident_gpu_pids)
        self.validation_only, self.emit, self.gpu_id = validation_only, emit, gpu_id
        if torch_module is None:
            import torch as torch_module
        self.torch = torch_module
        self.audit_callback = audit_callback or (lambda: gpu_audit(gpu_id))
        self.completed_calls = 0
        common = {"schema_version": 1, "run_id": self.out.name, "attempt_id": str(uuid.uuid4()),
            "started_at_unix": time.time(), "status": "running", "stage": "initializing",
            "study_kind": "cosmos_full_asym_and_breakdown", "validation_only": validation_only,
            "warmups_per_arm_per_comparison": WARMUPS, "formal_samples_per_arm_per_comparison": SAMPLES,
            "planned_timed_calls": 0 if validation_only else 8 * (WARMUPS + SAMPLES),
            "completed_timed_calls": 0, "comparisons": {}, "validation": {}, "gpu_audits": [],
            "all_samples_retained": True, "sequence": "ABAB at individual get_action granularity, separate 10+100 pairs in each pass",
            "timing_passes_are_separate": True, "diagnostic_hooks_installed_during_timing": False,
            "qk_recomputation_during_timing": False, "custom_attention_mask": None,
            "semantic_slots": SLOT_NAMES, "action_slot": 4, "action_slot_compressed": False,
            "visual_slots": [2, 3, 6, 7], "lowdim_slots": [0, 1, 5, 8],
            "full_tokens": 1764, "visual75_tokens": 1176,
            "full_asym_tokens": 392 + 4 * lowdim_grid ** 2,
            "allowed_resident_gpu_pids": list(self.allowed_resident_gpu_pids),
            "formal_kpi": False, "exclusive_gpu_audit_passed": False, "phase2_gate": "not_passed",
            "quality_evaluation": {"status": "not_performed", "task_success_claim": False},
            "provenance": copy.deepcopy(provenance or {}),
            "state_restore_outside_timing": ["Python RNG", "NumPy RNG", "Torch CPU RNG", "all CUDA RNG", "deep copy of the same actual official observation"]}
        self.profile = copy.deepcopy(common)
        self.profile["report_kind"] = "cuda_events_breakdown_and_pure_dit"
        self.profile["timing_scope"] = "Separate CUDA-event-instrumented get_action pass; pure DiT is sum of actual five net.forward intervals, scheduler-inclusive sampler also reported"
        self.benchmark = copy.deepcopy(common)
        self.benchmark["report_kind"] = "clean_full_asymmetric_wall_clock"
        self.benchmark["timing_scope"] = "Synchronized wall clock around official get_action, with no CUDA-event/stage/diagnostic wrappers; separate normal-output and action-only comparisons"
        self.events = []

    def save(self):
        for name, document in ((PROFILE_REPORT, self.profile), (BENCHMARK_REPORT, self.benchmark)):
            document["completed_timed_calls"] = self.completed_calls
            atomic_json(self.out / name, document)

    def common(self, key, value):
        self.profile[key] = copy.deepcopy(value)
        self.benchmark[key] = copy.deepcopy(value)

    def progress(self, kind, **data):
        row = {"timestamp_unix": time.time(), "kind": kind, "completed_timed_calls": self.completed_calls,
               "planned_timed_calls": self.benchmark["planned_timed_calls"], **data}
        for document in (self.profile, self.benchmark):
            document["stage"] = kind
            document["progress"] = {"stage": kind, "completed": self.completed_calls,
                "total": document["planned_timed_calls"], **data}
        self.save()
        with (self.out / "cosmos_full_asym_events.jsonl").open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if self.emit is not None:
            self.emit(kind, **{key: value for key, value in row.items() if key != "kind"})

    def audit(self, stage):
        row = validate_audit(self.audit_callback(), self_pid=os.getpid(),
                             allowed_resident_gpu_pids=self.allowed_resident_gpu_pids)
        row["stage"] = stage
        for document in (self.profile, self.benchmark):
            document["gpu_audits"].append(copy.deepcopy(row))
        return row

    def prepared_call(self, args):
        self.rng.restore()
        prepared = list(args)
        prepared[3] = copy.deepcopy(self.observation)
        return prepared

    def restored_call(self, original, args, kwargs):
        return original(*self.prepared_call(args), **kwargs)

    def _measure_comparison(self, oracle_arm, plan, original, args, kwargs, *,
                            profile=False, action_only=False):
        """Installation, RNG and copies precede timing; restoration follows it."""
        from contextlib import nullcontext
        from cosmos_profile_breakdown import CosmosGetActionProfiler, ActionOnlyFutureDecode
        document = self.profile if profile else self.benchmark
        key = oracle_arm if not action_only else "action_only"
        rows = {"baseline": {"warmup": [], "samples": []}, oracle_arm: {"warmup": [], "samples": []}}
        comparison = {"status": "running", "pass_kind": "cuda_events_profile" if profile else "clean_wall_clock",
            "future_pixel_decode_skipped": action_only, "arms": rows, "execution_order": [],
            "cuda_event_wrappers_installed": profile, "diagnostic_hooks_installed": False}
        document["comparisons"][key] = comparison
        event_profiler = (CosmosGetActionProfiler(self.model, torch_module=self.torch,
            block_start=self.block_start, block_end=plan.block_end,
            expected_dit_calls=5).prepare() if profile else None)
        self.audit(key + ("_profile" if profile else "_clean") + "_before")
        for pair_index, arm, measured in abab_sequence(oracle_arm):
            if arm != "baseline": plan.install()
            try:
                context = ActionOnlyFutureDecode(self.cosmos_utils) if action_only else nullcontext()
                with context:
                    prepared = self.prepared_call(args)
                    torch = self.torch
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    if profile:
                        # Wrapper creation and preallocation/priming are untimed.
                        with event_profiler as profiler:
                            result, sample = profiler.measure(lambda: original(*prepared, **kwargs))
                            elapsed_ms = sample["wall_ms"]
                    else:
                        start = time.perf_counter()
                        result = original(*prepared, **kwargs)
                        torch.cuda.synchronize()
                        elapsed_ms = (time.perf_counter() - start) * 1000
                        sample = None
                    item = {"pair_index": pair_index, "sample_index": pair_index - WARMUPS if measured else None,
                        "arm": arm, "wall_ms": elapsed_ms,
                        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                        "allocated_after_bytes": int(torch.cuda.memory_allocated()), "timestamp_unix": time.time()}
                    if sample is not None: item["profile"] = sample
                    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                        raise RuntimeError("Invalid actual wall-clock sample")
                    del result
            finally:
                if arm != "baseline": plan.close()
            rows[arm]["samples" if measured else "warmup"].append(item)
            comparison["execution_order"].append({"pair_index": pair_index, "arm": arm, "measured": measured})
            self.completed_calls += 1
            if arm != "baseline" and (pair_index + 1) % 10 == 0:
                if input_fingerprint(args, kwargs) != self.input_sha256:
                    raise RuntimeError("Official input mutated during repeated get_action")
                self.audit(key + ("_profile" if profile else "_clean") + "_pair_" + str(pair_index + 1))
            self.progress("cosmos_full_asym_progress", comparison=key, profile=profile,
                pair_index=pair_index, arm=arm, measured=measured,
                warmups_done=min(pair_index + 1, WARMUPS), formal_done=max(0, pair_index + 1 - WARMUPS))
        baseline = rows["baseline"]["samples"]
        oracle = rows[oracle_arm]["samples"]
        comparison["statistics"] = paired_statistics([r["wall_ms"] for r in baseline], [r["wall_ms"] for r in oracle])
        comparison["statistics"]["meets_25_percent_reduction"] = comparison["statistics"]["wall_clock_reduction_fraction"] >= .25
        for arm, statkey in (("baseline", "baseline"), (oracle_arm, "oracle")):
            formal = rows[arm]["samples"]
            rows[arm]["samples_ms"] = [r["wall_ms"] for r in formal]
            comparison["statistics"][statkey]["peak_allocated_bytes"] = max(r["peak_allocated_bytes"] for r in formal)
            comparison["statistics"][statkey]["peak_reserved_bytes"] = max(r["peak_reserved_bytes"] for r in formal)
            if profile: rows[arm]["summary"] = summarize_profile(formal)
        if profile:
            comparison["pure_dit_statistics"] = paired_statistics(
                [r["profile"]["components"]["dit_5_steps"]["cuda_ms"] for r in baseline],
                [r["profile"]["components"]["dit_5_steps"]["cuda_ms"] for r in oracle])
            comparison["pure_dit_statistics"]["scope"] = "Sum of the actual five DiT net.forward CUDA-event intervals inside the same official get_action; excludes EDM sampler CPU/scheduler gaps and VAE"
            comparison["sampler_inclusive_statistics"] = paired_statistics(
                [r["profile"]["sampler_inclusive"]["cuda_ms"] for r in baseline],
                [r["profile"]["sampler_inclusive"]["cuda_ms"] for r in oracle])
        comparison["status"] = "completed"
        self.progress("cosmos_full_asym_comparison_completed", comparison=key, profile=profile,
                      reduction=comparison["statistics"]["wall_clock_reduction_fraction"])

    def _capture_native(self, original, args, kwargs):
        """Validation-only source semantics/RoPE/autocast observation."""
        torch = self.torch
        captured = {"net_calls": [], "full_rope": None, "denoise_context": None,
                    "cuda_autocast_enabled": [], "vae_encode": [], "vae_decode": []}
        old = self.model.denoise
        had = "denoise" in self.model.__dict__
        old_attr = self.model.__dict__.get("denoise")
        handles, method_patches = [], []
        def shape_description(value):
            if hasattr(value, "shape"):
                return {"shape": list(value.shape), "dtype": str(getattr(value, "dtype", None))}
            if isinstance(value, (list, tuple)):
                return [shape_description(item) for item in value]
            return {"type": type(value).__name__}
        def patch_vae(name, category):
            original = getattr(self.model, name)
            had_local = name in self.model.__dict__
            previous = self.model.__dict__.get(name)
            def wrapper(*a, **k):
                value = a[0] if a else next(iter(k.values()), None)
                row = {"input": shape_description(value)}
                result = original(*a, **k)
                row["output"] = shape_description(result)
                captured[category].append(row)
                return result
            setattr(self.model, name, wrapper)
            method_patches.append((name, had_local, previous))
        def denoise(module_self, *a, **k):
            sigma = k.get("sigma", a[1] if len(a) > 1 else None)
            condition = k.get("condition", a[2] if len(a) > 2 else None)
            if sigma is None or condition is None:
                raise RuntimeError("Missing actual joint-denoising context")
            previous = captured["denoise_context"]
            captured["denoise_context"] = {"sigma": sigma, "condition": condition}
            try: return old(*a, **k)
            finally: captured["denoise_context"] = previous
        def net_pre(module, inputs, k):
            value = inputs[0] if inputs else k.get("x_B_C_T_H_W")
            timesteps = k.get("timesteps_B_T", inputs[1] if len(inputs) > 1 else None)
            fps = k.get("fps", inputs[3] if len(inputs) > 3 else None)
            context = captured["denoise_context"]
            if value is None or context is None or timesteps is None:
                raise RuntimeError("Actual net call lacks verified nine-slot context")
            import cosmos_diagnostics as semantics
            condition = context["condition"]
            metadata = semantics.capture_metadata(query_id=0, net_index=len(captured["net_calls"]),
                block_shape=(value.shape[0], 9, 14, 14, self.net.model_channels),
                timesteps_B_T=timesteps, sigma=context["sigma"],
                condition_mask=condition.condition_video_input_mask_B_C_T_H_W,
                use_video_condition=bool(condition.use_video_condition), source_frame_id=0)
            if not metadata["fixed_libero_condition_mask_verified"] or not metadata["use_video_condition"]:
                raise RuntimeError("Actual input is outside official nine-slot conditioning contract")
            captured["net_calls"].append({"shape": list(value.shape), "dtype": str(value.dtype),
                "fps": None if fps is None else (fps.detach().cpu().tolist() if hasattr(fps, "detach") else fps),
                "joint_conditioning": metadata})
        def first_block_pre(module, inputs, k):
            autocast = bool(torch.is_autocast_enabled("cuda"))
            captured["cuda_autocast_enabled"].append(autocast)
            if autocast: raise RuntimeError("Audited BF16 path must not enable CUDA autocast")
            rope = k.get("rope_emb_L_1_1_D", inputs[3] if len(inputs) > 3 else None)
            if rope is None: raise RuntimeError("No actual full-grid RoPE")
            if captured["full_rope"] is None: captured["full_rope"] = rope.detach().clone()
            elif not torch.equal(captured["full_rope"], rope):
                raise RuntimeError("Fixed-cache input produced multiple different native RoPE tables")
        try:
            self.model.denoise = types.MethodType(denoise, self.model)
            patch_vae("encode", "vae_encode")
            patch_vae("decode", "vae_decode")
            handles = [self.net.register_forward_pre_hook(net_pre, with_kwargs=True),
                       self.net.blocks[0].register_forward_pre_hook(first_block_pre, with_kwargs=True)]
            result = self.restored_call(original, args, kwargs)
        finally:
            for handle in handles: handle.remove()
            for name, had_local, previous in reversed(method_patches):
                if had_local: setattr(self.model, name, previous)
                else: self.model.__dict__.pop(name, None)
            if had: self.model.denoise = old_attr
            else: self.model.__dict__.pop("denoise", None)
        if len(captured["net_calls"]) != 5 or any(row["shape"][2] != 9 for row in captured["net_calls"]):
            raise RuntimeError("Require actual five-step complete-nine-slot official DiT")
        return result, captured

    def run(self, original_get_action, args, kwargs):
        from cosmos_oracle import FixedVisualOracle, CachedCosmosRoPE
        from cosmos_full_asym_oracle import FullAsymOracle
        from cosmos_oracle_audit import snapshot_hooks, describe_no_mask_backend, profile_fused_call
        from cosmos_profile_breakdown import ActionOnlyFutureDecode, CosmosGetActionProfiler
        torch = self.torch
        kwargs = dict(kwargs)
        if len(args) < 5 or args[1] is not self.model:
            raise ValueError("Study must receive the actual already-loaded official model and get_action input")
        if kwargs.get("randomize_seed", False) or (len(args) > 6 and args[6]):
            raise ValueError("Fixed-RNG paired inference cannot use randomized policy seeds")
        if self.block_end is not None and self.block_end > len(self.net.blocks) - 2:
            raise ValueError("Protect at least the last two blocks")
        self.observation = copy.deepcopy(args[3])
        self.input_sha256 = input_fingerprint(args, kwargs)
        self.common("input", {"sha256": self.input_sha256, "source": "first actual official LIBERO observation after reset and settling actions",
            "task_label": args[4] if isinstance(args[4], str) else "actual cached task embedding",
            "fixed_policy_seed": kwargs.get("seed", args[5] if len(args) > 5 else 1), "randomize_seed": False,
            "input_unchanged_after_benchmark": False})
        previous_input = self.benchmark["provenance"].get("preceding_oracle_input_sha256")
        self.common("preceding_oracle_input_sha256_match", None if previous_input is None else self.input_sha256 == previous_input)
        self.rng = RNGState(torch)
        self.common("hardware_runtime", {"python": platform.python_version(), "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "worker_pid": os.getpid(),
            "cuda_device_name": torch.cuda.get_device_name(), "cuda_device_capability": list(torch.cuda.get_device_capability())})
        original_hooks = snapshot_hooks(self.net)
        self.common("original_hook_snapshot", original_hooks)
        backend = describe_no_mask_backend(self.net)
        self.common("attention_configuration", backend)
        if backend.get("all_self_attention_no_mask") is not True:
            raise RuntimeError("Cannot prove official dense no-mask attention backend")
        self.common("source_sha256", {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("cosmos_oracle.py", "cosmos_oracle_benchmark.py", "cosmos_oracle_audit.py",
                         "cosmos_full_asym_oracle.py", "cosmos_full_asym_benchmark.py", "cosmos_profile_breakdown.py")})
        plans, cached = {}, None
        self.audit("before_validation")
        try:
            baseline_result, captured = self._capture_native(original_get_action, args, kwargs)
            native = describe_result(baseline_result, torch=torch)
            self.common("actual_denoiser", {"calls": captured["net_calls"], "call_count": 5,
                "batch_sizes": sorted({row["shape"][0] for row in captured["net_calls"]}),
                "cfg_batch_doubling_observed": any(row["shape"][0] > 1 for row in captured["net_calls"]),
                "cuda_autocast_enabled_during_validation": any(captured["cuda_autocast_enabled"]),
                "compute_bound_claim_verified": False})
            self.common("actual_vae", {"encode_calls": captured["vae_encode"], "decode_calls": captured["vae_decode"],
                "encode_scope": "Official raw video assembly including repeated camera observations and blank/control placeholders, not just two RGB frames",
                "decode_scope": "Official future-pixel helper decodes the complete joint latent, then retains two future camera images"})
            plans["visual75"] = FixedVisualOracle(self.net, compression=.75,
                block_start=self.block_start, block_end=self.block_end, grid=(14, 14))
            plans["full_asym"] = FullAsymOracle(self.net, lowdim_grid=self.lowdim_grid,
                block_start=self.block_start, block_end=self.block_end, grid=(14, 14))
            for plan in plans.values(): plan.prepare(full_rope=captured["full_rope"])
            cached = CachedCosmosRoPE(self.net, captured["full_rope"])
            cached.install()
            self.common("shared_cached_native_rope", True)
            validation = {"native_baseline": native}
            full_outputs = {}
            for arm in ("baseline", "visual75", "full_asym"):
                if arm != "baseline": plans[arm].install()
                try:
                    result, actual_backend = profile_fused_call(lambda: self.restored_call(original_get_action, args, kwargs), self.net)
                    evidence = describe_result(result, torch=torch, reference_shape=native["generated_latent_shape"], reference_actions=native["actions"])
                    evidence["actual_fused_attention"] = actual_backend
                    if actual_backend.get("actual_fused_kernel_verified") is not True or actual_backend.get("actual_bf16_no_mask_invocations_verified") is not True:
                        raise RuntimeError("Actual fused BF16 no-mask kernel was not verified for " + arm)
                    if arm == "baseline":
                        self._require_equal_actions_and_latent(result, baseline_result)
                        evidence["cached_rope_bitwise_equal_native_baseline"] = True
                    else: evidence["oracle_plan"] = plans[arm].metadata()
                    with CosmosGetActionProfiler(self.model, torch_module=torch,
                            block_start=self.block_start, block_end=plans["full_asym"].block_end,
                            expected_dit_calls=5).prepare() as contract_profiler:
                        profiled_result, contract = contract_profiler.measure(
                            lambda: self.restored_call(original_get_action, args, kwargs))
                    self._require_equal_actions_and_latent(profiled_result, result, check_value=True)
                    evidence["profiling_contract"] = contract
                    del profiled_result
                    validation[arm] = evidence
                    if arm in ("baseline", "full_asym"): full_outputs[arm] = result
                    else: del result
                finally:
                    if arm != "baseline": plans[arm].close()
                self.common("validation", validation)
                self.progress("cosmos_full_asym_validation_arm_completed", arm=arm)
            dependency, self.cosmos_utils = future_decode_dependency_audit(original_get_action)
            self.common("future_decode_dependency", dependency)
            if not dependency.get("action_only_safe"):
                raise RuntimeError("Future decode bypass requires verified non-dependence of action/latent/value outputs")
            for arm in ("baseline", "full_asym"):
                if arm != "baseline": plans[arm].install()
                try:
                    with ActionOnlyFutureDecode(self.cosmos_utils) as action_only:
                        result = self.restored_call(original_get_action, args, kwargs)
                    if action_only.calls != 1 or result.get("future_image_predictions") != {}:
                        raise RuntimeError("Action-only validation did not skip exactly one optional future-pixel helper")
                    self._require_equal_actions_and_latent(result, full_outputs[arm], check_value=True)
                    validation[arm]["action_only_bitwise_equal_actions_generated_latent_and_value"] = True
                    validation[arm]["action_only_audit"] = action_only.metadata()
                    del result
                finally:
                    if arm != "baseline": plans[arm].close()
            full_outputs.clear()
            clean_hooks = snapshot_hooks(self.net)
            self.common("clean_hook_snapshot", clean_hooks)
            if clean_hooks != original_hooks:
                raise RuntimeError("Validation left additional hooks installed before timing")
            validation["passed"] = True
            self.common("validation", validation)
            self.audit("after_validation")
            if not self.validation_only:
                # New visual75 baseline comparison reproduces the current split.
                self._measure_comparison("visual75", plans["visual75"], original_get_action, args, kwargs, profile=True)
                self._measure_comparison("full_asym", plans["full_asym"], original_get_action, args, kwargs, profile=True)
                self._measure_comparison("full_asym", plans["full_asym"], original_get_action, args, kwargs)
                self._measure_comparison("full_asym_action_only", plans["full_asym"], original_get_action, args, kwargs, action_only=True)
                # Provide pure DiT results in the requested benchmark JSON too;
                # keep source report and instrumented scope explicit.
                self.benchmark["pure_dit"] = copy.deepcopy(self.profile["comparisons"]["full_asym"]["pure_dit_statistics"])
                self.benchmark["pure_dit"]["source_report"] = PROFILE_REPORT
                self.benchmark["pure_dit"]["separate_instrumented_pass"] = True
                self.benchmark["sampler_inclusive"] = copy.deepcopy(self.profile["comparisons"]["full_asym"]["sampler_inclusive_statistics"])
                self._add_decode_bypass_comparison()
            self.audit("after_benchmark")
            if input_fingerprint(args, kwargs) != self.input_sha256:
                raise RuntimeError("Official fixed actual input was mutated")
            inputs = copy.deepcopy(self.benchmark["input"])
            inputs["input_unchanged_after_benchmark"] = True
            self.common("input", inputs)
            exclusive = all(row["exclusive"] for row in self.benchmark["gpu_audits"])
            self.common("exclusive_gpu_audit_passed", exclusive)
            self.common("formal_kpi", not self.validation_only and exclusive)
            self.common("status", "validation_completed" if self.validation_only else "benchmark_completed")
            self.common("ended_at_unix", time.time())
            self.progress("cosmos_full_asym_benchmark_completed")
            return baseline_result
        except BaseException as exc:
            for key, value in {"status": "failed", "error_type": type(exc).__name__, "error": str(exc), "ended_at_unix": time.time()}.items():
                self.common(key, value)
            self.save()
            raise
        finally:
            for plan in plans.values(): plan.close()
            if cached is not None: cached.close()
            self.rng.restore()

    def _require_equal_actions_and_latent(self, result, reference, *, check_value=False):
        """Validation only, outside any timed sample."""
        import numpy as np
        if not self.torch.equal(result["generated_latent"].view(self.torch.uint8),
                                reference["generated_latent"].view(self.torch.uint8)):
            raise RuntimeError("Decode/cache adapter changed the jointly generated latent")
        a_actions, b_actions = np.asarray(result["actions"]), np.asarray(reference["actions"])
        if (a_actions.dtype != b_actions.dtype or a_actions.shape != b_actions.shape or
                a_actions.tobytes() != b_actions.tobytes()):
            raise RuntimeError("Decode/cache adapter changed action output")
        if check_value:
            for name in ("value_prediction",):
                if name not in result or name not in reference:
                    raise RuntimeError("Decode bypass changed value presence")
                a, b = result[name], reference[name]
                if self.torch.is_tensor(a):
                    equal = self.torch.equal(a.view(self.torch.uint8), b.view(self.torch.uint8))
                else:
                    a, b = np.asarray(a), np.asarray(b)
                    equal = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                if not equal: raise RuntimeError("Decode bypass changed value output")

    def _add_decode_bypass_comparison(self):
        """Cross-pass descriptive means; never mislabel independent runs paired."""
        normal = self.benchmark["comparisons"]["full_asym"]["statistics"]
        action = self.benchmark["comparisons"]["action_only"]["statistics"]
        result = {"paired": False, "definition": "Descriptive ratio of independent normal-output and action-only pass means; within-pass baseline/Oracle ABAB statistics are separate"}
        for key in ("baseline", "oracle"):
            a, b = normal[key]["mean_ms"], action[key]["mean_ms"]
            result[key] = {"normal_get_action_mean_ms": a, "action_only_get_action_mean_ms": b,
                "reduction_fraction": 1 - b / a, "speedup_ratio": a / b}
        self.benchmark["future_decode_bypass_effect_cross_pass"] = result
