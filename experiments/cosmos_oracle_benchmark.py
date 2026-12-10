#!/usr/bin/env python3
"""Clean actual-input ABAB benchmark for the released nine-slot Cosmos Policy.

This driver is called at the first *real* official LIBERO get_action invocation.
It loads no weights and fabricates no observations. Setup, RNG restoration,
validation, profiler calls and GPU audits are outside each wall-clock interval.
The two compression levels each have their own 110-pair baseline comparison.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time
import types
import uuid

WARMUPS = 10
SAMPLES = 100
COMPRESSION_ARMS = {"oracle50": .5, "oracle75": .75}
SLOT_NAMES = ["blank", "current_proprio", "current_wrist", "current_primary", "action",
              "future_proprio", "future_wrist", "future_primary", "value"]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def sequence(oracle_arm):
    """A/B/A/B per inference, with independent 10+100 calls for each arm."""
    if oracle_arm not in COMPRESSION_ARMS:
        raise ValueError("Select oracle50 or oracle75")
    for pair_index in range(WARMUPS + SAMPLES):
        for arm in ("baseline", oracle_arm):
            yield pair_index, arm, pair_index >= WARMUPS


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower) if lower != upper else ordered[lower]


def sample_statistics(values, *, expected=SAMPLES):
    if (len(values) != expected or any(type(x) not in (int, float) or
            not math.isfinite(x) or x <= 0 for x in values)):
        raise ValueError(f"Require exactly {expected} finite positive measured samples")
    return {"samples": len(values), "mean_ms": statistics.mean(values),
            "std_ms": statistics.pstdev(values), "std_definition": "population",
            "median_ms": percentile(values, .5), "p05_ms": percentile(values, .05),
            "p95_ms": percentile(values, .95), "minimum_ms": min(values), "maximum_ms": max(values)}


def paired_statistics(baseline, oracle):
    """Pair by actual adjacent ABAB call, retaining all 100 unfiltered pairs."""
    baseline_stats = sample_statistics(baseline)
    oracle_stats = sample_statistics(oracle)
    differences = [a - b for a, b in zip(baseline, oracle)]
    fractions = [1 - b / a for a, b in zip(baseline, oracle)]
    base_mean, oracle_mean = baseline_stats["mean_ms"], oracle_stats["mean_ms"]
    return {"baseline": baseline_stats, "oracle": oracle_stats,
            "speedup_ratio": base_mean / oracle_mean,
            "wall_clock_reduction_fraction": 1 - oracle_mean / base_mean,
            "paired_difference_ms": {"mean": statistics.mean(differences),
                "std": statistics.pstdev(differences), "minimum": min(differences), "maximum": max(differences)},
            "paired_reduction_fraction": {"mean": statistics.mean(fractions),
                "std": statistics.pstdev(fractions), "minimum": min(fractions), "maximum": max(fractions)},
            "pairs": [{"sample_index": i, "baseline_ms": a, "oracle_ms": b,
                       "difference_ms": a - b, "reduction_fraction": 1 - b / a}
                      for i, (a, b) in enumerate(zip(baseline, oracle))],
            "filtered_samples": 0, "comparison_definition": "ratio of arm means; paired descriptive statistics retained separately"}


def rollout_eligible(comparisons):
    return [name for name in COMPRESSION_ARMS if name in comparisons and
            comparisons[name].get("statistics", {}).get("wall_clock_reduction_fraction", -math.inf) >= .20]


def input_fingerprint(args, kwargs):
    """Hash the actual read-only official input, excluding the resident model."""
    import numpy as np
    if len(args) < 5:
        raise ValueError("Require actual official get_action(cfg, model, stats, obs, task, ...) arguments")
    digest = hashlib.sha256()
    def visit(value):
        if isinstance(value, np.ndarray):
            digest.update(b"ndarray:")
            digest.update(str((value.dtype.str, value.shape)).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                digest.update(str(key).encode()); visit(value[key])
        elif isinstance(value, (list, tuple)):
            for item in value: visit(item)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            digest.update(json.dumps(value, sort_keys=True, allow_nan=False).encode())
        else:
            # Inputs here are released statistics, RGB/proprio NumPy arrays and
            # a task label; unknown objects are rejected rather than repr-hashed.
            raise TypeError("Unsupported actual input fingerprint type: " + type(value).__name__)
    for value in (args[2], args[3], args[4], args[5:], kwargs): visit(value)
    return digest.hexdigest()


class RNGState:
    def __init__(self, torch):
        import numpy as np
        self.torch = torch
        self.python = random.getstate()
        self.numpy = copy.deepcopy(np.random.get_state())
        self.cpu = torch.get_rng_state().clone()
        self.cuda = [value.clone() for value in torch.cuda.get_rng_state_all()]

    def restore(self):
        import numpy as np
        random.setstate(self.python)
        np.random.set_state(copy.deepcopy(self.numpy))
        self.torch.set_rng_state(self.cpu)
        self.torch.cuda.set_rng_state_all(self.cuda)


def describe_result(result, *, torch, reference_shape=None, reference_actions=None):
    """Validation-only transfers/reductions; never called inside timed samples."""
    import numpy as np
    if not isinstance(result, dict) or "generated_latent" not in result or "actions" not in result:
        raise ValueError("Require actual official generated_latent and actions outputs")
    latent = result["generated_latent"]
    shape = list(latent.shape)
    if len(shape) != 5 or shape[2] != 9:
        raise ValueError("Actual policy output must contain all nine semantic latent slots")
    if reference_shape is not None and shape != reference_shape:
        raise ValueError("Oracle changed the complete nine-slot output shape")
    if not bool(torch.isfinite(latent).all().item()):
        raise ValueError("Actual policy output contains nonfinite latent values")
    import cosmos_diagnostics as semantics
    semantics.validate_layout((shape[0], 9, 14, 14, 1), result.get("data_batch"))
    if not isinstance(result.get("data_batch"), dict):
        raise ValueError("Actual policy returned no data_batch for slot semantic validation")
    actions = np.asarray(result["actions"], dtype=np.float64)
    if actions.shape != (16, 7) or not np.isfinite(actions).all():
        raise ValueError("Official LIBERO action chunk must be finite [16,7]")
    description = {"generated_latent_shape": shape, "all_nine_slots_finite": True,
        "latent_dtype": str(latent.dtype), "action_shape": list(actions.shape),
        "actions": actions.tolist(), "action_distribution": {
            "minimum_per_dimension": actions.min(0).tolist(), "maximum_per_dimension": actions.max(0).tolist(),
            "mean_per_dimension": actions.mean(0).tolist(), "std_per_dimension": actions.std(0).tolist(),
            "quantiles_per_dimension": {str(q): np.quantile(actions, q, axis=0).tolist() for q in (0, .05, .5, .95, 1)},
            "max_absolute": float(np.abs(actions).max()), "finite": True},
        "reasonableness_scope": "finite 16x7 output and transparent distribution/error diagnostics; no arbitrary quality threshold or task-success inference"}
    description["semantic_indices"] = {name: semantics.numpy_value(result["data_batch"][name]).reshape(-1).tolist()
                                       for name in semantics.INDEX_FIELDS}
    if reference_actions is not None:
        reference = np.asarray(reference_actions, dtype=np.float64)
        if reference.shape != actions.shape:
            raise ValueError("Baseline and Oracle action chunks have different shapes")
        error = actions - reference
        description["action_error_vs_same_input_baseline"] = {
            "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "maximum_absolute_error": float(np.abs(error).max()),
            "mae_per_dimension": np.abs(error).mean(0).tolist(),
            "reference_is_ground_truth": False}
    return description


def gpu_audit(gpu_id="0"):
    """One untimed hardware/process snapshot; unknown new owners fail closed."""
    def query(scope, fields):
        result = subprocess.run(["nvidia-smi", "--id=" + gpu_id,
            "--query-" + scope + "=" + fields, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True)
        return result.stdout.strip()
    hardware_names = ["name", "uuid", "driver_version", "memory.total", "memory.used", "memory.free",
        "utilization.gpu", "temperature.gpu", "power.draw", "clocks.current.sm", "clocks.current.memory", "pstate"]
    raw = query("gpu", ",".join(hardware_names))
    columns = [value.strip() for value in raw.splitlines()[0].split(",")]
    if len(columns) != len(hardware_names): raise ValueError("Incomplete nvidia-smi hardware audit")
    processes = []
    for line in query("compute-apps", "pid,process_name,used_memory").splitlines():
        parts = [value.strip() for value in line.split(",", 2)]
        if len(parts) != 3: raise ValueError("Incomplete nvidia-smi process audit")
        processes.append({"pid": int(parts[0]), "process_name": parts[1], "used_memory_mib": parts[2]})
    return {"timestamp_unix": time.time(), "hardware": dict(zip(hardware_names, columns)),
            "compute_processes": processes, "compute_pids": sorted({row["pid"] for row in processes})}


def validate_audit(row, *, self_pid, allowed_resident_gpu_pids):
    pids = row.get("compute_pids") if isinstance(row, dict) else None
    if not isinstance(pids, list) or any(type(pid) is not int or pid <= 0 for pid in pids):
        raise RuntimeError("GPU process audit unavailable or invalid")
    unknown = sorted(set(pids) - {self_pid} - set(allowed_resident_gpu_pids))
    if self_pid not in pids or unknown:
        raise RuntimeError("GPU audit lacks this actual worker or contains unapproved processes: " + str(unknown))
    return {**row, "self_pid": self_pid, "approved_resident_pids_present": sorted(set(pids) & set(allowed_resident_gpu_pids)),
            "unknown_compute_pids": [], "exclusive": set(pids) == {self_pid}}


class CosmosOracleBenchmark:
    def __init__(self, model, out, *, seed=195, block_start=2, block_end=None,
                 allowed_resident_gpu_pids=(), validation_only=False, emit=None,
                 gpu_id="0", torch_module=None, audit_callback=None, provenance=None):
        if type(block_start) is not int or block_start < 2:
            raise ValueError("Protect at least the first two blocks")
        self.model, self.net = model, model.net
        self.out = Path(out)
        if (self.out / "cosmos_oracle_benchmark.json").exists():
            raise FileExistsError("Preserving an existing Cosmos Oracle report; select a new run directory")
        self.seed, self.block_start, self.block_end = seed, block_start, block_end
        self.allowed_resident_gpu_pids = tuple(allowed_resident_gpu_pids)
        if any(type(pid) is not int or pid <= 0 for pid in self.allowed_resident_gpu_pids):
            raise ValueError("Allowed resident process IDs must be explicit positive integers")
        self.validation_only, self.emit, self.gpu_id = validation_only, emit, gpu_id
        if torch_module is None:
            import torch as torch_module
        self.torch = torch_module
        self.audit_callback = audit_callback or (lambda: gpu_audit(gpu_id))
        self.completed_calls = 0
        self.document = {"schema_version": 1, "run_id": self.out.name, "attempt_id": str(uuid.uuid4()),
            "started_at_unix": time.time(), "status": "running", "study_kind": "cosmos_fixed_visual_oracle",
            "validation_only": validation_only, "warmups_per_arm_per_comparison": WARMUPS,
            "formal_samples_per_arm_per_comparison": SAMPLES,
            "planned_timed_calls": 0 if validation_only else 4 * (WARMUPS + SAMPLES), "completed_timed_calls": 0,
            "comparisons": {}, "validation": {}, "gpu_audits": [],
            "timing_scope": "synchronized wall clock around unmodified official get_action: preprocessing, VAE encode, joint denoising, action extraction, future VAE decode and postprocessing",
            "sequence": "two independent ABAB... comparisons: baseline/oracle50, then baseline/oracle75",
            "state_restore_outside_timing": ["Python RNG", "NumPy RNG", "Torch CPU RNG", "all CUDA RNG", "deep copy of same real RGB/proprio observation"],
            "diagnostic_hooks_installed_during_timing": False, "qk_recomputation_during_timing": False,
            "custom_attention_mask": None, "all_samples_retained": True,
            "allowed_resident_gpu_pids": list(self.allowed_resident_gpu_pids),
            "semantic_slots": SLOT_NAMES, "visual_slots": [2, 3, 6, 7], "protected_slots": [0, 1, 4, 5, 8],
            "full_tokens": 1764, "compressed_tokens": {"oracle50": 1372, "oracle75": 1176},
            "nominal_visual_token_compression": COMPRESSION_ARMS,
            "formal_kpi": False, "exclusive_gpu_audit_passed": False, "phase2_gate": "not_passed",
            "quality_evaluation": {"status": "not_started", "required_if_reduction_ge": .20,
                "minimum_complete_rollouts_per_arm": 10, "eligible_oracle_arms": []}}
        self.document["provenance"] = copy.deepcopy(provenance) if provenance is not None else {}

    def save(self):
        self.document["completed_timed_calls"] = self.completed_calls
        atomic_json(self.out / "cosmos_oracle_benchmark.json", self.document)

    def progress(self, kind, **data):
        self.document["stage"] = kind
        self.document["progress"] = {"stage": kind, "completed": self.completed_calls,
            "total": self.document["planned_timed_calls"], **data}
        self.save()
        row = {"timestamp_unix": time.time(), "kind": kind, "completed_timed_calls": self.completed_calls,
               "planned_timed_calls": self.document["planned_timed_calls"], **data}
        with (self.out / "cosmos_oracle_events.jsonl").open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if self.emit is not None: self.emit(kind, **{key: value for key, value in row.items() if key != "kind"})

    def audit(self, stage):
        row = validate_audit(self.audit_callback(), self_pid=os.getpid(),
                             allowed_resident_gpu_pids=self.allowed_resident_gpu_pids)
        row["stage"] = stage
        self.document["gpu_audits"].append(row)
        return row

    def restored_call(self, original, args, kwargs):
        self.rng.restore()
        prepared = list(args)
        prepared[3] = copy.deepcopy(self.observation)
        return original(*prepared, **kwargs)

    def _measure_comparison(self, oracle_arm, plan, original, args, kwargs):
        torch = self.torch
        rows = {"baseline": {"warmup": [], "samples": []}, oracle_arm: {"warmup": [], "samples": []}}
        comparison = {"oracle_compression_fraction": COMPRESSION_ARMS[oracle_arm],
                      "arms": rows, "execution_order": [], "status": "running"}
        self.document["comparisons"][oracle_arm] = comparison
        self.audit(oracle_arm + "_before_timing")
        for pair_index, arm, measured in sequence(oracle_arm):
            if arm == oracle_arm: plan.install()
            try:
                # All preparation, including copies and RNG, precedes the clock.
                self.rng.restore()
                prepared = list(args)
                prepared[3] = copy.deepcopy(self.observation)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = original(*prepared, **kwargs)
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 1000
                item = {"pair_index": pair_index, "sample_index": pair_index - WARMUPS if measured else None,
                    "arm": arm, "wall_ms": elapsed_ms,
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                    "allocated_after_bytes": int(torch.cuda.memory_allocated()),
                    "timestamp_unix": time.time()}
                if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                    raise RuntimeError("Invalid actual wall-clock measurement")
                del result
            finally:
                if arm == oracle_arm: plan.close()
            rows[arm]["samples" if measured else "warmup"].append(item)
            comparison["execution_order"].append({"pair_index": pair_index, "arm": arm, "measured": measured})
            self.completed_calls += 1
            if arm == oracle_arm and (pair_index + 1) % 10 == 0:
                if input_fingerprint(args, kwargs) != self.input_sha256:
                    raise RuntimeError("Actual fixed official input was mutated by repeated inference")
                self.audit(oracle_arm + "_pair_" + str(pair_index + 1))
            self.progress("cosmos_oracle_progress", comparison=oracle_arm, pair_index=pair_index, arm=arm,
                          measured=measured, warmups_done=min(pair_index + 1, WARMUPS),
                          formal_done=max(0, pair_index + 1 - WARMUPS))
        baseline = [r["wall_ms"] for r in rows["baseline"]["samples"]]
        oracle = [r["wall_ms"] for r in rows[oracle_arm]["samples"]]
        comparison["statistics"] = paired_statistics(baseline, oracle)
        for arm in rows:
            formal = rows[arm]["samples"]
            rows[arm]["samples_ms"] = [r["wall_ms"] for r in formal]
            rows[arm]["mean_ms"] = statistics.mean(rows[arm]["samples_ms"])
            comparison["statistics"]["baseline" if arm == "baseline" else "oracle"]["peak_allocated_bytes"] = max(r["peak_allocated_bytes"] for r in formal)
            comparison["statistics"]["baseline" if arm == "baseline" else "oracle"]["peak_reserved_bytes"] = max(r["peak_reserved_bytes"] for r in formal)
        comparison["statistics"]["meets_25_percent_reduction"] = comparison["statistics"]["wall_clock_reduction_fraction"] >= .25
        comparison["status"] = "completed"
        self.progress("cosmos_oracle_comparison_completed", comparison=oracle_arm,
                      reduction=comparison["statistics"]["wall_clock_reduction_fraction"])

    def run(self, original_get_action, args, kwargs):
        """Run once on the real evaluator's first observation; return baseline output."""
        from cosmos_oracle import FixedVisualOracle, CachedCosmosRoPE
        from cosmos_oracle_audit import snapshot_hooks, describe_no_mask_backend, profile_fused_call
        torch = self.torch
        kwargs = dict(kwargs)
        if len(args) < 5 or args[1] is not self.model:
            raise ValueError("Benchmark must receive the actual already-loaded official model and input")
        if kwargs.get("randomize_seed", False) or (len(args) > 6 and args[6]):
            raise ValueError("Randomized policy seeds are incompatible with fixed-input paired inference")
        if self.block_end is not None and self.block_end > len(self.net.blocks) - 2:
            raise ValueError("Protect at least the final two blocks")
        self.observation = copy.deepcopy(args[3])
        self.input_sha256 = input_fingerprint(args, kwargs)
        self.document["input"] = {"sha256": self.input_sha256, "source": "first official LIBERO observation after real reset, default initial state and ten settling actions",
            "task_label": args[4] if isinstance(args[4], str) else "actual cached embedding",
            "fixed_policy_seed": kwargs.get("seed", args[5] if len(args) > 5 else 1),
            "randomize_seed": False, "input_unchanged_after_benchmark": False}
        self.rng = RNGState(torch)
        self.document["hardware_runtime"] = {"python": platform.python_version(), "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "worker_pid": os.getpid(),
            "cuda_device_name": torch.cuda.get_device_name(), "cuda_device_capability": list(torch.cuda.get_device_capability())}
        self.document["original_hook_snapshot"] = snapshot_hooks(self.net)
        self.document["attention_configuration"] = describe_no_mask_backend(self.net)
        if self.document["attention_configuration"].get("all_self_attention_no_mask") is not True:
            raise RuntimeError("Released attention configuration does not prove dense no-mask self-attention")
        self.document["source_sha256"] = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("cosmos_oracle.py", "cosmos_oracle_benchmark.py", "cosmos_oracle_audit.py")}
        self.audit("before_validation")
        hooks, plans, cached = [], {}, None
        original_denoise = self.model.denoise
        had_denoise_attribute = "denoise" in self.model.__dict__
        original_denoise_attribute = self.model.__dict__.get("denoise")
        captured = {"net_calls": [], "full_rope": None, "denoise_context": None,
                    "cuda_autocast_enabled": []}
        def denoise(module_self, *call_args, **call_kwargs):
            sigma = call_kwargs.get("sigma", call_args[1] if len(call_args) > 1 else None)
            condition = call_kwargs.get("condition", call_args[2] if len(call_args) > 2 else None)
            if sigma is None or condition is None:
                raise RuntimeError("Cannot validate actual joint-denoising conditioning context")
            old = captured["denoise_context"]
            captured["denoise_context"] = {"sigma": sigma, "condition": condition}
            try: return original_denoise(*call_args, **call_kwargs)
            finally: captured["denoise_context"] = old
        def restore_denoise():
            if had_denoise_attribute: self.model.denoise = original_denoise_attribute
            else: self.model.__dict__.pop("denoise", None)
        def net_pre(module, inputs, call_kwargs):
            value = inputs[0] if inputs else call_kwargs.get("x_B_C_T_H_W")
            if value is None: raise RuntimeError("Could not observe actual denoiser input")
            fps = call_kwargs.get("fps", inputs[3] if len(inputs) > 3 else None)
            timesteps = call_kwargs.get("timesteps_B_T", inputs[1] if len(inputs) > 1 else None)
            context = captured["denoise_context"]
            if context is None or timesteps is None:
                raise RuntimeError("Actual net forward lacks verified joint-denoise metadata")
            import cosmos_diagnostics as semantics
            condition = context["condition"]
            metadata = semantics.capture_metadata(query_id=0, net_index=len(captured["net_calls"]),
                block_shape=(value.shape[0], 9, 14, 14, self.net.model_channels),
                timesteps_B_T=timesteps, sigma=context["sigma"],
                condition_mask=condition.condition_video_input_mask_B_C_T_H_W,
                use_video_condition=bool(condition.use_video_condition), source_frame_id=0)
            if not metadata["fixed_libero_condition_mask_verified"] or not metadata["use_video_condition"]:
                raise RuntimeError("Actual policy is outside the released four-conditioned/nine-slot joint-denoising contract")
            captured["net_calls"].append({"shape": list(value.shape), "dtype": str(value.dtype),
                "fps": None if fps is None else (fps.detach().cpu().tolist() if hasattr(fps, "detach") else fps),
                "joint_conditioning": metadata})
        def block_pre(module, inputs, call_kwargs):
            autocast = bool(torch.is_autocast_enabled("cuda"))
            captured["cuda_autocast_enabled"].append(autocast)
            if autocast:
                raise RuntimeError("Oracle residual arithmetic requires the audited native BF16 path without CUDA autocast")
            rope = call_kwargs.get("rope_emb_L_1_1_D", inputs[3] if len(inputs) > 3 else None)
            if rope is None: raise RuntimeError("Actual first-block call supplied no RoPE")
            if captured["full_rope"] is None: captured["full_rope"] = rope.detach().clone()
            elif not torch.equal(captured["full_rope"], rope):
                raise RuntimeError("Actual policy uses more than one RoPE table; fixed cache is invalid")
        try:
            self.model.denoise = types.MethodType(denoise, self.model)
            hooks = [self.net.register_forward_pre_hook(net_pre, with_kwargs=True),
                     self.net.blocks[0].register_forward_pre_hook(block_pre, with_kwargs=True)]
            baseline_result = self.restored_call(original_get_action, args, kwargs)
            native = describe_result(baseline_result, torch=torch)
            for handle in hooks: handle.remove()
            hooks = []
            restore_denoise()
            if not captured["net_calls"] or any(row["shape"][2] != 9 for row in captured["net_calls"]):
                raise RuntimeError("Actual denoising did not preserve the released nine-slot architecture")
            self.document["actual_denoiser"] = {"calls": captured["net_calls"], "call_count": len(captured["net_calls"]),
                "batch_sizes": sorted({row["shape"][0] for row in captured["net_calls"]}),
                "cfg_batch_doubling_observed": any(row["shape"][0] > 1 for row in captured["net_calls"]),
                "cuda_autocast_enabled_during_validation": any(captured["cuda_autocast_enabled"]),
                "compute_bound_claim_verified": False,
                "note": "Released policy's actual call count and batch are recorded; no invented CFG or compute-bound assumption"}
            for arm, compression in COMPRESSION_ARMS.items():
                plans[arm] = FixedVisualOracle(self.net, compression=compression,
                    block_start=self.block_start, block_end=self.block_end, grid=(14, 14))
                plans[arm].prepare(full_rope=captured["full_rope"])
            cached = CachedCosmosRoPE(self.net, captured["full_rope"])
            cached.install()
            self.document["shared_cached_native_rope"] = True
            validation = self.document["validation"]
            validation["native_baseline"] = native
            for arm in ("baseline", "oracle50", "oracle75"):
                if arm != "baseline": plans[arm].install()
                try:
                    result, backend = profile_fused_call(lambda: self.restored_call(original_get_action, args, kwargs), self.net)
                    evidence = describe_result(result, torch=torch, reference_shape=native["generated_latent_shape"], reference_actions=native["actions"])
                    evidence["actual_fused_attention"] = backend
                    if backend.get("actual_fused_kernel_verified") is not True:
                        raise RuntimeError("Actual fused attention kernel was not verified for " + arm)
                    if backend.get("actual_bf16_no_mask_invocations_verified") is not True:
                        raise RuntimeError("Actual BF16 no-mask attention invocation was not verified for " + arm)
                    if arm == "baseline":
                        equal = bool(torch.equal(result["generated_latent"], baseline_result["generated_latent"]))
                        import numpy as np
                        equal = equal and np.array_equal(np.asarray(result["actions"]), np.asarray(baseline_result["actions"]))
                        evidence["cached_rope_bitwise_equal_native_baseline"] = equal
                        if not equal: raise RuntimeError("Shared cached RoPE changed the native baseline output")
                    else: evidence["oracle_plan"] = plans[arm].metadata()
                    validation[arm] = evidence
                    del result
                finally:
                    if arm != "baseline": plans[arm].close()
                self.progress("cosmos_oracle_validation_arm_completed", arm=arm)
            self.document["clean_hook_snapshot"] = snapshot_hooks(self.net)
            if self.document["clean_hook_snapshot"] != self.document["original_hook_snapshot"]:
                raise RuntimeError("Validation left additional hooks installed before timing")
            validation["passed"] = True
            self.audit("after_validation")
            if not self.validation_only:
                for arm in COMPRESSION_ARMS:
                    self._measure_comparison(arm, plans[arm], original_get_action, args, kwargs)
            self.audit("after_benchmark")
            if input_fingerprint(args, kwargs) != self.input_sha256:
                raise RuntimeError("Official policy mutated the fixed actual input")
            self.document["input"]["input_unchanged_after_benchmark"] = True
            eligible = rollout_eligible(self.document["comparisons"])
            self.document["quality_evaluation"].update(eligible_oracle_arms=eligible,
                status="required_pending" if eligible else ("not_triggered" if not self.validation_only else "not_evaluated_validation_only"))
            self.document["exclusive_gpu_audit_passed"] = all(row["exclusive"] for row in self.document["gpu_audits"])
            self.document["formal_kpi"] = not self.validation_only and self.document["exclusive_gpu_audit_passed"]
            self.document["status"] = "validation_completed" if self.validation_only else "benchmark_completed"
            self.document["ended_at_unix"] = time.time()
            self.progress("cosmos_oracle_benchmark_completed", eligible_rollout_arms=eligible)
            return baseline_result
        except BaseException as exc:
            self.document.update(status="failed", error_type=type(exc).__name__, error=str(exc), ended_at_unix=time.time())
            self.save()
            raise
        finally:
            restore_denoise()
            for handle in hooks: handle.remove()
            for plan in plans.values(): plan.close()
            if cached is not None: cached.close()
            self.rng.restore()
