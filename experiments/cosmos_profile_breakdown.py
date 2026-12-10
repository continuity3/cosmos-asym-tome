"""CUDA Event decomposition of one real, unmodified Cosmos ``get_action``.

There are no module hooks, QK recomputations, per-stage synchronizations, tensor
reductions or profiler ranges. Event pools are allocated and primed before any
sample. Install an Oracle first and this context second; restore in reverse.

The five exclusive components sum to the whole CUDA-stream interval. These are
elapsed intervals, including host launch/idle gaps, NOT sums of GPU kernel
duration. A separate host ledger partitions synchronized wall time. Host stage
durations measure submission/Python time and are NOT GPU completion times.
"""
from __future__ import annotations

import functools
import math
import time


COMPONENTS = ("preprocess_h2d", "vae_encode", "dit_5_steps", "vae_decode", "postprocess_other")
_MARKER = "_cosmos_get_action_event_wrapper"


class CosmosProfileContractError(RuntimeError):
    pass


class _Patches:
    def __init__(self):
        self.saved = []

    def set(self, obj, name, value):
        self.saved.append((obj, name, name in vars(obj), vars(obj).get(name), value))
        setattr(obj, name, value)

    def close(self):
        errors = []
        while self.saved:
            obj, name, had_local, previous, installed = self.saved.pop()
            if getattr(obj, name) is not installed:
                errors.append(name)
            if had_local:
                setattr(obj, name, previous)
            else:
                obj.__dict__.pop(name, None)
        if errors:
            raise CosmosProfileContractError("Another adapter replaced profiled methods: " + ", ".join(errors))


def _audit_hooks(model):
    """Retain execution hooks but reject instrumentation hooks before sampling."""
    observed = []
    root = model if hasattr(model, "named_modules") else model.net
    for name, module in root.named_modules():
        for kind in ("_forward_pre_hooks", "_forward_hooks", "_backward_hooks"):
            for hook in getattr(module, kind, {}).values():
                while isinstance(hook, functools.partial):
                    hook = hook.func
                origin = getattr(hook, "__module__", type(hook).__module__)
                if not origin.startswith(("torch.distributed.fsdp", "torch.distributed._composable.fsdp")):
                    raise CosmosProfileContractError("Non-execution hook present: " + name + " " + kind + " " + origin)
                observed.append({"module": name, "kind": kind, "origin": origin})
    return observed


def _sum_ranges(ranges, field):
    return sum(row[field + "_end"] - row[field + "_start"] for row in ranges)


def partition_ranges(total_cuda_ms, total_host_ms, ranges, *, block_count, expected_dit_calls,
                     expected_encode_calls=1, expected_decode_calls=1):
    """Pure CPU, fail-closed ledger validation; never synthesize sample timings."""
    for value in (total_cuda_ms, total_host_ms):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise CosmosProfileContractError("Invalid whole-call timing")
    required = {"vae_encode": expected_encode_calls, "vae_decode": expected_decode_calls,
                "dit": expected_dit_calls, "selected": expected_dit_calls, "sampler": 1}
    if set(ranges) != set(required):
        raise CosmosProfileContractError("Missing interval categories")
    for key, expected in required.items():
        if len(ranges[key]) != expected:
            raise CosmosProfileContractError(f"Actual {key} count {len(ranges[key])} != expected {expected}")
        for row in ranges[key]:
            for field, total in (("cuda", total_cuda_ms), ("host", total_host_ms)):
                begin, end = row[field + "_start"], row[field + "_end"]
                if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (begin, end)):
                    raise CosmosProfileContractError("Nonfinite interval")
                if begin < -1e-5 or end <= begin or end > total + 1e-5:
                    raise CosmosProfileContractError("Invalid interval bounds: " + key)
    if not ranges["vae_encode"]:
        raise CosmosProfileContractError("Cannot identify preprocessing without actual VAE encode")
    first_encode = min(ranges["vae_encode"], key=lambda row: row["cuda_start"])
    preprocess = {field: first_encode[field + "_start"] for field in ("cuda", "host")}
    exclusive = ranges["vae_encode"] + ranges["vae_decode"] + ranges["dit"]
    # The sampler and selected 24-block region are nested evidence, never added
    # to the five-component total or used to absorb overlap.
    for field in ("cuda", "host"):
        ordered = sorted(exclusive, key=lambda row: row[field + "_start"])
        last = preprocess[field]
        for row in ordered:
            if row[field + "_start"] < last - 1e-5:
                raise CosmosProfileContractError("Overlapping exclusive intervals: " + field)
            last = row[field + "_end"]
        for inner, outer in zip(ranges["selected"], ranges["dit"]):
            if inner[field + "_start"] < outer[field + "_start"] - 1e-5 or inner[field + "_end"] > outer[field + "_end"] + 1e-5:
                raise CosmosProfileContractError("Selected region is outside its DiT invocation")
        sampler = ranges["sampler"][0]
        for inner in ranges["dit"]:
            if inner[field + "_start"] < sampler[field + "_start"] - 1e-5 or inner[field + "_end"] > sampler[field + "_end"] + 1e-5:
                raise CosmosProfileContractError("DiT invocation is outside the five-step sampler")
    values = {"preprocess_h2d": preprocess,
              "vae_encode": {field: _sum_ranges(ranges["vae_encode"], field) for field in ("cuda", "host")},
              "dit_5_steps": {field: _sum_ranges(ranges["dit"], field) for field in ("cuda", "host")},
              "vae_decode": {field: _sum_ranges(ranges["vae_decode"], field) for field in ("cuda", "host")}}
    totals = {"cuda": total_cuda_ms, "host": total_host_ms}
    residual = {field: totals[field] - sum(row[field] for row in values.values()) for field in totals}
    if any(value < -1e-5 for value in residual.values()):
        raise CosmosProfileContractError("Exclusive components exceed whole-call interval")
    values["postprocess_other"] = {field: max(0., value) for field, value in residual.items()}
    counts = {"preprocess_h2d": 1, "vae_encode": expected_encode_calls,
              "dit_5_steps": expected_dit_calls, "vae_decode": expected_decode_calls,
              "postprocess_other": 1}
    components = {key: {"cuda_ms": values[key]["cuda"], "host_ms": values[key]["host"],
                   "fraction_of_total_cuda": values[key]["cuda"] / total_cuda_ms,
                   "fraction_of_total_host": values[key]["host"] / total_host_ms,
                   "count": counts[key]} for key in COMPONENTS}
    def nested(key):
        return {"cuda_ms": _sum_ranges(ranges[key], "cuda"),
                "host_ms": _sum_ranges(ranges[key], "host"), "count": len(ranges[key])}
    selected = nested("selected")
    selected.update(blocks_per_call=block_count, block_invocations=block_count * expected_dit_calls,
                    fraction_of_total_cuda=selected["cuda_ms"] / total_cuda_ms,
                    fraction_of_dit_cuda=selected["cuda_ms"] / components["dit_5_steps"]["cuda_ms"])
    return {"components": components, "dit_5_steps": dict(components["dit_5_steps"]),
            "selected_24_blocks": selected, "sampler_inclusive": nested("sampler"),
            "component_cuda_sum_ms": sum(row["cuda_ms"] for row in components.values()),
            "component_host_sum_ms": sum(row["host_ms"] for row in components.values()),
            "cuda_closure_error_ms": total_cuda_ms - sum(row["cuda_ms"] for row in components.values()),
            "host_closure_error_ms": total_host_ms - sum(row["host_ms"] for row in components.values()),
            "count_contract_passed": True}


class CosmosGetActionProfiler:
    """Reversible event-only wrappers, usable repeatedly across ABAB arms.

    ``prepare`` primes pools once. Every context captures the methods currently
    installed (including an Oracle), and restores exactly those methods. Use
    ``with profiler: result, row = profiler.measure(call)`` inside each arm.
    """
    def __init__(self, model, *, torch_module=None, device="cuda", block_start=2,
                 block_end=26, expected_dit_calls=5, expected_encode_calls=1,
                 expected_decode_calls=1):
        if torch_module is None:
            import torch as torch_module
        self.torch, self.model, self.net, self.device = torch_module, model, model.net, device
        self.block_start, self.block_end = block_start, block_end
        if not 0 <= block_start < block_end <= len(self.net.blocks):
            raise ValueError("Invalid selected block interval")
        if expected_dit_calls < 1 or expected_encode_calls < 1 or expected_decode_calls < 0:
            raise ValueError("Invalid expected invocation counts")
        self.expected_dit_calls = expected_dit_calls
        self.expected_encode_calls, self.expected_decode_calls = expected_encode_calls, expected_decode_calls
        self._prepared = self._active = self._measuring = False
        self._patches = _Patches()

    def prepare(self):
        if self._prepared:
            return self
        if not str(self.device).startswith("cuda"):
            raise CosmosProfileContractError("An explicit CUDA device is required")
        cuda = self.torch.cuda
        self._capacities = {"vae_encode": self.expected_encode_calls,
            "vae_decode": max(1, self.expected_decode_calls), "dit": self.expected_dit_calls,
            "selected": self.expected_dit_calls, "sampler": 1}
        self._pool = {key: [(cuda.Event(enable_timing=True), cuda.Event(enable_timing=True))
                    for _ in range(count)] for key, count in self._capacities.items()}
        self._policy_events = (cuda.Event(enable_timing=True), cuda.Event(enable_timing=True))
        stream = cuda.current_stream(self.device)
        for pairs in (*self._pool.values(), [self._policy_events]):
            for start, end in pairs:
                start.record(stream); end.record(stream)
        cuda.synchronize(self.device)
        self._prepared = True
        return self

    def __enter__(self):
        if self._active:
            raise CosmosProfileContractError("Profiler is already installed")
        self.prepare()
        self.hook_audit = _audit_hooks(self.model)
        bindings = [(self.model, "encode", "vae_encode"), (self.model, "decode", "vae_decode"),
                    (self.net, "forward", "dit"), (self.model.sampler, "forward", "sampler")]
        try:
            for obj, attr, category in bindings:
                original = getattr(obj, attr)
                if getattr(original, _MARKER, False):
                    raise CosmosProfileContractError("Another Cosmos profiler is installed")
                def wrapper(*args, _fn=original, _key=category, **kwargs):
                    if not self._measuring:
                        return _fn(*args, **kwargs)
                    return self._timed(_key, _fn, args, kwargs)
                setattr(wrapper, _MARKER, True)
                self._patches.set(obj, attr, wrapper)
            first = self.net.blocks[self.block_start]
            last = self.net.blocks[self.block_end - 1]
            if first is last:
                original = first.forward
                def selected(*args, **kwargs):
                    if not self._measuring:
                        return original(*args, **kwargs)
                    return self._timed("selected", original, args, kwargs)
                self._patches.set(first, "forward", selected)
            else:
                first_fn, last_fn = first.forward, last.forward
                def first_forward(*args, **kwargs):
                    if self._measuring:
                        self._selected_open = self._begin("selected")
                    return first_fn(*args, **kwargs)
                def last_forward(*args, **kwargs):
                    try:
                        return last_fn(*args, **kwargs)
                    finally:
                        if self._measuring:
                            if self._selected_open is None:
                                raise CosmosProfileContractError("Selected exit without entry")
                            self._end("selected", self._selected_open)
                            self._selected_open = None
                self._patches.set(first, "forward", first_forward)
                self._patches.set(last, "forward", last_forward)
            self._active = True
            return self
        except BaseException:
            self._patches.close()
            raise

    def close(self):
        if self._measuring:
            raise CosmosProfileContractError("Cannot restore during a measurement")
        self._patches.close()
        self._active = False

    def __exit__(self, *exc):
        self.close()

    def _check_stream(self):
        if self.torch.cuda.current_stream(self.device).cuda_stream != self._stream_id:
            raise CosmosProfileContractError("CUDA stream changed inside get_action")

    def _begin(self, key):
        self._check_stream()
        if key in self._open:
            raise CosmosProfileContractError("Nested interval in category " + key)
        index = self._used[key]
        if index >= len(self._pool[key]):
            raise CosmosProfileContractError("Preallocated event capacity exceeded for " + key)
        self._used[key] += 1
        self._open.add(key)
        start, _ = self._pool[key][index]
        host_start = (time.perf_counter() - self._wall_start) * 1000
        start.record(self._stream)
        self._host[key].append({"host_start": host_start})
        return index

    def _end(self, key, index):
        self._check_stream()
        _, end = self._pool[key][index]
        end.record(self._stream)
        self._host[key][index]["host_end"] = (time.perf_counter() - self._wall_start) * 1000
        self._open.remove(key)

    def _timed(self, key, fn, args, kwargs):
        index = self._begin(key)
        try:
            return fn(*args, **kwargs)
        finally:
            self._end(key, index)

    def measure(self, call):
        if not self._active or self._measuring:
            raise CosmosProfileContractError("Measurement requires one active idle profiler")
        cuda = self.torch.cuda
        self._stream = cuda.current_stream(self.device)
        self._stream_id = self._stream.cuda_stream
        self._used = {key: 0 for key in self._pool}
        self._host = {key: [] for key in self._pool}
        self._selected_open = None
        self._open = set()
        start, end = self._policy_events
        cuda.synchronize(self.device)
        self._wall_start = time.perf_counter()
        self._measuring = True
        start.record(self._stream)
        try:
            result = call()
            self._check_stream()
        finally:
            end.record(self._stream)
            cuda.synchronize(self.device)
            wall_ms = (time.perf_counter() - self._wall_start) * 1000
            self._measuring = False
        if self._open or self._selected_open is not None:
            raise CosmosProfileContractError("An interval did not close")
        total_cuda_ms = float(start.elapsed_time(end))
        ranges = {key: [{**self._host[key][i], "cuda_start": float(start.elapsed_time(a)),
                    "cuda_end": float(start.elapsed_time(b))}
                for i, (a, b) in enumerate(pairs[:self._used[key]])] for key, pairs in self._pool.items()}
        row = partition_ranges(total_cuda_ms, wall_ms, ranges,
            block_count=self.block_end - self.block_start, expected_dit_calls=self.expected_dit_calls,
            expected_encode_calls=self.expected_encode_calls, expected_decode_calls=self.expected_decode_calls)
        row.update(wall_ms=wall_ms, total_cuda_ms=total_cuda_ms,
            wall_minus_cuda_interval_ms=wall_ms - total_cuda_ms, ranges=ranges,
            pure_kernel_time=False, per_stage_synchronization=False, diagnostic_hooks_installed=False,
            qk_recomputation=False, existing_execution_hooks_preserved=self.hook_audit,
            definitions={"preprocess_h2d": "get_action entry to first model.encode entry: image preprocessing, proprio normalization, raw video assembly, CPU-H2D and conditioning setup",
                "vae_encode": "model.encode method intervals, actual tokenizer encode and its model scaling only",
                "dit_5_steps": "sum of five net.forward intervals; excludes scheduler/EDM arithmetic outside net.forward",
                "selected_24_blocks": "nested first-selected forward entry to last-selected forward exit; includes the single region merge/unmerge when Oracle installed",
                "sampler_inclusive": "one sampler.forward interval containing all five DiT calls plus solver and denoise conditioning overhead",
                "vae_decode": "model.decode method intervals; future pixel transfer/conversion is in postprocess_other",
                "postprocess_other": "exclusive remainder: latent injection/scheduler gaps/action extraction, unnormalization, future pixel CPU transfer/conversion, value extraction and final synchronization",
                "cuda_ms": "elapsed CUDA-stream interval including host launch/idle gaps, not pure kernel time",
                "host_ms": "unsynchronized CPU submission/Python interval; final whole-call sync belongs to other"})
        return result, row


class ActionOnlyFutureDecode:
    """Skip optional future-pixel visualization, preserving joint generation.

    Official get_action extracts the action chunk BEFORE calling this helper.
    This adapter retains future/value joint denoising and value extraction. The
    existing latent clone at the helper call site is retained. Batch-one LIBERO
    returns an empty future-image dictionary; no placeholder pixels are made.
    """
    def __init__(self, cosmos_utils_module):
        self.module = cosmos_utils_module
        self.calls = 0
        self.installed = False
        self._patches = _Patches()

    def __enter__(self):
        if self.installed:
            raise CosmosProfileContractError("Action-only adapter already installed")
        original = self.module.get_future_images_from_generated_samples
        if getattr(original, "_cosmos_action_only_skip", False):
            raise CosmosProfileContractError("Another action-only adapter is installed")
        def skip(model, sample, cfg, *args, **kwargs):
            if cfg.suite != "libero" or sample.shape[0] != 1:
                raise CosmosProfileContractError("Action-only future decode adapter is validated only for batch-one LIBERO")
            self.calls += 1
            result = {}
            if cfg.use_wrist_image:
                result["future_wrist_image"] = None
                if cfg.num_wrist_images == 2:
                    result["future_wrist_image2"] = None
            if cfg.use_third_person_image:
                result["future_image"] = None
                if cfg.num_third_person_images == 2:
                    result["future_image2"] = None
            return result
        skip._cosmos_action_only_skip = True
        self._patches.set(self.module, "get_future_images_from_generated_samples", skip)
        self.installed = True
        return self

    def __exit__(self, *exc):
        self._patches.close()
        self.installed = False

    def metadata(self):
        return {"calls": self.calls, "future_pixel_decode_skipped": True,
                "joint_future_and_value_denoising_preserved": True,
                "action_extraction_precedes_optional_future_pixel_helper": True,
                "future_image_predictions": "empty dictionary for batch-one LIBERO",
                "latent_clone_at_upstream_helper_call_site_retained": True,
                "scope": "action/value/latent outputs retained; no future image visualization output"}
