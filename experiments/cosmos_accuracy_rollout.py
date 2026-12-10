#!/usr/bin/env python3
"""Actual paired LIBERO-spatial rollouts for completed accuracy-aware ablations.

One model load, ten task/init-state pairs per arm, official 220 control steps
and 16-action open-loop chunks. Candidate actions alone drive its environment;
same-observation Baseline shadows are diagnostics, timed separately.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
import types

from cosmos_oracle_benchmark import RNGState, atomic_json, sample_statistics, gpu_audit, validate_audit, input_fingerprint

REPORT_NAME = "cosmos_libero_rollout_eval.json"
TASK_IDS = tuple(range(10))
CONTROL_LIMIT = 220
SETTLING_STEPS = 10
CHUNK_SIZE = 16


class RolloutFailure(BaseException):
    """Never allow the upstream evaluator to turn an exception into task failure."""


def selected_configs(report, ids=None):
    if report.get("status") != "benchmark_completed":
        raise ValueError("Rollouts require a completed actual ablation benchmark, not a scan")
    rows = report.get("selected_configs")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 2:
        raise ValueError("Select one or two measured configurations, including the lowest-error fallback")
    result = []
    for row in rows:
        identifier = row.get("config_id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", identifier) or identifier == "baseline":
            raise ValueError("Candidate requires a distinct configuration identity")
        config = row.get("config", {})
        if config.get("oracle_kind") not in (None, "accuracy", "phase_aware", "protected_spatial"):
            raise ValueError("Unknown measured Oracle factory kind")
        slots = config.get("slot_tokens")
        if not isinstance(slots, dict) or set(slots) != {str(i) for i in range(9)}:
            raise ValueError("Candidate must declare all nine semantic slot counts")
        if any(type(count) is not int or not 1 <= count <= 196 for count in slots.values()) or slots["4"] != 196:
            raise ValueError("Invalid slot count or compressed action slot")
        if sum(slots.values()) >= 1764:
            raise ValueError("Candidate has no token compression")
        begin, end = config.get("block_start"), config.get("block_end")
        if type(begin) is not int or type(end) is not int or not 0 <= begin < end <= 28:
            raise ValueError("Candidate has invalid block boundaries")
        if any(type(config.get(key)) is not bool for key in ("preserve_current_residual", "mass_correction")):
            raise ValueError("Candidate must explicitly declare residual and mass correction")
        if config.get("attention_backend") not in ("native", "dense_sdpa", "flex"):
            raise ValueError("Candidate attention backend unavailable")
        if config["attention_backend"] == "native" and config["mass_correction"]:
            raise ValueError("Native no-mask attention cannot apply mass correction")
        if type(row.get("meets_speed_target")) is not bool or not row.get("selection_reason") or not isinstance(row.get("measured_metrics"), dict):
            raise ValueError("Candidate must retain measured selection/speed provenance")
        result.append(copy.deepcopy(row))
    names = [row["config_id"] for row in result]
    if len(names) != len(set(names)):
        raise ValueError("Repeated selected configuration")
    if ids is not None:
        if not 1 <= len(ids) <= 2 or len(ids) != len(set(ids)) or not set(ids) <= set(names):
            raise ValueError("Requested selection is not in the measured configuration list")
        result = [row for row in result if row["config_id"] in ids]
    return result


def array_fingerprint(array):
    import numpy as np
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256(str(value.dtype).encode() + repr(tuple(value.shape)).encode() + value.tobytes()).hexdigest()
    return dict(sha256=digest, shape=list(value.shape), dtype=str(value.dtype))


def observation_fingerprint(observation):
    parts = {name: array_fingerprint(observation[name]) for name in ("primary_image", "wrist_image", "proprio")}
    return dict(sha256=hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest(), arrays=parts)


def checked_actions(actions):
    import numpy as np
    value = np.asarray(actions)
    if value.shape != (16, 7) or not np.issubdtype(value.dtype, np.number) or not bool(np.isfinite(value).all()):
        raise ValueError("Actual policy must return a finite 16x7 action chunk")
    return value.copy()


def action_error(candidate, baseline):
    import numpy as np
    a, b = checked_actions(candidate).astype(np.float64), checked_actions(baseline).astype(np.float64)
    difference = a - b
    return dict(rmse=float(np.sqrt(np.square(difference).mean())), mae=float(np.abs(difference).mean()),
        maximum_absolute_error=float(np.abs(difference).max()), mae_per_dimension=np.abs(difference).mean(0).tolist(),
        gripper_mae=float(np.abs(difference[:, 6]).mean()),
        per_predicted_step_rmse=np.sqrt(np.square(difference).mean(1)).tolist(),
        per_predicted_step_gripper_mae=np.abs(difference[:, 6]).tolist(), reference_is_ground_truth=False)


def backend_control_error(candidate, reference):
    """Descriptive same-observation distances, including arm-only error."""
    import numpy as np
    delta = checked_actions(candidate).astype(np.float64) - checked_actions(reference).astype(np.float64)
    return dict(action_7d_rmse=float(np.sqrt(np.square(delta).mean())),
        arm_6d_rmse=float(np.sqrt(np.square(delta[:, :6]).mean())),
        gripper_mae=float(np.abs(delta[:, 6]).mean()))


def strict_episode(*, cfg, env, initial_state, task_id, arm, prepare_observation,
                   seed_everywhere, dummy_action, query, save_frame=None):
    """Official simple-policy loop without any exception-swallowing boundary."""
    import numpy as np
    if cfg.chunk_size != CHUNK_SIZE or cfg.num_open_loop_steps != CHUNK_SIZE or cfg.num_denoising_steps_action != 5:
        raise ValueError("Expected official five-step/16-action policy settings")
    seed_everywhere(cfg.seed)
    env.reset()
    obs = env.set_init_state(np.asarray(initial_state).copy())
    episode = dict(task_id=task_id, arm=arm, initial_state_index=0,
        initial_state=array_fingerprint(initial_state), seed=cfg.seed, environment_seed=0,
        deterministic_step_seed=0, settling_steps=SETTLING_STEPS, control_steps=[], query_indices=[],
        started_at_unix=time.time(), full_rollout_completed=False)
    for _ in range(SETTLING_STEPS):
        seed_everywhere(0)
        result = env.step(dummy_action(cfg.model_family))
        if not isinstance(result, (tuple, list)) or len(result) != 4:
            raise ValueError("Unexpected LIBERO simulator step result")
        obs = result[0]
    queue = deque()
    success = False
    for step in range(CONTROL_LIMIT):
        seed_everywhere(0)
        observation = prepare_observation(obs, None, cfg.flip_images)
        if step == 0:
            episode["initial_observation"] = observation_fingerprint(observation)
        if save_frame is not None:
            save_frame(observation["primary_image"])
        if not queue:
            actions, evidence = query(observation, step)
            actions = checked_actions(actions)
            episode["query_indices"].append(evidence["query_index"])
            for offset, action in enumerate(actions):
                row = dict(action=action.tolist(), source_query_index=evidence["query_index"], chunk_offset=offset)
                if evidence.get("action_error") is not None:
                    row.update(baseline_shadow_action=evidence["baseline_shadow_actions"][offset],
                        action_rmse=evidence["action_error"]["per_predicted_step_rmse"][offset],
                        gripper_mae=evidence["action_error"]["per_predicted_step_gripper_mae"][offset])
                queue.append(row)
        row = queue.popleft()
        result = env.step(row["action"])
        if not isinstance(result, (tuple, list)) or len(result) != 4:
            raise ValueError("Unexpected LIBERO simulator step result")
        obs, reward, done, _ = result
        if not math.isfinite(float(reward)):
            raise ValueError("Simulator returned nonfinite reward")
        row.update(control_step=step, reward=float(reward), done=bool(done))
        episode["control_steps"].append(row)
        if bool(done):
            success = True
            break
    control = len(episode["control_steps"])
    if control < 1 or (not success and control != CONTROL_LIMIT):
        raise ValueError("Incomplete trajectory cannot count as a completed failure")
    episode.update(success=success, actual_control_steps=control, actual_env_steps=control + SETTLING_STEPS,
        policy_queries=len(episode["query_indices"]), full_rollout_completed=True, ended_at_unix=time.time(),
        termination="success" if success else "official_step_limit")
    return episode


def summarize_episodes(episodes, queries, arms):
    import numpy as np
    expected = {(arm, task) for arm in arms for task in TASK_IDS}
    actual = [(row.get("arm"), row.get("task_id")) for row in episodes]
    if len(actual) != len(expected) or set(actual) != expected or any(row.get("full_rollout_completed") is not True for row in episodes):
        raise ValueError("Every arm must complete all ten distinct task/init-state pairs")
    result = {}
    for arm in arms:
        rows = [row for row in episodes if row["arm"] == arm]
        calls = [row for row in queries if row["arm"] == arm]
        successes = sum(row["success"] is True for row in rows)
        summary = dict(complete_episodes=10, successes=successes, success_rate=successes / 10,
            initial_state_index=0, actual_control_steps=sum(row["actual_control_steps"] for row in rows),
            policy_queries=len(calls), online_policy_latency=sample_statistics([row["online_policy_wall_ms"] for row in calls], expected=len(calls)),
            latency_scope="clean synchronized get_action, both arms share future-pixel mode; adapter setup, shadow, input/RNG copying, validation and report I/O excluded")
        if arm != "baseline":
            candidate = np.asarray([row["policy_actions"] for row in calls], dtype=np.float64)
            baseline = np.asarray([row["baseline_shadow_actions"] for row in calls], dtype=np.float64)
            difference = candidate - baseline
            executed = [step for episode in rows for step in episode["control_steps"]]
            summary["same_observation_action_error"] = dict(rmse=float(np.sqrt(np.square(difference).mean())),
                mae=float(np.abs(difference).mean()), gripper_mae=float(np.abs(difference[..., 6]).mean()),
                mae_per_dimension=np.abs(difference).mean((0, 1)).tolist(), reference_is_ground_truth=False,
                scope="all16 predicted actions at actual candidate-visited chunk-start observations; unexecuted tail included")
            summary["executed_step_shadow_error"] = dict(
                rmse=float(np.sqrt(np.mean([row["action_rmse"] ** 2 for row in executed]))),
                gripper_mae=float(np.mean([row["gripper_mae"] for row in executed])),
                scope="executed chunk entries, each forecast is compared at the same actual chunk-start observation; no per-step requery")
            summary["baseline_shadow_latency"] = sample_statistics([row["baseline_shadow_wall_ms"] for row in calls], expected=len(calls))
            summary["baseline_shadow_total_ms_excluded_from_online"] = sum(row["baseline_shadow_wall_ms"] for row in calls)
        result[arm] = summary
    return result


def _bitwise_same(a, b, torch):
    import numpy as np
    for key in ("actions", "value_prediction"):
        left, right = np.asarray(a[key]), np.asarray(b[key])
        if left.shape != right.shape or left.dtype != right.dtype or left.tobytes() != right.tobytes():
            raise ValueError("Output changed in untimed invariance check: " + key)
    left, right = a["generated_latent"], b["generated_latent"]
    if (left.dtype != right.dtype or left.shape != right.shape or
            not torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))):
        raise ValueError("Generated latent changed in untimed invariance check")


class RolloutPolicy:
    def __init__(self, model, selected, original, cfg, dataset_stats, cosmos_utils, *, skip_future_pixels=True):
        import torch
        self.torch, self.model, self.net = torch, model, model.net
        self.selected, self.original, self.cfg, self.stats = selected, original, cfg, dataset_stats
        self.cosmos_utils, self.skip_future_pixels = cosmos_utils, skip_future_pixels
        self.cached, self.plans, self.validation = None, {}, {}

    def _context(self):
        if not self.skip_future_pixels:
            return nullcontext()
        from cosmos_profile_breakdown import ActionOnlyFutureDecode
        return ActionOnlyFutureDecode(self.cosmos_utils)

    def _arguments(self, observation, label):
        return ((self.cfg, self.model, self.stats, copy.deepcopy(observation), label),
            dict(seed=self.cfg.seed, randomize_seed=False, num_denoising_steps_action=5,
                 generate_future_state_and_value_in_parallel=True))

    def _attention_backend_controls(self, observation, label, before, baseline_actions, full_rope):
        """One untimed three-way control; none of these actions drive the env."""
        from cosmos_protected_oracle import make_protected_oracle
        baseline = checked_actions(baseline_actions)
        fingerprint = observation_fingerprint(observation)
        evidence = dict(schema_version=1, status="not_applicable", untimed=True,
            included_in_online_latency=False, included_in_policy_query_count=False,
            environment_actions_executed=False, observation=fingerprint,
            get_action_input_sha256=input_fingerprint(*self._arguments(observation, label)),
            seed=self.cfg.seed, randomize_seed=False, future_pixel_decode_skipped=self.skip_future_pixels,
            baseline_actions=baseline.tolist(),
            reference="cached full baseline, same actual observation and restored RNG", cases=[])
        try:
            for selected in self.selected:
                config = selected["config"]
                if not config["mass_correction"] or not any(config["slot_tokens"][str(slot)] == 9 for slot in (1, 5)):
                    continue
                case = dict(selected_config_id=selected["config_id"], selected_config=copy.deepcopy(config), controls=[])
                actions = {}
                for identifier, backend, mass in (("native_no_bias", "native", False),
                        ("dense_sdpa_no_bias", "dense_sdpa", False),
                        ("dense_sdpa_log_bias", "dense_sdpa", True)):
                    variant = copy.deepcopy(config)
                    variant.update(attention_backend=backend, mass_correction=mass)
                    plan = make_protected_oracle(self.net, variant).prepare(full_rope=full_rope)
                    try:
                        plan.prime_attention()
                        plan.install()
                        before.restore()
                        args, kwargs = self._arguments(observation, label)
                        with self._context():
                            output = self.original(*args, **kwargs)
                        action = checked_actions(output["actions"])
                        del output
                    finally:
                        plan.close()
                    actions[identifier] = action
                    case["controls"].append(dict(control_id=identifier, config=variant,
                        actions=action.tolist(), error_vs_cached_full_baseline=backend_control_error(action, baseline)))
                case["comparisons"] = dict(
                    native_no_bias_to_dense_sdpa_no_bias=backend_control_error(actions["dense_sdpa_no_bias"], actions["native_no_bias"]),
                    dense_sdpa_no_bias_to_dense_sdpa_log_bias=backend_control_error(actions["dense_sdpa_log_bias"], actions["dense_sdpa_no_bias"]))
                evidence["cases"].append(case)
            if observation_fingerprint(observation) != fingerprint:
                raise ValueError("Backend control changed the actual first observation")
            if evidence["cases"]:
                evidence["status"] = "completed"
            self.validation["attention_backend_controls"] = evidence
        finally:
            before.restore()

    def prepare(self, observation, label):
        from cosmos_oracle import CachedCosmosRoPE
        from cosmos_protected_oracle import make_protected_oracle
        torch = self.torch
        before = RNGState(torch)
        block = self.net.blocks[0]
        had_own = "forward" in block.__dict__
        own = block.__dict__.get("forward")
        original = block.forward
        tables = []
        def capture(module, *args, **kwargs):
            rope = kwargs.get("rope_emb_L_1_1_D", args[3] if len(args) > 3 else None)
            if rope is None:
                raise ValueError("Actual first block supplied no native RoPE")
            if not tables:
                tables.append(rope.detach().clone())
            elif not torch.equal(tables[0], rope):
                raise ValueError("Native rollout RoPE varies within policy call")
            return original(*args, **kwargs)
        block.forward = types.MethodType(capture, block)
        args, kwargs = self._arguments(observation, label)
        try:
            with self._context():
                native = self.original(*args, **kwargs)
        finally:
            if had_own:
                block.forward = own
            else:
                delattr(block, "forward")
        if not tables:
            raise ValueError("Actual policy never invoked the joint denoiser")
        self.cached = CachedCosmosRoPE(self.net, tables[0]).install()
        before.restore()
        args, kwargs = self._arguments(observation, label)
        with self._context():
            cached = self.original(*args, **kwargs)
        _bitwise_same(native, cached, torch)
        baseline_actions = checked_actions(cached["actions"])
        del native, cached
        self.validation["baseline"] = dict(cached_rope_bitwise_equal_native=True)
        for row in self.selected:
            config = copy.deepcopy(row["config"])
            plan = make_protected_oracle(self.net, config).prepare(full_rope=tables[0])
            plan.prime_attention()
            self.plans[row["config_id"]] = plan
        self._attention_backend_controls(observation, label, before, baseline_actions, tables[0])
        # The same actual initial observation validates all selected arms before
        # any online policy timer. Decode-enabled results are discarded.
        for arm in ("baseline", *self.plans):
            plan = self.plans.get(arm)
            if plan is not None:
                plan.install()
            try:
                before.restore()
                args, kwargs = self._arguments(observation, label)
                decoded = self.original(*args, **kwargs)
                checked_actions(decoded["actions"])
                if not bool(torch.isfinite(decoded["generated_latent"]).all().item()):
                    raise ValueError("Nonfinite generated latent in rollout preparation")
                if self.skip_future_pixels:
                    before.restore()
                    args, kwargs = self._arguments(observation, label)
                    with self._context():
                        skipped = self.original(*args, **kwargs)
                    _bitwise_same(decoded, skipped, torch)
                    del skipped
                self.validation.setdefault(arm, {}).update(
                    action_only_bitwise_equal_actions_generated_latent_and_value=self.skip_future_pixels,
                    finite_latent=True, action_shape=[16, 7],
                    oracle_plan=plan.metadata() if plan is not None else None)
                del decoded
            finally:
                if plan is not None:
                    plan.close()
        before.restore()

    def _timed(self, observation, label, plan):
        args, kwargs = self._arguments(observation, label)
        if plan is not None:
            plan.install()
        try:
            with self._context():
                self.torch.cuda.synchronize()
                start = time.perf_counter()
                result = self.original(*args, **kwargs)
                self.torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
        finally:
            if plan is not None:
                plan.close()
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid actual online latency")
        return result, elapsed

    def query(self, arm, observation, label):
        import numpy as np
        if self.cached is None:
            self.prepare(observation, label)
        fingerprint = observation_fingerprint(observation)
        before = RNGState(self.torch)
        result, online = self._timed(observation, label, self.plans.get(arm))
        after = RNGState(self.torch)
        actions = checked_actions(result["actions"])
        finite = bool(self.torch.isfinite(result["generated_latent"]).all().item())
        if not finite:
            raise ValueError("Actual rollout generated nonfinite latent")
        evidence = dict(policy_actions=actions.tolist(), online_policy_wall_ms=online, observation=fingerprint,
            generated_latent_shape=list(result["generated_latent"].shape), finite_generated_latent=True,
            baseline_shadow_actions=None, baseline_shadow_wall_ms=None, action_error=None,
            shadow_actions_executed=False, seed=self.cfg.seed, randomize_seed=False)
        del result
        if arm != "baseline":
            before.restore()
            try:
                shadow, elapsed = self._timed(observation, label, None)
                baseline = checked_actions(shadow["actions"])
                evidence.update(baseline_shadow_actions=baseline.tolist(), baseline_shadow_wall_ms=elapsed,
                    action_error=action_error(actions, baseline), same_actual_observation_and_rng=True,
                    shadow_observation=observation_fingerprint(observation))
                del shadow
            finally:
                after.restore()
        if observation_fingerprint(observation) != fingerprint:
            raise ValueError("Policy changed the actual shared observation")
        return actions, evidence

    def close(self):
        for plan in self.plans.values():
            plan.close()
        if self.cached is not None:
            self.cached.close()


class NoDiagnosticProfile:
    def __init__(self, model, args, log):
        self.query = 0
        self.episode = -1
        self.task = None
        self.previous = {}
        log.emit("model_loaded", diagnostic_hooks_installed=False, purpose="full paired quality rollouts")
    def call(self, original, *args, **kwargs):
        self.query += 1
        return original(*args, **kwargs)


def verify_benchmark_source_closure(root, benchmark):
    """Bind the entire benchmark-declared implementation, including helpers."""
    rows = benchmark.get("provenance", {}).get("inference_source_snapshot", {}).get("files")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Formal benchmark must declare its actual frozen inference sources")
    hashes = {}
    for row in rows:
        name, expected = row.get("path"), row.get("sha256")
        if (not isinstance(name, str) or Path(name).name != name or name in hashes or
                not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise ValueError("Invalid or duplicate benchmark inference source identity")
        path = Path(root) / "experiments" / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Actual rollout implementation differs from the measured inference closure: " + name)
        hashes[name] = expected
    required = {"cosmos_accuracy_oracle.py", "cosmos_semantic_oracle.py", "cosmos_protected_oracle.py",
        "cosmos_oracle.py", "cosmos_profile_breakdown.py", "cosmos_oracle_benchmark.py", "phase1_cosmos.py", "cosmos_offline.py"}
    if not required <= set(hashes):
        raise ValueError("Formal benchmark inference closure omits actual rollout dependencies")
    for name, expected in benchmark.get("source_sha256", {}).items():
        if hashes.get(name) != expected:
            raise ValueError("Benchmark source hashes disagree with its frozen manifest")
    return dict(all_declared_sources_matched=True, source_files=len(hashes), source_sha256=hashes,
        scope="Every actual benchmark-declared source, including inherited packed Block, cache, decode adapter, RNG and loader helpers")


def _source_snapshot(root, out):
    folder = out / "source_snapshot"
    manifest = folder / "manifest.json"
    if manifest.exists():
        value = json.loads(manifest.read_text())
        for row in value["files"]:
            if Path(row["path"]).name != row["path"]:
                raise ValueError("Unsafe source snapshot path")
            actual = (root / "experiments" / row["path"]).read_bytes()
            frozen = (folder / row["path"]).read_bytes()
            if actual != frozen or hashlib.sha256(frozen).hexdigest() != row["sha256"]:
                raise ValueError("Actual/frozen rollout source differs")
        required = {"cosmos_accuracy_rollout.py", "cosmos_accuracy_oracle.py",
                    "cosmos_semantic_oracle.py", "cosmos_semantic_study.py", "cosmos_protected_oracle.py"}
        if not required <= {row["path"] for row in value["files"]}:
            raise ValueError("Controller must freeze the new rollout and core")
        return value
    folder.mkdir(exist_ok=False)
    names = ("cosmos_accuracy_rollout.py", "cosmos_accuracy_oracle.py", "cosmos_semantic_oracle.py",
        "cosmos_semantic_study.py", "cosmos_protected_oracle.py", "cosmos_oracle.py",
        "cosmos_full_asym_oracle.py", "cosmos_profile_breakdown.py", "cosmos_oracle_benchmark.py",
        "cosmos_oracle_audit.py", "cosmos_oracle_run.py", "phase1_cosmos.py", "cosmos_offline.py",
        "cosmos_diagnostics.py", "prepare_cosmos_vae.py")
    rows = []
    for name in names:
        data = (root / "experiments" / name).read_bytes()
        compile(data, name, "exec")
        (folder / name).write_bytes(data)
        rows.append(dict(path=name, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)))
    value = dict(captured_at_unix=time.time(), files=rows)
    atomic_json(manifest, value)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--selected-id", action="append")
    parser.add_argument("--allow-resident-gpu-pid", type=int, action="append", default=[])
    parser.add_argument("--keep-future-pixels", action="store_true")
    parser.add_argument("--save-video", action="store_true")
    args = parser.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    if not out.is_relative_to(root / "monitor/artifacts") or (out / REPORT_NAME).exists():
        raise ValueError("Use a fresh project artifact directory; completed evidence is immutable")
    raw = args.ablation.resolve().read_bytes()
    ablation = json.loads(raw)
    selected = selected_configs(ablation, args.selected_id)
    source_closure = verify_benchmark_source_closure(root, ablation)
    out.mkdir(parents=True, exist_ok=True)
    snapshot = _source_snapshot(root, out)
    (out / "ablation_benchmark_snapshot.json").write_bytes(raw)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_API_TOKEN"):
        os.environ.pop(key, None)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", COSMOS_SMOKE="0",
        MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", DETERMINISTIC="True")
    from cosmos_oracle_run import smoke_args
    import phase1_cosmos as runtime
    options = smoke_args(argparse.Namespace(root=root, out=out, seed=args.seed))
    options.functional_smoke = False
    options.tasks = list(TASK_IDS)
    options.max_policy_calls = options.max_control_steps = 100000
    sys.path[:0] = [options.repo, options.libero_root]
    os.environ["LIBERO_CONFIG_PATH"] = options.libero_config
    from cosmos_offline import select_local_libero_source
    select_local_libero_source(options.libero_root)
    from cosmos_policy.experiments.robot.libero import run_libero_eval as official
    from cosmos_policy.experiments.robot import cosmos_utils
    from cosmos_oracle_audit import snapshot_hooks
    import numpy as np
    log = runtime.Log(out)
    arms = ["baseline"] + [row["config_id"] for row in selected]
    report = dict(schema_version=1, status="running", started_at_unix=time.time(), suite="libero_spatial",
        run_id=out.name, seed=args.seed, arms=arms, selected_configs=selected, episodes_required_per_arm=10,
        episodes=[], policy_queries=[], gpu_audits=[], source_snapshot=snapshot,
        source_sha256={row["path"]: row["sha256"] for row in snapshot["files"]},
        ablation_benchmark_sha256=hashlib.sha256(raw).hexdigest(), ablation_benchmark_run_id=ablation.get("run_id"),
        ablation_benchmark_attempt_id=ablation.get("attempt_id"), latency_reference=ablation.get("selected_configs"),
        benchmark_source_closure=source_closure,
        all_selected_miss_speed_target=not any(row["meets_speed_target"] for row in selected),
        future_pixel_decode_skipped=not args.keep_future_pixels, joint_future_and_value_generation_preserved=True,
        diagnostic_hooks_installed=False, qk_recomputation=False, baseline_shadow_actions_executed=False,
        ground_truth_action_error_available=False, task_success_claim_available=False,
        protocol=dict(tasks=list(TASK_IDS), initial_state_index=0, settling_steps=10, max_control_steps=220,
            chunk_size=16, denoising_steps=5, environment_seed=0, step_rng_seed=0,
            environment_constructor_global_seed=args.seed,
            independent_environment_per_arm=True, same_initial_state_per_task=True,
            comparison_scope="ten paired task/init-state episodes per arm; bounded quality estimate, not population SR"))
    state = dict(policy=None)
    def save(stage, **extra):
        report["progress"] = dict(stage=stage, complete_episodes=len(report["episodes"]),
            total_episodes=10 * len(arms), **extra)
        atomic_json(out / REPORT_NAME, report)
        log.emit(stage, complete_episodes=len(report["episodes"]), total_episodes=10*len(arms), **extra)
    def audit(stage):
        row = validate_audit(gpu_audit(), self_pid=os.getpid(), allowed_resident_gpu_pids=args.allow_resident_gpu_pid)
        row["stage"] = stage
        report["gpu_audits"].append(row)
    original_task, original_profile = official.run_task, runtime.Profile
    original_action = official.get_action
    def run_task(cfg, task_suite, task_id, model, planning_model, dataset_stats, worker_pool, resize_size,
                 total_episodes=0, total_successes=0, log_file=None):
        if task_id not in TASK_IDS or planning_model is not None or worker_pool is not None:
            raise RolloutFailure("Unexpected task/planning/parallel evaluation path")
        try:
            if state["policy"] is None:
                state["policy"] = RolloutPolicy(model, selected, original_action, cfg, dataset_stats,
                    cosmos_utils, skip_future_pixels=not args.keep_future_pixels)
                hooks = snapshot_hooks(model.net)
                if hooks["total_forward_hooks"] or hooks["total_forward_pre_hooks"]:
                    raise ValueError("Diagnostic hooks remain before actual rollouts")
                report["clean_hook_snapshot"] = hooks
                torch = state["policy"].torch
                report["hardware_runtime"] = dict(python=sys.version, torch=torch.__version__,
                    torch_cuda=torch.version.cuda, worker_pid=os.getpid(),
                    cuda_device_name=torch.cuda.get_device_name(),
                    cuda_device_capability=list(torch.cuda.get_device_capability()))
            task = task_suite.get_task(task_id)
            initial_states, _ = official.load_initial_states(cfg, task_suite, task_id, log_file)
            initial = np.asarray(initial_states[0]).copy()
            initial_obs_hash = None
            task_baseline = None
            # Alternate arm traversal by task to reduce systematic heat/order drift.
            order = arms if task_id % 2 == 0 else list(reversed(arms))
            for arm in order:
                audit("task_%d_%s_before" % (task_id, arm))
                save("rollout_episode_started", task_id=task_id, arm=arm)
                official.set_seed_everywhere(cfg.seed)
                env, label = official.get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
                frames = [] if args.save_video else None
                def query(observation, control_step):
                    actions, evidence = state["policy"].query(arm, observation, label)
                    controls = state["policy"].validation["attention_backend_controls"]
                    controls["formal_benchmark_input_sha256"] = ablation["input"]["sha256"]
                    controls["get_action_input_matches_formal_benchmark"] = (
                        controls["get_action_input_sha256"] == ablation["input"]["sha256"])
                    evidence.update(query_index=len(report["policy_queries"]), arm=arm, task_id=task_id,
                        source_control_step=control_step, initial_state_index=0)
                    report["policy_queries"].append(evidence)
                    if len(report["policy_queries"]) % 5 == 0:
                        audit("query_%d" % len(report["policy_queries"]))
                    save("rollout_policy_query", arm=arm, task_id=task_id, source_control_step=control_step)
                    return actions, evidence
                try:
                    episode = strict_episode(cfg=cfg, env=env, initial_state=initial, task_id=task_id, arm=arm,
                        prepare_observation=official.prepare_observation, seed_everywhere=official.set_seed_everywhere,
                        dummy_action=official.get_libero_dummy_action, query=query,
                        save_frame=(lambda frame: frames.append(np.asarray(frame).copy())) if frames is not None else None)
                finally:
                    env.close()
                episode["task_description"] = label
                observed = episode["initial_observation"]["sha256"]
                if initial_obs_hash is None:
                    initial_obs_hash = observed
                elif observed != initial_obs_hash:
                    raise ValueError("Paired task reset/settling observations differ across arms")
                if arm == "baseline":
                    task_baseline = episode
                if frames:
                    import imageio.v2 as imageio
                    folder = out / "videos"
                    folder.mkdir(exist_ok=True)
                    filename = "task-%02d-%s.mp4" % (task_id, arm)
                    imageio.mimwrite(folder / filename, frames, fps=30)
                    episode["observation_video"] = "videos/" + filename
                report["episodes"].append(episode)
                report["validation"] = state["policy"].validation
                audit("task_%d_%s_completed" % (task_id, arm))
                save("rollout_episode_completed", arm=arm, task_id=task_id, success=episode["success"])
            if task_baseline is None:
                raise ValueError("Baseline task trajectory missing")
            # Upstream aggregate is bootstrap bookkeeping only. Our authoritative
            # report retains all arms separately and never merges their SRs.
            return total_episodes + 1, total_successes + int(task_baseline["success"])
        except Exception as exc:
            raise RolloutFailure("Actual complete rollout failed: " + type(exc).__name__ + ": " + str(exc)) from exc
    official.run_task, runtime.Profile = run_task, NoDiagnosticProfile
    save("rollout_loading_official_model")
    try:
        code = runtime.smoke(options)
        if code != 0:
            raise RolloutFailure("Audited official offline loader failed")
        report["summary"] = summarize_episodes(report["episodes"], report["policy_queries"], arms)
        for row in snapshot["files"]:
            if hashlib.sha256((root / "experiments" / row["path"]).read_bytes()).hexdigest() != row["sha256"]:
                raise RolloutFailure("Frozen source changed during actual quality evaluation")
        audit("all_rollouts_completed")
        report.update(status="completed", ended_at_unix=time.time(), task_success_claim_available=True,
            all_required_rollouts_complete=True, source_snapshot_unchanged=True)
        save("rollout_completed")
        return 0
    except BaseException as exc:
        report.update(status="failed", ended_at_unix=time.time(), task_success_claim_available=False,
            all_required_rollouts_complete=False, error=type(exc).__name__ + ": " + str(exc), traceback=traceback.format_exc())
        atomic_json(out / REPORT_NAME, report)
        traceback.print_exc()
        return 1
    finally:
        if state["policy"] is not None:
            state["policy"].close()
        official.run_task, runtime.Profile = original_task, original_profile


if __name__ == "__main__":
    sys.exit(main())
