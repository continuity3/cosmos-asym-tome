#!/usr/bin/env python3
"""Fixed-input Cosmos accuracy repair scan and independent candidate benchmarks.

A scan is exploratory: 3 warmups + 5 retained samples per configuration/scope,
not the formal speed claim. Candidate verification uses separate adjacent ABAB
passes for normal wall time, action-only wall time and actual five-call DiT
CUDA intervals, each 10 warmups + 100 unfiltered formal samples per arm.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time
import uuid

from cosmos_oracle_benchmark import (RNGState, SLOT_NAMES, atomic_json, describe_result,
    gpu_audit, input_fingerprint, paired_statistics, validate_audit)
from cosmos_full_asym_benchmark import CosmosFullAsymStudy, future_decode_dependency_audit

REPORT = 'cosmos_error_ablation.json'
SCAN_WARMUPS, SCAN_SAMPLES = 3, 5
WARMUPS, SAMPLES = 10, 100
VISUAL, LOWDIM = (2, 3, 6, 7), (0, 1, 5, 8)


def configuration(*, visual=49, lowdim=196, wrist=None, block_start=2,
                  block_end=26, logs=False, preserve_current_residual=False):
    slots = {str(i): 196 for i in range(9)}
    for i in VISUAL: slots[str(i)] = visual
    for i in LOWDIM: slots[str(i)] = lowdim
    if wrist is not None: slots['2'] = wrist
    return dict(slot_tokens=slots, block_start=block_start, block_end=block_end,
        preserve_current_residual=preserve_current_residual,
        mass_correction=logs, attention_backend='dense_sdpa' if logs else 'native')


def initial_matrix():
    rows = [dict(config_id='A_visual50_native', config=configuration(visual=98)),
            dict(config_id='B_visual75_native', config=configuration(visual=49))]
    for size in (1, 4, 16):
        for logs in (False, True):
            suffix = 'logs_dense' if logs else 'none_native'
            rows.append(dict(config_id=f'C_lowdim{size}_{suffix}',
                config=configuration(visual=196, lowdim=size, logs=logs)))
            rows.append(dict(config_id=f'D_visual75_lowdim{size}_{suffix}',
                config=configuration(visual=49, lowdim=size, logs=logs)))
    return rows


def _accuracy(row):
    error = row['validation']['action_error_vs_same_input_baseline']
    return float(error['rmse']), float(error['mae_per_dimension'][6])


def _timing(row):
    samples = row['short_measurements']['action_only']['samples']
    return statistics.mean(value['wall_ms'] for value in samples)


def pareto_configs(rows):
    """Error/error/observed short latency Pareto front; no invented tolerance."""
    vectors = {row['config_id']: (*_accuracy(row), _timing(row)) for row in rows}
    result = []
    for row in rows:
        vector = vectors[row['config_id']]
        dominated = any(all(a <= b for a, b in zip(other, vector)) and
                        any(a < b for a, b in zip(other, vector))
                        for key, other in vectors.items() if key != row['config_id'])
        if not dominated: result.append(row)
    return result


def select_candidates(rows, baseline_action_only_ms, *, max_candidates=2,
                      accuracy_rmse_threshold=.05, accuracy_gripper_threshold=.05):
    if max_candidates not in (1, 2) or not rows or baseline_action_only_ms <= 0:
        raise ValueError('Require one or two candidates and measured short baseline')
    front = pareto_configs(rows)
    def metrics(row):
        rmse, gripper = _accuracy(row)
        latency = _timing(row)
        return dict(action_rmse=rmse, gripper_mae=gripper,
            action_only_mean_ms=latency,
            action_only_reduction_fraction=1 - latency / baseline_action_only_ms,
            accuracy_filter_passed=rmse <= accuracy_rmse_threshold and gripper <= accuracy_gripper_threshold)
    # A provisional speed filter is explicit and never substitutes for 100
    # adjacent ABAB samples. Prefer accuracy-filtered Pareto points that also
    # reach the distinct step-3 25% action-only threshold in the short scan.
    rank = lambda row: (not metrics(row)['accuracy_filter_passed'],
        metrics(row)['action_only_reduction_fraction'] < .25,
        metrics(row)['action_rmse'], metrics(row)['gripper_mae'], metrics(row)['action_only_mean_ms'], row['config_id'])
    chosen = sorted(front, key=rank)[:max_candidates]
    result = []
    for row in chosen:
        measured = metrics(row)
        measured['timing_scope'] = 'exploratory non-ABAB 3-warmup/5-sample action-only scan; formal paired benchmark required'
        result.append(dict(config_id=row['config_id'], config=copy.deepcopy(row['config']),
            selection_reason='Pareto front of action RMSE, gripper MAE and observed short action-only latency; accuracy filter then step-3 speed filter then error ranking',
            meets_speed_target=measured['action_only_reduction_fraction'] >= .25,
            measured_metrics=measured))
    return result


def followup_matrix(rows):
    """Explore block protection, wrist preservation and current residual repair."""
    full = [row for row in rows if row['config_id'].startswith('D_')]
    if not full:
        raise ValueError('The initial full-asymmetry matrix has not been measured')
    best = min(full, key=lambda row: (*_accuracy(row), _timing(row), row['config_id']))
    original_logs = next(row for row in rows if row['config_id'] == 'D_visual75_lowdim1_logs_dense')
    proposals = []
    for origin, prefix in ((best, 'E_best'), (original_logs, 'E_original_full1_logs')):
        for start in (4, 6):
            config = copy.deepcopy(origin['config']); config['block_start'] = start
            proposals.append(dict(config_id=f'{prefix}_start{start}', config=config,
                parent_config_id=origin['config_id']))
    for wrist in (98, 196):
        config = copy.deepcopy(best['config']); config['slot_tokens']['2'] = wrist
        proposals.append(dict(config_id=f'F_current_wrist{wrist}', config=config,
            parent_config_id=best['config_id']))
    for origin_id, wrist in (('G_best_current_residual', None), ('G_wrist196_current_residual', 196)):
        config = copy.deepcopy(best['config']); config['preserve_current_residual'] = True
        if wrist is not None: config['slot_tokens']['2'] = wrist
        proposals.append(dict(config_id=origin_id, config=config, parent_config_id=best['config_id']))
    # Identical configurations are measured once. Preserve the explicit reason
    # and parent rather than misrepresent duplicates as independent evidence.
    seen = {json.dumps(row['config'], sort_keys=True) for row in rows}
    output = []
    for row in proposals:
        key = json.dumps(row['config'], sort_keys=True)
        if key not in seen:
            output.append(row); seen.add(key)
    return output, best['config_id']


def _small_stats(values):
    if not values or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('Actual finite positive timing samples required')
    return dict(samples=len(values), mean_ms=statistics.mean(values), std_ms=statistics.pstdev(values),
        minimum_ms=min(values), maximum_ms=max(values), std_definition='population')


class CosmosErrorAblation:
    prepared_call = CosmosFullAsymStudy.prepared_call
    restored_call = CosmosFullAsymStudy.restored_call
    _capture_native = CosmosFullAsymStudy._capture_native
    _require_equal_actions_and_latent = CosmosFullAsymStudy._require_equal_actions_and_latent

    def __init__(self, model, out, *, stage='scan', scan_report=None,
                 seed=195, allowed_resident_gpu_pids=(), emit=None, gpu_id='0',
                 torch_module=None, audit_callback=None, provenance=None,
                 accuracy_rmse_threshold=.05, accuracy_gripper_threshold=.05,
                 accuracy_threshold_source='provisional_filter_pending_user_confirmation',
                 max_candidates=2, block_end=26):
        if stage not in ('scan', 'benchmark'):
            raise ValueError('Select a new scan or benchmark stage directory')
        if stage == 'benchmark' and scan_report is None:
            raise ValueError('Formal candidate benchmark requires an immutable completed scan report')
        if max_candidates not in (1, 2): raise ValueError('Choose at most two candidates')
        for value in (accuracy_rmse_threshold, accuracy_gripper_threshold):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('Accuracy filters must be explicit finite nonnegative numbers')
        if any(type(pid) is not int or pid <= 0 for pid in allowed_resident_gpu_pids):
            raise ValueError('Allowed GPU process IDs must be explicit')
        self.out = Path(out)
        if (self.out / REPORT).exists(): raise FileExistsError('Preserving an existing ablation report; use a fresh run ID')
        self.model, self.net = model, model.net
        self.stage, self.scan_report = stage, Path(scan_report) if scan_report is not None else None
        self.seed, self.block_end, self.max_candidates = seed, block_end, max_candidates
        self.allowed_resident_gpu_pids, self.emit = tuple(allowed_resident_gpu_pids), emit
        if torch_module is None:
            import torch as torch_module
        self.torch = torch_module
        self.audit_callback = audit_callback or (lambda: gpu_audit(gpu_id))
        self.completed_calls = 0
        self.document = dict(schema_version=1, run_id=self.out.name, attempt_id=str(uuid.uuid4()),
            started_at_unix=time.time(), status='running', stage='initializing', phase=stage,
            study_kind='cosmos_error_ablation', seed=seed, planned_timed_calls=0, completed_timed_calls=0,
            configurations=[], comparisons={}, selected_configs=[], gpu_audits=[], validation={},
            provenance=copy.deepcopy(provenance or {}), all_samples_retained=True,
            scan_protocol=dict(warmups=SCAN_WARMUPS, samples=SCAN_SAMPLES, paired_abab=False,
                claim='Exploratory accuracy/speed ranking only; not a formal 100-sample speed result'),
            benchmark_protocol=dict(warmups_per_arm=WARMUPS, samples_per_arm=SAMPLES,
                sequence='ABAB at individual actual get_action granularity; separate normal, action-only and CUDA-profile passes'),
            targets=dict(normal_end_to_end_reduction=.25, action_only_end_to_end_reduction=.30,
                step3_action_only_selection_reduction=.25, distinct_thresholds=True),
            accuracy_filter=dict(action_rmse_max=accuracy_rmse_threshold, gripper_mae_max=accuracy_gripper_threshold,
                source=accuracy_threshold_source, interpretation='Filtering tolerance only; no task-success or statistical-equivalence proof'),
            allowed_resident_gpu_pids=list(self.allowed_resident_gpu_pids), semantic_slots=SLOT_NAMES,
            formal_kpi=False, phase2_gate='not_passed', task_success_rate=None, task_quality_verified=False,
            diagnostic_hooks_installed_during_timing=False, qk_recomputation_during_timing=False,
            native_and_dense_corrected_backends_reported_separately=True)

    def save(self):
        self.document['completed_timed_calls'] = self.completed_calls
        atomic_json(self.out / REPORT, self.document)

    def progress(self, kind, **data):
        self.document['stage'] = kind
        self.document['progress'] = dict(stage=kind, completed=self.completed_calls,
            total=self.document['planned_timed_calls'], **data)
        self.save()
        row = dict(timestamp_unix=time.time(), kind=kind, completed_timed_calls=self.completed_calls,
            planned_timed_calls=self.document['planned_timed_calls'], **data)
        with (self.out / 'cosmos_error_ablation_events.jsonl').open('a') as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        if self.emit is not None:
            self.emit(kind, **{key: val for key, val in row.items() if key != 'kind'})

    def audit(self, stage):
        row = validate_audit(self.audit_callback(), self_pid=os.getpid(),
            allowed_resident_gpu_pids=self.allowed_resident_gpu_pids)
        row['stage'] = stage; self.document['gpu_audits'].append(row)
        return row

    def _plan(self, config):
        from cosmos_accuracy_oracle import AccuracyOracle
        plan = AccuracyOracle(self.net, **config)
        plan.prepare(full_rope=self.full_rope)
        return plan

    def _validate_config(self, row, original, args, kwargs):
        from cosmos_oracle_audit import profile_fused_call, snapshot_hooks
        plan = self._plan(row['config'])
        plan.install()
        try:
            result, backend = profile_fused_call(lambda: self.restored_call(original, args, kwargs), self.net)
            evidence = describe_result(result, torch=self.torch, reference_shape=self.native['generated_latent_shape'],
                reference_actions=self.native['actions'])
            evidence['oracle_plan'] = plan.metadata()
            evidence['actual_attention_audit'] = backend
            evidence['native_fused_no_mask_required'] = row['config']['attention_backend'] == 'native'
            if evidence['native_fused_no_mask_required'] and (backend.get('actual_fused_kernel_verified') is not True or
                    backend.get('actual_bf16_no_mask_invocations_verified') is not True):
                raise RuntimeError('Native candidate failed fused BF16/no-mask verification: ' + row['config_id'])
            # Dense log-mass correction is an explicit correctness reference;
            # its backend is not represented as the original no-mask contract.
            evidence['dense_log_bias_scope'] = ('Explicit dense SDPA score bias; original no-mask/fused claim does not apply'
                if row['config']['mass_correction'] else None)
            from cosmos_profile_breakdown import ActionOnlyFutureDecode
            with ActionOnlyFutureDecode(self.cosmos_utils) as skip:
                action_result = self.restored_call(original, args, kwargs)
            self._require_equal_actions_and_latent(action_result, result, check_value=True)
            if skip.calls != 1 or action_result.get('future_image_predictions') != {}:
                raise RuntimeError('Optional future decode bypass contract failed')
            evidence['action_only_same_arm_bitwise_equal_actions_latent_value'] = True
            evidence['action_only_adapter'] = skip.metadata()
            del result, action_result
        finally:
            plan.close()
        if snapshot_hooks(self.net) != self.document['original_hook_snapshot']:
            raise RuntimeError('Validation left diagnostic hooks installed')
        row['validation'] = evidence
        return plan

    def _short_measurements(self, config_id, plan, original, args, kwargs):
        from cosmos_profile_breakdown import CosmosGetActionProfiler, ActionOnlyFutureDecode
        from contextlib import nullcontext
        result = {}
        for scope in ('pure_dit_profile', 'action_only'):
            rows = dict(warmup=[], samples=[])
            profiler = (CosmosGetActionProfiler(self.model, torch_module=self.torch,
                block_start=plan.block_start if plan else 2, block_end=self.block_end,
                expected_dit_calls=5).prepare() if scope == 'pure_dit_profile' else None)
            for i in range(SCAN_WARMUPS + SCAN_SAMPLES):
                if plan is not None: plan.install()
                try:
                    prepared = self.prepared_call(args)
                    with ActionOnlyFutureDecode(self.cosmos_utils) if scope == 'action_only' else nullcontext():
                        self.torch.cuda.synchronize(); self.torch.cuda.reset_peak_memory_stats()
                        if profiler is not None:
                            with profiler:
                                output, profile = profiler.measure(lambda: original(*prepared, **kwargs))
                            wall = profile['wall_ms']
                        else:
                            start = time.perf_counter(); output = original(*prepared, **kwargs)
                            self.torch.cuda.synchronize(); wall = (time.perf_counter() - start) * 1000
                            profile = None
                        sample = dict(iteration=i, sample_index=i-SCAN_WARMUPS if i >= SCAN_WARMUPS else None,
                            wall_ms=wall, timestamp_unix=time.time(),
                            peak_allocated_bytes=int(self.torch.cuda.max_memory_allocated()),
                            peak_reserved_bytes=int(self.torch.cuda.max_memory_reserved()))
                        if profile is not None: sample['profile'] = profile
                        del output
                finally:
                    if plan is not None: plan.close()
                rows['samples' if i >= SCAN_WARMUPS else 'warmup'].append(sample)
                self.completed_calls += 1
                self.progress('cosmos_error_scan_sample', config_id=config_id, scope=scope,
                    measured=i >= SCAN_WARMUPS, sample_index=i-SCAN_WARMUPS)
            rows['wall_statistics'] = _small_stats([r['wall_ms'] for r in rows['samples']])
            if profiler is not None:
                rows['pure_dit_statistics'] = _small_stats([r['profile']['components']['dit_5_steps']['cuda_ms'] for r in rows['samples']])
                rows['sampler_inclusive_statistics'] = _small_stats([r['profile']['sampler_inclusive']['cuda_ms'] for r in rows['samples']])
            result[scope] = rows
        self.audit('after_scan_' + config_id)
        return result

    def _scan(self, original, args, kwargs):
        matrix = initial_matrix()
        self.document['planned_timed_calls'] = (len(matrix) + 1) * 2 * (SCAN_WARMUPS + SCAN_SAMPLES)
        self.document['baseline_short_measurements'] = self._short_measurements('baseline', None, original, args, kwargs)
        def measure(row):
            self.document['configurations'].append(row)
            self.progress('cosmos_error_scan_config_started', config_id=row['config_id'])
            plan = self._validate_config(row, original, args, kwargs)
            row['short_measurements'] = self._short_measurements(row['config_id'], plan, original, args, kwargs)
            base = self.document['baseline_short_measurements']
            base_dit = base['pure_dit_profile']['pure_dit_statistics']['mean_ms']
            base_action = base['action_only']['wall_statistics']['mean_ms']
            row['exploratory_reduction'] = dict(
                pure_dit=1-row['short_measurements']['pure_dit_profile']['pure_dit_statistics']['mean_ms']/base_dit,
                action_only=1-row['short_measurements']['action_only']['wall_statistics']['mean_ms']/base_action,
                paired_abab=False, formal_speed_claim=False)
            row['status'] = 'scan_completed'
            self.progress('cosmos_error_scan_config_completed', config_id=row['config_id'])
        for row in matrix: measure(row)
        extra, best = followup_matrix(self.document['configurations'])
        self.document['followup_selection'] = dict(best_full_config_id=best,
            criterion='Lowest action RMSE then gripper MAE, then observed short action-only latency among measured full-asymmetry D configurations',
            additional_config_ids=[row['config_id'] for row in extra])
        self.document['planned_timed_calls'] += len(extra) * 2 * (SCAN_WARMUPS + SCAN_SAMPLES)
        for row in extra: measure(row)
        base = self.document['baseline_short_measurements']['action_only']['wall_statistics']['mean_ms']
        filt = self.document['accuracy_filter']
        self.document['pareto_config_ids'] = [row['config_id'] for row in pareto_configs(self.document['configurations'])]
        self.document['selected_configs'] = select_candidates(self.document['configurations'], base,
            max_candidates=self.max_candidates, accuracy_rmse_threshold=filt['action_rmse_max'],
            accuracy_gripper_threshold=filt['gripper_mae_max'])
        self.document['selection_is_provisional_short_scan'] = True
        self.document['accuracy_filter_any_passed'] = any(row['measured_metrics']['accuracy_filter_passed']
            for row in self.document['selected_configs'])

    def _formal_pair(self, row, original, args, kwargs, scope):
        from cosmos_profile_breakdown import CosmosGetActionProfiler, ActionOnlyFutureDecode
        from contextlib import nullcontext
        plan = self._plan(row['config'])
        profile = scope == 'pure_dit_profile'
        profiler = (CosmosGetActionProfiler(self.model, torch_module=self.torch,
            block_start=plan.block_start, block_end=plan.block_end, expected_dit_calls=5).prepare() if profile else None)
        rows = {arm: dict(warmup=[], samples=[]) for arm in ('baseline', row['config_id'])}
        comparison = dict(status='running', scope=scope, config_id=row['config_id'], config=copy.deepcopy(row['config']),
            arms=rows, execution_order=[], diagnostic_hooks_installed=False,
            cuda_event_wrappers_installed=profile, future_pixel_decode_skipped=scope == 'action_only')
        self.document['comparisons'].setdefault(row['config_id'], {})[scope] = comparison
        self.audit(row['config_id'] + '_' + scope + '_before')
        for i in range(WARMUPS + SAMPLES):
            for arm in ('baseline', row['config_id']):
                if arm != 'baseline': plan.install()
                try:
                    prepared = self.prepared_call(args)
                    with ActionOnlyFutureDecode(self.cosmos_utils) if scope == 'action_only' else nullcontext():
                        self.torch.cuda.synchronize(); self.torch.cuda.reset_peak_memory_stats()
                        if profile:
                            with profiler:
                                output, data = profiler.measure(lambda: original(*prepared, **kwargs))
                            wall = data['wall_ms']
                        else:
                            start = time.perf_counter(); output = original(*prepared, **kwargs)
                            self.torch.cuda.synchronize(); wall = (time.perf_counter()-start)*1000; data = None
                        sample = dict(pair_index=i, sample_index=i-WARMUPS if i >= WARMUPS else None,
                            arm=arm, wall_ms=wall, timestamp_unix=time.time(),
                            peak_allocated_bytes=int(self.torch.cuda.max_memory_allocated()),
                            peak_reserved_bytes=int(self.torch.cuda.max_memory_reserved()),
                            allocated_after_bytes=int(self.torch.cuda.memory_allocated()))
                        if data is not None: sample['profile'] = data
                        del output
                finally:
                    if arm != 'baseline': plan.close()
                rows[arm]['samples' if i >= WARMUPS else 'warmup'].append(sample)
                comparison['execution_order'].append(dict(pair_index=i, arm=arm, measured=i >= WARMUPS))
                self.completed_calls += 1
                self.progress('cosmos_error_benchmark_sample', config_id=row['config_id'], scope=scope,
                    arm=arm, pair_index=i, measured=i >= WARMUPS)
            if (i+1) % 10 == 0:
                if input_fingerprint(args, kwargs) != self.input_sha256:
                    raise RuntimeError('Fixed official observation mutated')
                self.audit(row['config_id'] + '_' + scope + '_pair' + str(i+1))
        a, b = (rows[arm]['samples'] for arm in ('baseline', row['config_id']))
        comparison['wall_statistics'] = paired_statistics([r['wall_ms'] for r in a], [r['wall_ms'] for r in b])
        for key, arm in (('baseline', 'baseline'), ('oracle', row['config_id'])):
            raw = rows[arm]['samples']
            rows[arm]['samples_ms'] = [r['wall_ms'] for r in raw]
            comparison['wall_statistics'][key]['peak_allocated_bytes'] = max(r['peak_allocated_bytes'] for r in raw)
            comparison['wall_statistics'][key]['peak_reserved_bytes'] = max(r['peak_reserved_bytes'] for r in raw)
        if profile:
            comparison['pure_dit_statistics'] = paired_statistics(
                [r['profile']['components']['dit_5_steps']['cuda_ms'] for r in a],
                [r['profile']['components']['dit_5_steps']['cuda_ms'] for r in b])
            comparison['sampler_inclusive_statistics'] = paired_statistics(
                [r['profile']['sampler_inclusive']['cuda_ms'] for r in a],
                [r['profile']['sampler_inclusive']['cuda_ms'] for r in b])
        comparison['status'] = 'completed'
        self.progress('cosmos_error_benchmark_scope_completed', config_id=row['config_id'], scope=scope)

    def _benchmark(self, original, args, kwargs):
        data = self.scan_report.read_bytes(); scan = json.loads(data)
        if scan.get('status') != 'scan_completed' or scan.get('phase') != 'scan':
            raise ValueError('Formal benchmark requires a completed actual scan')
        if scan['input']['sha256'] != self.input_sha256:
            raise ValueError('Formal benchmark input differs from the scan')
        for name in ('cosmos_accuracy_oracle.py', 'cosmos_error_ablation.py'):
            if scan['source_sha256'][name] != self.document['source_sha256'][name]:
                raise ValueError('Accuracy source changed between scan and formal benchmark: ' + name)
        candidates = scan['selected_configs'][:self.max_candidates]
        if not candidates or len({row['config_id'] for row in candidates}) != len(candidates):
            raise ValueError('Scan must select one or two unique concrete configurations')
        self.document['scan_source'] = dict(path=str(self.scan_report), sha256=hashlib.sha256(data).hexdigest(),
            run_id=scan['run_id'], attempt_id=scan['attempt_id'], input_sha256=scan['input']['sha256'])
        self.document['selection_is_provisional_short_scan'] = False
        self.document['planned_timed_calls'] = len(candidates) * 3 * 2 * (WARMUPS + SAMPLES)
        for candidate in candidates:
            row = dict(config_id=candidate['config_id'], config=copy.deepcopy(candidate['config']),
                scan_selection_reason=candidate['selection_reason'])
            self.document['configurations'].append(row)
            plan = self._validate_config(row, original, args, kwargs); plan.close()
            for scope in ('normal', 'action_only', 'pure_dit_profile'):
                self._formal_pair(row, original, args, kwargs, scope)
            measured = self.document['comparisons'][row['config_id']]
            normal = measured['normal']['wall_statistics']['wall_clock_reduction_fraction']
            action = measured['action_only']['wall_statistics']['wall_clock_reduction_fraction']
            dit = measured['pure_dit_profile']['pure_dit_statistics']['wall_clock_reduction_fraction']
            rmse, grip = _accuracy(row); filt = self.document['accuracy_filter']
            metrics = dict(action_rmse=rmse, gripper_mae=grip,
                normal_end_to_end_reduction_fraction=normal, action_only_reduction_fraction=action,
                pure_dit_reduction_fraction=dit, normal_target_25pct_passed=normal >= .25,
                action_only_main_target_30pct_passed=action >= .30,
                step3_action_only_target_25pct_passed=action >= .25,
                accuracy_filter_passed=rmse <= filt['action_rmse_max'] and grip <= filt['gripper_mae_max'],
                timing_scope='Independent clean 10-warmup/100-formal-sample adjacent ABAB per scope; DiT from a separate CUDA-profile pass')
            self.document['selected_configs'].append(dict(config_id=row['config_id'], config=copy.deepcopy(row['config']),
                selection_reason='Measured scan Pareto candidate, independently verified on complete paired 100-sample runs; finite/error filtering does not establish task success',
                meets_speed_target=action >= .25, measured_metrics=metrics))
            row['status'] = 'benchmark_completed'
        if self.scan_report.read_bytes() != data: raise RuntimeError('Immutable source scan changed during benchmark')

    def run(self, original_get_action, args, kwargs):
        from cosmos_oracle import CachedCosmosRoPE
        from cosmos_oracle_audit import snapshot_hooks, describe_no_mask_backend
        if len(args) < 5 or args[1] is not self.model:
            raise ValueError('Require actual already-loaded official get_action input')
        kwargs = dict(kwargs)
        if kwargs.get('randomize_seed', False) or (len(args) > 6 and args[6]):
            raise ValueError('The paired fixed-input study cannot randomize policy seed')
        self.observation = copy.deepcopy(args[3]); self.input_sha256 = input_fingerprint(args, kwargs)
        self.document['input'] = dict(sha256=self.input_sha256, source='Actual official LIBERO first observation',
            fixed_policy_seed=kwargs.get('seed', args[5] if len(args)>5 else 1), randomize_seed=False,
            input_unchanged_after_benchmark=False)
        self.rng = RNGState(self.torch)
        self.document['hardware_runtime'] = dict(worker_pid=os.getpid(), python=platform.python_version(),
            torch=self.torch.__version__, torch_cuda=self.torch.version.cuda,
            cuda_device_name=self.torch.cuda.get_device_name(),
            cuda_device_capability=list(self.torch.cuda.get_device_capability()))
        names = ('cosmos_accuracy_oracle.py', 'cosmos_error_ablation.py', 'cosmos_oracle.py',
            'cosmos_oracle_benchmark.py', 'cosmos_oracle_audit.py', 'cosmos_full_asym_benchmark.py',
            'cosmos_profile_breakdown.py')
        self.document['source_sha256'] = {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in names}
        self.document['original_hook_snapshot'] = snapshot_hooks(self.net)
        self.document['native_attention_configuration'] = describe_no_mask_backend(self.net)
        if self.document['native_attention_configuration'].get('all_self_attention_no_mask') is not True:
            raise RuntimeError('Native backend is outside verified dense/no-mask policy contract')
        cached = None
        self.audit('before_validation')
        try:
            baseline, captured = self._capture_native(original_get_action, args, kwargs)
            self.full_rope = captured['full_rope']
            self.native = describe_result(baseline, torch=self.torch)
            cached = CachedCosmosRoPE(self.net, self.full_rope); cached.install()
            cached_result = self.restored_call(original_get_action, args, kwargs)
            self._require_equal_actions_and_latent(cached_result, baseline, check_value=True)
            self.document['validation'] = dict(native_baseline=self.native, cached_native_bitwise_equal=True)
            del cached_result
            self.document['actual_denoiser'] = dict(calls=captured['net_calls'], call_count=5,
                batch_sizes=sorted({r['shape'][0] for r in captured['net_calls']}),
                cfg_batch_doubling_observed=any(r['shape'][0]>1 for r in captured['net_calls']))
            self.document['actual_vae'] = dict(encode_calls=captured['vae_encode'], decode_calls=captured['vae_decode'])
            dependency, self.cosmos_utils = future_decode_dependency_audit(original_get_action)
            self.document['future_decode_dependency'] = dependency
            if not dependency['action_only_safe']: raise RuntimeError('Future decode action-independence unverified')
            self.document['validation']['passed'] = True
            self.progress('cosmos_error_native_validation_completed')
            if self.stage == 'scan': self._scan(original_get_action, args, kwargs)
            else: self._benchmark(original_get_action, args, kwargs)
            self.audit('after_study')
            if input_fingerprint(args, kwargs) != self.input_sha256:
                raise RuntimeError('Fixed official observation mutated')
            self.document['input']['input_unchanged_after_benchmark'] = True
            self.document['clean_hook_snapshot'] = snapshot_hooks(self.net)
            if self.document['clean_hook_snapshot'] != self.document['original_hook_snapshot']:
                raise RuntimeError('A diagnostic hook survived the study')
            self.document['exclusive_gpu_audit_passed'] = all(r['exclusive'] for r in self.document['gpu_audits'])
            self.document['formal_kpi'] = self.stage == 'benchmark' and self.document['exclusive_gpu_audit_passed']
            self.document['status'] = 'scan_completed' if self.stage == 'scan' else 'benchmark_completed'
            self.document['ended_at_unix'] = time.time()
            self.progress('cosmos_error_ablation_completed')
            return baseline
        except BaseException as exc:
            self.document.update(status='failed', error_type=type(exc).__name__, error=str(exc), ended_at_unix=time.time())
            self.save(); raise
        finally:
            if cached is not None: cached.close()
            self.rng.restore()
