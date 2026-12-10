"""Evidence protocol for replayed closed-loop Cosmos observations and dynamic merging.

The corpus is reconstructed from executed, recorded actions, never invented
observations. Every chunk-start image/proprio fingerprint must match the prior
complete rollout. Cached full-model actions are same-observation teachers,
not ground-truth robot actions. Diagnostic scores are excluded from timers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from cosmos_accuracy_rollout import action_error, array_fingerprint, checked_actions, observation_fingerprint
from cosmos_oracle_benchmark import atomic_json

CORPUS_REPORT = 'cosmos_dynamic_corpus.json'
CORPUS_ARRAYS = 'cosmos_dynamic_corpus.npz'
REPORT = 'cosmos_dynamic_ablation.json'
ROLLOUT_REPORT = 'cosmos_dynamic_libero_rollout_eval.json'


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def phase_indices(count, maximum=5):
    """Predetermined trajectory coverage, independent of any candidate error."""
    if type(count) is not int or count < 1 or type(maximum) is not int or maximum < 1:
        raise ValueError('Positive trajectory/query counts required')
    if count <= maximum:
        return list(range(count))
    return sorted({round(index * (count - 1) / (maximum - 1)) for index in range(maximum)}) if maximum > 1 else [count // 2]


def deterministic_screen_ids(records, per_episode=1):
    """Choose mid-trajectory observations, not optimistic first-frame errors."""
    groups = {}
    for row in records:
        groups.setdefault((row['source_arm'], row['task_id'], row['initial_state_index']), []).append(row)
    result = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda row: row['source_control_step'])
        result.extend(rows[index]['observation_id'] for index in phase_indices(len(rows), per_episode))
    return result


def error_summary(rows):
    """Report both mean/max observation RMSE and the pooled action RMSE."""
    import numpy as np
    if not rows:
        raise ValueError('Empty quality corpus')
    errors = [row['action_error'] for row in rows]
    differences = np.asarray([np.asarray(row['actions'], dtype=np.float64) -
        np.asarray(row['baseline_actions'], dtype=np.float64) for row in rows])
    if not bool(np.isfinite(differences).all()):
        raise ValueError('Nonfinite quality evidence')
    return dict(observations=len(rows), mean_observation_action_rmse=statistics.mean(row['rmse'] for row in errors),
        max_observation_action_rmse=max(row['rmse'] for row in errors),
        pooled_action_rmse=float(np.sqrt(np.square(differences).mean())),
        gripper_mae=float(np.abs(differences[..., 6]).mean()),
        max_observation_gripper_mae=max(row['gripper_mae'] for row in errors),
        reference_is_ground_truth=False, weighting='Every observation and all 16x7 predicted actions receive equal weight')


def conditional_rollout_gate(candidate, fixed, benchmark):
    """User's conditional admission, explicit descriptive significance rule."""
    baseline_error = fixed['pooled_action_rmse']
    improvement = 1 - candidate['pooled_action_rmse'] / baseline_error if baseline_error > 0 else 0.
    action_reduction = benchmark['action_only']['wall_statistics']['wall_clock_reduction_fraction']
    dit_speedup = benchmark['pure_dit_profile']['pure_dit_statistics']['speedup_ratio']
    comparison = benchmark['same_corpus_error_comparison']
    lowered = comparison['significant_rmse_reduction']
    return dict(admitted=lowered and action_reduction >= .28,
        relative_pooled_rmse_reduction_vs_fixed=improvement, descriptive_error_improvement_passed=lowered,
        significance_definition='Paired task-cluster bootstrap95 CI for Fixed minus candidate mean-observation RMSE has lower bound above zero; conditional on this finite replay corpus',
        action_only_reduction_fraction=action_reduction, required_action_only_reduction=.28,
        user_accuracy_target_passed=candidate['pooled_action_rmse'] < .10,
        user_dit_target_passed=dit_speedup >= 1.8,
        user_action_only_target_passed=action_reduction >= .30,
        required_rollouts_per_arm_if_admitted=50)


def reconstruct_corpus(root, out, old_report, *, emit=None):
    """Simulator-only exact replay. No model/checkpoint construction occurs."""
    import numpy as np
    from cosmos_policy.experiments.robot.libero import run_libero_eval as official
    from libero.libero import benchmark
    root, out, old_report = Path(root), Path(out), Path(old_report)
    old_bytes = old_report.read_bytes(); source = json.loads(old_bytes)
    if source.get('status') != 'completed' or not source.get('all_required_rollouts_complete'):
        raise ValueError('Complete actual previous rollout evidence required')
    if (out / CORPUS_REPORT).exists() or (out / CORPUS_ARRAYS).exists():
        raise FileExistsError('Corpus evidence is immutable')
    suite = benchmark.get_benchmark_dict()['libero_spatial']()
    cfg = official.PolicyEvalConfig()
    cfg.seed = source['seed']; cfg.flip_images = True; cfg.env_img_res = 256
    cfg.initial_states_path = 'DEFAULT'
    report = dict(schema_version=1, run_id=out.name, status='running', created_at_unix=time.time(),
        source_rollout_path=str(old_report), source_rollout_sha256=hashlib.sha256(old_bytes).hexdigest(),
        corpus_origin='Exact simulator replay of all recorded executed actions from previous baseline/P/Y closed-loop episodes',
        baseline_reference='Original cached full-model actions or baseline shadow, same actual observation and RNG',
        model_loaded=False, exact_prior_observation_fingerprints_required=True, observations=[], episodes=[])
    arrays = {}
    queries = {row['query_index']: row for row in source['policy_queries']}
    for episode in source['episodes']:
        task_id, arm = episode['task_id'], episode['arm']
        from cosmos_offline import numpy_initial_states_compat
        with numpy_initial_states_compat():
            initial = np.asarray(suite.get_task_init_states(task_id)[episode['initial_state_index']]).copy()
        if array_fingerprint(initial) != episode['initial_state']:
            raise ValueError('Official initial state differs from prior rollout')
        official.set_seed_everywhere(source['seed'])
        env, label = official.get_libero_env(suite.get_task(task_id), cfg.model_family, resolution=cfg.env_img_res)
        if label != episode['task_description']:
            raise ValueError('Task instruction differs from prior rollout')
        captured = []
        try:
            official.set_seed_everywhere(source['seed']); env.reset(); obs = env.set_init_state(initial)
            for _ in range(episode['settling_steps']):
                official.set_seed_everywhere(0); obs, _, _, _ = env.step(official.get_libero_dummy_action(cfg.model_family))
            by_step = {queries[index]['source_control_step']: queries[index] for index in episode['query_indices']}
            for step in episode['control_steps']:
                control_step = step['control_step']; official.set_seed_everywhere(0)
                observation = official.prepare_observation(obs, None, cfg.flip_images)
                if control_step in by_step:
                    old = by_step[control_step]
                    if observation_fingerprint(observation) != old['observation']:
                        raise ValueError('Exact recorded observation replay mismatch: task%d %s step%d' % (task_id, arm, control_step))
                    identifier = 'q%04d' % old['query_index']
                    reference = old['policy_actions'] if arm == 'baseline' else old['baseline_shadow_actions']
                    checked_actions(reference)
                    row = dict(observation_id=identifier, source_query_index=old['query_index'], source_arm=arm,
                        task_id=task_id, initial_state_index=episode['initial_state_index'], source_control_step=control_step,
                        task_description=label, observation=old['observation'], baseline_actions=reference,
                        old_fixed_actions=old['policy_actions'] if arm != 'baseline' else None,
                        seed=source['seed'], randomize_seed=False,
                        arrays={name: identifier+'_'+name for name in ('primary_image','wrist_image','proprio')})
                    for name, key in row['arrays'].items(): arrays[key] = np.asarray(observation[name]).copy()
                    report['observations'].append(row); captured.append(identifier)
                obs, reward, done, _ = env.step(step['action'])
                if bool(done) != step['done'] or float(reward) != step['reward']:
                    raise ValueError('Simulator termination/reward differs from original executed trajectory')
            if len(captured) != len(episode['query_indices']):
                raise ValueError('Missing recorded query observations')
        finally:
            env.close()
        report['episodes'].append(dict(task_id=task_id, source_arm=arm, success=episode['success'],
            full_recorded_trajectory_replayed=True, observations=captured))
        atomic_json(out / (CORPUS_REPORT+'.progress'), report)
        if emit: emit('cosmos_dynamic_corpus_episode', complete_episodes=len(report['episodes']), total_episodes=len(source['episodes']), observations=len(report['observations']))
    if len(report['observations']) != len(queries):
        raise ValueError('Not every actual prior query was reconstructed')
    with (out / CORPUS_ARRAYS).open('xb') as handle: np.savez_compressed(handle, **arrays)
    report.update(status='completed', completed_at_unix=time.time(), arrays_file=CORPUS_ARRAYS,
        arrays_sha256=sha256_file(out/CORPUS_ARRAYS), observations_count=len(report['observations']),
        default_screen_ids=deterministic_screen_ids(report['observations']), all_prior_fingerprints_matched=True)
    atomic_json(out/CORPUS_REPORT, report)
    if old_report.read_bytes() != old_bytes: raise ValueError('Original complete rollout evidence changed')
    return report


class ObservationCorpus:
    def __init__(self, report_path):
        import numpy as np
        self.path=Path(report_path); data=self.path.read_bytes(); self.report=json.loads(data)
        self.sha256=hashlib.sha256(data).hexdigest()
        if self.report.get('status')!='completed' or not self.report.get('all_prior_fingerprints_matched'):
            raise ValueError('Incomplete or unverified observation corpus')
        array_path=self.path.parent/self.report['arrays_file']
        if sha256_file(array_path)!=self.report['arrays_sha256']: raise ValueError('Corpus arrays hash mismatch')
        self.arrays=np.load(array_path,allow_pickle=False)
        self.records={row['observation_id']:row for row in self.report['observations']}
        if len(self.records)!=len(self.report['observations']): raise ValueError('Duplicate corpus identity')
    def get(self, identifier):
        row=self.records[identifier]
        observation={name:self.arrays[key].copy() for name,key in row['arrays'].items()}
        if observation_fingerprint(observation)!=row['observation']: raise ValueError('Corpus observation hash mismatch')
        return observation, copy.deepcopy(row)
    def close(self): self.arrays.close()


def default_matrix():
    from cosmos_protected_study import protected_configuration
    rows=[dict(config_id='Fixed_Y_reference',config=protected_configuration(blank=196,proprio=9,wrist=49,logs=True),
        purpose='Exact previous speed-priority Fixed Oracle, now evaluated on common closed-loop corpus')]
    def dynamic(**overrides):
        config=dict(oracle_kind='dynamic_sink_foreground',block_start=2,block_end=26,
                sink_topk=32,sink_group_size=8,sink_score='l2',foreground_topk=49,
                background_group_size=8,foreground_slots=[2,3],foreground_score='variance',
                current_proprio_tokens=9,future_proprio_tokens=1,value_tokens=1,fixed_visual_tokens=49,
                attention_backend='triton',mass_correction=True,preserve_current_residual=True)
        config.update(overrides);return config
    rows.append(dict(config_id='Fixed_Y_dynamic_Triton_control',config=dynamic(sink_topk=196,
        foreground_slots=[],preserve_current_residual=False),purpose='Same token grouping and correction as FixedY with Triton attention; isolates kernel/routing changes'))
    for score in ('variance','cosine','action_attention'):
        for sink in (16,32):
            for backend in ('native','triton'):
                config=dynamic(sink_topk=sink,foreground_score=score,attention_backend=backend,mass_correction=backend=='triton')
                rows.append(dict(config_id='Dynamic_sink%d_%s_%s'%(sink,score,backend),config=config,
                    purpose='Step0 dynamic mask; reused for all five denoising calls, same corpus observations'))
    extras=[('Dynamic_sink32_variance_bg4_Triton',dict(background_group_size=4)),
        ('Dynamic_sink32_variance_dense_log_control',dict(attention_backend='dense_sdpa')),
        ('Dynamic_fullblank_variance_bg8_Triton',dict(sink_topk=196)),
        ('Dynamic_fullblank_variance_bg4_Triton',dict(sink_topk=196,background_group_size=4)),
        ('Dynamic_sink64_variance_Triton',dict(sink_topk=64)),
        ('Dynamic_sink32_allvisual_variance_Triton',dict(foreground_slots=[2,3,6,7])),
        ('Dynamic_sink32_action_sink_Triton',dict(sink_score='action_attention'))]
    for identifier,overrides in extras:
        rows.append(dict(config_id=identifier,config=dynamic(**overrides),purpose='Targeted sink/foreground/log-mass attribution control'))
    return rows


def validate_matrix(rows):
    if not isinstance(rows,list) or not rows: raise ValueError('Nonempty concrete configuration matrix required')
    names=[]
    for row in rows:
        name=row.get('config_id');config=row.get('config')
        if not isinstance(name,str) or not name or any(char not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-'for char in name):
            raise ValueError('Safe concrete configuration identity required')
        if not isinstance(config,dict):raise ValueError('Concrete configuration dictionary required')
        if config.get('oracle_kind') not in ('dynamic_sink_foreground','protected_spatial'):raise ValueError('Unknown Oracle kind')
        names.append(name)
    if len(names)!=len(set(names)) or 'Fixed_Y_reference'not in names:raise ValueError('Include one unique Fixed_Y_reference and unique candidates')
    return copy.deepcopy(rows)


def select_dynamic_candidates(matrix,quality,teacher_rows,screen_ids):
    """Keep the lowest-error repair and a speed-admitted exploratory repair."""
    references={'Fixed_Y_reference','Fixed_Y_dynamic_Triton_control'}
    pool=[row for row in matrix if row['config_id']not in references]
    if not pool:raise ValueError('No actual repair candidates')
    rank=lambda row:(quality[row['config_id']]['summary']['pooled_action_rmse'],
        quality[row['config_id']]['summary']['gripper_mae'],row['config_id'])
    baseline=statistics.mean(row['wall_ms']for row in teacher_rows if row['observation_id']in set(screen_ids))
    def speed(row):return 1-statistics.mean(item['wall_ms']for item in quality[row['config_id']]['observations'])/baseline
    best=min(pool,key=rank);selected=[best]
    fast=[row for row in pool if row['config_id']!=best['config_id']and speed(row)>=.28]
    remainder=[row for row in pool if row['config_id']!=best['config_id']]
    if fast:selected.append(min(fast,key=rank))
    elif remainder:selected.append(min(remainder,key=rank))
    return selected,dict(excluded_reference_controls=sorted(references),
        policy='Lowest observed screen RMSE repair plus lowest-error distinct repair with exploratory action-only mean reduction>=28%; if none, next-lowest error fallback. All selected require full-corpus quality and independent100ABAB.',
        exploratory_baseline_mean_ms=baseline,exploratory_action_only_reductions={row['config_id']:speed(row)for row in pool},
        speed_filter_formal=False,screen_observations_not_filtered=True)


from cosmos_error_ablation import CosmosErrorAblation


class _RequestPlan:
    """Keep request reset explicit while reusing audited formal timing code."""
    def __init__(self,study,plan):self.study,self.plan=study,plan
    def __getattr__(self,name):return getattr(self.plan,name)
    def install(self):
        self.plan.install();self.study.active_plan=self
        return self
    def close(self):
        self.plan.close()
        if self.study.active_plan is self:self.study.active_plan=None
    def begin_request(self):
        method=getattr(self.plan,'begin_request',None)
        if method is not None:method()


class CosmosDynamicStudy(CosmosErrorAblation):
    """Actual policy replay accuracy first, then independent clean100ABAB."""
    def __init__(self,*args,corpus,matrix_path=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.corpus=ObservationCorpus(corpus);self.matrix_path=Path(matrix_path)if matrix_path else None
        self.active_plan=None
        self.document.update(study_kind='cosmos_dynamic_sink_foreground',variant='dynamic_v1',
            corpus=dict(path=str(corpus),sha256=self.corpus.sha256,arrays_sha256=self.corpus.report['arrays_sha256'],
                observations=self.corpus.report['observations_count'],origin=self.corpus.report['corpus_origin']),
            quality_results={},same_corpus_error_comparisons={},diagnostics_untimed_only=True,
            targets=dict(pooled_closed_loop_reference_action_rmse_below=.10,pure_dit_speedup_minimum=1.8,
                action_only_reduction_minimum=.30,conditional_rollout_action_only_reduction=.28),
            accuracy_filter=dict(source='Explicit user target',action_rmse_max=.10,strictly_less_than=True,
                scope='Full same-observation replay corpus; not fixed first-input error'))

    def save(self):
        self.document['completed_timed_calls']=self.completed_calls
        atomic_json(self.out/REPORT,self.document)

    def prepared_call(self,args):
        prepared=list(args);prepared[3]=copy.deepcopy(self.observation);self.rng.restore()
        if self.active_plan is not None:self.active_plan.begin_request()
        return tuple(prepared)

    def _plan(self,config):
        if config.get('oracle_kind')=='dynamic_sink_foreground':
            from cosmos_dynamic_oracle import make_dynamic_oracle
            plan=make_dynamic_oracle(self.net,config).prepare(full_rope=self.full_rope)
        else:
            from cosmos_protected_oracle import make_protected_oracle
            plan=make_protected_oracle(self.net,config).prepare(full_rope=self.full_rope)
        plan.prime_attention()
        return _RequestPlan(self,plan)

    def _arguments(self,args,record,observation):
        result=list(args);result[3]=copy.deepcopy(observation);result[4]=record['task_description']
        return tuple(result)

    def _quality(self,row,original,args,kwargs,identifiers,scope):
        from cosmos_profile_breakdown import ActionOnlyFutureDecode
        from cosmos_dynamic_metrics import action_metrics
        plan=self._plan(row['config']);records=[]
        plan.install()
        try:
            for identifier in identifiers:
                observation,record=self.corpus.get(identifier)
                prepared=self._arguments(args,record,observation)
                self.rng.restore();plan.begin_request()
                with ActionOnlyFutureDecode(self.cosmos_utils):
                    self.torch.cuda.synchronize();start=time.perf_counter()
                    result=original(*prepared,**kwargs);self.torch.cuda.synchronize()
                    elapsed=(time.perf_counter()-start)*1000
                actions=checked_actions(result['actions'])
                if not bool(self.torch.isfinite(result['generated_latent']).all().item()):raise ValueError('Nonfinite actual dynamic output')
                if observation_fingerprint(observation)!=record['observation']:raise ValueError('Policy mutated corpus observation')
                raw=dict(observation_id=identifier,task_id=record['task_id'],source_arm=record['source_arm'],
                    source_control_step=record['source_control_step'],observation_sha256=record['observation']['sha256'],
                    actions=actions.tolist(),baseline_actions=record['baseline_actions'],
                    action_error=action_error(actions,record['baseline_actions']),wall_ms=elapsed,
                    seed=record['seed'],randomize_seed=False)
                counters=getattr(plan.plan,'request_counters',None)
                if counters is not None:raw['request_counters']=counters()
                diagnostics=getattr(plan.plan,'diagnostics',None)
                if scope=='screen'and diagnostics is not None:
                    # This extraction starts only after the synchronized
                    # inference timer. Dynamic scoring itself stays timed.
                    raw['diagnostics_untimed']=diagnostics()
                records.append(raw);del result
                self.document['quality_results'][row['config_id']]=dict(scope=scope,observation_ids=list(identifiers),observations=records,status='running')
                self.progress('cosmos_dynamic_quality_observation',config_id=row['config_id'],scope=scope,
                    completed_observations=len(records),total_observations=len(identifiers))
            result=dict(scope=scope,observation_ids=list(identifiers),observations=records,status='completed',
                summary=action_metrics(records),oracle_metadata=plan.metadata())
            diagnostics=getattr(plan.plan,'diagnostics',None)
            if diagnostics is not None:
                # Synchronization/CPU reads here are untimed and never enter
                # the following clean timing passes.
                self.torch.cuda.synchronize();result['last_observation_diagnostics_untimed']=diagnostics()
            self.document['quality_results'][row['config_id']]=result
            return result
        finally:plan.close()

    def _validate_config(self,row,original,args,kwargs):
        """Functional invariance, not a diagnostic profiling hook in timing."""
        from cosmos_oracle_benchmark import describe_result
        from cosmos_profile_breakdown import ActionOnlyFutureDecode
        plan=self._plan(row['config']);plan.install()
        try:
            result=self.restored_call(original,args,kwargs)
            validation=describe_result(result,torch=self.torch,reference_shape=self.native['generated_latent_shape'],reference_actions=self.native['actions'])
            with ActionOnlyFutureDecode(self.cosmos_utils)as adapter:
                skipped=self.restored_call(original,args,kwargs)
            self._require_equal_actions_and_latent(result,skipped,check_value=True)
            if adapter.calls!=1 or skipped.get('future_image_predictions')!={}:raise ValueError('Action-only bypass contract failed')
            validation.update(action_only_same_arm_bitwise_equal_actions_latent_value=True,oracle_plan=plan.metadata())
            row['validation']=validation;del result,skipped
        finally:plan.close()
        return plan

    def _validate_teacher(self,original,args,kwargs):
        """Recompute every teacher once to verify the historical cached reference."""
        import numpy as np
        from cosmos_profile_breakdown import ActionOnlyFutureDecode
        from cosmos_oracle_benchmark import input_fingerprint
        checked=[];raw=[]
        for identifier in self.corpus.records:
            observation,record=self.corpus.get(identifier)
            self.rng.restore()
            actual_args=self._arguments(args,record,observation)
            with ActionOnlyFutureDecode(self.cosmos_utils):
                self.torch.cuda.synchronize();start=time.perf_counter()
                result=original(*actual_args,**kwargs);self.torch.cuda.synchronize()
                elapsed=(time.perf_counter()-start)*1000
            actual=checked_actions(result['actions']);reference=np.asarray(record['baseline_actions'],dtype=actual.dtype)
            if actual.tobytes()!=reference.tobytes():raise ValueError('Prior cached full-model reference not exactly reproducible: '+identifier)
            checked.append(identifier)
            raw.append(dict(observation_id=identifier,task_id=record['task_id'],observation_sha256=record['observation']['sha256'],
                get_action_input_sha256=input_fingerprint(actual_args,kwargs),actions=actual.tolist(),
                baseline_actions=record['baseline_actions'],action_dtype=str(actual.dtype),action_bytes_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                wall_ms=elapsed,seed=record['seed'],randomize_seed=False))
            del result
            self.document['teacher_validation']=dict(status='running',exact_action_bytes_matched_ids=checked,observations=raw)
            self.progress('cosmos_dynamic_teacher_validation',completed_observations=len(checked),total_observations=len(self.corpus.records))
        self.document['teacher_validation'].update(status='completed',all_reference_action_bytes_exactly_reproduced=True)

    def _scan(self,original,args,kwargs):
        from cosmos_dynamic_metrics import compare_errors
        matrix=validate_matrix(json.loads(self.matrix_path.read_text())if self.matrix_path else default_matrix())
        self.document['configuration_matrix']=matrix
        if self.matrix_path:self.document['matrix_source']=dict(path=str(self.matrix_path),sha256=sha256_file(self.matrix_path))
        if any(row['config'].get('attention_backend')=='triton'for row in matrix):
            validation_path=self.out.parent/'cosmos-dynamic-attention-20261204/cosmos_dynamic_attention_validation.json'
            kernel=json.loads(validation_path.read_text())
            actual_kernel=sha256_file(Path(__file__).parent/'cosmos_dynamic_attention.py')
            if kernel.get('status')!='complete'or kernel['source_sha256']['cosmos_dynamic_attention.py']!=actual_kernel:
                raise ValueError('Actual Triton source differs from completed native-environment kernel validation')
            self.document['attention_kernel_validation']=dict(path=str(validation_path),sha256=sha256_file(validation_path),
                source_sha256=kernel['source_sha256'],scope=kernel['scope'])
        self.document['screen_protocol']=dict(observation_ids=self.corpus.report['default_screen_ids'],
            selection='One predetermined middle query per each of the30 original source trajectories; no candidate-error based frame filtering')
        self._validate_teacher(original,args,kwargs)
        identifiers=self.corpus.report['default_screen_ids']
        for row in matrix:
            self.document['configurations'].append(copy.deepcopy(row))
            self.audit('before_quality_'+row['config_id'])
            self._quality(row,original,args,kwargs,identifiers,'screen')
            self.audit('after_quality_'+row['config_id'])
        fixed=self.document['quality_results']['Fixed_Y_reference']['observations']
        for row in matrix:
            if row['config_id']=='Fixed_Y_reference':continue
            measured=self.document['quality_results'][row['config_id']]
            comparison=compare_errors(fixed,measured['observations'])
            self.document['same_corpus_error_comparisons'][row['config_id']]=comparison
        selected,policy=select_dynamic_candidates(matrix,self.document['quality_results'],
            self.document['teacher_validation']['observations'],identifiers)
        self.document['selection_policy']=policy
        # Full235-query accuracy is mandatory for selected candidates and
        # same-corpus Fixed; screening30-frame scores never become final error.
        for row in [next(row for row in matrix if row['config_id']=='Fixed_Y_reference')]+selected:
            previous=self.document['quality_results'].pop(row['config_id'])
            self.document.setdefault('screen_quality_results',{})[row['config_id']]=previous
            self._quality(row,original,args,kwargs,list(self.corpus.records),'full_corpus')
        fixed=self.document['quality_results']['Fixed_Y_reference']['observations']
        for row in selected:
            comparison=compare_errors(fixed,self.document['quality_results'][row['config_id']]['observations'])
            self.document['same_corpus_error_comparisons'][row['config_id']]=comparison
            self.document['selected_configs'].append(dict(config_id=row['config_id'],config=row['config'],
                selection_reason=policy['policy'],
                quality_summary=self.document['quality_results'][row['config_id']]['summary']))
        self.document['planned_timed_calls']=0

    def _benchmark(self,original,args,kwargs):
        data=self.scan_report.read_bytes();scan=json.loads(data)
        if scan.get('status')!='scan_completed'or scan.get('variant')!='dynamic_v1'or scan['corpus']['sha256']!=self.corpus.sha256:
            raise ValueError('Completed dynamic same-corpus scan required')
        if scan['input']['sha256']!=self.input_sha256:raise ValueError('Formal repeated input differs from scan bootstrap input')
        snapshot=self.document['provenance']['inference_source_snapshot']['files']
        scan_sources={row['path']:row['sha256']for row in scan['provenance']['inference_source_snapshot']['files']}
        for item in snapshot:
            if scan_sources.get(item['path'])!=item['sha256']:raise ValueError('Implementation changed after accuracy selection: '+item['path'])
        self.document.update(scan_source=dict(path=str(self.scan_report),sha256=hashlib.sha256(data).hexdigest(),run_id=scan['run_id']),
            quality_results=copy.deepcopy(scan['quality_results']),same_corpus_error_comparisons=copy.deepcopy(scan['same_corpus_error_comparisons']),
            teacher_validation=copy.deepcopy(scan['teacher_validation']))
        candidates=scan['selected_configs'][:2]
        self.document['planned_timed_calls']=len(candidates)*3*2*(10+100)
        for candidate in candidates:
            row=copy.deepcopy(candidate);self.document['configurations'].append(row)
            plan=self._validate_config(row,original,args,kwargs);plan.close()
            for scope in('normal','action_only','pure_dit_profile'):self._formal_pair(row,original,args,kwargs,scope)
            measurements=self.document['comparisons'][row['config_id']]
            measurements['same_corpus_error_comparison']=self.document['same_corpus_error_comparisons'][row['config_id']]
            gate=conditional_rollout_gate(self.document['quality_results'][row['config_id']]['summary'],
                self.document['quality_results']['Fixed_Y_reference']['summary'],measurements)
            self.document['selected_configs'].append(dict(config_id=row['config_id'],config=row['config'],quality_summary=row['quality_summary'],
                conditional_rollout_gate=gate,selection_reason=row['selection_reason']))
        if self.scan_report.read_bytes()!=data:raise ValueError('Immutable source scan changed')

    def run(self,*args,**kwargs):
        try:return super().run(*args,**kwargs)
        finally:self.corpus.close()


def expanded_schedule(arms):
    """Each arm executes ten official tasks by five official init states."""
    if not isinstance(arms,(list,tuple))or len(arms)<2 or len(set(arms))!=len(arms)or arms[0]!='baseline':
        raise ValueError('Baseline plus distinct selected candidate arms required')
    return [(task,initial,tuple(arms if(task*5+initial)%2==0 else reversed(arms)))for task in range(10)for initial in range(5)]


def wilson_interval(successes,total):
    if type(successes)is not int or type(total)is not int or total<1 or not 0<=successes<=total:raise ValueError('Actual success counts required')
    z=1.959963984540054;p=successes/total;scale=1+z*z/total
    middle=(p+z*z/(2*total))/scale
    radius=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/scale
    return [max(0.,middle-radius),min(1.,middle+radius)]


def expanded_summary(episodes,queries,arms):
    from cosmos_dynamic_metrics import action_metrics
    from cosmos_oracle_benchmark import sample_statistics
    expected={(arm,task,initial)for arm in arms for task in range(10)for initial in range(5)}
    actual=[(row['arm'],row['task_id'],row['initial_state_index'])for row in episodes]
    if len(actual)!=len(expected)or set(actual)!=expected or any(row.get('full_rollout_completed')is not True for row in episodes):
        raise ValueError('Every arm must complete all50 distinct task/init-state pairs')
    result={}
    for arm in arms:
        own=[row for row in episodes if row['arm']==arm];calls=[row for row in queries if row['arm']==arm]
        successes=sum(row['success']is True for row in own)
        result[arm]=dict(complete_episodes=50,successes=successes,success_rate=successes/50,
            success_rate_wilson_95ci=wilson_interval(successes,50),
            policy_queries=len(calls),actual_control_steps=sum(row['actual_control_steps']for row in own),
            online_policy_latency=sample_statistics([row['online_policy_wall_ms']for row in calls],expected=len(calls)))
        if arm!='baseline':
            quality=[dict(observation_id='online%06d'%row['query_index'],task_id=row['task_id'],
                observation_sha256=row['observation']['sha256'],actions=row['policy_actions'],baseline_actions=row['baseline_shadow_actions'])for row in calls]
            result[arm]['same_observation_action_error']=action_metrics(quality)
            baseline={(row['task_id'],row['initial_state_index']):row for row in episodes if row['arm']=='baseline'}
            base_only=sum(baseline[(row['task_id'],row['initial_state_index'])]['success']and not row['success']for row in own)
            candidate_only=sum(row['success']and not baseline[(row['task_id'],row['initial_state_index'])]['success']for row in own)
            n=base_only+candidate_only
            p=min(1.,2*sum(math.comb(n,k)*(.5**n)for k in range(min(base_only,candidate_only)+1)))if n else 1.
            result[arm]['paired_success_comparison']=dict(baseline_only_successes=base_only,candidate_only_successes=candidate_only,
                mcnemar_exact_two_sided_pvalue=p,comparison_is_equivalence_test=False)
    return result


def run_expanded_rollouts(a,options,log):
    """At least50 full actual episodes per admitted arm, never error-as-failure."""
    import os
    import sys
    import traceback
    import types
    import numpy as np
    from cosmos_accuracy_rollout import RolloutPolicy,NoDiagnosticProfile,RolloutFailure,strict_episode,_bitwise_same
    from cosmos_oracle_benchmark import RNGState,gpu_audit,validate_audit
    from cosmos_oracle import CachedCosmosRoPE
    from cosmos_profile_breakdown import ActionOnlyFutureDecode
    from cosmos_oracle_audit import snapshot_hooks
    from cosmos_policy.experiments.robot.libero import run_libero_eval as official
    from cosmos_policy.experiments.robot import cosmos_utils
    import phase1_cosmos as runtime
    if a.benchmark_report is None:raise ValueError('Completed measured benchmark required')
    data=a.benchmark_report.read_bytes();benchmark=json.loads(data)
    if benchmark.get('status')!='benchmark_completed':raise ValueError('Complete100sampleABAB required')
    selected=[row for row in benchmark['selected_configs']if row['conditional_rollout_gate']['admitted']]
    if not selected:raise ValueError('No candidate passed actual conditional rollout admission')
    selected=selected[:1]
    frozen=benchmark['provenance']['inference_source_snapshot']['files']
    for row in frozen:
        if Path(row['path']).name!=row['path']or sha256_file(a.root/'experiments'/row['path'])!=row['sha256']:
            raise ValueError('Measured implementation closure changed before quality rollouts')
    class DynamicRolloutPolicy(RolloutPolicy):
        def _make(self,config,rope):
            if config.get('oracle_kind')=='dynamic_sink_foreground':
                from cosmos_dynamic_oracle import make_dynamic_oracle
                plan=make_dynamic_oracle(self.net,config).prepare(full_rope=rope)
            else:
                from cosmos_protected_oracle import make_protected_oracle
                plan=make_protected_oracle(self.net,config).prepare(full_rope=rope)
            plan.prime_attention();return plan
        def prepare(self,observation,label):
            torch=self.torch;before=RNGState(torch);block=self.net.blocks[0]
            had='forward'in block.__dict__;own=block.__dict__.get('forward');original=block.forward;tables=[]
            def capture(module,*args,**kwargs):
                rope=kwargs.get('rope_emb_L_1_1_D',args[3]if len(args)>3 else None)
                if rope is None:raise ValueError('Actual first block supplied no RoPE')
                if not tables:tables.append(rope.detach().clone())
                return original(*args,**kwargs)
            block.forward=types.MethodType(capture,block)
            try:
                args,kwargs=self._arguments(observation,label)
                with self._context():native=self.original(*args,**kwargs)
            finally:
                if had:block.forward=own
                else:delattr(block,'forward')
            if not tables:raise ValueError('Actual policy supplied no denoiser RoPE')
            self.cached=CachedCosmosRoPE(self.net,tables[0]).install();before.restore()
            args,kwargs=self._arguments(observation,label)
            with self._context():cached=self.original(*args,**kwargs)
            _bitwise_same(native,cached,torch);del native,cached
            for row in self.selected:self.plans[row['config_id']]=self._make(row['config'],tables[0])
            for arm in('baseline',*self.plans):
                plan=self.plans.get(arm)
                if plan is not None:plan.install()
                try:
                    before.restore()
                    if plan is not None and hasattr(plan,'begin_request'):plan.begin_request()
                    args,kwargs=self._arguments(observation,label);decoded=self.original(*args,**kwargs)
                    before.restore()
                    if plan is not None and hasattr(plan,'begin_request'):plan.begin_request()
                    args,kwargs=self._arguments(observation,label)
                    with self._context():skipped=self.original(*args,**kwargs)
                    _bitwise_same(decoded,skipped,torch);checked_actions(skipped['actions'])
                    self.validation[arm]=dict(action_only_bitwise_equal_actions_generated_latent_and_value=True,
                        oracle_plan=plan.metadata()if plan else None)
                    del decoded,skipped
                finally:
                    if plan is not None:plan.close()
            before.restore()
        def _timed(self,observation,label,plan):
            if plan is not None and hasattr(plan,'begin_request'):plan.begin_request()
            return super()._timed(observation,label,plan)
    options.functional_smoke=False;options.tasks=list(range(10));options.max_policy_calls=options.max_control_steps=100000
    arms=['baseline']+[row['config_id']for row in selected]
    report=dict(schema_version=1,run_id=a.out.name,status='running',suite='libero_spatial',started_at_unix=time.time(),
        benchmark_source=dict(path=str(a.benchmark_report),sha256=hashlib.sha256(data).hexdigest()),selected_configs=selected,
        source_snapshot=json.loads((a.out/'source_snapshot/manifest.json').read_text()),arms=arms,
        episodes_required_per_arm=50,episodes=[],policy_queries=[],gpu_audits=[],future_pixel_decode_skipped=True,
        baseline_shadow_actions_executed=False,ground_truth_action_error_available=False,task_success_claim_available=False,
        formal_kpi=False,protocol=dict(tasks=list(range(10)),initial_state_indices=list(range(5)),
            policy_seed=a.seed,environment_seed=0,step_rng_seed=0,settling_steps=10,max_control_steps=220,
            chunk_size=16,denoising_steps=5,independent_environment_per_arm=True,source='Official initial state indices0..4; identical state and seeds per paired arm'))
    policy=None
    def save(kind,**extra):
        report['progress']=dict(stage=kind,complete_episodes=len(report['episodes']),total_episodes=50*len(arms),**extra)
        atomic_json(a.out/ROLLOUT_REPORT,report);log.emit(kind,**report['progress'])
    def audit(stage):
        row=validate_audit(gpu_audit(),self_pid=os.getpid(),allowed_resident_gpu_pids=a.allow_resident_gpu_pid)
        row['stage']=stage;report['gpu_audits'].append(row)
    original_task,original_profile,original_action=official.run_task,runtime.Profile,official.get_action
    def run_task(cfg,task_suite,task_id,model,planning_model,dataset_stats,worker_pool,resize_size,total_episodes=0,total_successes=0,log_file=None):
        nonlocal policy
        try:
            if planning_model is not None or worker_pool is not None:raise ValueError('Unexpected planning/parallel path')
            if policy is None:
                policy=DynamicRolloutPolicy(model,selected,original_action,cfg,dataset_stats,cosmos_utils,skip_future_pixels=True)
                hooks=snapshot_hooks(model.net)
                if hooks['total_forward_hooks']or hooks['total_forward_pre_hooks']:raise ValueError('Diagnostic hooks remain')
                report['clean_hook_snapshot']=hooks
            initial_states,_=official.load_initial_states(cfg,task_suite,task_id,log_file)
            task=task_suite.get_task(task_id);baseline_successes=0
            for _,initial_index,order in [row for row in expanded_schedule(arms)if row[0]==task_id]:
                initial=np.asarray(initial_states[initial_index]).copy();initial_hash=None
                for arm in order:
                    audit('before_task%d_init%d_%s'%(task_id,initial_index,arm));save('dynamic_rollout_episode_started',task_id=task_id,initial_state_index=initial_index,arm=arm)
                    official.set_seed_everywhere(cfg.seed);env,label=official.get_libero_env(task,cfg.model_family,resolution=cfg.env_img_res)
                    def query(observation,control_step):
                        actions,evidence=policy.query(arm,observation,label)
                        evidence.update(query_index=len(report['policy_queries']),arm=arm,task_id=task_id,source_control_step=control_step,initial_state_index=initial_index)
                        report['policy_queries'].append(evidence)
                        save('dynamic_rollout_policy_query',task_id=task_id,initial_state_index=initial_index,arm=arm)
                        return actions,evidence
                    try:
                        episode=strict_episode(cfg=cfg,env=env,initial_state=initial,task_id=task_id,arm=arm,
                            prepare_observation=official.prepare_observation,seed_everywhere=official.set_seed_everywhere,dummy_action=official.get_libero_dummy_action,query=query)
                    finally:env.close()
                    episode.update(initial_state_index=initial_index,task_description=label)
                    observed=episode['initial_observation']['sha256']
                    if initial_hash is None:initial_hash=observed
                    elif observed!=initial_hash:raise ValueError('Paired initial observation differs across arms')
                    report['episodes'].append(episode);report['validation']=policy.validation
                    if arm=='baseline':baseline_successes+=int(episode['success'])
                    audit('after_task%d_init%d_%s'%(task_id,initial_index,arm));save('dynamic_rollout_episode_completed',task_id=task_id,initial_state_index=initial_index,arm=arm,success=episode['success'])
            return total_episodes+5,total_successes+baseline_successes
        except Exception as exc:raise RolloutFailure(type(exc).__name__+': '+str(exc))from exc
    official.run_task,runtime.Profile=run_task,NoDiagnosticProfile
    save('dynamic_rollout_loading_official_model')
    try:
        code=runtime.smoke(options)
        if code!=0:raise RolloutFailure('Official model loader failed')
        report['summary']=expanded_summary(report['episodes'],report['policy_queries'],arms)
        audit('all_dynamic_rollouts_completed')
        report.update(status='completed',ended_at_unix=time.time(),task_success_claim_available=True,all_required_rollouts_complete=True)
        save('dynamic_rollout_completed');return 0
    except BaseException as exc:
        report.update(status='failed',ended_at_unix=time.time(),task_success_claim_available=False,all_required_rollouts_complete=False,
            error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
        atomic_json(a.out/ROLLOUT_REPORT,report);traceback.print_exc();return 1
    finally:
        if policy is not None:policy.close()
        official.run_task,runtime.Profile=original_task,original_profile
