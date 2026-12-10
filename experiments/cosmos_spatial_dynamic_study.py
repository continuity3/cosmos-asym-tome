"""Strict-local spatial background merging, preserving completed v1/v2 bytes.

Selected patches are singleton tokens; remaining patches are pooled only
inside declared neighboring spatial cells. Empty cells receive zero mass
and negative-infinite key bias. Optional trained-prefix probes reuse Q/K.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

from cosmos_dynamic_study import (CosmosDynamicStudy,_RequestPlan,conditional_rollout_gate,
    default_matrix as v1_matrix,sha256_file,ROLLOUT_REPORT,expanded_schedule,expanded_summary,
    select_dynamic_candidates,validate_matrix,
    checked_actions,atomic_json,action_error,observation_fingerprint)


def spatial_matrix():
    old={row['config_id']:row for row in v1_matrix()}
    rows=[copy.deepcopy(old['Fixed_Y_reference']),copy.deepcopy(old['Dynamic_fullblank_variance_bg4_Triton'])]
    rows[1]['config_id']='V1_Morton_fullblank_variance_bg4_control'
    rows[1]['purpose']='Unchanged prior Morton grouping control; excluded from strict-local repair selection'
    template=copy.deepcopy(old['Dynamic_sink32_variance_bg4_Triton']['config'])
    template.update(spatial_grouping='strict_local')
    for sink in(16,32,196):
        for group in(4,8):
            config=copy.deepcopy(template);config.update(sink_topk=sink,background_group_size=group)
            rows.append(dict(config_id='Spatial_sink%d_variance_bg%d_Triton'%(sink,group),config=config,
                purpose='Top foreground/sink singleton protection with disjoint bounded spatial background cells'))
    for identifier,overrides in(
        ('Spatial_fullblank_cosine_bg4_Triton',dict(sink_topk=196,foreground_score='cosine')),
        ('Spatial_sink32_projected_bg4_Triton',dict(sink_topk=32,sink_score='action_attention',foreground_score='action_attention',projected_probe_heads=[0,8])),
        ('Spatial_fullblank_projected_bg4_Triton',dict(sink_topk=196,sink_score='action_attention',foreground_score='action_attention',projected_probe_heads=[0,8])),
        ('Spatial_fullblank_allvisual_variance_bg4_Triton',dict(sink_topk=196,foreground_slots=[2,3,6,7]))):
        config=copy.deepcopy(template);config.update(overrides)
        rows.append(dict(config_id=identifier,config=config,purpose='Strict-local foreground/sink attribution repair'))
    return rows


def select_spatial_candidates(matrix,quality,teacher_rows,screen_ids):
    eligible=[row for row in matrix if row['config_id']=='Fixed_Y_reference'or row['config'].get('spatial_grouping')=='strict_local']
    selected,policy=select_dynamic_candidates(eligible,quality,teacher_rows,screen_ids)
    policy['excluded_reference_controls']=list(dict.fromkeys(policy['excluded_reference_controls']+['V1_Morton_fullblank_variance_bg4_control']))
    policy['strict_local_candidates_only']=True
    return selected,policy


class CosmosSpatialDynamicStudy(CosmosDynamicStudy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.document['variant']='dynamic_spatial_v3'
        self.document['spatial_grouping_scope']=dict(mode='strict_local',v1_morton_control_only=True,
            reference_controls_excluded_from_final_selection=True,group_mass_zero_allowed_for_empty_cells=True,
            empty_key_log_mass='negative_infinity',dynamic_group_mass_built_once_per_request=True)
        self.document['projected_attention_scope']=dict(prefix_block='block_start-1',default_heads=[0,8],
            heads_are_config_specific=True,only_configs_declaring_projected_probe_heads=True,
            head_selection='Predeclared fixed per configuration; no test-result-driven head selection',
            query_slot=4,key_slots=list(range(9)),denominator='all1764keys',
            extra_qkv_projection=False,computed_once_at_denoising_step=0,
            scoring_and_partition_inside_policy_timer=True)
        self.document.update(qk_recomputation_during_timing=True,
            diagnostic_qk_recomputation_during_timing=False,
            intentional_action_probe_qk_during_step0=True,probe_compute_timed=True,
            probe_execution_config_specific=True,
            qk_recomputation_scope='Only configurations declaring projected_probe_heads compute one intentional trained-Q/K action-probe score product at Step0, included in policy timing. Variance/cosine configurations do not execute this probe. Event instrumentation performs no diagnostic QK recomputation; no extra QKV projections are computed.')
        if self.matrix_path is None:
            self.matrix_path=self.out/'spatial_configuration_matrix.json'
            with self.matrix_path.open('x')as handle:json.dump(spatial_matrix(),handle,indent=2)

    def _plan(self,config):
        from cosmos_spatial_dynamic_oracle import make_spatial_dynamic_oracle
        plan=make_spatial_dynamic_oracle(self.net,config).prepare(full_rope=self.full_rope)
        plan.prime_attention()
        return _RequestPlan(self,plan)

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
                spatial_diagnostics=None
                if row['config'].get('spatial_grouping')=='strict_local':
                    if diagnostics is None:raise ValueError('Strict-local runtime spatial diagnostics missing')
                    spatial_diagnostics=diagnostics()
                    if 'spatial_validation'not in spatial_diagnostics:raise ValueError('Actual per-observation spatial/mass proof missing')
                    raw['spatial_validation_untimed']=spatial_diagnostics['spatial_validation']
                if scope=='screen'and diagnostics is not None:
                    # This extraction starts only after the synchronized
                    # inference timer. Dynamic scoring itself stays timed.
                    raw['diagnostics_untimed']=spatial_diagnostics if spatial_diagnostics is not None else diagnostics()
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

    def _scan(self,original,args,kwargs):
        from cosmos_dynamic_metrics import compare_errors
        matrix=validate_matrix(json.loads(self.matrix_path.read_text())if self.matrix_path else spatial_matrix())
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
        selected,policy=select_spatial_candidates(matrix,self.document['quality_results'],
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
        if scan.get('status')!='scan_completed'or scan.get('variant')!='dynamic_spatial_v3'or scan['corpus']['sha256']!=self.corpus.sha256:
            raise ValueError('Completed actual projected-QK same-corpus scan required')
        if scan['input']['sha256']!=self.input_sha256:raise ValueError('Formal fixed input differs from projected scan')
        snapshot=self.document['provenance']['inference_source_snapshot']['files']
        scan_sources={row['path']:row['sha256']for row in scan['provenance']['inference_source_snapshot']['files']}
        for item in snapshot:
            if scan_sources.get(item['path'])!=item['sha256']:raise ValueError('Actual projected implementation changed after selection: '+item['path'])
        candidates=scan['selected_configs'][:2]
        selected_ids=[row['config_id']for row in candidates]
        self.document.update(scan_source=dict(path=str(self.scan_report),sha256=hashlib.sha256(data).hexdigest(),run_id=scan['run_id']),
            quality_results={name:copy.deepcopy(scan['quality_results'][name])for name in['Fixed_Y_reference']+selected_ids},
            same_corpus_error_comparisons={name:copy.deepcopy(scan['same_corpus_error_comparisons'][name])for name in selected_ids},
            teacher_validation=copy.deepcopy(scan['teacher_validation']),configuration_matrix=copy.deepcopy(scan['configuration_matrix']),
            compact_formal_report=True,all_other_screen_diagnostics_preserved_in_verified_scan=True)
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
        if self.scan_report.read_bytes()!=data:raise ValueError('Immutable projected source scan changed')


# The complete strict50-per-arm loop is copied unchanged except the explicit
# spatial factory import, so measured v1/v2 implementations are never replaced.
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
                from cosmos_spatial_dynamic_oracle import make_spatial_dynamic_oracle as make_dynamic_oracle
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
