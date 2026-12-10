"""New paper controls and complete multi-suite LIBERO protocol.

Nothing in this module replaces a previous experiment. Suite horizons come
from the loaded official evaluator; simulator errors abort the run. Action
distances are descriptive shadow diagnostics and never an SR admission gate.
"""
from __future__ import annotations

from collections import deque
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback
import types

from cosmos_accuracy_rollout import (RolloutPolicy,checked_actions,array_fingerprint,
    observation_fingerprint,_bitwise_same,NoDiagnosticProfile,RolloutFailure)
from cosmos_oracle_benchmark import RNGState,atomic_json,sample_statistics,gpu_audit,validate_audit,input_fingerprint

SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
METHODS=('dense','ours','uniform','drop')
ROLLOUT_REPORT='cosmos_paper_rollout.json'
BENCHMARK_REPORT='cosmos_paper_benchmark.json'
CHUNK_SIZE=16
SETTLING_STEPS=10


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def method_rows(methods):
    if not methods or len(methods)!=len(set(methods))or not set(methods)<=set(METHODS):
        raise ValueError('Select distinct predeclared paper methods')
    from cosmos_spatial_dynamic_study import spatial_matrix
    ours=next(row for row in spatial_matrix()if row['config_id']=='Spatial_sink196_variance_bg4_Triton')
    definitions=dict(dense=dict(config_id='dense',config=None,nominal_tokens=1764,
        description='Uncompressed official Cosmos Policy, shared cached native RoPE'),
        ours=dict(config_id='ours',config=copy.deepcopy(ours['config']),nominal_tokens=697,
            original_config_id=ours['config_id'],description='Exact unchanged completed strict-local current-visual protection configuration'),
        uniform=dict(config_id='uniform',config=dict(oracle_kind='paper_uniform_fixed',uniform_tokens_per_slot=77,
            block_start=2,block_end=26,attention_backend='triton',mass_correction=True),nominal_tokens=693,
            description='Same fixed spatial partition for every one of the9 semantic slots; action is also merged'),
        drop=dict(config_id='drop',config=dict(oracle_kind='paper_hard_drop',block_start=2,block_end=26,
            attention_backend='triton',mass_correction=True),nominal_tokens=697,
            description='Hard visual-token representative selection with nearest-fill restoration; no visual entry residual'))
    return[copy.deepcopy(definitions[name])for name in methods]


def make_plan(net,config):
    if config.get('oracle_kind')in('paper_uniform_fixed','paper_hard_drop'):
        from cosmos_paper_baselines import make_paper_oracle
        return make_paper_oracle(net,config)
    from cosmos_spatial_dynamic_oracle import make_spatial_dynamic_oracle
    return make_spatial_dynamic_oracle(net,config)


def official_suite_protocol(official,suite):
    if suite not in SUITES:raise ValueError('Unsupported requested paper suite')
    table={getattr(key,'value',key):value for key,value in official.TASK_MAX_STEPS.items()}
    if suite not in table or type(table[suite])is not int or table[suite]<1:
        raise ValueError('Official evaluator has no valid suite horizon')
    source=Path(official.__file__).resolve()
    return dict(suite=suite,max_control_steps=table[suite],official_task_max_steps=table,
        official_evaluator_path=str(source),official_evaluator_sha256=sha256(source),
        horizon_source='Loaded official run_libero_eval.TASK_MAX_STEPS, never the old fixed220 wrapper',
        tasks=list(range(10)),initial_state_indices=list(range(5)),policy_seed=195,environment_seed=0,
        step_rng_seed=0,settling_steps=10,chunk_size=16,denoising_steps=5,
        independent_environment_per_arm=True,errors_are_failures=False,
        reference_action_error_used_as_sr_gate=False)


def paired_schedule(methods):
    if not methods or len(methods)!=len(set(methods)):raise ValueError('Distinct method identities required')
    # Balanced initial-state/arm order; this is a full-episode schedule, not
    # the separate per-get_action ABAB timing protocol.
    return[(task,initial,tuple(methods if(task*5+initial)%2==0 else reversed(methods)))
        for task in range(10)for initial in range(5)]


def strict_paper_episode(*,cfg,env,initial_state,task_id,initial_state_index,arm,max_control_steps,
                         prepare_observation,seed_everywhere,dummy_action,query,deadline=None):
    """Official chunk queue with an explicit official per-suite horizon."""
    import numpy as np
    if (cfg.seed!=195 or cfg.chunk_size!=16 or cfg.num_open_loop_steps!=16 or
        cfg.num_denoising_steps_action!=5 or type(max_control_steps)is not int or max_control_steps<1):
        raise ValueError('Expected seed195, five denoising steps,16-action chunks and official horizon')
    def check_deadline():
        if deadline is not None and time.monotonic()>=deadline:raise TimeoutError('Paper study wall-time bound reached; trajectory remains incomplete')
    check_deadline();seed_everywhere(195);env.reset();obs=env.set_init_state(np.asarray(initial_state).copy())
    episode=dict(task_id=task_id,initial_state_index=initial_state_index,arm=arm,
        initial_state=array_fingerprint(initial_state),seed=195,environment_seed=0,deterministic_step_seed=0,
        settling_steps=10,max_control_steps=max_control_steps,control_steps=[],query_indices=[],
        started_at_unix=time.time(),full_rollout_completed=False)
    for _ in range(10):
        check_deadline();seed_everywhere(0);result=env.step(dummy_action(cfg.model_family))
        if not isinstance(result,(list,tuple))or len(result)!=4:raise ValueError('Unexpected LIBERO simulator step result')
        obs=result[0]
    queue=deque();success=False
    for step in range(max_control_steps):
        check_deadline();seed_everywhere(0)
        observation=prepare_observation(obs,None,cfg.flip_images)
        if step==0:episode['initial_observation']=observation_fingerprint(observation)
        if not queue:
            actions,evidence=query(observation,step);actions=checked_actions(actions)
            episode['query_indices'].append(evidence['query_index'])
            for offset,action in enumerate(actions):
                row=dict(action=action.tolist(),source_query_index=evidence['query_index'],chunk_offset=offset)
                if evidence.get('action_error')is not None:
                    row.update(baseline_shadow_action=evidence['baseline_shadow_actions'][offset],
                        action_rmse=evidence['action_error']['per_predicted_step_rmse'][offset],
                        gripper_mae=evidence['action_error']['per_predicted_step_gripper_mae'][offset])
                queue.append(row)
        row=queue.popleft();result=env.step(row['action'])
        if not isinstance(result,(list,tuple))or len(result)!=4:raise ValueError('Unexpected LIBERO simulator step result')
        obs,reward,done,_=result
        if not math.isfinite(float(reward)):raise ValueError('Nonfinite simulator reward')
        row.update(control_step=step,reward=float(reward),done=bool(done));episode['control_steps'].append(row)
        if done:success=True;break
    count=len(episode['control_steps'])
    if count<1 or(not success and count!=max_control_steps):raise ValueError('An incomplete trajectory cannot count as a failure')
    episode.update(success=success,actual_control_steps=count,actual_env_steps=count+10,
        policy_queries=len(episode['query_indices']),full_rollout_completed=True,ended_at_unix=time.time(),
        termination='success'if success else'official_step_limit')
    return episode


def summarize_paper_rollouts(episodes,queries,methods,max_control_steps):
    from cosmos_dynamic_study import wilson_interval
    from cosmos_dynamic_metrics import action_metrics
    expected={(arm,task,init)for arm in methods for task in range(10)for init in range(5)}
    actual=[(e['arm'],e['task_id'],e['initial_state_index'])for e in episodes]
    if len(actual)!=len(expected)or set(actual)!=expected:raise ValueError('Every requested method must complete all50 task/init pairs')
    if any(e.get('full_rollout_completed')is not True or(e['success']is not True and e['actual_control_steps']!=max_control_steps)for e in episodes):
        raise ValueError('Partial/error trajectory cannot enter success statistics')
    result={}
    for arm in methods:
        own=[e for e in episodes if e['arm']==arm];calls=[q for q in queries if q['arm']==arm]
        successes=sum(e['success']is True for e in own)
        result[arm]=dict(complete_episodes=50,successes=successes,success_rate=successes/50,
            success_rate_wilson_95ci=wilson_interval(successes,50),actual_control_steps=sum(e['actual_control_steps']for e in own),
            policy_queries=len(calls),online_policy_latency=sample_statistics([q['online_policy_wall_ms']for q in calls],expected=len(calls)),
            latency_scope='Synchronized get_action with future-pixel decode skipped in every method; shadows, setup and I/O excluded')
        shadow=[q for q in calls if q.get('baseline_shadow_actions')is not None]
        if shadow:
            if len(shadow)!=len(calls):raise ValueError('Only some queries have a shadow reference')
            result[arm]['same_observation_action_error']=action_metrics([dict(observation_id='q%07d'%q['query_index'],
                task_id=q['task_id'],observation_sha256=q['observation']['sha256'],actions=q['policy_actions'],
                baseline_actions=q['baseline_shadow_actions'])for q in calls])
            result[arm]['shadow_is_ground_truth']=False
    return result


class PaperRolloutPolicy(RolloutPolicy):
    """Use original official get_action and unchanged Ours plan semantics."""
    def prepare(self,observation,label):
        from cosmos_oracle import CachedCosmosRoPE
        torch=self.torch;before=RNGState(torch);block=self.net.blocks[0]
        had='forward'in block.__dict__;own=block.__dict__.get('forward');original=block.forward;tables=[]
        def capture(module,*args,**kwargs):
            rope=kwargs.get('rope_emb_L_1_1_D',args[3]if len(args)>3 else None)
            if rope is None:raise ValueError('Actual denoiser supplied no RoPE')
            if not tables:tables.append(rope.detach().clone())
            return original(*args,**kwargs)
        block.forward=types.MethodType(capture,block)
        try:
            args,kwargs=self._arguments(observation,label)
            with self._context():native=self.original(*args,**kwargs)
        finally:
            if had:block.forward=own
            else:delattr(block,'forward')
        if not tables:raise ValueError('No actual joint denoiser call')
        self.cached=CachedCosmosRoPE(self.net,tables[0]).install();before.restore()
        args,kwargs=self._arguments(observation,label)
        with self._context():cached=self.original(*args,**kwargs)
        _bitwise_same(native,cached,torch);del native,cached
        self.validation['dense']=dict(cached_rope_bitwise_equal_native=True)
        for row in self.selected:
            plan=make_plan(self.net,row['config']).prepare(full_rope=tables[0]);plan.prime_attention()
            self.plans[row['config_id']]=plan
        for arm in('baseline',*self.plans):
            plan=self.plans.get(arm)
            if plan is not None:plan.install()
            try:
                before.restore()
                if plan is not None:plan.begin_request()
                args,kwargs=self._arguments(observation,label);decoded=self.original(*args,**kwargs)
                checked_actions(decoded['actions'])
                if not bool(torch.isfinite(decoded['generated_latent']).all().item()):raise ValueError('Nonfinite generated latent')
                before.restore()
                if plan is not None:plan.begin_request()
                args,kwargs=self._arguments(observation,label)
                with self._context():skipped=self.original(*args,**kwargs)
                _bitwise_same(decoded,skipped,torch)
                name='dense'if arm=='baseline'else arm
                self.validation.setdefault(name,{}).update(action_only_bitwise_equal_actions_latent_value=True,
                    action_shape=[16,7],complete_joint_latent_shape=list(decoded['generated_latent'].shape),
                    finite_latent=True,oracle_plan=plan.metadata()if plan else None)
                del decoded,skipped
            finally:
                if plan is not None:plan.close()
        before.restore()

    def _timed(self,observation,label,plan):
        if plan is not None:plan.begin_request()
        return super()._timed(observation,label,plan)


def save_keyframe(out,observation,query_index):
    """Untimed actual RGB/proprio input capture, never generated-future GT."""
    import numpy as np
    folder=Path(out)/'keyframes';folder.mkdir(exist_ok=True)
    path=folder/('q%07d.npz'%query_index)
    if path.exists():raise FileExistsError('Actual keyframe evidence already exists')
    np.savez_compressed(path,**{name:np.asarray(observation[name])for name in('primary_image','wrist_image','proprio')})
    return dict(path='keyframes/'+path.name,sha256=sha256(path),size_bytes=path.stat().st_size,
        observation=observation_fingerprint(observation),scope='Actual chunk-start model input; no generated pixels and no future-ground-truth claim')


def validate_spatial_reuse(path,root,ours_config):
    """Bind previous50 Dense/Ours trajectories without copying them as new SR."""
    path=Path(path);old=json.loads(path.read_bytes())
    if old.get('status')!='completed'or old.get('suite')!='libero_spatial'or not old.get('all_required_rollouts_complete'):
        raise ValueError('Completed original spatial rollout required for reuse')
    protocol=old['protocol']
    for key,value in dict(tasks=list(range(10)),initial_state_indices=list(range(5)),policy_seed=195,
        environment_seed=0,step_rng_seed=0,settling_steps=10,max_control_steps=220,chunk_size=16,denoising_steps=5).items():
        if protocol.get(key)!=value:raise ValueError('Spatial reuse protocol differs: '+key)
    if old.get('future_pixel_decode_skipped')is not True:raise ValueError('Spatial reference uses a different future-decode mode')
    candidates=[row for row in old['selected_configs']if row['config']==ours_config]
    if len(candidates)!=1:raise ValueError('Previous Ours configuration differs from the unchanged requested method')
    ours_id=candidates[0]['config_id'];expected={(arm,task,init)for arm in('baseline',ours_id)for task in range(10)for init in range(5)}
    actual=[(e['arm'],e['task_id'],e['initial_state_index'])for e in old['episodes']]
    if len(actual)!=100 or set(actual)!=expected or any(e.get('full_rollout_completed')is not True for e in old['episodes']):
        raise ValueError('Spatial reuse requires exactly50 complete paired episodes per reference arm')
    manifest=json.loads((path.parent/'source_snapshot/manifest.json').read_bytes())
    for row in manifest['files']:
        if Path(row['path']).name!=row['path']or sha256(Path(root)/'experiments'/row['path'])!=row['sha256']:
            raise ValueError('Original spatial inference source changed: '+row['path'])
    benchmark=Path(old['benchmark_source']['path'])
    if sha256(benchmark)!=old['benchmark_source']['sha256']:raise ValueError('Original spatial benchmark lineage changed')
    signatures={}
    for e in old['episodes']:
        key=e['task_id'],e['initial_state_index'];signature=(e['initial_state'],e['initial_observation'])
        if key in signatures and signatures[key]!=signature:raise ValueError('Original spatial paired initial states differ')
        signatures[key]=signature
    reference=dict(path=str(path.resolve()),sha256=sha256(path),source_files=len(manifest['files']),
        original_benchmark=old['benchmark_source'],method_aliases=dict(dense='baseline',ours=ours_id),
        complete_episodes_reused_per_method=50,original_summary={name:old['summary'][identifier]for name,identifier in dict(dense='baseline',ours=ours_id).items()},
        new_execution=False,interpretation='Original retained Dense/Ours50-per-arm reference; not recounted as newly executed episodes')
    return reference,signatures


def run_paper_rollouts(a,options,log):
    import numpy as np
    from cosmos_policy.experiments.robot.libero import run_libero_eval as official
    from cosmos_policy.experiments.robot import cosmos_utils
    from cosmos_oracle_audit import snapshot_hooks
    import phase1_cosmos as runtime
    rows=method_rows(a.methods);selected=[row for row in rows if row['config']is not None]
    protocol=official_suite_protocol(official,a.suite)
    options.functional_smoke=False;options.suite=a.suite;options.tasks=list(range(10));options.trials=5
    options.max_policy_calls=options.max_control_steps=10000000
    report=dict(schema_version=1,run_id=a.out.name,status='running',study='cosmos_paper_multisuite',suite=a.suite,
        started_at_unix=time.time(),methods=rows,arms=list(a.methods),protocol=protocol,
        source_snapshot=json.loads((a.out/'source_snapshot/manifest.json').read_bytes()),episodes_required_per_arm=50,
        episodes=[],policy_queries=[],gpu_audits=[],validation={},future_pixel_decode_skipped=True,
        baseline_shadow_actions_executed=False,ground_truth_action_error_available=False,
        task_success_claim_available=False,all_required_rollouts_complete=False,formal_kpi=False,
        keyframe_protocol=dict(control_step_interval=64,always_initial_query=True,
            selection='Every fourth actual policy query, fixed before observing method errors or outcomes',timed_io=False))
    signatures={}
    if a.reference_rollout is not None:
        if a.suite!='libero_spatial'or set(a.methods)!={'uniform','drop'}:
            raise ValueError('Spatial reuse is only for the additional Uniform/Drop50-per-arm execution')
        ours=next(row for row in method_rows(['ours']))['config']
        report['reused_spatial_reference'],signatures=validate_spatial_reuse(a.reference_rollout,a.root,ours)
    policy=None;deadline=time.monotonic()+a.wall_seconds
    def save(kind,**extra):
        report['progress']=dict(stage=kind,complete_episodes=len(report['episodes']),total_episodes=50*len(a.methods),**extra)
        atomic_json(a.out/ROLLOUT_REPORT,report);log.emit(kind,**report['progress'])
    def audit(stage):
        row=validate_audit(gpu_audit(),self_pid=os.getpid(),allowed_resident_gpu_pids=a.allow_resident_gpu_pid)
        row['stage']=stage;report['gpu_audits'].append(row)
    original_task,original_profile,original_action=official.run_task,runtime.Profile,official.get_action
    def run_task(cfg,task_suite,task_id,model,planning_model,dataset_stats,worker_pool,resize_size,total_episodes=0,total_successes=0,log_file=None):
        nonlocal policy
        try:
            if cfg.task_suite_name!=a.suite or planning_model is not None or worker_pool is not None:
                raise ValueError('Unexpected suite/planning/parallel policy path')
            if task_id not in range(10):raise ValueError('Unexpected task outside predeclared ten-task suite')
            if policy is None:
                policy=PaperRolloutPolicy(model,selected,original_action,cfg,dataset_stats,cosmos_utils,skip_future_pixels=True)
                hooks=snapshot_hooks(model.net)
                if hooks['total_forward_hooks']or hooks['total_forward_pre_hooks']:raise ValueError('Diagnostic hooks remain')
                report['clean_hook_snapshot']=hooks
            initial_states,_=official.load_initial_states(cfg,task_suite,task_id,log_file)
            if len(initial_states)<5:raise ValueError('Official initial states0..4 are not all available')
            task=task_suite.get_task(task_id);dense_successes=0
            for _,initial_index,order in[row for row in paired_schedule(a.methods)if row[0]==task_id]:
                initial=np.asarray(initial_states[initial_index]).copy();pair=task_id,initial_index
                for arm in order:
                    audit('before_task%d_init%d_%s'%(task_id,initial_index,arm));save('paper_rollout_episode_started',task_id=task_id,initial_state_index=initial_index,arm=arm)
                    official.set_seed_everywhere(195);env,label=official.get_libero_env(task,cfg.model_family,resolution=cfg.env_img_res)
                    def query(observation,control_step):
                        actions,evidence=policy.query('baseline'if arm=='dense'else arm,observation,label)
                        evidence.update(query_index=len(report['policy_queries']),suite=a.suite,arm=arm,task_id=task_id,
                            source_control_step=control_step,initial_state_index=initial_index,task_description=label,
                            get_action_input_sha256=input_fingerprint(*policy._arguments(observation,label)))
                        if control_step%64==0:evidence['actual_input_capture']=save_keyframe(a.out,observation,evidence['query_index'])
                        report['policy_queries'].append(evidence);save('paper_rollout_policy_query',task_id=task_id,initial_state_index=initial_index,arm=arm)
                        return actions,evidence
                    try:
                        episode=strict_paper_episode(cfg=cfg,env=env,initial_state=initial,task_id=task_id,
                            initial_state_index=initial_index,arm=arm,max_control_steps=protocol['max_control_steps'],
                            prepare_observation=official.prepare_observation,seed_everywhere=official.set_seed_everywhere,
                            dummy_action=official.get_libero_dummy_action,query=query,deadline=deadline)
                    finally:env.close()
                    episode['task_description']=label;signature=(episode['initial_state'],episode['initial_observation'])
                    if pair in signatures and signatures[pair]!=signature:raise ValueError('Paired/reference initial state or observation differs')
                    signatures[pair]=signature;report['episodes'].append(episode);report['validation']=policy.validation
                    if arm=='dense':dense_successes+=int(episode['success'])
                    audit('after_task%d_init%d_%s'%(task_id,initial_index,arm));save('paper_rollout_episode_completed',task_id=task_id,initial_state_index=initial_index,arm=arm,success=episode['success'])
            return total_episodes+5,total_successes+dense_successes
        except Exception as exc:raise RolloutFailure(type(exc).__name__+': '+str(exc))from exc
    official.run_task,runtime.Profile=run_task,NoDiagnosticProfile
    save('paper_rollout_loading_official_model')
    try:
        code=runtime.smoke(options)
        if code!=0:raise RolloutFailure('Official model loader failed')
        report['summary']=summarize_paper_rollouts(report['episodes'],report['policy_queries'],a.methods,protocol['max_control_steps'])
        audit('all_paper_rollouts_completed')
        report.update(status='completed',ended_at_unix=time.time(),task_success_claim_available=True,all_required_rollouts_complete=True)
        save('paper_rollout_completed');return 0
    except BaseException as exc:
        report.update(status='failed',ended_at_unix=time.time(),task_success_claim_available=False,all_required_rollouts_complete=False,
            error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
        atomic_json(a.out/ROLLOUT_REPORT,report);traceback.print_exc();return 1
    finally:
        if policy is not None:policy.close()
        official.run_task,runtime.Profile=original_task,original_profile


def benchmark_class():
    """Lazy definition keeps protocol/unit tests free of CUDA/model imports."""
    from cosmos_error_ablation import CosmosErrorAblation
    from cosmos_dynamic_study import _RequestPlan
    class CosmosPaperBenchmark(CosmosErrorAblation):
        def __init__(self,*args,methods,suite,**kwargs):
            super().__init__(*args,stage='scan',**kwargs)
            self.stage='benchmark';self.rows=[row for row in method_rows(methods)if row['config']is not None]
            if not self.rows:raise ValueError('A compressed paper method is required for a paired benchmark')
            self.active_plan=None
            self.document.update(study_kind='cosmos_paper_controls',phase='benchmark',suite=suite,
                methods=method_rows(['dense']+[row['config_id']for row in self.rows]),accuracy_filter=None,
                selection_protocol='Predeclared methods; no RMSE/SR/speed filtering',
                reference_action_error_used_as_gate=False,planned_timed_calls=len(self.rows)*3*2*110,
                diagnostic_qk_recomputation_during_timing=False,qk_recomputation_during_timing=False,
                dynamic_step0_scoring_and_grouping_timed=True)
        def save(self):
            self.document['completed_timed_calls']=self.completed_calls;atomic_json(self.out/BENCHMARK_REPORT,self.document)
        def prepared_call(self,args):
            prepared=list(args);prepared[3]=copy.deepcopy(self.observation);self.rng.restore()
            if self.active_plan is not None:self.active_plan.begin_request()
            return tuple(prepared)
        def _plan(self,config):
            plan=make_plan(self.net,config).prepare(full_rope=self.full_rope);plan.prime_attention()
            return _RequestPlan(self,plan)
        def _validate_config(self,row,original,args,kwargs):
            from cosmos_dynamic_study import CosmosDynamicStudy
            return CosmosDynamicStudy._validate_config(self,row,original,args,kwargs)
        def _benchmark(self,original,args,kwargs):
            for source in self.rows:
                row=copy.deepcopy(source);self.document['configurations'].append(row)
                plan=self._validate_config(row,original,args,kwargs);plan.close()
                for scope in('normal','action_only','pure_dit_profile'):self._formal_pair(row,original,args,kwargs,scope)
                self.document['selected_configs'].append(copy.deepcopy(row))
    return CosmosPaperBenchmark
