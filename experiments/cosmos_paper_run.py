#!/usr/bin/env python3
"""Offline actual-model entry for the new paper controls/multi-suite study."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import traceback


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=('rollout','benchmark'),required=True)
    p.add_argument('--suite',choices=('libero_spatial','libero_object','libero_goal','libero_10'),required=True)
    p.add_argument('--methods',nargs='+',choices=('dense','ours','uniform','drop'),default=['dense','ours'])
    p.add_argument('--reference-rollout',type=Path)
    p.add_argument('--seed',type=int,default=195)
    p.add_argument('--wall-seconds',type=int,default=21600)
    p.add_argument('--allow-resident-gpu-pid',type=int,action='append',default=[])
    a=p.parse_args(argv)
    if a.seed!=195 or not 1<=a.wall_seconds<=21600:p.error('The predeclared study uses seed195 and a bound of at most6hours')
    if len(a.methods)!=len(set(a.methods)):p.error('Method identities must not repeat')
    if a.stage=='benchmark'and not set(a.methods)-{'dense'}:p.error('A compressed method is required for paired timing')
    if a.reference_rollout is not None and(a.stage!='rollout'or a.suite!='libero_spatial'or set(a.methods)!={'uniform','drop'}):
        p.error('Reference reuse is only for additional spatial Uniform/Drop rollouts')
    return a


def environment(a):
    from cosmos_oracle_run import smoke_args
    for key in('HF_TOKEN','HUGGING_FACE_HUB_TOKEN','HF_API_TOKEN'):os.environ.pop(key,None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',COSMOS_SMOKE='0',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',DETERMINISTIC='True')
    options=smoke_args(a);options.suite=a.suite
    sys.path[:0]=[options.repo,options.libero_root]
    from cosmos_offline import select_local_libero_source
    select_local_libero_source(options.libero_root);os.environ['LIBERO_CONFIG_PATH']=options.libero_config
    return options


def bind_official_loader(a,filename):
    """Attach the actual audited loader outcome after upstream returns."""
    from cosmos_paper_study import sha256
    from cosmos_oracle_benchmark import atomic_json
    path=a.out/'cosmos_smoke_summary.json'
    summary=json.loads(path.read_bytes())
    if not summary.get('policy_weight_load'):raise ValueError('Actual audited official weight-load evidence missing')
    report=json.loads((a.out/filename).read_bytes())
    report['official_loader_summary']=dict(path=path.name,sha256=sha256(path),
        suite=summary['suite'],policy_weight_load=summary['policy_weight_load'],
        precomputed_task_embeddings=summary['precomputed_task_embeddings'])
    if summary['suite']!=a.suite:raise ValueError('Actual official loader used another suite')
    atomic_json(a.out/filename,report)


def main(argv=None):
    a=parse_args(argv);a.root=a.root.resolve();a.out=a.out.resolve()
    if not a.out.is_relative_to(a.root/'monitor/artifacts'):raise ValueError('Use a new project artifact directory')
    a.out.mkdir(parents=True,exist_ok=True);options=environment(a)
    import phase1_cosmos as runtime
    log=runtime.Log(a.out)
    from cosmos_paper_study import run_paper_rollouts,NoDiagnosticProfile,benchmark_class
    if a.stage=='rollout':
        result=run_paper_rollouts(a,options,log)
        if result==0:bind_official_loader(a,'cosmos_paper_rollout.json')
        return result
    from cosmos_policy.experiments.robot.libero import run_libero_eval as official
    from cosmos_oracle_run import OracleRunFailure
    original_action,original_profile=official.get_action,runtime.Profile;invoked=False
    def action(*args,**kwargs):
        nonlocal invoked
        if invoked:raise OracleRunFailure('Paper fixed-input benchmark may bootstrap exactly once')
        invoked=True
        try:
            driver=benchmark_class()(args[1],a.out,methods=a.methods,suite=a.suite,seed=195,
                allowed_resident_gpu_pids=tuple(a.allow_resident_gpu_pid),emit=log.emit,
                provenance=dict(inference_source_snapshot=json.loads((a.out/'source_snapshot/manifest.json').read_bytes())))
            return driver.run(original_action,args,kwargs)
        except Exception as exc:raise OracleRunFailure(type(exc).__name__+': '+str(exc))from exc
    official.get_action,runtime.Profile=action,NoDiagnosticProfile
    try:
        result=runtime.smoke(options)
        if result==0 and not invoked:raise OracleRunFailure('No actual model query occurred')
        if result==0:bind_official_loader(a,'cosmos_paper_benchmark.json')
        return result
    except BaseException as exc:
        runtime.write_json(a.out/'cosmos_paper_failure.json',dict(error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc(),complete=False))
        traceback.print_exc();return 1
    finally:official.get_action,runtime.Profile=original_action,original_profile


if __name__=='__main__':sys.exit(main())
