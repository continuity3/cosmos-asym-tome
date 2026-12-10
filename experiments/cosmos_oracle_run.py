#!/usr/bin/env python3
"""Real offline Cosmos Oracle entry point; reuse the audited official loader."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback


class OracleRunFailure(BaseException):
    """Escape the upstream evaluator's broad Exception handler on failed evidence."""


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--validation-only', action='store_true')
    p.add_argument('--block-start', type=int, default=2)
    p.add_argument('--block-end', type=int)
    p.add_argument('--seed', type=int, default=195)
    p.add_argument('--allow-resident-gpu-pid', type=int, action='append', default=[])
    return p


def smoke_args(a):
    root = a.root.resolve()
    folder = root / 'checkpoints/cosmos-policy-libero'
    return argparse.Namespace(
        repo=str(root/'upstream/cosmos-policy'), libero_root=str(root/'upstream/LIBERO'),
        libero_config=str(root/'configs/libero'),
        checkpoint=str(folder/'Cosmos-Policy-LIBERO-Predict2-2B.pt'),
        stats=str(folder/'libero_dataset_statistics.json'),
        text_embeddings=str(folder/'libero_t5_embeddings.pkl'),
        vae_checkpoint=str(root/'checkpoints/cosmos-predict2/tokenizer/tokenizer.pth'),
        vae_verification=str(root/'monitor/artifacts/cosmos-vae-verification.json'),
        out=str(a.out.resolve()), suite='libero_spatial', tasks=[0], trials=1,
        seed=a.seed, functional_smoke=True, diagnostic_pilot=False,
        max_policy_calls=1, max_control_steps=12, save_captures=False, layers=[])


def main(argv=None):
    a = parser().parse_args(argv)
    a.root = a.root.resolve(); a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.out.is_relative_to(a.root/'monitor/artifacts'):
        raise ValueError('Outputs must remain under this project monitor/artifacts')
    # All external GPU processes are preserved; only explicitly audited residents
    # may coexist. No credentials are forwarded to the offline evaluator.
    for key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_API_TOKEN'):
        os.environ.pop(key, None)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', COSMOS_SMOKE='0',
                      MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', DETERMINISTIC='True')
    import phase1_cosmos as existing
    options = smoke_args(a)
    sys.path[:0] = [options.repo, options.libero_root]
    from cosmos_offline import select_local_libero_source
    select_local_libero_source(options.libero_root)
    os.environ['LIBERO_CONFIG_PATH'] = options.libero_config
    from cosmos_policy.experiments.robot.libero import run_libero_eval as official
    from cosmos_oracle_benchmark import CosmosOracleBenchmark
    base_action = official.get_action
    log = existing.Log(a.out)
    invoked = False

    def action(*args, **kwargs):
        nonlocal invoked
        if invoked:
            raise OracleRunFailure('The fixed-input benchmark must start only once')
        invoked = True
        model = args[1] if len(args) > 1 else kwargs['model']
        try:
            driver = CosmosOracleBenchmark(model, a.out, seed=a.seed,
                block_start=a.block_start, block_end=a.block_end,
                allowed_resident_gpu_pids=tuple(a.allow_resident_gpu_pid),
                validation_only=a.validation_only, emit=log.emit, provenance={
                    'inference_source_snapshot': json.loads((a.out/'source_snapshot/manifest.json').read_text()),
                    'policy_checkpoint_verification': json.loads((a.root/'monitor/artifacts/cosmos-checkpoint-verification.json').read_text()),
                    'vae_verification': json.loads((a.root/'monitor/artifacts/cosmos-vae-verification.json').read_text()),
                    'official_repository_revision': __import__('subprocess').check_output(
                        ['git','-C',options.repo,'rev-parse','HEAD'],text=True).strip()})
            return driver.run(base_action, args, kwargs)
        except Exception as exc:
            log.emit('cosmos_oracle_failed', error=type(exc).__name__+': '+str(exc))
            raise OracleRunFailure(str(exc)) from exc

    official.get_action = action
    try:
        result = existing.smoke(options)
        if result == 0 and not invoked:
            raise OracleRunFailure('No real fixed-input inference was performed')
        return result
    except OracleRunFailure as exc:
        existing.write_json(a.out/'cosmos_oracle_failure.json', dict(
            error=str(exc), traceback=traceback.format_exc(), complete=False))
        traceback.print_exc()
        return 1
    finally:
        official.get_action = base_action


if __name__ == '__main__':
    sys.exit(main())
