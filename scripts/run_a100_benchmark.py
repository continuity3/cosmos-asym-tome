#!/usr/bin/env python3
"""Run the original Cosmos paper-control benchmark in a portable project root.

This launcher does not download weights or change the model. It prepares the
local LIBERO config, checks the pinned VAE and captures source provenance;
measurements are performed by experiments/cosmos_paper_run.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
VAE_SHA256 = '38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981'
VAE_SIZE = 507609880
VAE_REV = 'f50c09f5d8ab133a90cac3f4886a6471e9ba3f18'
ASSET_SHA256 = {
    'Cosmos-Policy-LIBERO-Predict2-2B.pt': '8818528d8c9150cda0ddf8c711b0f221b21dac8ac379bd26d5690235954d33e2',
    'libero_t5_embeddings.pkl': '8a03499676c6c196127c577144b9fd09bb02c30f9caf058adbcef09bb99ad8f5',
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT, help='project root containing experiments, upstream and checkpoints')
    p.add_argument('--run-id', required=True, help='new, unique identifier; existing output is never overwritten')
    p.add_argument('--suite', default='libero_spatial', choices=['libero_spatial', 'libero_object', 'libero_goal', 'libero_10'])
    p.add_argument('--methods', nargs='+', default=['dense', 'ours', 'uniform', 'drop'], choices=['dense', 'ours', 'uniform', 'drop'])
    p.add_argument('--allow-resident-gpu-pid', type=int, action='append', default=[], help='Explicitly identify a resident process; results then are not exclusive')
    p.add_argument('--wall-seconds', type=int, default=21600)
    p.add_argument('--fixed-visual', action='store_true', help='run the separate fixed visual 50%%/75%% oracle benchmark instead of the four paper methods')
    p.add_argument('--prepare-only', action='store_true', help='check assets and create config/manifest without running inference')
    a = p.parse_args(argv)
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}', a.run_id): p.error('run-id must be a simple identifier')
    if 'dense' not in a.methods or len(set(a.methods)) != len(a.methods) or len(a.methods) < 2:
        p.error('select dense and at least one distinct compressed method')
    if not 1 <= a.wall_seconds <= 21600: p.error('wall-seconds must be between 1 and 21600')
    if any(i <= 0 for i in a.allow_resident_gpu_pid): p.error('resident PID must be positive')
    return a


def check_inputs(root: Path):
    source = root / 'upstream/cosmos-policy/cosmos_policy/experiments/robot/libero/run_libero_eval.py'
    libero = root / 'upstream/LIBERO/libero/libero'
    weights = root / 'checkpoints/cosmos-policy-libero'
    vae = root / 'checkpoints/cosmos-predict2/tokenizer/tokenizer.pth'
    required = [source, weights / 'libero_dataset_statistics.json', vae]
    required += [weights / name for name in ASSET_SHA256]
    required += [libero / 'bddl_files', libero / 'init_files', libero / 'assets']
    missing = [str(p) for p in required if not p.exists()]
    if missing: raise FileNotFoundError('Missing required inputs:\n  ' + '\n  '.join(missing))
    for name, expected in ASSET_SHA256.items():
        actual = digest(weights / name)
        if actual != expected: raise ValueError(f'{name}: SHA256 mismatch ({actual})')
    if vae.stat().st_size != VAE_SIZE or digest(vae) != VAE_SHA256:
        raise ValueError('VAE size or SHA256 mismatch')
    return vae


def prepare_local(root: Path, vae: Path):
    config_dir = root / 'configs/libero'
    config_dir.mkdir(parents=True, exist_ok=True)
    # JSON strings are valid YAML, including paths with spaces or punctuation.
    base = root / 'upstream/LIBERO/libero/libero'
    values = {'benchmark_root': base, 'bddl_files': base / 'bddl_files',
              'init_states': base / 'init_files', 'datasets': root / 'data/libero-eval-no-demonstrations-needed',
              'assets': base / 'assets'}
    config = '\n'.join(f'{k}: {json.dumps(str(v))}' for k, v in values.items()) + '\n'
    (config_dir / 'config.yaml').write_text(config)
    artifacts = root / 'monitor/artifacts'
    artifacts.mkdir(parents=True, exist_ok=True)
    report = dict(repo='nvidia/Cosmos-Predict2-2B-Video2World', revision=VAE_REV,
                  filename='tokenizer/tokenizer.pth', local_path=str(vae.resolve()),
                  size=VAE_SIZE, algorithm='sha256', digest=VAE_SHA256,
                  checked_at=datetime.now(timezone.utc).isoformat(), credential_persisted=False,
                  status='done', ready=True, source='Local byte verification')
    (artifacts / 'cosmos-vae-verification.json').write_text(json.dumps(report, indent=2) + '\n')
    policy = root / 'checkpoints/cosmos-policy-libero/Cosmos-Policy-LIBERO-Predict2-2B.pt'
    policy_report = dict(ready=True, repo='nvidia/Cosmos-Policy-LIBERO-Predict2-2B',
        revision='cb689ec0e3347c13667d70a78a3447388f5c3bb8',
        checkpoint_directory=str(policy.parent), verified_files=[dict(path=policy.name,
        size=policy.stat().st_size, algorithm='sha256', digest=ASSET_SHA256[policy.name])],
        source='Local byte verification') if policy.is_file() else dict(ready=False)
    (artifacts / 'cosmos-checkpoint-verification.json').write_text(json.dumps(policy_report, indent=2) + '\n')


def snapshot(root: Path, out: Path, run_id: str):
    folder = out / 'source_snapshot'
    folder.mkdir(parents=True)
    entries = []
    for source in sorted((root / 'experiments').glob('*.py')):
        data = source.read_bytes()
        compile(data, source.name, 'exec')
        (folder / source.name).write_bytes(data)
        entries.append(dict(path=source.name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    if not entries: raise ValueError('No experiment sources found')
    manifest = dict(run_id=run_id, captured_at_unix=time.time(), captured_before_model_load=True, files=entries)
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def main(argv=None):
    a = parse_args(argv)
    root = a.root.expanduser().resolve()
    vae = check_inputs(root)
    prepare_local(root, vae)
    if a.prepare_only:
        print('Asset hashes verified and local LIBERO config prepared. No GPU work performed.')
        return 0
    out = root / 'monitor/artifacts' / a.run_id
    out.mkdir(parents=True, exist_ok=False)
    snapshot(root, out, a.run_id)
    if a.fixed_visual:
        if a.suite != 'libero_spatial': raise ValueError('fixed visual oracle only supports libero_spatial')
        command = [sys.executable, str(root / 'experiments/cosmos_oracle_run.py'), '--root', str(root), '--out', str(out)]
    else:
        command = [sys.executable, str(root / 'experiments/cosmos_paper_run.py'), '--root', str(root),
                   '--out', str(out), '--stage', 'benchmark', '--suite', a.suite,
                   '--methods', *a.methods, '--wall-seconds', str(a.wall_seconds)]
    for pid in a.allow_resident_gpu_pid: command += ['--allow-resident-gpu-pid', str(pid)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
               MUJOCO_EGL_DEVICE_ID='0', COSMOS_SMOKE='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONUNBUFFERED='1')
    for key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_API_TOKEN'): env.pop(key, None)
    print('Results:', out, flush=True)
    print('Running original paired benchmark with physical GPU 0.', flush=True)
    try:
        result = subprocess.run(command, cwd=root, env=env, timeout=a.wall_seconds, check=False)
    except subprocess.TimeoutExpired:
        print('Benchmark exceeded wall-time limit; partial evidence is retained.', file=sys.stderr)
        return 124
    report_path = out / ('cosmos_oracle_benchmark.json' if a.fixed_visual else 'cosmos_paper_benchmark.json')
    if result.returncode != 0:
        print(f'Benchmark exited {result.returncode}; inspect the output directory.', file=sys.stderr)
        return result.returncode
    if not report_path.is_file():
        print('Benchmark did not produce its result JSON.', file=sys.stderr)
        return 2
    report = json.loads(report_path.read_text())
    manifest = json.loads((out / 'source_snapshot/manifest.json').read_text())
    changed = [item['path'] for item in manifest['files']
               if not (root / 'experiments' / item['path']).is_file()
               or digest(root / 'experiments' / item['path']) != item['sha256']]
    if changed:
        print('Source changed during benchmark; result is not verified: ' + ', '.join(changed), file=sys.stderr)
        return 2
    expected = 440 if a.fixed_visual else 660 * (len(a.methods) - 1)
    if (report.get('run_id') != a.run_id or (not a.fixed_visual and report.get('suite') != a.suite)
            or report.get('status') != 'benchmark_completed'
            or report.get('completed_timed_calls') != expected
            or report.get('planned_timed_calls') != expected):
        print('Benchmark report did not pass completion checks; retained as incomplete.', file=sys.stderr)
        return 2
    print('Completed report:', report_path)
    return 0


if __name__ == '__main__':
    try: raise SystemExit(main())
    except (FileNotFoundError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(2)
