import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_a100_benchmark.py'
spec = importlib.util.spec_from_file_location('a100_launcher', SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class LauncherTests(unittest.TestCase):
    def test_invalid_or_unpaired_methods_rejected(self):
        with self.assertRaises(SystemExit): m.parse_args(['--run-id', '../bad'])
        with self.assertRaises(SystemExit): m.parse_args(['--run-id', 'ok', '--methods', 'ours'])
        with self.assertRaises(SystemExit): m.parse_args(['--run-id', 'ok', '--methods', 'dense', 'dense'])

    def test_preparation_writes_portable_paths(self):
        with tempfile.TemporaryDirectory(prefix='space path ') as d:
            root = Path(d)
            vae = root / 'tokenizer.pth'
            m.prepare_local(root, vae)
            config = (root / 'configs/libero/config.yaml').read_text()
            self.assertIn(json.dumps(str(root / 'upstream/LIBERO/libero/libero/assets')), config)
            report = json.loads((root / 'monitor/artifacts/cosmos-vae-verification.json').read_text())
            self.assertEqual(report['local_path'], str(vae.resolve()))
            self.assertEqual(report['digest'], m.VAE_SHA256)

    def test_paper_and_fixed_commands_and_completion(self):
        for fixed in (False, True):
            with self.subTest(fixed=fixed), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                (root / 'experiments').mkdir()
                (root / 'experiments/sample.py').write_text('x = 1\n')
                seen = []
                def fake_run(command, **kwargs):
                    seen.append(command)
                    out = root / 'monitor/artifacts/trial'
                    if fixed:
                        report = dict(run_id='trial', status='benchmark_completed',
                                      completed_timed_calls=440, planned_timed_calls=440)
                        filename = 'cosmos_oracle_benchmark.json'
                    else:
                        report = dict(run_id='trial', suite='libero_spatial', status='benchmark_completed',
                                      completed_timed_calls=1980, planned_timed_calls=1980)
                        filename = 'cosmos_paper_benchmark.json'
                    (out / filename).write_text(json.dumps(report))
                    return SimpleNamespace(returncode=0)
                args = ['--root', str(root), '--run-id', 'trial'] + (['--fixed-visual'] if fixed else [])
                with patch.object(m, 'check_inputs', return_value=root/'vae'), \
                     patch.object(m, 'prepare_local'), patch.object(m.subprocess, 'run', side_effect=fake_run):
                    self.assertEqual(m.main(args), 0)
                self.assertEqual(Path(seen[0][1]).name,
                                 'cosmos_oracle_run.py' if fixed else 'cosmos_paper_run.py')
                self.assertTrue((root / 'monitor/artifacts/trial/source_snapshot/manifest.json').is_file())

    def test_snapshot_records_original_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'experiments').mkdir()
            (root / 'experiments/sample.py').write_text('value = 1\n')
            out = root / 'run'
            m.snapshot(root, out, 'test-run')
            data = json.loads((out / 'source_snapshot/manifest.json').read_text())
            self.assertEqual(data['run_id'], 'test-run')
            self.assertEqual(data['files'][0]['sha256'], m.digest(root / 'experiments/sample.py'))

if __name__ == '__main__': unittest.main()
