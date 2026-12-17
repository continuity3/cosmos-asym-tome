"""CPU regression tests for ATM-Refresh. No model weights, simulator or GPU required."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from atm_refresh.campaign import Campaign
from atm_refresh.cosmos.cosmos_flops_observer import attention_flops
from atm_refresh.paths import task_ids
from atm_refresh.report import run
from atm_refresh.wam.rollout import parse

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from atm_refresh.cosmos.policy_refresh import START, STOP, N, Refresh, partition
    from atm_refresh.wam.refresh import predict
    from atm_refresh.wam.selector import install, plan, score, validate_plan


class ProtocolTest(unittest.TestCase):
    def test_queue_and_smoke_limit(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d,
            patch("atm_refresh.campaign.signal.signal"),
            patch("atm_refresh.campaign.event"),
        ):
            root = Path(d)
            campaign = Campaign(root, None)
            self.assertEqual(campaign.next("cosmos"), (0, 0))
            campaign.jobs["c0"] = (0, 0)
            self.assertEqual(campaign.next("cosmos"), (1, 0))
            self.assertEqual(campaign.next("openwam"), (0, 0))
            smoke = Campaign(root, None, smoke=True)
            smoke.jobs["w0"] = (0, 0)
            self.assertIsNone(smoke.next("openwam"))
            smoke.done["cosmos"].add((0, 0))
            self.assertIsNone(smoke.next("cosmos"))

    def test_report_rejects_unmatched_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "protocol.json").write_text(json.dumps({"smoke": True}))
            log = root / "records/openwam/00/00.json"
            log.parent.mkdir(parents=True)
            side = dict(state_hash="a" * 64, input_hash="b" * 64, steps=19, calls=1, success=True)
            row = dict(
                model="openwam",
                ep=0,
                seed=0,
                task=0,
                task_name=task_ids("openwam")[0],
                vanilla=side,
                refresh=dict(side, success=False),
            )
            log.write_text(json.dumps(row))
            good = run(root)
            self.assertEqual((good["pairs"], good["target"], good["errors"]), (1, 2, []))
            self.assertEqual(good["models"]["openwam"]["only_vanilla"], 1)
            self.assertIsNone(good["models"]["cosmos"]["refresh_pct"])
            for key in ("input_hash", "state_hash"):
                row["refresh"] = dict(side, **{key: "c" * 64})
                log.write_text(json.dumps(row))
                bad = run(root)
                self.assertEqual(bad["pairs"], 0)
                self.assertIn(key, bad["errors"][0])

    def test_official_timeout_is_a_matched_failure(self) -> None:
        log = (
            "[PAIR] seed=3 state=" + "a" * 64 + "\n[PAIR] steps=720 ik_failures=2\n"
            "[RESULT] episode=0 failed max_steps=720\nSuccess rate: 0/1 => 0.0\n"
        )
        self.assertFalse(parse(log, 3, 720)["success"])
        with self.assertRaises(RuntimeError):
            parse(log, 4, 720)

    def test_rectangular_attention_cost(self) -> None:
        kv = (1, 392, 24, 128)
        rows = attention_flops((1, 130, 24, 128), kv, kv)
        self.assertEqual(rows["matmul_flops"], 4 * 130 * 392 * 24 * 128)


@unittest.skipIf(torch is None, "PyTorch required for tensor tests")
class RefreshTest(unittest.TestCase):
    def test_cosmos_camera_order_and_real_anchors(self) -> None:
        plans, core = partition(torch.zeros(3, 196), False)
        self.assertEqual(core, [list(range(49))] * 3)
        for i, (active, idle, fresh, stale, ratio) in plans.items():
            self.assertEqual((len(active), len(idle)), (1808, 348))
            self.assertTrue(torch.equal(torch.cat((active, idle)).sort().values, torch.arange(N)))
            self.assertTrue(((idle >= START) & (idle < STOP)).all())
            self.assertEqual(torch.bincount(fresh // 196).tolist(), [80, 80, 80])
            self.assertTrue(torch.equal(idle, stale + START))
            if i == 2:
                self.assertTrue((ratio == 1).all())
            else:
                # The 31 rotated rows from step 2 have a newer real anchor.
                self.assertEqual(int((ratio == 1).sum()), 31 * 3)
                self.assertEqual(int((ratio == 2).sum()), 85 * 3)

    def test_cosmos_all_active_and_forecast(self) -> None:
        """A linear per-row signal must survive both partial evaluations exactly."""

        class Attention:
            def compute_attention(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
                self.last_lengths = (q.size(1), k.size(1))
                return q.flatten(2)

        sa = Attention()
        block = SimpleNamespace(
            self_attn=sa,
            cross_attn=SimpleNamespace(forward=lambda x: x),
            mlp=SimpleNamespace(forward=lambda x: x),
        )
        net = SimpleNamespace(blocks=[block])
        for mode in ("full", "all", "refresh"):
            with Refresh(net, mode):
                for step in range(5):
                    x = torch.arange(N, dtype=torch.float32).reshape(1, N, 1, 1) + step
                    actual = sa.compute_attention(x, torch.zeros_like(x))
                    actual = block.cross_attn.forward(actual)
                    actual = block.mlp.forward(actual.reshape(1, 11, 14, 14, 1))
                    self.assertTrue(torch.equal(actual.flatten(), x.flatten()))
                    n = 1808 if mode == "refresh" and step in (2, 3) else N
                    self.assertEqual(sa.last_lengths, (n, N))
            self.assertNotIn("compute_attention", vars(sa))
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with Refresh(net):
                raise RuntimeError("interrupted")
        self.assertNotIn("compute_attention", vars(sa))

    def test_wam_row_history_and_rotation(self) -> None:
        fg = torch.arange(0, 120, 4)
        p = plan(fg)
        self.assertEqual(len(validate_plan(p, fg)), 6)
        self.assertEqual([i for i, item in enumerate(p) if item is None], [0, 1, 5, 9])
        last = torch.tensor([2, 5], dtype=torch.bfloat16)
        forecast = predict(last, torch.tensor([1, 3]), torch.tensor([2.0, 0.5]))
        self.assertEqual(forecast.dtype, last.dtype)
        self.assertEqual(forecast.tolist(), [4.0, 6.0])
        self.assertEqual(last.tolist(), [2.0, 5.0])

    def test_wam_action_score_uses_full_key_axis_and_mask(self) -> None:
        x = torch.zeros(1, 392, 2)
        mask = torch.ones(392, 392, dtype=torch.bool)
        mask[-32:, 120] = False
        expected = torch.full((120,), 2 / 391)
        expected[0] = 1 / 391
        torch.testing.assert_close(score(x, x, mask, 1, 2), expected, rtol=1e-5, atol=1e-8)

    def test_wam_disabled_and_exception_restore(self) -> None:
        driver = SimpleNamespace(run_joint_loop=object(), num_layers=30, attention_mask_mode="mutual")
        arch = SimpleNamespace(mot_driver=driver, _compiled_mot_run_joint_loop=None)
        original = driver.run_joint_loop
        with install(arch, enabled=False):
            self.assertIs(driver.run_joint_loop, original)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with install(arch):
                self.assertIsNot(driver.run_joint_loop, original)
                raise RuntimeError("interrupted")
        self.assertIs(driver.run_joint_loop, original)


if __name__ == "__main__":
    unittest.main()
