import types
import unittest
import torch
from cosmos_taylor_4plus1 import Taylor4Plus1


class DummySampler(torch.nn.Module):
    def forward(self, fn, x, *, num_steps=5, solver_option='2ab', **kwargs):
        self.received = []
        # x changes each call: a direct x0 extrapolation is demonstrably wrong.
        for i, sigma in enumerate([4., 3., 2., 1., .1]):
            x = x + .3
            s = torch.tensor([sigma], dtype=x.dtype)
            y = fn(x, s)
            self.received.append((x.clone(), s.clone(), y.clone()))
        return y


class Tests(unittest.TestCase):
    def test_schedule_and_epsilon_prediction(self):
        sampler = DummySampler()
        model = types.SimpleNamespace(sampler=sampler, config=types.SimpleNamespace(use_flowunipc_scheduler=False))
        true_calls = []
        def x0(x, s):
            true_calls.append(s.item())
            return x - s.reshape(1,1) * (2 + 0.25*s.reshape(1,1))
        with Taylor4Plus1(model) as adapter:
            for _ in range(2):
                sampler(x0, torch.zeros(1,1), num_steps=5, solver_option='2ab')
                x, s, predicted = sampler.received[2]
                torch.testing.assert_close(predicted, x - s.reshape(1,1)*(2+0.25*s.reshape(1,1)))
            self.assertEqual(len(true_calls), 8)
            self.assertEqual(len(adapter.reports), 2)
            self.assertEqual([r['real_x0_evaluations'] for r in adapter.reports], [4,4])
        self.assertNotIn('forward', sampler.__dict__)

    def test_bad_scheduler_and_cleanup(self):
        sampler = DummySampler()
        model = types.SimpleNamespace(sampler=sampler, config=types.SimpleNamespace(use_flowunipc_scheduler=False))
        with self.assertRaises(ValueError):
            with Taylor4Plus1(model):
                sampler(lambda x,s:x, torch.zeros(1,1), num_steps=4)
        self.assertNotIn('forward', sampler.__dict__)
        model.config.use_flowunipc_scheduler = True
        with self.assertRaises(ValueError):
            with Taylor4Plus1(model): pass

    def test_failure_no_success_report(self):
        sampler = DummySampler()
        model = types.SimpleNamespace(sampler=sampler, config=types.SimpleNamespace(use_flowunipc_scheduler=False))
        with Taylor4Plus1(model) as adapter:
            with self.assertRaises(ArithmeticError):
                sampler(lambda x,s: (_ for _ in ()).throw(ArithmeticError()), torch.zeros(1,1), num_steps=5)
            self.assertEqual(adapter.reports, [])

if __name__ == '__main__': unittest.main()
