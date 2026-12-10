"""Isolated 4+1 first-order epsilon extrapolation for Cosmos Policy 2ab.

Wrap the *sampler* x0 callable, not the generated sample or the underlying
networks. The standard 5 denoiser calls and original scheduler are preserved:
real, real, extrapolated, real, real (the final sample-clean call is real).
Every sampler invocation owns its own history. No model weights or source are
changed. One x0 evaluation can involve multiple networks when CFG is enabled.
"""
from __future__ import annotations

import types


class Taylor4Plus1:
    def __init__(self, model):
        self.model = model
        self.sampler = model.sampler
        self.reports = []
        self._installed = False

    def __enter__(self):
        if self._installed:
            raise RuntimeError('Patch is already installed')
        if getattr(self.model.config, 'use_flowunipc_scheduler', False):
            raise ValueError('This adapter only supports the x0/2ab sampler, not FlowUniPC')
        self._had_own = 'forward' in self.sampler.__dict__
        self._own_forward = self.sampler.__dict__.get('forward')
        self._original = self.sampler.forward
        adapter = self

        def wrapped_forward(sampler, x0_fn, x_sigma_max, *args, **kwargs):
            if args:
                raise ValueError('Expected explicit keyword sampler settings')
            if kwargs.get('num_steps', 35) != 5 or kwargs.get('solver_option', '2ab') != '2ab':
                raise ValueError('Only the official five-call 2ab schedule is supported')
            if kwargs.get('S_churn', 0) != 0:
                raise ValueError('Noised churn would invalidate history semantics')
            state = {'calls': 0, 'real': 0, 'extrapolated': 0, 'history': []}

            def forecast_x0(x, sigma):
                index = state['calls']
                state['calls'] += 1
                if index >= 5:
                    raise RuntimeError('Unexpected additional model call in 2ab sampler')
                # x0_fn uses B-shaped sigma; broadcast across latent dimensions.
                s = sigma.reshape(sigma.shape[0], *([1] * (x.ndim - 1)))
                if index == 2:
                    if len(state['history']) != 2:
                        raise RuntimeError('Missing real denoising anchors')
                    s0, eps0 = state['history'][0]
                    s1, eps1 = state['history'][1]
                    eps = eps1 + ((s - s1) / (s1 - s0)) * (eps1 - eps0)
                    state['extrapolated'] += 1
                    return x - s * eps
                result = x0_fn(x, sigma)
                state['real'] += 1
                if index < 2:
                    state['history'].append((s.detach().clone(), ((x - result) / s).detach().clone()))
                return result

            try:
                output = adapter._original(forecast_x0, x_sigma_max, **kwargs)
                if (state['calls'], state['real'], state['extrapolated']) != (5, 4, 1):
                    raise RuntimeError('Expected exactly five scheduler calls, four true evaluations and one extrapolation')
                adapter.reports.append({'schedule_calls': state['calls'], 'real_x0_evaluations': state['real'],
                    'extrapolated_evaluations': state['extrapolated'], 'extrapolated_index_zero_based': 2,
                    'final_clean_is_real': True, 'space': 'epsilon=(x-x0)/sigma', 'solver': '2ab'})
                return output
            finally:
                state['history'].clear()

        self.sampler.forward = types.MethodType(wrapped_forward, self.sampler)
        self._installed = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._had_own:
            self.sampler.forward = self._own_forward
        else:
            delattr(self.sampler, 'forward')
        self._installed = False
        return False
