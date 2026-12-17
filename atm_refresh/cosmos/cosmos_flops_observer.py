"""Read-only real-forward projection/attention FLOPs ledger for Cosmos DiT.

No Torch import or tensor arithmetic is needed to count: every matrix extent is
read from an actual module invocation. FMA=2 is the conventional logical dense
matmul count, including packed empty-key slots, excluding kernel tile padding,
backward, weight loading, and runtime initialization. Opaque scalar estimates
are separate from the primary matmul total and must not be added a second time
when another dispatcher observes the same arithmetic.

Install after the selected adapter so the ledger sees the executed row counts.
Hooks are diagnostic only: never use this instrumented call as a latency sample.
"""

from __future__ import annotations

import copy
import math
import re
from collections import Counter, defaultdict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def shape(value):
    return tuple(int(n) for n in value.shape)


def _tensor(value):
    return hasattr(value, "shape") and hasattr(value, "dtype")


def _first_tensor(values):
    if _tensor(values):
        return values
    if isinstance(values, (list, tuple)):
        for value in values:
            result = _first_tensor(value)
            if result is not None:
                return result
    if isinstance(values, dict):
        for value in values.values():
            result = _first_tensor(value)
            if result is not None:
                return result
    return None


def linear_flops(input_shape, weight_shape):
    x, w = tuple(input_shape), tuple(weight_shape)
    require(
        len(x) >= 1 and len(w) == 2 and all(type(n) is int and n >= 0 for n in x + w),
        "Invalid real linear dimensions",
    )
    require(x[-1] == w[1], "Actual linear input/weight inner dimension differs")
    return 2 * math.prod(x[:-1]) * w[0] * w[1]


def attention_dimensions(q_shape, k_shape, v_shape, layout="bshd"):
    require(layout.lower() in ("bshd", "bhsd", "sbhd"), "Unsupported attention tensor layout")

    def unpack(value):
        require(
            len(value) == 4 and all(type(n) is int and n >= 1 for n in value),
            "Actual four-dimensional QKV required",
        )
        return dict(zip(layout.lower(), value))

    q, k, v = (unpack(tuple(value)) for value in (q_shape, k_shape, v_shape))
    require(
        q["b"] == k["b"] == v["b"]
        and k["s"] == v["s"]
        and q["d"] == k["d"]
        and k["h"] == v["h"]
        and q["h"] % k["h"] == 0,
        "Actual attention QKV dimensions disagree",
    )
    return dict(
        batch=q["b"],
        query_tokens=q["s"],
        key_tokens=k["s"],
        query_heads=q["h"],
        kv_heads=k["h"],
        qk_head_dim=q["d"],
        value_head_dim=v["d"],
    )


def attention_flops(q_shape, k_shape, v_shape, layout="bshd"):
    d = attention_dimensions(q_shape, k_shape, v_shape, layout)
    qk = 2 * d["batch"] * d["query_heads"] * d["query_tokens"] * d["key_tokens"] * d["qk_head_dim"]
    av = 2 * d["batch"] * d["query_heads"] * d["query_tokens"] * d["key_tokens"] * d["value_head_dim"]
    return dict(qk_matmul_flops=qk, av_matmul_flops=av, matmul_flops=qk + av, **d)


def _qualified(module):
    return type(module).__module__ + "." + type(module).__qualname__


def _kind(module):
    classes = {cls.__name__ for cls in type(module).__mro__}
    if "LayerNormMLP" in classes and all(hasattr(module, name) for name in ("fc1_weight", "fc2_weight")):
        return "fused_linear_pair"
    if classes & {"Linear", "NonDynamicallyQuantizableLinear", "LayerNormLinear"} and hasattr(
        module, "weight"
    ):
        if len(shape(module.weight)) == 2:
            return "linear"
    if "RMSNorm" in classes and type(module).__module__.startswith("transformer_engine"):
        return "opaque_te_rmsnorm"
    return None


def _under(path, parent):
    return path.startswith(parent + ".")


class CosmosFlopsObserver:
    def __init__(
        self,
        net,
        *,
        capture_step=0,
        capture_block=2,
        capture_tensors=True,
        capture_callback=None,
        expected_steps=5,
        expected_blocks=None,
    ):
        self.net = net
        self.capture_step = capture_step
        self.capture_block = capture_block
        self.capture_tensors = capture_tensors
        self.capture_callback = capture_callback
        self.expected_steps = expected_steps
        self.expected_blocks = expected_blocks
        self.handles = []
        self._inventory = []
        self._module_paths = {}
        self._attention_modules = {}
        self._install_ids = {}
        self.reset()

    @property
    def current_context(self):
        return dict(
            step_index=self._active_step,
            block_index=self._active_block,
            scope="dit_block"
            if self._active_block is not None
            else "dit_nonblock"
            if self._active_step is not None
            else "outside_dit",
            opaque_scope=self._opaque_scope,
        )

    def reset(self):
        require(not getattr(self, "_net_depth", 0), "Cannot reset FLOPs ledger inside a real forward")
        self.ledger = []
        self.crosscheck_captures = []
        self.block_entries = []
        self.net_calls = []
        self._active_step = None
        self._active_block = None
        self._net_depth = 0
        self._block_stack = []
        self._opaque_scope = None
        self._pending = defaultdict(list)
        return self

    def inventory(self):
        """Plain module types and direct parameter shapes, never weight values."""
        result = []
        for name, module in self.net.named_modules():
            parameters = []
            if hasattr(module, "named_parameters"):
                for key, value in module.named_parameters(recurse=False):
                    parameters.append(dict(name=key, shape=list(shape(value)), dtype=str(value.dtype)))
            result.append(
                dict(
                    module_path=name,
                    module_type=_qualified(module),
                    direct_parameters=parameters,
                    counting_kind="attention" if name in self._attention_modules else _kind(module),
                )
            )
        return result

    def _pre(self, module, hook):
        self.handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))

    def _post(self, module, hook):
        self.handles.append(module.register_forward_hook(hook, with_kwargs=True))

    def install(self):
        require(
            not self.handles,
            "Observer already installed; close it before re-installing after a plan change",
        )
        try:
            return self._install()
        except BaseException:
            self.close()
            raise

    def _install(self):
        modules = list(self.net.named_modules())
        by_name = dict(modules)
        self._all_modules = by_name
        self._install_ids = {}
        self._module_paths = {id(module): name for name, module in modules}
        self._pre(self.net, self._net_pre)
        self._post(self.net, self._net_post)
        blocks = []
        for name, module in modules:
            match = re.search(r"(?:^|\.)blocks\.(\d+)$", name)
            if match:
                blocks.append((int(match.group(1)), name, module))
        require(
            len({index for index, _, _ in blocks}) == len(blocks),
            "Repeated block-index namespaces require an explicit single DiT root",
        )
        self._block_indices = [index for index, _, _ in sorted(blocks)]
        for index, name, module in blocks:
            self._pre(module, lambda m, a, k, index=index, name=name: self._block_pre(index, name, a, k))
            self._post(module, lambda m, a, k, o, index=index: self._block_post(index))
        # The outer attn_op owns QK+AV. TE's nested fused/unfused implementation
        # modules must never be counted again underneath that operation.
        candidates = [
            name
            for name, module in modules
            if name.endswith("attn_op")
            or type(module).__name__ in ("DotProductAttention", "TritonMassAttentionOp")
        ]
        attention = []
        for name in sorted(candidates, key=lambda value: (value.count("."), value)):
            if not any(_under(name, parent) for parent in attention):
                attention.append(name)
        self._attention_modules = {name: by_name[name] for name in attention}
        for name, module in modules:
            if hasattr(module, "attn_op") and not hasattr(module.attn_op, "register_forward_pre_hook"):
                raise ValueError("Opaque functional attention has no module hooks: " + name + ".attn_op")
        selected = {
            name: _kind(module)
            for name, module in modules
            if _kind(module) in ("linear", "fused_linear_pair")
        }
        skip = {name for name in selected if any(_under(child, name) for child in selected)}
        self.skipped_parent_linear_paths = sorted(skip)
        for name, module in modules:
            kind = "attention" if name in self._attention_modules else _kind(module)
            if name in skip or kind is None:
                continue
            # Parameters inside an attention backend are opaque implementation
            # details; actual Cosmos QKV/output projections live on its parent.
            if kind != "attention" and any(_under(name, parent) for parent in attention):
                continue
            self._pre(
                module, lambda m, a, k, name=name, kind=kind: self._operation_pre(name, kind, m, a, k)
            )
            self._post(module, lambda m, a, k, o, name=name: self._operation_post(name, m, o))
            self._install_ids[name] = id(module)
        self._inventory = self.inventory()
        return self

    def _net_pre(self, module, args, kwargs):
        require(self._net_depth == 0, "Nested diffusion-network forward would double-count steps")
        self._net_depth = 1
        self._active_step = len(self.net_calls)
        self._active_block = None
        x = _first_tensor((args, kwargs))
        self.net_calls.append(
            dict(step_index=self._active_step, input_shape=list(shape(x)) if x is not None else None)
        )

    def _net_post(self, module, args, kwargs, output):
        require(not self._block_stack, "Unbalanced real block hooks")
        self._net_depth = 0
        self._active_step = None
        self._active_block = None

    def _block_pre(self, index, name, args, kwargs):
        require(
            self._active_step is not None, "Block ran outside the observed diffusion-network forward"
        )
        self._block_stack.append(self._active_block)
        self._active_block = index
        x = _first_tensor((args, kwargs))
        self.block_entries.append(
            dict(
                step_index=self._active_step,
                block_index=index,
                module_path=name,
                input_shape=list(shape(x)) if x is not None else None,
            )
        )

    def _block_post(self, index):
        require(self._active_block == index and self._block_stack, "Unbalanced block-index context")
        self._active_block = self._block_stack.pop()

    def _operation_pre(self, name, kind, module, args, kwargs):
        require(
            self._active_step is not None, "Observed main operation ran outside a diffusion-network call"
        )
        row = dict(
            ledger_index=len(self.ledger),
            module_path=name,
            module_type=_qualified(module),
            op_kind=kind,
            **self.current_context,
            matmul_flops=0,
            opaque_scalar_estimated_flops=0,
        )
        tensors = {}
        if kind in ("linear", "fused_linear_pair"):
            x = _first_tensor((args, kwargs))
            require(x is not None, "No actual linear input tensor")
            row.update(input_shape=list(shape(x)), input_dtype=str(x.dtype))
            if kind == "linear":
                w = module.weight
                row.update(weight_shape=list(shape(w)), matmul_flops=linear_flops(shape(x), shape(w)))
                tensors = dict(input=x, weight=w, bias=getattr(module, "bias", None))
                row["bias_scalar_additions_excluded"] = (
                    math.prod(shape(x)[:-1]) * shape(w)[0] if tensors["bias"] is not None else 0
                )
            else:
                first, second = module.fc1_weight, module.fc2_weight
                first_shape = shape(first)
                second_shape = shape(second)
                # GLU variants have twice the intermediate projection width.
                require(
                    first_shape[0] in (second_shape[1], 2 * second_shape[1]),
                    "Unsupported actual fused MLP weight topology",
                )
                hidden = shape(x)[:-1] + (second_shape[1],)
                row.update(
                    weight_shapes=[list(first_shape), list(second_shape)],
                    matmul_flops=linear_flops(shape(x), first_shape)
                    + linear_flops(hidden, second_shape),
                )
                tensors = dict(input=x, fc1_weight=first, fc2_weight=second)
        elif kind == "attention":
            supplied = list(args[:3])
            if len(supplied) < 3:
                supplied = [kwargs.get(key) for key in ("q", "k", "v")]
                if not all(_tensor(value) for value in supplied):
                    supplied = [kwargs.get(key) for key in ("query_layer", "key_layer", "value_layer")]
            require(
                len(supplied) == 3 and all(_tensor(value) for value in supplied),
                "Actual Q/K/V tensors required",
            )
            q, k, v = supplied
            parent_name = name.rsplit(".", 1)[0] if "." in name else ""
            parent = self._all_modules.get(parent_name)
            layout = getattr(module, "qkv_format", getattr(parent, "qkv_format", "bshd"))
            logical = attention_flops(shape(q), shape(k), shape(v), layout)
            row.update(
                **logical,
                q_shape=list(shape(q)),
                k_shape=list(shape(k)),
                v_shape=list(shape(v)),
                qkv_layout=layout,
                attention_kind="cross"
                if "cross_attn" in name
                else "self"
                if "self_attn" in name
                else "unknown",
            )
            rows = logical["batch"] * logical["query_heads"] * logical["query_tokens"]
            keys = logical["key_tokens"]
            row["opaque_scalar_estimates"] = dict(
                logical_one_pass_softmax=rows * (4 * keys - 1),
                score_scale=rows * keys,
                per_key_log_mass_add=rows * keys if getattr(module, "log_s", None) is not None else 0,
                max_comparisons_not_flops=rows * (keys - 1),
            )
            row["opaque_scalar_estimated_flops"] = sum(
                value
                for key, value in row["opaque_scalar_estimates"].items()
                if key != "max_comparisons_not_flops"
            )
            tensors = dict(q=q, k=k, v=v, log_s=getattr(module, "log_s", None))
        elif kind == "opaque_te_rmsnorm":
            x = _first_tensor((args, kwargs))
            dims = shape(x)
            width = dims[-1]
            rows = math.prod(dims[:-1])
            estimate = rows * (4 * width + 2)
            row.update(
                input_shape=list(dims),
                opaque_scalar_estimated_flops=estimate,
                opaque_scalar_estimates=dict(weighted_rmsnorm=estimate),
                scalar_convention="Per row: n squares +(n-1) sum +divide+eps+rsqrt +n scale+n affine =4n+2; rsqrt counted as1",
            )
        self.ledger.append(row)
        selected = (
            self.capture_tensors
            and row["step_index"] == self.capture_step
            and row["block_index"] == self.capture_block
            and kind in ("linear", "attention", "fused_linear_pair")
        )
        capture = (
            {
                key: (value.detach() if hasattr(value, "detach") else value)
                for key, value in tensors.items()
            }
            if selected
            else None
        )
        previous_opaque = self._opaque_scope
        if kind in ("attention", "opaque_te_rmsnorm"):
            self._opaque_scope = "attention" if kind == "attention" else "te_rmsnorm"
            row["opaque_scope"] = self._opaque_scope
        self._pending[id(module)].append((row, capture, previous_opaque))

    def _operation_post(self, name, module, output):
        require(self._pending[id(module)], "Missing paired operation pre-hook")
        row, capture, previous_opaque = self._pending[id(module)].pop()
        actual = _first_tensor(output)
        require(actual is not None, "No actual operation output tensor")
        row["output_shape"] = list(shape(actual))
        row["output_dtype"] = str(actual.dtype)
        self._opaque_scope = previous_opaque
        if capture is not None:
            row["capture_phase"] = "post"
            capture["actual_output"] = actual.detach() if hasattr(actual, "detach") else actual
            entry = dict(metadata=copy.deepcopy(row), **capture)
            self.crosscheck_captures.append(entry)
            if self.capture_callback is not None:
                self.capture_callback(copy.deepcopy(row), capture)

    def summary(self):
        require(
            not self._net_depth and not any(self._pending.values()),
            "Incomplete real-forward observation cannot be summarized",
        )
        current = dict(self.net.named_modules())
        require(
            all(
                name in current and id(current[name]) == identity
                for name, identity in self._install_ids.items()
            ),
            "A plan replaced observed modules; install observer only after plan.install",
        )
        totals = Counter()
        per_step = defaultdict(Counter)
        per_block = defaultdict(Counter)
        for row in self.ledger:
            totals["matmul_flops"] += row["matmul_flops"]
            totals["opaque_scalar_estimated_flops"] += row["opaque_scalar_estimated_flops"]
            totals[row["op_kind"] + "_calls"] += 1
            per_step[row["step_index"]]["matmul_flops"] += row["matmul_flops"]
            if row["block_index"] is not None:
                per_block[row["block_index"]]["matmul_flops"] += row["matmul_flops"]
            if row["op_kind"] == "attention":
                totals[row["attention_kind"] + "_attention_matmul_flops"] += row["matmul_flops"]
            elif row["op_kind"] in ("linear", "fused_linear_pair"):
                totals["projection_matmul_flops"] += row["matmul_flops"]
        entries = Counter((row["step_index"], row["block_index"]) for row in self.block_entries)
        expected_blocks = (
            self.expected_blocks if self.expected_blocks is not None else len(self._block_indices)
        )
        complete = (
            len(self.net_calls) == self.expected_steps
            and len(self._block_indices) == expected_blocks
            and all(
                entries[step, index] == 1
                for step in range(self.expected_steps)
                for index in self._block_indices
            )
        )
        return dict(
            scope="Real forward of the supplied diffusion network only; compression installed before observer",
            convention=dict(
                fma_flops=2,
                logical_dense_matmul=True,
                causal=False,
                kernel_tile_padding_included=False,
                packed_empty_key_slots_included=True,
                backward_included=False,
                latency_measurement=False,
                opaque_scalar_estimates_separate=True,
                opaque_rsqrt_exp_div_each_counted_as_one=True,
            ),
            exclusions=[
                "VAE and policy preprocessing outside supplied net",
                "weight loading and warmup outside observed call",
                "norm/GELU/RoPE/residual/Fourier/bias scalar arithmetic outside explicitly separate opaque estimates",
                "physical tensor-core padded lanes and instruction-level counts",
                "compression scoring/merge/restore: separate overhead observer",
            ],
            totals=dict(totals),
            per_step={str(key): dict(value) for key, value in sorted(per_step.items())},
            per_block={str(key): dict(value) for key, value in sorted(per_block.items())},
            net_calls=copy.deepcopy(self.net_calls),
            block_entries=copy.deepcopy(self.block_entries),
            raw_ledger=copy.deepcopy(self.ledger),
            coverage_contract=dict(
                expected_steps=self.expected_steps,
                observed_steps=len(self.net_calls),
                expected_blocks=expected_blocks,
                observed_blocks=len(self._block_indices),
                one_entry_per_step_block=complete,
            ),
            skipped_parent_linear_paths=self.skipped_parent_linear_paths,
            crosscheck_captured_operations=len(self.crosscheck_captures),
            inventory=copy.deepcopy(self._inventory),
        )

    def close(self):
        for handle in reversed(self.handles):
            handle.remove()
        self.handles = []
        return self

    def __enter__(self):
        return self.install()

    def __exit__(self, *args):
        self.close()
