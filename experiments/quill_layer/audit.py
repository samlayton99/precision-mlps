"""Audit a captured graph, including operands of every nonconstant product."""

from collections import Counter
from copy import deepcopy
from operator import getitem
from types import MethodType

import torch
from torch.utils._python_dispatch import TorchDispatchMode

# Closed allowlist. Review any additions against the serialized forward graph.
WIRING = {
    "__and__",
    "__or__",
    "_assert_tensor_metadata",
    "abs",
    "add",
    "all",
    "amax",
    "amin",
    "any",
    "arange",
    "bitwise_not",
    "broadcast_tensors",
    "cat",
    "clamp",
    "clamp_min",
    "clone",
    "cumsum",
    "eq",
    "flatten",
    "ge",
    "gt",
    "isfinite",
    "le",
    "mT",
    "maximum",
    "minimum",
    "neg",
    "numpy_T",
    "pad",
    "reshape",
    "select",
    "sigmoid",
    "slice",
    "split_with_sizes",
    "stack",
    "sub",
    "sum",
    "to",
    "unbind",
    "unsqueeze",
    "where",
    "zeros_like",
}
PROJECTIONS = {"matmul", "linear", "bmm", "mul"}


def audit(program):
    graph = program.graph
    inputs = set(program.graph_signature.user_inputs)
    assert inputs == {"cue", "a", "b", "a_support", "b_support", "mask"}
    buffers = program.graph_signature.inputs_to_buffers
    ops, products, uses = Counter(), Counter(), Counter()
    sources, depth = {}, {}
    sigmoids = 0
    for node in graph.nodes:
        parents = node.all_input_nodes
        sources[node] = set().union(*(sources[i] for i in parents))
        depth[node] = max((depth[i] for i in parents), default=0)
        if node.op == "placeholder":
            if node.name in inputs:
                sources[node].add(node.name)
            else:
                assert node.name in buffers
                uses[buffers[node.name]] += len(node.users)
            continue
        if node.op == "output":
            continue
        assert node.op == "call_function"
        if node.target is getitem:
            # Static extraction from a split, not an operand-supplied index.
            assert type(node.args[1]) is int
            continue
        op = str(node.target)
        ops[op] += 1
        namespace, kind, _ = op.split(".")
        assert namespace == "aten"
        if kind == "sigmoid":
            depth[node] += 1
            sigmoids += node.meta["val"].numel()
        if kind in {"div", "linalg_vector_norm"}:
            assert sources[node] == {"cue"}
        elif kind in PROJECTIONS:
            x, w = node.args[:2]
            left, right = sources.get(x, set()), sources.get(w, set())
            if kind in {"matmul", "linear"}:
                assert not right, (node, right)
            if kind == "bmm":
                assert right == {"cue"}, (node, right)
            # Label both activation × constant and activation × cue explicitly.
            assert not (right - {"cue"} and left - {"cue"}), (node, left, right)

            def label(origin):
                return "data" if origin - {"cue"} else ("cue" if origin else "constant")

            products[f"{kind}({label(left)}, {label(right)})"] += 1
        else:
            assert kind in WIRING, op
    return {
        "operators": dict(ops),
        "products": dict(products),
        "weight_users": dict(uses),
        "sigmoid_depth": max(depth.values()),
        "sigmoid_scalars": sigmoids,
        "ops_excluding_tuple_access": sum(ops.values()),
    }


class Counts(TorchDispatchMode):
    """Actual eager operations. Hidden tensor sizes are not peak memory."""

    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.counts["calls"] += 1
        op = str(func)
        if op == "aten.sigmoid.default":
            self.counts["sigmoid_calls"] += 1
            self.counts["sigmoid_scalars"] += out.numel()
            self.counts["largest_sigmoid_bytes"] = max(
                self.counts["largest_sigmoid_bytes"], out.nbytes
            )
        if op == "aten.where.self":
            self.counts["where_elements"] += out.numel()
        if op in ("aten.mm.default", "aten.bmm.default", "aten.mv.default"):
            self.counts["projection_macs"] += out.numel() * args[0].shape[-1]
        return out


def _hard_select(y, w):
    assert ((w == 0) | (w == 1)).all()
    assert (w.sum(1) <= 1).all()
    bits = w.reshape(len(w), *([1] * (y.ndim - 2)), -1).bool()
    return torch.where(bits, y, 0).sum(-1)


def all_columns(model):
    """Same weights, replace bmm readouts by explicit all-column hard selection."""
    baseline = deepcopy(model)

    def scalar_select(self, x, w):
        return _hard_select(self.forward(x), w)

    def pair_select(self, x, y, w):
        return _hard_select(self.forward(x, y), w)

    baseline.scalar.select = MethodType(scalar_select, baseline.scalar)
    baseline.pair.select = MethodType(pair_select, baseline.pair)
    return baseline
