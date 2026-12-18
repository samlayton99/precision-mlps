"""Measure the actual eager FP64 mixed forward of the frozen checkpoint.

Run from the repository root with python -m docs.quill_cpu_v1.trace --check.
Use --write only to refresh trace.json. With no flags this prints a summary.
The observer reads local tensors and dispatch metadata. It adds no model ops.
"""

import argparse
import hashlib
import inspect
import json
import linecache
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from experiments.quill_layer.verify import OUT, reload_model, storage
from src.quill_layer.layer import PivotLayer, _expand_small, _undo_expansion
from src.quill_layer.primitives import PairBank, ScalarBank
from src.quill_v1.layers import CapReader

HASH = "f8bb19e7571bca90ce32bc253f3b0e9cf720086d325acfc64e14a42fa0a5bdaa"
REPORT = Path(__file__).with_suffix(".json")
MAIN = ("matmul", "solve")
EXTRA = ("min_plus", "two_hop")
FIELDS = [
    "external",
    "normalize",
    "transpose",
    "use_a",
    "use_eye",
    "use_ones",
    "use_zero",
    "identity",
    "shifted",
    "scale",
    "nonnegative_a",
    "nonnegative_b",
    "exits",
    "stochastic",
    "logdet",
    "lu",
    "output_scale",
    "finish",
    "neural",
    "plus",
    "minimum",
    "maximum",
    "both",
    "one",
    "first",
    "fold_min",
    "fold_max",
    "fold_sub",
]

# Separate logical costs from data movement and from nonarithmetic gates.
MOVEMENT = {
    "_to_copy",
    "_unsafe_view",
    "arange",
    "cat",
    "clone",
    "constant_pad_nd",
    "expand",
    "ones_like",
    "permute",
    "scalar_tensor",
    "select",
    "slice",
    "split_with_sizes",
    "stack",
    "t",
    "transpose",
    "unbind",
    "unsqueeze",
    "view",
    "zeros_like",
}
ARITHMETIC = ("multiply", "add", "subtract")


def cost(op, args, out):
    if op in MOVEMENT:
        return Counter()
    v = out.numel()
    if op in ("mm", "mv", "bmm"):
        d = args[0].shape[-1]
        return Counter(multiply=v * d, add=v * (d - 1), projection_macs=v * d)
    if op == "linalg_vector_norm":
        assert args[1] == 2
        return Counter(multiply=args[0].numel(), add=args[0].numel() - v, sqrt=v)
    if op == "sum":
        return Counter(add=args[0].numel() - v)
    if op == "mul" and out.dtype == torch.bool:
        return Counter(boolean=v)
    if op in ("mul", "add", "sub", "div", "neg"):
        assert out.is_floating_point()
        name = {
            "mul": "multiply",
            "add": "add",
            "sub": "subtract",
            "div": "division",
            "neg": "negate",
        }[op]
        return Counter({name: v})
    if op == "sigmoid":
        return Counter(sigmoid=v, sigmoid_calls=1)
    if op == "where":
        return (
            Counter(select_boolean=v)
            if out.dtype == torch.bool
            else Counter(select_numeric=v)
        )
    if op in ("amin", "amax"):
        return Counter(extrema_reduce=args[0].numel() - v)
    if op in ("minimum", "maximum"):
        return Counter(pointwise_minmax=v)
    if op in ("all", "any"):
        return Counter(boolean_reduce=args[0].numel() - v)
    if op in ("ge", "gt", "eq", "ne", "le", "lt"):
        return Counter(compare=v)
    if op in ("bitwise_or", "bitwise_and", "bitwise_not"):
        return Counter(boolean=v)
    if op in ("abs", "clamp_min", "clamp"):
        return Counter({op: v})
    raise AssertionError(f"Unclassified eager operator {op}")


def line_number(prefix):
    source, first = inspect.getsourcelines(PivotLayer._compute)
    return next(first + i for i, s in enumerate(source) if s.strip().startswith(prefix))


LOOP = line_number("for k in range(n)")
END = line_number("z = torch.where(normalize, 4.0 * z")
BLOCKS = {
    CapReader.forward.__code__: "cue",
    ScalarBank.forward.__code__: "pivot_profile",
    PairBank.product.__code__: "scale_column_product",
    PairBank.select.__code__: "pair_profiles",
    ScalarBank.select.__code__: "finish_profile",
    _expand_small.__code__: "dyadic",
    _undo_expansion.__code__: "dyadic",
}


def phase():
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code in BLOCKS:
            return BLOCKS[frame.f_code]
        if frame.f_code is PivotLayer._compute.__code__:
            if frame.f_lineno < LOOP:
                return "setup"
            return "step" if frame.f_lineno < END else "output"
        frame = frame.f_back
    raise AssertionError("Operator outside the instrumented layer")


class Meter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.totals = Counter()
        self.blocks = defaultdict(Counter)
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        key = str(func)
        self.ops[key] += 1
        count = cost(key.split(".")[1], args, out)
        if count:
            count["arithmetic"] = sum(count[k] for k in ARITHMETIC)
            self.totals.update(count)
            self.blocks[phase()].update(count)
        return out

    def report(self):
        return {"totals": self.totals, "blocks": self.blocks, "aten_calls": self.ops}


def batch(layer, names, n):
    # Repeat the same blocks at n=16. All off-block zeros are present.
    a = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=torch.float64)
    b = torch.tensor([[0.3, 0.1], [0.2, 0.4]], dtype=torch.float64)
    a = torch.block_diag(*([a] * (n // 2))).repeat(2, 1, 1)
    b = torch.block_diag(*([b] * (n // 2))).repeat(2, 1, 1)
    return layer.keys[[layer.names.index(k) for k in names]], a, b


def references(names, a, b):
    if names == MAIN:
        return torch.stack((a[0] @ b[0], torch.linalg.solve(a[1], b[1])))
    x = a[:, :, :, None]
    y = b[:, None, :, :]
    return torch.stack(((x[0] + y[0]).amin(1), 1.0 - (1.0 - 0.2 * x[1] * y[1]).prod(1)))


def measure(layer, n):
    args = batch(layer, MAIN, n)
    expected = references(MAIN, *args[1:])
    with Meter() as plain:
        actual, support, ok = layer(*args)
    assert support.all() and ok.all()
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)
    bits = torch.ones_like(args[1])
    with Meter() as explicit:
        result = layer(*args, bits, bits, bits)
    for x, y in zip((actual, support, ok), result, strict=True):
        assert torch.equal(x, y)
    assert plain.totals["sigmoid_calls"] == 6 * n + 1
    widths = [2 * n - k - 1 for k in range(n)]
    assert plain.totals["sigmoid"] == 2 * 32 * (
        n * n + sum(1 + 2 * n + n + w + 3 * n * w for w in widths)
    )
    return {
        "shape": [2, n, n],
        "dense": plain.report(),
        "explicit_fp64_bits": explicit.totals,
        "max_errors": (actual - expected).abs().flatten(1).amax(1).tolist(),
    }


def capture(scope, names):
    return {name: scope[name].tolist() for name in names.split()}


class Trace:
    """Read state at loop boundaries and selected activations from live frames.

    Source anchors intentionally refer to the frozen implementation. Fail
    on a missing anchor instead of falling back to an algebraic re-creation.
    """

    def __init__(self):
        self.steps = []
        self.activations = []

    def __call__(self, frame, event, arg):
        code = frame.f_code
        if code in (ScalarBank._features.__code__, PairBank._features.__code__):
            if event == "return":
                self.activations.append(arg.detach())
            return self
        if code is CapReader.forward.__code__:
            if event == "return":
                self.reader = capture(frame.f_locals, "length scores")
            return self
        if code is not PivotLayer._compute.__code__:
            return None
        if event != "line":
            return self
        line = linecache.getline(code.co_filename, frame.f_lineno).strip()
        scope = frame.f_locals
        if frame.f_lineno == LOOP:
            if "k" not in scope:
                self.setup = capture(
                    scope, "gates control pair_w finish_w m pm rhs pr c z present ok"
                )
            else:
                self.steps[-1].update(
                    capture(
                        scope,
                        "x px y py old reset pivot t valid_p values inv logs scaled u v "
                        "term update take keep z present ok",
                    )
                )
                self.steps[-1]["shifts"] = [v.tolist() for v in scope["shifts"]]
        elif line.startswith("x, px ="):
            self.steps.append(
                {"k": scope["k"], "raw_column": scope["z"][:, :, :1].tolist()}
            )
        elif line.startswith("term = torch.where(normalize"):
            self.steps[-1]["pair_readout"] = scope["term"].tolist()
        elif line.startswith("term = _undo_expansion"):
            self.steps[-1]["before_undo"] = scope["term"].tolist()
        elif line.startswith("z = torch.where(finish.bool()"):
            self.finish = capture(scope, "z mapped ok")
        return self

    def record(self, layer, args):
        previous = sys.gettrace()
        try:
            sys.settrace(self)
            output = layer(*args)
        finally:
            sys.settrace(previous)
        assert len(self.steps) == 2 and len(self.activations) == 13
        for k, step in enumerate(self.steps):
            assert step["k"] == k and "before_undo" in step and "pair_readout" in step
        return output

    def features(self, layer):
        # Two different pairs in the same call. The first padded column
        # is absent on the matmul row, so the first B entry has index 1.
        fields = self.activations[4]
        assert tuple(fields.shape) == (2, 2, 3, 2, 32)
        samples = []
        for i, j in ((0, 1), (1, 2)):
            plus, minus = fields[i, 0, j]
            x = self.steps[0]["u"][i][0][0]
            y = self.steps[0]["v"][i][0][j]
            terms = (plus - minus) * layer.pair.square
            actual = self.steps[0]["pair_readout"][i][0][j]
            assert abs(terms.sum().item() - actual) <= 1e-13
            samples.append(
                {
                    "batch": i,
                    "row": 0,
                    "column": j,
                    "x": x,
                    "y": y,
                    "projected": [(x + y) / 2, (x - y) / 2],
                    "positive_features": plus.tolist(),
                    "negative_features": minus.tolist(),
                    "summands": terms.tolist(),
                    "readout": actual,
                }
            )
        return {
            "sigmoid_shapes": [list(x.shape) for x in self.activations],
            "first_pivot_sigmoids": self.activations[0][:, 0, 0].tolist(),
            "first_step_square_examples": samples,
        }


def walkthrough(layer, names):
    args = batch(layer, names, 2)
    observer = Trace()
    y, present, ok = observer.record(layer, args)
    assert ok.all() and present.all()
    expected = references(names, *args[1:])
    torch.testing.assert_close(y, expected, atol=1e-11, rtol=0)
    for measured, direct in zip((y, present, ok), layer(*args), strict=True):
        assert torch.equal(measured, direct)
    indices = [layer.names.index(name) for name in names]
    assert torch.equal(
        layer.controls[indices], torch.tensor(observer.setup["control"], dtype=y.dtype)
    )
    record = {
        "programs": list(names),
        "indices": indices,
        "cues": args[0].tolist(),
        "a": args[1].tolist(),
        "b": args[2].tolist(),
        "reader": observer.reader,
        "setup": observer.setup,
        "steps": observer.steps,
        "finish": observer.finish,
        "y": y.tolist(),
        "present": present.tolist(),
        "ok": ok.tolist(),
        "independent_reference": expected.tolist(),
        "max_errors": (y - expected).abs().flatten(1).amax(1).tolist(),
    }
    if names == MAIN:
        record["features"] = observer.features(layer)
        record["max_solve_residual"] = (
            (args[1][1] @ y[1] - args[2][1]).abs().max().item()
        )
    return record


def weights(layer):
    fields = (
        FIELDS
        + ["pair." + k for k in layer.pair.names]
        + ["finish." + k for k in layer.scalar.names]
    )
    assert len(fields) == layer.controls.shape[1]
    rows = {}
    for name in ("product", "log_survival"):
        i = layer.pair.names.index(name)
        nonzero = {
            str(j): v for j, v in enumerate(layer.pair.readout[i].tolist()) if v != 0
        }
        rows[name] = {"nonzero": nonzero, "bias": layer.pair.bias[i].item()}
    return dict(
        **storage(layer),
        shapes={k: list(v.shape) for k, v in layer.state_dict().items()},
        programs=list(layer.names),
        fields=fields,
        threshold=layer.reader.threshold,
        slope=layer.pair.slope.item(),
        shifts=layer.pair.shifts.tolist(),
        directions=layer.pair.directions.tolist(),
        square=layer.pair.square.tolist(),
        scalar_names=list(layer.scalar.names),
        scalar_rows=layer.scalar.readout.tolist(),
        scalar_bias=layer.scalar.bias.tolist(),
        selected_pair_rows=rows,
    )


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    path = OUT / "layer.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH:
        raise RuntimeError("Expected the frozen v1 layer.pt")
    layer = reload_model(path)
    return {
        "checkpoint_sha256": HASH,
        "implementation": "3cf5ee9094867d6950b024f36cbdfdc3ae7060a6",
        "torch_version": torch.__version__,
        "weights": weights(layer),
        "primary": walkthrough(layer, MAIN),
        "alternatives": walkthrough(layer, EXTRA),
        "conventions": [
            "Eager FP64 two-example forward, implicit dense support, no output mask.",
            "At side 16, A and B repeat their 2x2 blocks down the diagonal. Off-block zeros are present.",
            "explicit_fp64_bits supplies three additional all-one FP64 support and mask planes.",
            "arithmetic = multiply + add + subtract. Length-d dot costs d multiplies and d-1 adds.",
            "Euclidean norms count one square per input and d-1 adds per output. Sqrt and division are separate.",
            "projection_macs includes only the multiply count in mm, mv and bmm and overlaps arithmetic.",
            "Unary negations, sigmoid, absolute value, clamps, comparisons and Boolean logic count separately.",
            "Each clamp counts once. Each min/max or logical reduction of d entries costs d-1 comparisons or gates.",
            "isfinite decomposes into abs, ne, eq and Boolean multiplication, counted under those operations.",
            "select_numeric and select_boolean count where output elements. Memory operations are excluded.",
            "ATen calls also include data movement. The block tables partition the logical work of this eager run.",
        ],
        "measurements": {str(n): measure(layer, n) for n in (2, 16)},
    }


def compare(actual, saved, location="trace"):
    if isinstance(actual, dict):
        assert set(actual) == set(saved), location
        for key in actual:
            compare(actual[key], saved[key], location + "." + key)
    elif isinstance(actual, list):
        assert len(actual) == len(saved), location
        for i, (a, b) in enumerate(zip(actual, saved, strict=True)):
            compare(a, b, f"{location}[{i}]")
    elif isinstance(actual, float):
        assert math.isclose(actual, saved, abs_tol=1e-11, rel_tol=1e-12), location
    else:
        assert actual == saved, location


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument(
        "--check", action="store_true", help="Verify the saved trace without writing it"
    )
    flags.add_argument(
        "--write", action="store_true", help="Replace the recorded trace"
    )
    args = parser.parse_args()
    result = run()
    if args.check:
        compare(result, json.loads(REPORT.read_text()))
        print("Verified checkpoint, trace and operation counts.")
    if args.write:
        REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for batch_name in ("primary", "alternatives"):
        for name, value in zip(
            result[batch_name]["programs"], result[batch_name]["y"], strict=True
        ):
            print(name, value)
    for side, measurement in result["measurements"].items():
        print("side", side, dict(measurement["dense"]["totals"]))


if __name__ == "__main__":
    main()
