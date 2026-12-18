"""Fresh inputs, corruptions, counterexamples and measurements on one checkpoint."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F

from src.quill_layer import Program, build_layer, catalog
from src.quill_layer.primitives import PairBank, ScalarBank, periodic_law

from .audit import Counts, all_columns, audit
from .cases import DT, SEED, TOL, check, inputs, keys, truth

OUT = Path(__file__).resolve().parents[2] / "results/quill_layer"


def save_model(model, path):
    torch.save(
        {
            "names": model.names,
            "pair_names": model.pair.names,
            "centers": model.pair.centers,
            "state_dict": model.state_dict(),
        },
        path,
    )


def reload_model(path):
    """Read only frozen tensors and metadata. No numerical construction."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    state = data["state_dict"]
    scalar = ScalarBank(
        *(state[f"scalar.{x}"] for x in ("slope", "shifts", "readout", "bias"))
    )
    pair = PairBank(
        data["pair_names"],
        data["centers"],
        *(
            state[f"pair.{x}"]
            for x in ("slope", "shifts", "directions", "square", "readout", "bias")
        ),
    )
    model = build_layer(banks=(scalar, pair))
    assert data["names"] == model.names
    model.load_state_dict(state, strict=True)
    return model.eval()


def storage(model):
    state = model.state_dict()
    unique = {
        v.untyped_storage().data_ptr(): v.untyped_storage().nbytes()
        for v in state.values()
    }
    return {
        "elements_per_buffer": {name: t.numel() for name, t in state.items()},
        "unique_storage_bytes": sum(unique.values()),
        "logical_elements_including_aliases": sum(t.numel() for t in state.values()),
    }


def noisy(cue, radius):
    # Exact tangent: the smallest possible cosine within this L2 ball.
    orthogonal = cue.roll(1, dims=0)
    return (1 - radius**2) * cue + radius * (1 - radius**2) ** 0.5 * orthogonal


def controls(model):
    cue = model.keys
    n, d = cue.shape
    assert torch.equal(cue @ cue.T, torch.eye(n, dtype=DT))
    expected = torch.eye(n, dtype=DT)
    assert torch.equal(model.reader(noisy(cue, 0.5999)), expected)
    assert not model.reader(noisy(cue, 0.6001)).any()
    assert not model.reader(0.2499 * cue).any()
    assert not model.reader(-cue).any()
    i, j = torch.triu_indices(n, n, offset=1)
    assert not model.reader((cue[i] + cue[j]) / 2).any()
    block = torch.arange(d)[:, None]
    for width in (6, 7):
        corruption = (torch.arange(d) - block) % d < width
        x = cue[:, None] * (1 - 2 * corruption.double())
        read = model.reader(x.flatten(0, 1))
        if width == 6:
            assert torch.equal(read, expected.repeat_interleave(d, 0))
        else:
            assert not read.any()
    rng = torch.Generator().manual_seed(SEED)
    unrelated = F.normalize(torch.randn(100_000, d, generator=rng, dtype=DT))
    hits = int(model.reader(unrelated).sum())
    assert hits == 0
    return {
        "keys": n,
        "dimension": d,
        "tangent_recovered_at_0.5999": n,
        "tangent_rejected_at_0.6001": n,
        "pairs_rejected": i.numel(),
        "six_sign_bursts_recovered": n * d,
        "seven_sign_bursts_rejected": n * d,
        "unrelated_hits_of_100000": hits,
    }


def same_operands(model):
    names = (
        "matmul",
        "solve",
        "inverse",
        "ordered_difference",
        "gaussian",
        "exponential_dot",
        "product_cauchy",
        "two_hop",
        "min_plus",
        "logdet",
    )
    a = torch.tensor(
        [[0.83, 0.21, 0.11], [0.02, 0.82, 0.14], [0.09, 0.04, 0.85]], dtype=DT
    )
    b = torch.tensor(
        [[0.3, 0.1, 0.4], [0.22, 0.07, 0.19], [0.08, 0.13, 0.33]], dtype=DT
    )
    data = tuple(
        t.repeat(len(names), 1, 1)
        for t in (a, b, torch.ones_like(a), torch.ones_like(b))
    )
    cue = keys(model, names)
    result = model(noisy(cue, 0.5999), *data)
    errors = check(result, truth(names, data))
    assert result[0].flatten(1).round(decimals=6).unique(dim=0).size(0) == len(names)
    # Replacing a key by another valid key silently selects that other program.
    swapped = model(cue.roll(1, 0), *data)
    for old, new in zip(result, swapped, strict=True):
        assert torch.equal(old.roll(1, 0), new)
    return {"names": names, "max_error": max(errors), "silent_replacements": len(names)}


def invalid(model):
    names = (
        "matmul",
        "matmul",
        "matmul",
        "matmul",
        "matmul",
        "matmul",
        "matmul",
        "matmul",
        "matmul",
        "solve",
        "solve",
        "absorption",
        "discounted",
        "apsp",
        "two_hop",
        "exponential_dot",
        "solve",
    )
    cue = keys(model, names)
    a, b, p, q = inputs(names, 4, SEED, sparse=False)
    mask = torch.ones_like(b)
    cue[0] = 0
    cue[1] *= 0.24
    cue[2, 0] = torch.nan
    cue[3] = (model.keys[0] + model.keys[1]) / 2
    a[4, 0, 0] = 1.000001
    b[5, 1, 0] = torch.inf
    p[6, 1, 0] = 0.5
    q[7, 1, 0] = 0.749
    mask[8, 1, 0] = 0.251
    a[9] = torch.eye(4).roll(1, 0)  # condition number one
    a[10, 0, 0] = 0.49
    b[11] = 0
    a[12] *= 0.99999
    a[13, 0, 0] = -0.1
    a[14, 0, 0] = -0.1
    a[15] = b[15] = 1
    # The one remaining good example must not be contaminated.
    y, s, ok = model(cue, a, b, p, q, mask)
    assert not ok[:-1].any() and not y[:-1].any() and not s[:-1].any()
    assert ok[-1] and s[-1].all()
    torch.testing.assert_close(
        y[-1], torch.linalg.solve(a[-1], b[-1]), atol=TOL, rtol=0
    )
    return len(names) - 1


def export_check(model, path):
    names = model.names
    n = 4
    data = inputs(names, n, SEED)
    mask = torch.ones_like(data[1])
    args = (model.keys, *data, mask)
    with Counts() as counter:
        output = model(*args)
    check(output, truth(names, data))
    program = torch.export.export(model, args)
    torch.export.save(program, path)
    restored = torch.export.load(path)
    summary = audit(restored)
    assert summary["sigmoid_scalars"] == counter.counts["sigmoid_scalars"]
    run = restored.module()
    peak = 0.0
    for i in range(1, 6):
        sequence = names[i:] + names[:i]
        cue = noisy(keys(model, sequence), 0.5999)
        data = inputs(sequence, n, SEED + 100 + i)
        a, b, p, q = data
        y, s = truth(sequence, data)
        mask = (torch.arange(y.numel()).view_as(y) + i) % 5 != 0
        args = (cue, a, b, p + 0.249, q - 0.249, mask.double() + 0.249)
        expected = torch.where(mask, y, 0), s & mask
        result = run(*args)
        peak = max(peak, *check(result, expected))
        for eager, captured in zip(model(*args), result, strict=True):
            assert torch.equal(eager, captured)
    bad = cue.clone()
    bad[::2] = torch.nan
    y, s, ok = run(bad, *args[1:])
    assert not y[::2].any() and not s[::2].any() and not ok[::2].any()
    assert ok[1::2].all()
    return dict(
        summary,
        n=n,
        batch=len(names),
        bytes=path.stat().st_size,
        fresh_cases=5 * len(names),
        max_error=peak,
        eager_ops=counter.counts,
    )


def sweep(model):
    explicit = all_columns(model)
    rows = []
    for n in (1, 2, 4, 7, 8, 16, 32):
        repeats = 4 if n < 32 else 2
        errors, difference = {}, 0.0
        for i in range(repeats):
            names = model.names
            data = inputs(names, n, SEED + n * 100 + i, sparse=bool(i % 2))
            args = (noisy(model.keys, 0.5999), *data)
            expected = truth(names, data)
            actual = model(*args)
            for name, err in zip(names, check(actual, expected), strict=True):
                errors[name] = max(err, errors.get(name, 0.0))
            other = explicit(*args)
            check(other, expected)
            difference = max(difference, (actual[0] - other[0]).abs().max().item())
        rows.append(
            {
                "n": n,
                "batches": repeats,
                "max_errors": errors,
                "max_vs_all_columns": difference,
            }
        )
        print(n, max(errors.values()), difference, flush=True)
    return rows


def ablations(model):
    names = model.names
    data = inputs(names, 6, SEED + 45, sparse=False)
    y, s = truth(names, data)
    result = {}
    for group in ("square", "pair_nonproduct", "reciprocal", "final_exp", "log_pivot"):
        copy = deepcopy(model)
        pair, scalar = copy.pair, copy.scalar
        if group == "square":
            pair.square.zero_()
        elif group == "pair_nonproduct":
            pair.readout[1:].zero_()
            pair.bias[1:].zero_()
        else:
            fields = ("exp", "failure_complement") if group == "final_exp" else (group,)
            for field in fields:
                j = scalar.names.index(field)
                scalar.readout[j].zero_()
                scalar.bias[j].zero_()
        out, support, ok = copy(model.keys, *data)
        err = (y - out).abs().flatten(1).amax(1)
        failed = (~ok) | (s != support).flatten(1).any(1) | (err > TOL)
        result[group] = [name for name, miss in zip(names, failed, strict=True) if miss]
    return result


def extension(model):
    additions = [
        Program("survival", pair="log_survival", finish="exp", check="nonnegative"),
        Program(
            "minimax",
            geometry="closure",
            pair="max",
            reduce="min",
            identity=0.0,
            check="nonnegative_a",
        ),
        Program("periodic", pair="periodic", finish="exp"),
    ]
    banks = (deepcopy(model.scalar), model.pair.append(periodic_law()))
    extended = build_layer(extra=additions, banks=banks)
    assert torch.equal(model.keys, extended.keys[: len(model.names)])
    assert torch.equal(model.pair.readout, extended.pair.readout[:-1])
    assert torch.equal(model.pair.directions, extended.pair.directions)
    errors = {}
    for n in (3, 8, 16):
        data = inputs(extended.names, n, SEED + 2600 + n)
        results = extended(extended.keys, *data)
        error = check(results, truth(extended.names, data))
        for name, value in zip(extended.names, error, strict=True):
            errors[name] = max(value, errors.get(name, 0.0))
    return {"names": extended.names, "max_errors": errors, **storage(extended)}


def challenge(model):
    # Every pivot equals .75. x_i doubles at each step after x_2, so x_n=1.
    ill_conditioned = []
    for n in (12, 24, 32, 40, 48, 52):
        a = 0.75 * (torch.eye(n, dtype=DT) - torch.ones(n, n, dtype=DT).tril(-1))
        for case in ("doubling", "cancellation"):
            if case == "doubling":
                b = torch.zeros(n, 1, dtype=DT)
                b[0, 0] = 0.75 * 2 ** (2 - n)
                exact_last = 1.0
            else:
                # Dyadic, moderate entries. The solution alternates +1/4, -1/4.
                b = torch.full((n, 1), 0.1875, dtype=DT)
                b[1::2] = -0.375
                exact_last = -0.25
            y, _, ok = model(keys(model, ["solve"]), a[None], b[None])
            ill_conditioned.append(
                {
                    "n": n,
                    "case": case,
                    "accepted": ok.item(),
                    "last": y[0, -1, 0].item(),
                    "expected": exact_last,
                    "cond": torch.linalg.cond(a).item(),
                    "residual": (a @ y[0] - b).abs().max().item(),
                }
            )
    names = ("solve", "matmul", "gaussian")
    a, b, p, q = inputs(names, 7, SEED, sparse=False)
    clean = truth(names, (a, b, p, q))[0]
    data = a + 1e-5, b - 1e-5, p, q
    actual = model(noisy(keys(model, names), 0.59), *data)
    errors = check(actual, truth(names, data))
    drift = (actual[0] - clean).abs().flatten(1).amax(1).tolist()
    return {
        "ill_conditioned": ill_conditioned,
        "perturbed_names": names,
        "max_error_vs_perturbed": errors,
        "max_change_vs_clean": drift,
    }


class _Schedule(torch.nn.Module):
    """Static method choice when tracing an optional path."""

    def __init__(self, model, method):
        super().__init__()
        self.model = model
        self.method = method

    def forward(self, cue, a, b, a_support, b_support, mask):
        return getattr(self.model, self.method)(cue, a, b, a_support, b_support, mask)


def schedules(model):
    """Admit each supported cue under noise, reject others in the same call."""
    products = {p.name for p in catalog() if p.geometry == "product"}
    assert set(model.names) == {p.name for p in catalog()}
    # The pivot fast path bypasses the identity product readout.
    j = model.pair.names.index("product")
    assert model.pair.bias[j] == 0 and model.pair.readout[j, -1] == 1
    assert not model.pair.readout[j, :-1].any()
    result = {}
    for method in ("products", "pivots", "compact"):
        path = _Schedule(model, method)
        selected = torch.tensor(
            [
                method == "compact" or (p in products) == (method == "products")
                for p in model.names
            ]
        )
        report = {"names": [p for i, p in enumerate(model.names) if selected[i]]}
        worst = 0.0
        for n in (1, 4, 13):
            a, b, p, q = inputs(model.names, n, SEED + 300 + n)
            mask = torch.arange(b.numel()).reshape_as(b) % 3 != 0
            args = (
                noisy(model.keys, 0.5999),
                a,
                b,
                p - 0.249,
                q + 0.249,
                mask.double() - 0.249,
            )
            y, s = truth(model.names, (a, b, p, q))
            expected = torch.where(mask, y, 0), mask & s
            mixed = model(*args)
            check(mixed, expected)
            out = path(*args)
            check(tuple(x[selected] for x in out), tuple(x[selected] for x in expected))
            assert all(not x[~selected].any() for x in out)
            worst = max(
                worst, (out[0][selected] - mixed[0][selected]).abs().max().item()
            )
            if n == 4:
                graph = torch.export.export(path, args)
                report["audit_at_4"] = audit(graph)
                assert all(
                    torch.equal(v, w)
                    for v, w in zip(out, graph.module()(*args), strict=True)
                )
            bad = list(args)
            bad[0] = noisy(model.keys, 0.6001)
            assert all(not x.any() for x in path(*bad))
        report["worst_vs_mixed"] = worst
        result[method] = report
    return result


def work(model):
    """Compare the same cue on each path, without CPU timing instrumentation."""
    rows = []
    for n in (4, 8, 16, 32, 64):
        counts = {}
        for mode, name in (
            ("mixed", "matmul"),
            ("products", "matmul"),
            ("pivots", "solve"),
        ):
            data = inputs((name,), n, SEED + n, sparse=False)
            args = (keys(model, [name]), *data)
            path = model if mode == "mixed" else getattr(model, mode)
            with Counts() as recorder:
                output = path(*args)
            check(output, truth((name,), data))
            counts[mode] = recorder.counts
        rows.append(dict(n=n, **counts))
    return rows


def extra_timings(model):
    """Cost of the optional reduced-input graph on the unextended bank."""
    from .benchmark import CROSS, timed

    rows = []
    for n, names in ((8, CROSS), (32, CROSS), (128, ("matmul",))):
        data = inputs(names, n, SEED + 600 + n, sparse=False)
        args = (keys(model, names), *data)
        expected = truth(names, data)
        row = {"n": n, "names": names}
        paths = [("mixed", model), ("compact", model.compact)]
        if n == 128:
            paths = [("mixed", model), ("products", model.products)]
        for label, path in paths:
            out, info = timed(path, args, repeats=3)
            row[label] = dict(**info, error=max(check(out, expected)))
        rows.append(row)
    return rows


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "layer.pt"
    source = build_layer()
    save_model(source, path)
    model = reload_model(path)
    report = {
        "torch": torch.__version__,
        "seed": SEED,
        "threads": torch.get_num_threads(),
        "names": model.names,
        "checkpoint_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "storage": storage(model),
        "controls": controls(model),
        "fixed_operands": same_operands(model),
        "invalid_rejected": invalid(model),
        "capture": export_check(model, OUT / "layer4.pt2"),
        "sweep": sweep(model),
        "ablation_failures": ablations(model),
        "extensions": extension(model),
        "challenges": challenge(model),
        "schedules": schedules(model),
        "work": work(model),
        "extra_timings": extra_timings(model),
    }
    for name, state in model.state_dict().items():
        assert torch.equal(state, source.state_dict()[name])
    (OUT / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
