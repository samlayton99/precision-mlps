"""Reproduce the shared profile and correlated path experiments on one CPU thread.

The construction oracle integrates the bivariate normal density at the two
thresholds over correlation. Its derivative identity follows by integrating
∂ρ φρ = ∂x∂y φρ on the lower rectangle. The validation oracle conditions
on one of the variables instead. Neither integral enters the exported model.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from scipy.integrate import quad
from scipy.linalg import lstsq
from scipy.special import ndtr

from experiments.expJ12_adaptive_polynomial_qi.compiler import polynomial_profiles
from src.quill_layer import Program, build_layer
from src.quill_layer.primitives import build_banks, periodic_law
from src.quill_ops.compiler import box_points

from .cases import SEED, check, inputs, keys, truth

OUT = Path(__file__).resolve().parents[2] / "results/quill_layer"
_OTHER = ("solve", "apsp", "two_hop", "matmul", "logdet")
_RHO, _W = (0.25 * x for x in np.polynomial.legendre.leggauss(32))
_RHO += 0.25


def correlated(points):
    """Log probability that a path with two correlated thresholds fails."""
    x, y = points.T
    a, b = x[:, None], y[:, None]
    v = 1 - _RHO**2
    pdf = np.exp(-0.5 * (a * a - 2 * _RHO * a * b + b * b) / v) / (
        2 * np.pi * np.sqrt(v)
    )
    probability = ndtr(x) * ndtr(y) + pdf @ _W
    return np.log1p(-0.2 * probability)


def conditional_probability(x, y):
    def integrand(t):
        return (
            np.exp(-0.5 * t * t)
            * ndtr((y - 0.5 * t) / np.sqrt(0.75))
            / np.sqrt(2 * np.pi)
        )

    return quad(integrand, -np.inf, x, epsabs=1e-14, epsrel=2e-14)[0]


def correlated_model():
    scalar, pair = build_banks()
    return build_layer(
        extra=[Program("correlated", pair="correlated", finish="failure_complement")],
        banks=(scalar, pair.append_radon("correlated", correlated)),
    )


def mixed_case(model):
    """Signed threshold coordinates with absent paths and stored zeros."""
    n = 5
    names = ("correlated", *_OTHER)
    a, b, p, q = inputs(("matmul", *_OTHER), n, SEED + 523)
    rng = torch.Generator().manual_seed(SEED + 524)
    a[0].uniform_(-1, 1, generator=rng)
    b[0].uniform_(-1, 1, generator=rng)
    p[0].fill_(1)
    q[0].fill_(1)
    a[0, 0, :3] = torch.tensor([-1.0, 0.0, 1.0])
    b[0, :3, 0] = torch.tensor([1.0, 0.0, -1.0])
    p[0, 0, -1], p[0, -1], q[0, 2, 1] = 0, 0, 0
    active = p[0, :, :, None].bool() & q[0, None, :, :].bool()
    probability = torch.zeros_like(active, dtype=a.dtype)
    for i, k, j in active.nonzero().tolist():
        probability[i, k, j] = conditional_probability(
            float(a[0, i, k]), float(b[0, k, j])
        )
    direct = 1 - (1 - 0.2 * probability).prod(1)
    y, support = truth(_OTHER, (a[1:], b[1:], p[1:], q[1:]))
    expected = (torch.cat((direct[None], y)), torch.cat((active.any(1)[None], support)))
    return (keys(model, names), a, b, p, q), expected


def _maxerr(x, y):
    return float((x - y).abs().max())


def _columns(bank, args):
    count = len(bank.names)
    w = torch.cat((torch.eye(count), torch.zeros(1, count))).double()
    fields = tuple(t.expand(len(w), *t.shape) for t in args)
    selected = bank.select(*fields, w)
    late = torch.where(w.bool()[:, None, None, :], bank(*fields), 0.0).sum(-1)
    error = _maxerr(selected, late)
    assert error < 1e-11
    return error


def _targets(x):
    t = 1 + 0.5 * x
    return torch.stack((t.reciprocal(), x.exp(), -torch.expm1(x), t.log()), -1)


def _profile_report(centers):
    scalar, pair = build_banks(centers=centers)
    p = pair.append(periodic_law())
    t = torch.from_numpy(box_points(1, power=13, seed=5241)).flatten()
    x, y = torch.from_numpy(box_points(2, power=13, seed=5242)).T
    u, v = 1 + 0.5 * x, 1 + 0.5 * y
    m = (u + v) / 2
    ref = torch.stack(
        (
            x * y,
            torch.log1p(-0.2 * x * y),
            -torch.log1p(0.16 * (x - y) ** 2),
            -0.2 * (x - y) ** 2,
            0.5 * (u * (u / m).log() + v * (v / m).log()),
            -0.2 * (torch.pi / 2 * (x - y)).sin() ** 2,
        ),
        -1,
    )
    errors = {}
    for bank, actual, target in ((scalar, scalar(t), _targets(t)), (p, p(x, y), ref)):
        errors.update(zip(bank.names, (actual - target).abs().amax(0).tolist()))
    assert max(errors.values()) < 1e-10
    return {
        "centers": len(scalar.shifts),
        "scalar_samples": len(t),
        "pair_samples": len(x),
        "max_abs": errors,
        "scalar_selection_vs_late": _columns(scalar, (t[:63].view(7, 9),)),
        "pair_selection_vs_late": _columns(p, (x[:11, None], y[None, :13])),
        "installed_state_bytes": sum(
            t.nbytes for b in (scalar, pair) for t in b.state_dict().values()
        ),
        "periodic_extra_bytes": p.readout[-1].nbytes + p.bias[-1].nbytes,
    }


def _nodes(dim, degree):
    """Capture the exact construction labels, excluding validation points."""
    rows = []

    def capture(z):
        rows.append(z)
        return np.zeros((len(z), 1))

    polynomial_profiles(
        capture, dim, degree, coordinate_matrix=np.eye(dim) / np.sqrt(dim)
    )
    return torch.from_numpy(np.concatenate(rows))


def _plain_fit(train, test, features, target):
    """Direct tanh-equivalent sigmoid readout fit including an intercept."""
    design = features(train)
    x = torch.cat((design, design.new_ones(len(train), 1)), 1)
    y = target(train)
    fit, _, rank, _ = lstsq(x.numpy(), y.numpy(), cond=1e-14, lapack_driver="gelsd")
    coeff = torch.from_numpy(fit)
    error = features(test) @ coeff[:-1] + coeff[-1] - target(test)
    return coeff, {
        "labels": len(train),
        "features": design.size(1),
        "rank": int(rank),
        "train_max_abs": _maxerr(x @ coeff, y),
        "test_max_abs": float(error.abs().max()),
    }


def _radon_slice(pair):
    h = pair.shifts.numel()
    return slice(4 * h, -h - 1)


def _fit_controls(model, args, expected):
    """Same features and nodes, then extra samples on the actual deployment box."""
    scalar, pair = model.scalar, model.pair

    def gaussian_phi(z):
        return pair._features(z @ pair.directions[2:].T).flatten(1)

    def gaussian_target(z):
        return torch.from_numpy(correlated(z.numpy()))

    report = {}
    for dim, degree, features, fn, deployed in (
        (
            1,
            28,
            lambda z: scalar._features(z[:, 0]),
            lambda z: _targets(z[:, 0]),
            lambda z: scalar(z[:, 0]),
        ),
        (2, 24, gaussian_phi, gaussian_target, lambda z: pair(*z.T)[:, -1]),
    ):
        test = torch.from_numpy(box_points(dim, power=12, seed=511 + dim))
        train = _nodes(dim, degree)
        more = torch.from_numpy(
            box_points(dim, power=8 if dim == 1 else 11, seed=993 + dim)
        )
        stats = {
            "test_points": len(test),
            "qi_test_max_abs": _maxerr(deployed(test), fn(test)),
        }
        for label, data in (("same_nodes", train), ("more_box_labels", more)):
            coeff, metrics = _plain_fit(data, test, features, fn)
            if dim == 2:
                direct = deepcopy(model)
                direct.pair.readout[-1, _radon_slice(pair)] = coeff[:-1]
                direct.pair.bias[-1] = coeff[-1]
                values, support, ok = direct(*args)
                assert ok.all() and torch.equal(support, expected[1])
                metrics["correlated_result_max_abs"] = _maxerr(
                    values[0], expected[0][0]
                )
            stats[label] = metrics
        report["scalar_outputs" if dim == 1 else "correlated"] = stats
    return report


def _cost(base, expanded, n):
    names = _OTHER
    data = inputs(names, n, SEED + 540 + n)
    args = (keys(base, names), *data)
    assert torch.equal(keys(expanded, names), args[0])
    expected = truth(names, data)
    runs = (
        ("base", base),
        ("expanded", expanded),
        ("expanded_compact", expanded.compact),
    )
    for _, model in runs:
        check(model(*args), expected)
    times = {name: [] for name, _ in runs}
    for i in range(9):
        k = i % len(runs)
        for name, model in runs[k:] + runs[:k]:
            start = perf_counter()
            model(*args)
            times[name].append(1000 * (perf_counter() - start))
    return {
        "n": n,
        "batch": names,
        "median_ms": {k: median(v) for k, v in times.items()},
        "samples_ms": times,
    }


def _preserved(base, expanded):
    assert base.names == expanded.names[:-1]
    assert torch.equal(base.keys, expanded.keys[:-1])
    # One extra pair selector between the original pair and scalar selectors.
    j = -len(base.scalar.names)
    installed = expanded.controls[:-1]
    assert not installed[:, j - 1].any()
    assert torch.equal(
        base.controls, torch.cat((installed[:, : j - 1], installed[:, j:]), 1)
    )
    for k, value in base.scalar.state_dict().items():
        assert torch.equal(value, expanded.scalar.state_dict()[k])
    assert torch.equal(base.pair.square, expanded.pair.square)
    assert torch.equal(base.pair.directions, expanded.pair.directions[:2])
    assert torch.equal(base.pair.bias, expanded.pair.bias[:-1])
    weights = expanded.pair.readout[:-1]
    extra = _radon_slice(expanded.pair)
    assert not weights[:, extra].any()
    retained = torch.cat((weights[:, : extra.start], weights[:, extra.stop :]), dim=1)
    assert torch.equal(base.pair.readout, retained)
    data = inputs(base.names, 4, SEED + 523)
    reference = truth(base.names, data)
    args = (base.keys, *data)
    before = base(*args)
    check(before, reference)
    changes = {}
    for name, fn in (("mixed", expanded), ("compact", expanded.compact)):
        result = fn(*args)
        check(result, reference)
        changes[name] = _maxerr(before[0], result[0])
    return {"original_programs": len(base.names), "n": 4, "max_change": changes}


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    model = correlated_model()
    args, expected = mixed_case(model)
    errors = check(model(*args), expected)
    path = OUT / "correlated.pt2"
    torch.export.save(torch.export.export(model, args), path)
    restored = torch.export.load(path).module()
    exported_errors = check(restored(*args), expected)
    shorter, mask, status = model.compact(*args)
    assert not status[0] and not mask[0].any() and not shorter[0].any()
    check((shorter[1:], mask[1:], status[1:]), tuple(v[1:] for v in expected))
    removed = deepcopy(model)
    removed.pair.readout[-1].zero_()
    removed.pair.bias[-1].zero_()
    blank, support, ok = removed(*args)
    assert ok.all() and torch.equal(support, expected[1])
    assert _maxerr(blank[1:], expected[0][1:]) < 1e-9
    points = torch.from_numpy(box_points(2, power=7, seed=345))
    independent = torch.tensor(
        [conditional_probability(*row) for row in points.tolist()], dtype=torch.double
    )
    exact = torch.log1p(-0.2 * independent)
    base = build_layer()
    report = {
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "primary_profiles": _profile_report(32),
        "full_qi_profiles": _profile_report(None),
        "direct_fit_controls": _fit_controls(model, args, expected),
        "general_law": {
            "artifact": str(path.name),
            "artifact_bytes": path.stat().st_size,
            "program_names": model.names,
            "n": args[1].shape[1],
            "batch": ("correlated", *_OTHER),
            "max_abs": errors,
            "exported_max_abs": exported_errors,
            "compact_accepted": status.tolist(),
            "append_checks": _preserved(base, model),
            "independent_points": len(points),
            "quadrature_max_abs": _maxerr(
                torch.from_numpy(correlated(points.numpy())), exact
            ),
            "profile_max_abs": _maxerr(model.pair(*points.T)[:, -1], exact),
            "zeroed_row_max_abs": _maxerr(blank[0], expected[0][0]),
            "pair_selection_vs_late": _columns(
                model.pair, (points[:11, :1], points[:13, 1][None])
            ),
            "state_bytes": {
                k: sum(t.nbytes for t in m.state_dict().values())
                for k, m in (("base", base), ("expanded", model))
            },
            "unrelated_batch_cost": [_cost(base, model, n) for n in (5, 12)],
        },
    }
    assert report["general_law"]["zeroed_row_max_abs"] > 0.05
    (OUT / "primitives.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
