"""The primitive bank implements bounded laws, including in a mixed batch."""

import numpy as np
import pytest
import torch

from experiments.quill_layer.cases import check, inputs, keys, truth
from experiments.quill_layer.primitives import correlated_model, mixed_case
from src.quill_layer import build_layer
from src.quill_layer.primitives import PairLaw, build_banks, periodic_law
from src.quill_ops.compiler import box_points


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def extended():
    return correlated_model()


def close(actual, expected, atol=1e-11):
    torch.testing.assert_close(actual, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("centers", [32, None])
def test_values_and_gradients_including_box_corners(centers):
    scalar, pair = build_banks(centers=centers)
    x, y = torch.from_numpy(box_points(2, power=10, seed=13)).T.requires_grad_()
    t = 1 + 0.5 * x
    scalar_truth = torch.stack((1 / t, x.exp(), -x.expm1(), t.log()), -1)
    v = 1 + 0.5 * y
    m = (t + v) / 2
    pair_truth = torch.stack(
        (
            x * y,
            (1 - 0.2 * x * y).log(),
            -(1 + 0.16 * (x - y).square()).log(),
            -0.2 * (x - y).square(),
            (t * (t / m).log() + v * (v / m).log()) / 2,
        ),
        -1,
    )
    close(pair.product(x, y), x * y)
    for predicted, target, args in (
        (scalar(x), scalar_truth, (x,)),
        (pair(x, y), pair_truth, (x, y)),
    ):
        close(predicted, target)
        # Compare input derivatives as well as values at independent samples.
        for column in (predicted - target).unbind(-1):
            derivatives = torch.autograd.grad(column.sum(), args, retain_graph=True)
            assert all(d.abs().max() < 1e-9 for d in derivatives)


def test_selection_is_a_reordered_linear_map(extended):
    rng = torch.Generator().manual_seed(955)
    for bank, shapes in (
        (extended.scalar, ((8, 4),)),
        (extended.pair, ((8, 4, 1), (8, 1, 7))),
    ):
        args = tuple(torch.rand(s, generator=rng, dtype=torch.double) for s in shapes)
        columns = bank(*args)
        n = len(bank.names)
        # Include silence and a linear combination. Only the one-hot and
        # silent cases occur in the deployment graph.
        w = torch.eye(8, n, dtype=torch.double)
        w[-1] = torch.linspace(-0.2, 0.2, n)
        late = (columns * w.view(8, *([1] * (columns.ndim - 2)), n)).sum(-1)
        close(bank.select(*args, w), late)
        assert not late[-2].any()


def test_append_reuses_features_and_rejects_bad_profiles():
    _, original = build_banks()
    extra = original.append(periodic_law())
    x, y = torch.from_numpy(box_points(2, power=10, seed=616)).T
    assert extra.names[:-1] == original.names
    assert torch.equal(extra.readout[:-1], original.readout)
    assert torch.equal(extra.shifts, original.shifts)
    assert torch.equal(extra.directions, original.directions)
    close(extra(x, y)[:, :-1], original(x, y))
    close(extra(x, y)[:, -1], -0.2 * (torch.pi / 2 * (x - y)).sin().square())
    with pytest.raises(ValueError, match="new nonempty"):
        extra.append(periodic_law())
    with pytest.raises(ValueError, match="Sampled error"):
        original.append(PairLaw("too_fast", x=lambda t: np.sin(500 * t)))
    with pytest.raises(ValueError, match="Sampled error"):
        original.append_radon("too_fast", lambda z: np.sin(500 * z[:, 0]))
    with pytest.raises(ValueError, match="tolerance"):
        build_banks(centers=8)
    # No call can mutate the offline cache or an earlier installation.
    extra.square.zero_()
    assert torch.equal(original.square, build_banks()[1].square)
    close(extra.product(x, y), torch.zeros_like(x))


def test_second_arbitrary_law_keeps_radon_geometry(extended):
    old = extended.pair
    new = old.append_radon("curved", lambda z: np.sin(z[:, 0] * (1 + 0.4 * z[:, 1])))
    assert torch.equal(new.directions, old.directions)
    assert torch.equal(new.readout[:-1], old.readout)
    u, v = torch.from_numpy(box_points(2, power=9, seed=337)).T
    close(new(u, v)[:, -1], torch.sin(u * (1 + 0.4 * v)))
    # A regular profile can be added before or after Radon extensions.
    latest = new.append(periodic_law())
    flags = latest.supported(torch.eye(len(latest.names), dtype=torch.double))
    assert flags.tolist() == [True] * 5 + [False, False, True]
    close(latest(u, v)[:, -1], -0.2 * (torch.pi / 2 * (u - v)).sin().square())


def test_preserves_all_addresses_and_mixed_results(extended):
    base = build_layer()
    assert extended.names[:-1] == base.names
    assert torch.equal(extended.keys[:-1], base.keys)
    assert torch.equal(extended.pair.square, base.pair.square)
    assert torch.equal(extended.pair.bias[:-1], base.pair.bias)
    assert torch.equal(extended.scalar.readout, base.scalar.readout)
    h = len(base.pair.shifts)
    before = extended.pair.readout[:-1]
    padded = torch.cat((before[:, : 4 * h], before[:, -h - 1 :]), dim=1)
    assert torch.equal(padded, base.pair.readout)
    assert not before[:, 4 * h : -h - 1].any()
    data = inputs(base.names, 4, 136)
    args = (base.keys, *data)
    reference = truth(base.names, data)
    check(base(*args), reference)
    check(extended(*args), reference)
    check(extended.compact(*args), reference)


def test_correlated_law_mixed_with_pivots_and_rejection(extended):
    args, expected = mixed_case(extended)
    check(extended(*args), expected)
    # The compact entry point must reject the missing 2D law even when
    # ordinary graph and solve requests in the same batch succeed.
    y, mask, valid = extended.compact(*args)
    assert not valid[0] and not y[0].any() and not mask[0].any()
    check((y[1:], mask[1:], valid[1:]), tuple(v[1:] for v in expected))
    # For 7 fully present paths at thresholds (1,1), the final sum < -1.
    # The repeated failure-complement profile is only valid on [-1,1].
    ones = torch.ones(1, 7, 7, dtype=torch.double)
    y, mask, valid = extended(keys(extended, ("correlated",)), ones, ones)
    assert not valid.any() and not y.any() and not mask.any()
