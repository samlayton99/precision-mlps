"""Analytic checks for the mixed, fixed-law pivot layer."""

import pytest
import torch

from src.quill_layer import PivotLayer, Program, build_layer, catalog

DT = torch.float64


def fp(values):
    return torch.tensor(values, dtype=DT)


def cues(layer, *names):
    return layer.keys[[layer.names.index(name) for name in names]]


def close(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=2e-11)


@pytest.fixture(scope="module")
def layer():
    return build_layer()


def test_mixed_rectangular_internal_and_external_rows(layer):
    cue = cues(layer, "matmul", "solve", "apsp", "two_hop", "min_plus", "inverse")
    a = fp([[0.75, 0.125], [0.25, 0.875]])
    b = fp([[0.4], [0.7]])
    inv = fp([[0.875, -0.125], [-0.25, 0.75]]) / 0.625
    expected = torch.stack(
        [
            a @ b,
            inv @ b,
            fp([[0], [0.25]]),
            1.0 - (1.0 - 0.2 * a * b.T).prod(1, keepdim=True),
            (a + b.T).amin(1, keepdim=True),
            inv[:, :1],
        ]
    )
    # The tangent to a radius-r perturbation ball has cosine sqrt(1-r²).
    r = 0.599
    noisy = (1 - r * r) * cue + r * (1 - r * r) ** 0.5 * cue.roll(1, dims=0)
    args = (a.expand(len(cue), -1, -1), b.expand(len(cue), -1, -1))
    out, support, ok = layer(noisy, *args)
    assert ok.all() and support.all()
    close(out, expected)
    assert torch.equal(out, layer(cue, *args)[0])


def test_empty_present_zero_and_masked_ordered_fold(layer):
    # Terms for i=0,j=0 occur at indices 1,2,3. The first value is a
    # supported zero, so the answer is 0 - 0.2 - 0.3, not 0.2 - 0.3.
    a = torch.full((3, 4, 4), float("nan"), dtype=DT)
    a[:, 0, 1:] = fp([0, 0.2, 0.3])
    b = torch.ones(3, 4, 2, dtype=DT)
    pa = torch.isfinite(a).to(DT) - 0.125
    pb = torch.ones_like(b) + 0.25
    mask = torch.ones_like(b)
    mask[:, 0, 1] = 0.25
    out, support, ok = layer(
        cues(layer, "ordered_difference", "matmul", "gaussian"), a, b, pa, pb, mask
    )
    assert ok.all() and support[:, 0, 0].all() and support.sum() == 3
    close(out[:, 0, 0], fp([-0.5, 0.5, torch.exp(fp(-0.2 * (1 + 0.8**2 + 0.7**2)))]))
    assert (out[~support] == 0).all()


def test_sparse_closure_zero_edges_and_cycles(layer):
    inf = float("inf")
    # An edge of length zero is visible to all closures. No route leaves 3.
    a = fp(
        [
            [inf, 0, 0.7, inf],
            [inf, inf, 0.3, inf],
            [inf, 0.2, inf, 0.6],
            [inf, inf, inf, inf],
        ]
    )
    cue = cues(layer, "apsp", "widest", "reachability", "reliable")
    batch = a.expand(len(cue), -1, -1)
    out, support, ok = layer(cue, batch, torch.zeros_like(batch), batch.isfinite())
    assert ok.all()
    wanted = fp(
        [
            [1, 1, 1, 1],
            [0, 1, 1, 1],
            [0, 1, 1, 1],
            [0, 0, 0, 1],
        ]
    )
    assert torch.equal(support, wanted.bool().expand_as(support))
    close(
        out[0], fp([[0, 0, 0.3, 0.9], [0, 0, 0.3, 0.9], [0, 0.2, 0, 0.6], [0, 0, 0, 0]])
    )
    close(out[1, 0], fp([1, 0.2, 0.7, 0.6]))
    close(out[2], wanted)
    close(out[3, 0], fp([1, 0.14, 0.7, 0.42]))


def test_terminal_kernel_paths_and_absent_terminals(layer):
    # 0 -> 1 -> 2 beats the 0 -> 2 edge. The middle terminal is cheaper
    # for the second column. The third column is unreachable.
    a = fp([[0, 0.25, 0.8], [0, 0, 0.2], [0, 0, 0]])[None]
    b = fp([[0, 0, 0], [0, 0.1, 0], [0.05, 0.2, 0]])[None]
    cue = cues(layer, "terminal_kernel")
    out, support, ok = layer(cue, a, b, a > 0, b > 0)
    assert ok.all()
    assert support[:, :, :2].all() and not support[:, :, 2].any()
    close(out[0, :, :2], torch.exp(-fp([[0.5, 0.35], [0.25, 0.1], [0.05, 0.2]])))
    b[0, 2, 0] = 1.0
    out, support, ok = layer(cue, a, b, a > 0, b > 0)
    assert not ok.any() and not out.any() and not support.any()


@pytest.mark.parametrize("n", [1, 5, 13])
def test_pivot_trace_matches_solve_logdet_and_packed_lu(layer, n):
    g = torch.Generator().manual_seed(140 + n)
    eye = torch.eye(n, dtype=DT)
    a = 0.82 * eye + (torch.rand(n, n, generator=g, dtype=DT) - 0.5) * 0.25 / n
    b = torch.rand(n, n, generator=g, dtype=DT) - 0.5
    cue = cues(layer, "solve", "transpose_solve", "logdet", "lu", "inverse")
    out, support, ok = layer(cue, a.expand(5, -1, -1), b.expand(5, -1, -1))
    assert ok.all() and support[[0, 1, 3, 4]].all()
    close(a @ out[0], b)
    close(a.T @ out[1], b)
    close(out[2, 0, 0], torch.linalg.slogdet(a).logabsdet)
    assert support[2].sum() == 1
    close((torch.tril(out[3], -1) + eye) @ torch.triu(out[3]), a)
    close(a @ out[4], eye)


def test_graph_systems_and_contracts(layer):
    q = fp([[0.1, 0.2], [0.1, 0.1]])
    exits = fp([[0.7, 0], [0.3, 0.5]])
    fundamental = fp([[0.9, 0.2], [0.1, 0.9]]) / 0.79
    p = fp([[0.5, 0.5], [0.25, 0.75]])
    cue = cues(
        layer, "absorption", "expected_time", "discounted", "absorption", "discounted"
    )
    a = torch.stack([q, q, p, q, q])
    b = torch.stack([exits, exits, exits, exits * 0.95, exits])
    out, support, ok = layer(cue, a, b)
    assert ok.tolist() == [True, True, True, False, False]
    assert not support[~ok].any() and not out[~ok].any()
    close(out[0], fundamental @ exits)
    close(out[1], fundamental @ torch.ones_like(exits))
    close((torch.eye(2) - 0.4 * p) @ out[2], exits)


def test_row_local_rejection_and_pivot_bounds(layer):
    cue = cues(layer, "solve").repeat(13, 1)
    a = torch.eye(2, dtype=DT).repeat(len(cue), 1, 1)
    b = torch.ones_like(a)
    cue[0] = 0.0
    cue[1] = -cue[1]
    cue[2] = (cue[2] + layer.keys[0]) / 2
    cue[3, 0] = float("nan")
    b[4, 0, 0] = float("inf")
    a[5, 0, 1] = 1.01
    a[6] = a[6].flip(0)
    a[7, 0, 0] = 0.499
    a[8] = fp([[1, 0.9], [-0.9, 1]])  # second pivot above 1.5
    pa, pb, mask = torch.ones_like(a), torch.ones_like(b), torch.ones_like(b)
    pa[9, 1, 1] = 0.6
    mask[10, 1, 1] = 0.4
    a[11] = fp([[0.5, 0.5], [-0.5, 1]])  # both pivot endpoints
    out, support, ok = layer(cue, a, b, pa, pb, mask)
    assert ok.tolist() == [False] * 11 + [True, True]
    assert not support[~ok].any() and not out[~ok].any()
    close(a[ok] @ out[ok], b[ok])


def test_no_cross_example_gradients_and_local_solve_derivative(layer):
    cue = cues(layer, "solve", "matmul")
    a = fp([[0.8, 0.1], [-0.2, 0.75]]).repeat(2, 1, 1)
    b = fp([[-0.2], [0.3]]).repeat(2, 1, 1).requires_grad_()
    out, _, ok = layer(cue, a, b)
    assert ok.all()
    out[0].sum().backward()
    close(a[0].T @ b.grad[0], torch.ones_like(b[0]))
    assert not b.grad[1].any()


def test_program_installation_validation(layer):
    with pytest.raises(ValueError, match="uniquely"):
        build_layer(extra=[Program("solve")])
    with pytest.raises(ValueError, match="requires product"):
        PivotLayer([Program("bad", "min", geometry="solve")], layer.scalar, layer.pair)
    with pytest.raises(ValueError, match="Unknown"):
        build_layer(extra=[Program("bad", "unknown")])
    from src.quill_layer.primitives import PairLaw

    with pytest.raises(ValueError, match="reserved"):
        build_layer(
            banks=(layer.scalar, layer.pair.append(PairLaw("add", x=lambda x: x)))
        )
    extra = Program("bottleneck", "max", "min", geometry="closure", identity=0.0)
    extended = build_layer(extra=[extra])
    assert torch.equal(extended.keys[:-1], layer.keys)
    assert extended.names[:-1] == tuple(p.name for p in catalog())
    a = fp([[0, 0.4, 0.9], [0, 0, 0.3], [0, 0, 0]])[None]
    out, support, ok = extended(extended.keys[-1:], a, a, a > 0)
    assert ok.all() and support[0, 0, 2] and out[0, 0, 2] == 0.4


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
def test_integer_support_extremes(layer, dtype):
    a = torch.ones(3, 1, 1, dtype=DT)
    flags = torch.tensor([0, 1, torch.iinfo(dtype).min], dtype=dtype).reshape_as(a)
    _, present, ok = layer(cues(layer, "matmul").repeat(3, 1), a, a, flags)
    assert ok.tolist() == [True, True, False]
    assert present.flatten().tolist() == [False, True, False]


def test_power_of_two_boundaries_and_inactive_gates(layer):
    from src.quill_layer.layer import _expand_small, _undo_expansion

    e = fp([4, 8, 16, 32, 64, 124])
    points = 2.0 ** (-e)
    neighbors = torch.cat(
        [
            points,
            torch.nextafter(points, torch.ones_like(points)),
            torch.nextafter(points, torch.zeros_like(points)),
        ]
    )
    y = torch.cat([neighbors, -neighbors, fp([0])]).reshape(1, 1, -1).repeat(2, 1, 1)
    expanded, shifts = _expand_small(y, torch.tensor([True, False])[:, None, None])
    assert torch.equal(expanded[1], y[1])
    assert (expanded[0, 0, :-1].abs() >= 1 / 16).all()
    assert expanded.abs().amax() <= 1
    assert torch.equal(_undo_expansion(expanded, shifts), y)

    # With a 1x1 identity the pivot row is rhs/4 and all gates are visible.
    a = torch.ones(2, 1, 1, dtype=DT)
    out, _, ok = layer(cues(layer, "solve", "matmul"), a, y * 4)
    assert ok.all()
    torch.testing.assert_close(out[0], y[0] * 4, rtol=1e-10, atol=0)
    close(out[1], y[1] * 4)


def test_small_rhs_over_many_scales_and_independent_banded_system(layer):
    g = torch.Generator().manual_seed(317)
    n = 24
    a = 0.88 * torch.eye(n, dtype=DT)
    a = a + 0.06 * torch.randn(12, n, n, generator=g, dtype=DT) / n
    b = torch.randn(12, n, 2, generator=g, dtype=DT)
    b /= b.abs().amax((1, 2), keepdim=True)
    b *= (2.0 ** (-8 * torch.arange(12, dtype=DT)))[:, None, None]
    out, _, ok = layer(cues(layer, "solve").repeat(12, 1), a, b)
    assert ok.all()
    ref = torch.linalg.solve(a, b)
    relative = (out - ref).abs().amax((1, 2)) / ref.abs().amax((1, 2))
    assert relative.max() < 1e-10

    n = 40
    a = 0.85 * torch.eye(n, dtype=DT)
    a += 0.95 * torch.diag(torch.ones(n - 1, dtype=DT), diagonal=-1)
    a -= 0.55 * torch.diag(torch.ones(n - 2, dtype=DT), diagonal=-2)
    b = torch.zeros(n, 1, dtype=DT)
    b[0] = 1e-8
    out, _, ok = layer(cues(layer, "solve"), a[None], b[None])
    assert ok.all()
    close(out[0], torch.linalg.solve(a, b))


def test_residual_does_not_certify_accuracy(layer):
    n = 48
    a = 0.75 * (torch.eye(n, dtype=DT) - torch.ones(n, n, dtype=DT).tril(-1))
    # These right sides differ by less than 2e-14 but the exact final
    # coordinates differ by one. This tests sensitivity without demanding
    # a particular forward error or a platform-specific rounding pattern.
    exact = torch.full((2, n, 1), 0.25, dtype=DT)
    exact[:, 1::2] = -0.25
    exact[1, 0] += 2.0 ** (2 - n)
    exact[1, 1:, 0] += 2.0 ** torch.arange(2 - n, 1, dtype=DT)
    b = a @ exact
    assert (b[0] - b[1]).abs().max() < 2e-14
    assert exact[1, -1] - exact[0, -1] == 1.0
    out, _, ok = layer(cues(layer, "solve", "solve"), a.expand(2, -1, -1), b)
    assert ok.all() and (a @ out - b).abs().max() < 1e-9


def test_same_weights_static_schedules_and_rejections(layer):
    n = 17
    g = torch.Generator().manual_seed(43)
    a = torch.rand(5, n, n, generator=g, dtype=DT) * 0.1
    a[-1] += 0.8 * torch.eye(n, dtype=DT)
    b = torch.rand(5, n, n, generator=g, dtype=DT) * 0.1
    support = torch.rand(5, n, n, generator=g) > 0.5
    support[-1] = True
    # Empty first tile on ordered subtraction. First present term in
    # a later tile must still have positive sign.
    support[0, :, :13] = False
    cue = cues(layer, "ordered_difference", "min_plus", "gaussian", "apsp", "solve")
    mask = torch.rand(5, n, n, generator=g) > 0.2
    args = cue, a, b, support, None, mask
    full, present, ok = layer(*args)
    assert ok.all()
    for call, active in [
        (layer.products, [True, True, True, False, False]),
        (layer.pivots, [False, False, False, True, True]),
        (layer.compact, [True] * 5),
    ]:
        value, bits, valid = call(*args)
        assert valid.tolist() == active
        close(value[valid], full[valid])
        assert torch.equal(bits[valid], present[valid])
        assert not bits[~valid].any() and not value[~valid].any()
