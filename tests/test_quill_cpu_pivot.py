"""Analytic systems, control isolation and the exported neural pivot path."""

from collections import Counter

import pytest
import torch

from src.quill_cpu.pivot import PivotCircuit


def fp(values):
    return torch.tensor(values, dtype=torch.float64)


@pytest.fixture(scope="module")
def net():
    return PivotCircuit(2)


def inputs(net):
    a = fp([[0.9, 0.2], [-0.1, 0.84]])
    b = fp([[-0.5, 0.8], [0.4, -0.7]])
    q = fp([[0.1, 0.2], [0.1, 0.1]])
    exits = fp([[0.7, 0], [0.3, 0.5]])
    transition = fp([[0.5, 0.5], [0.25, 0.75]])
    return (
        net.keys,
        torch.stack([a, a, a, q, q, transition]),
        torch.stack([b, b, b, exits, exits, b]),
    )


def test_six_cues_one_computation(net):
    cue, a, b = inputs(net)
    assert net.names == (
        "solve",
        "transpose_solve",
        "inverse_columns",
        "absorb",
        "expected_time",
        "discounted_reward",
    )
    # Closed-form 2x2 inverses, independent of elimination and linalg.solve.
    inv = fp([[0.84, -0.2], [0.1, 0.9]]) / 0.776
    fundamental = fp([[0.9, 0.2], [0.1, 0.9]]) / 0.79
    discounted = fp([[0.775, 0.15], [0.075, 0.85]]) / 0.6475
    truth = torch.stack(
        [
            inv @ b[0],
            inv.T @ b[1],
            inv,
            fundamental @ b[3],
            fundamental @ torch.ones_like(b[4]),
            discounted @ b[5],
        ]
    )
    # A norm-.59 perturbation directed towards the cap boundary.
    r = 0.59
    noisy = (1 - r * r) * cue + r * (1 - r * r) ** 0.5 * cue.roll(1, 0)
    x, det, ok = net(noisy, a, b)
    assert ok.all()
    torch.testing.assert_close(x, truth, atol=1e-11, rtol=0)
    torch.testing.assert_close(
        det, fp([0.776] * 3 + [0.79, 0.79, 0.6475]), atol=1e-11, rtol=0
    )
    assert torch.equal(net(cue, a, b)[0], x)


def test_independent_rejections(net):
    key = net.keys[0]
    cue = key.repeat(16, 1)
    cue[1] = -key
    cue[2] = (key + net.keys[1]) / 2
    cue[3] = 0.24 * key
    cue[4, 0] = float("nan")
    cue[5, 0] = float("inf")
    a = torch.eye(2, dtype=torch.float64).repeat(len(cue), 1, 1)
    b = torch.ones_like(a)
    a[6, 0, 1] = float("nan")
    b[7, 1, 1] = float("inf")
    b[8, 1, 0] = -1.001
    a[9, 0, 1] = 1.021
    a[10] = 1  # Singular with a valid first pivot.
    a[11] = a[0].flip(0)  # Invertible, but would require a row exchange.
    a[12, 0, 0] = 0.679999
    a[13] = fp([[1, 0.2], [-0.2, 1]])  # Second pivot 1.04.
    a[14] = fp([[1, 0.6], [0.6, 1]])  # Second pivot 0.64.
    x, det, ok = net(cue, a, b)
    assert ok.tolist() == [True] + [False] * 14 + [True]
    assert not x[~ok].any() and not det[~ok].any()
    torch.testing.assert_close(x[ok], b[ok], atol=1e-11, rtol=0)


def test_graph_contracts(net):
    cue, a, b = inputs(net)
    # Nonstochastic rows, signed probabilities with correct mass,
    # a closed transient class, and an invertible but too-small pivot.
    cue = torch.stack([cue[3], cue[4], cue[5], cue[5], cue[3], cue[3]])
    a = a[[3, 4, 5, 5, 3, 3]]
    b = b[[3, 4, 5, 5, 3, 3]]
    b[0, 0, 0] = 0.6
    b[1, 0] = fp([0.8, -0.1])
    a[2, 0, 0] = 0.4
    # Keep all entries in range, with a negative transition of small size.
    a[3, 0] = fp([1.01, -0.01])
    a[4] = fp([[0, 1], [1, 0]])
    b[4] = 0
    a[5, 0] = fp([0.4, 0.1])
    b[5, 0] = fp([0.5, 0])
    x, det, ok = net(cue, a, b)
    assert not ok.any() and not x.any() and not det.any()


def test_absorbing_path_without_immediate_exits():
    net = PivotCircuit(5)
    # Four deterministic moves, then a choice of exits on the next step.
    q = torch.diag(torch.ones(4, dtype=torch.float64), diagonal=1)
    exits = torch.zeros(5, 2, dtype=torch.float64)
    exits[-1] = fp([0.25, 0.75])
    x, det, ok = net(net.keys[3:5], q.expand(2, -1, -1), exits.expand(2, -1, -1))
    assert ok.all()
    torch.testing.assert_close(det, fp([1, 1]), atol=1e-11, rtol=0)
    torch.testing.assert_close(x[0], exits[-1].expand(5, 2), atol=1e-11, rtol=0)
    times = fp([5, 4, 3, 2, 1])[:, None].expand(5, 2)
    torch.testing.assert_close(x[1], times, atol=1e-11, rtol=0)


def test_rectangular_inverse_and_polarization_guard():
    net = PivotCircuit(3, rhs=1)
    a = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    a[0] = fp([[0.75, 0, 0], [0.1, 0.8, 0], [0.2, 0, 0.95]])
    # First polarized coordinate is 1.02 despite admissible true pivots.
    a[1, 0, 1] = a[1, 2, 0] = 1.02
    x, det, ok = net(net.keys[2:3].repeat(2, 1), a, a[:, :, :1].clamp(-1, 1))
    assert ok.tolist() == [True, False]
    assert not x[1].any() and det[1] == 0
    expected = fp([1, -0.1 / 0.8, -0.2 / 0.95]) / 0.75
    torch.testing.assert_close(x[0, :, 0], expected, atol=1e-11, rtol=0)
    torch.testing.assert_close(det[0], fp(0.75 * 0.8 * 0.95), atol=1e-11, rtol=0)


def test_single_pivot_endpoint_and_discount():
    net = PivotCircuit(1, rhs=2, gamma=0.2)
    a = fp([0.68, 1.02, 1]).view(3, 1, 1)
    b = fp([1, -0.1]).expand(3, 1, 2)
    x, det, ok = net(net.keys[[0, 2, 5]], a, b)
    assert ok.all()
    torch.testing.assert_close(det, fp([0.68, 1.02, 0.8]), rtol=0, atol=1e-12)
    expected = fp([[1 / 0.68, -0.1 / 0.68], [1 / 1.02, 0], [1.25, -0.125]])
    torch.testing.assert_close(x[:, 0], expected, rtol=0, atol=1e-11)


def test_static_signature(net):
    for n, rhs in [(0, 1), (4097, 1), (2, 0), (2, 4097), (True, 2), (2, 1.5)]:
        with pytest.raises(ValueError):
            PivotCircuit(n, rhs)
    for gamma in [1, -1, float("nan")]:
        with pytest.raises(ValueError):
            PivotCircuit(2, gamma=gamma)
    cue, a, b = inputs(net)
    for invalid in [
        (cue[:0], a[:0], b[:0]),
        (cue[:, :3], a, b),
        (cue, a[1:], b),
        (cue, a, b[:, :, :1]),
        (cue, a.float(), b),
    ]:
        with pytest.raises(ValueError):
            net(*invalid)


def test_export_has_one_shared_mlp_and_no_arithmetic_shortcuts(net):
    args = inputs(net)
    program = torch.export.export(net, args)
    run = program.module()
    for expected, got in zip(net(*args), run(*args)):
        assert torch.equal(expected, got)
    # Reuse the identical export with changed controls and an invalid row.
    cue, a, b = args
    cue = cue.clone()
    cue[0] = 0
    cue[1] = cue[2]
    x, det, ok = run(cue, a, b)
    assert not ok[0] and not x[0].any() and det[0] == 0
    assert ok[1:].all() and torch.equal(x[1], x[2])

    graph = program.graph
    ops = [node for node in graph.nodes if node.op == "call_function"]
    names = [str(node.target) for node in ops]
    layers = net.n + (net.n - 1).bit_length()
    assert names.count("aten.tanh.default") == layers
    assert names.count("aten.linear.default") == 2 * layers + 2
    assert sum(t.numel() for t in net.gate.buffers()) == 15301
    # The only norm and division normalize the cue in CapReader.
    cue_node = next(
        node for node in graph.nodes if node.op == "placeholder" and node.name == "cue"
    )
    buffers = program.graph_signature.inputs_to_buffers
    linear_weights = Counter(
        buffers[node.args[1].name]
        for node in ops
        if node.target == torch.ops.aten.linear.default
    )
    assert linear_weights == {
        "reader.weights": 1,
        "discount": 1,
        "gate.first": layers,
        "gate.readout": layers,
    }
    for name in ("aten.linalg_vector_norm.default", "aten.div.Tensor"):
        (node,) = [node for node in ops if str(node.target) == name]
        assert node.args[0] is cue_node
    for node, name in zip(ops, names):
        if "aten.mul." in name:
            assert type(node.args[1]) in (float, int)
        if name != "aten.linalg_vector_norm.default":
            assert not any(
                op in name
                for op in (
                    "linalg",
                    "reciprocal",
                    "matmul",
                    "bmm",
                    "mm.",
                    "prod.",
                    "cond",
                    "while_loop",
                    "index",
                    "gather",
                    "nonzero",
                    "item.default",
                )
            )
