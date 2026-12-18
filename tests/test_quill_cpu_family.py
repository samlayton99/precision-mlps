"""Cross-program and cross-backend checks of the installed v1 network."""

import io

import pytest
import torch

from experiments.quill_cpu.families import audit, pair_inputs
from src.quill_cpu import (
    Circuit,
    ExtendedMachine,
    Family,
    PivotCircuit,
    build_cpu,
    frozen_machine,
    pair_programs,
    programs,
)
from src.quill_cpu.native import fused
from src.quill_machine import Instruction as I
from src.quill_machine import frame, unpack


@pytest.fixture(scope="module")
def cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield build_cpu()
    finally:
        torch.set_num_threads(old)


def test_single_checkpoint_with_new_and_old_cues(cpu):
    machine = cpu.machine
    assert len(programs()) == 45
    f = Family.from_cpu(cpu, pair_programs())
    assert torch.equal(f.keys, cpu.reader.weights[-4:])
    (q, h), ref = pair_inputs(f, machine, 3, 98)
    assert not f(cpu.reader.weights[:4], h)[:, 16].any()
    old = frozen_machine()
    earlier = frame(old, {0: 0.5 * torch.eye(3), 1: torch.eye(3)}, key=old.bank.keys[0])
    stream = io.BytesIO()
    torch.jit.save(torch.jit.script(cpu), stream)
    stream.seek(0)
    saved = torch.jit.load(stream)
    h = torch.cat((h, earlier))
    q = torch.cat((q, cpu.reader.weights[:1]))
    for path in (saved, saved.routed):
        out = path(q, h)
        ok, x, _ = unpack(machine, out)
        assert ok.all()
        torch.testing.assert_close(x[:4, 3], ref, atol=1e-10, rtol=0)
        torch.testing.assert_close(
            x[4, 2], 0.5 * torch.eye(3, dtype=torch.double), atol=1e-10, rtol=0
        )
        torch.testing.assert_close(
            saved.machine.routed(saved.enter(q, h)), out, atol=1e-10, rtol=0
        )
    points = torch.tensor([[0.1, 0.5]], dtype=torch.double)
    torch.testing.assert_close(
        saved.machine.bank(points, old.bank.keys),
        old.bank(points, old.bank.keys),
        rtol=0,
        atol=1e-11,
    )


def test_two_nonlinear_stages_one_export(cpu):
    m = cpu.machine
    f = Family(m, pair_programs())
    (q, h), ref = pair_inputs(f, m, 4, 81)
    g = torch.export.export(f, (q, h))
    stats = audit(g)
    assert stats["max_tanh_depth"] == 2
    assert stats["operators"]["aten.tanh.default"] == 2
    # The same graph receives reused, rejected, and out-of-order cues.
    q[0] = 0
    q[1] = q[3]
    for net in (g.module(), fused(f)):
        out = net(q, h)
        ok, x, _ = unpack(m, out)
        assert ok.tolist() == [0, 1, 1, 1]
        assert torch.equal(out[0, m.prefix :], h[0, m.prefix :])
        torch.testing.assert_close(x[1:, 3], ref[[3, 2, 3]], rtol=0, atol=1e-10)
    # A newly introduced function can also be an ordered fold.
    program = [I("mxm", 2, 0, 1, "product", "log_rbf")]
    copy = build_cpu()
    key = copy.append(program)
    torch.testing.assert_close(
        Circuit(m, program)(h[:1]), copy.routed(key[None], h[:1]), rtol=0, atol=1e-11
    )


@pytest.mark.parametrize("layout", ["mxm", "via", "mxv", "rows", "union"])
def test_algebras_with_identical_wiring(cpu, layout):
    m = cpu.machine
    specs = (
        ("product", "add", "set"),
        ("add", "min", "min"),
        ("and", "or", "or"),
        ("heat", "wave", "set"),
    )
    choice = {}
    for name, op, accum in specs:
        fold = "add" if layout not in ("mxm", "mxv", "rows") else op
        if layout in ("mxv", "rows") and fold == "wave":
            fold = "max"
        fn = "first" if layout == "rows" else name
        choice[name] = [
            I(layout, 2, 0, 0 if layout == "rows" else 1, fn, fold, accum, mask=3)
        ]
    net = Family(m, choice)
    a = torch.tensor(
        [[0.1, 0.2, 0.3], [0.1, 0.4, 0.0], [0.2, 0.2, 0.2]], dtype=torch.double
    )
    data = {0: (a, a > 0), 1: a.T, 2: a * 0.5, 3: (a, a != 0.2)}
    h = torch.cat([frame(m, data, program=p) for p in choice.values()])
    ref = m.routed(h)
    actual = net(net.keys, h)
    torch.testing.assert_close(actual, ref, rtol=0, atol=1e-10)
    # Out-of-domain coordinates must not suppress valid elementary operations.
    raw = h.clone()
    raw[:, m.prefix] = 2.0
    torch.testing.assert_close(net(net.keys, raw), m.routed(raw), rtol=0, atol=1e-10)


def test_fixed_structure_rejects_incompatible_and_ambiguous_definitions(cpu):
    m = cpu.machine
    with pytest.raises(ValueError, match="wiring"):
        Family(m, {"a": [I("mxv", 1, 0, 1)], "b": [I("mxm", 1, 0, 1)]})
    with pytest.raises(ValueError):
        Circuit(m, [I("lu", 0, 0, 0, "exp")])
    with pytest.raises(ValueError):
        ExtendedMachine(frozen_machine(), {"product": lambda z: z[:, 0]})
    with pytest.raises(ValueError):
        Circuit(m, [I("rows", 0, 0, 0, reduce="exp")])
    with pytest.raises(ValueError):
        Circuit(m, [I("zip", 0, 0, 1, "missing")])


def test_odd_equilibrium_and_genuine_small_input(cpu):
    m = cpu.machine
    f = Circuit(m, [I("zip", 0, 0, 1, "flux", repeat=0)] * 12, odd=["flux"])
    y = torch.ones(8, 8, dtype=torch.double)
    for x0 in (0.0, 1e-12):
        x = x0 * y
        h = frame(m, {0: x, 1: y}, key=m.bank.keys[0])
        ok, values, _ = unpack(m, f(h))
        assert ok.item() == 1
        for _ in range(96):
            x = torch.sin(1.4 * x)
        if x0 == 0:
            assert torch.equal(values[0, 0], x)
        else:
            torch.testing.assert_close(values[0, 0], x, rtol=0, atol=1e-8)


def test_guarded_support_and_unrounded_operands(cpu):
    m = cpu.machine
    net = torch.jit.script(cpu)
    a = torch.eye(3, dtype=torch.double)
    h = frame(m, {0: (0.211 * a, a), 1: 0.45 * a}, key=m.bank.keys[0]).repeat(3, 1)
    q = cpu.reader.weights[:1].repeat(3, 1)
    raw = h.clone()
    values, marks = raw[:, m.prefix :].chunk(2, 1)
    values[marks == 0.0] = 0.15
    marks.add_(0.24)
    marks[1, 0] = 0.49
    values[2, 0] = 0.212
    perturbed = q.clone()
    perturbed[:, :6].neg_()
    actual = net.guarded(perturbed, raw)
    expected = net(q, h)
    assert torch.equal(actual[0], expected[0])
    assert actual[1, 16] == 0 and torch.equal(actual[1, m.prefix :], raw[1, m.prefix :])
    assert actual[2, 16] == 1
    assert abs(unpack(m, actual)[1][2, 2, 0, 0] - 0.212 * 0.45) < 1e-10


def test_compact_pivot_uses_frozen_schur_readout(cpu):
    m = cpu.machine
    net = PivotCircuit(3, machine=m)
    assert torch.equal(net.gate.last[0], m.bank.readout[:, 1])
    assert sum(x.numel() for x in net.gate.buffers()) == 883
    a = 0.91 * torch.eye(3, dtype=torch.double)[None]
    b = torch.ones(1, 3, 2, dtype=torch.double)
    for run in (net, fused(net)):
        x, det, ok = run(net.keys[:1], a, b)
        assert ok.all()
        torch.testing.assert_close(x, b / 0.91, rtol=0, atol=1e-10)
        assert abs(det.item() - 0.91**3) < 1e-10


def test_extra_law_iterator_and_saturating_prefix(cpu):
    m = cpu.machine
    h = frame(m, {0: torch.eye(4) * 0.2, 1: torch.eye(4) * 0.3}, key=m.bank.keys[0])
    net = type(cpu)(m, [iter([I("zip", 2, 0, 1, "exp")])])
    ok, x, _ = unpack(m, net.routed(net.reader.weights, h))
    assert ok.item() and abs(x[0, 2, 0, 0] - torch.exp(h[0, m.prefix])) < 1e-10
    p = [I("mxm", 2, 0, 1, "first")]
    a = torch.tensor(
        [65536.0, 2.0**-32, 2.0**-32, -65536.0], dtype=torch.double
    ).repeat(4, 1)
    h = frame(m, {0: a, 1: torch.ones_like(a)}, program=p)
    actual = Circuit(m, p)(h)
    assert actual[0, 16] == 1 and torch.equal(m.routed(h), actual)
