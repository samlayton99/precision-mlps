"""Recurrent CPU regression tests with both direct and independent oracles."""

import io

import pytest
import torch

from src.quill_cpu.catalog import ROOT, frozen_machine, resident
from src.quill_cpu.recurrent import RecurrentCPU
from src.quill_machine import Instruction as I
from src.quill_machine import assemble, frame, library, unpack


def reload_cpu(cpu):
    stream = io.BytesIO()
    torch.jit.save(torch.jit.script(cpu.eval()), stream)
    stream.seek(0)
    return torch.jit.load(stream)


@pytest.fixture(scope="module")
def net():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield reload_cpu(RecurrentCPU(frozen_machine(), resident()))
    finally:
        torch.set_num_threads(old)


def test_all_tapes_legacy_catalog_and_direct_calls(net):
    machine = net.machine
    old = torch.jit.load(str(ROOT / "stress" / "workloads.pt"))
    programs = resident()
    keys = net.reader.weights
    assert not list(net.parameters())
    assert keys.shape == (41, 64)
    assert torch.equal(keys @ keys.T, torch.eye(len(keys)))
    assert torch.equal(net.legacy_signs, old.signs)
    assert net.ticks(1) == 12 and net.ticks(32) == 198
    tape = torch.stack([assemble(p).flatten() for p in programs.values()])
    assert torch.equal(net.recall(keys), tape)
    assert net.codes.numel() + net.dictionary.numel() + len(net.levels) < tape.numel()

    a = torch.eye(2, dtype=torch.double) * 0.94
    b = a.roll(1, 0) / 2.0
    h = frame(machine, {0: a, 1: b}, key=old.signs[0] / 4.0).repeat(len(keys), 1)
    h[:, :16] = old.signs / 4.0
    assert torch.equal(net.legacy_enter(h), old.enter(h))
    assert torch.equal(net.enter(keys, h), old.enter(h))
    expected = old.routed(h)
    assert torch.equal(net.legacy_routed(h), expected)
    for actual in (net.routed(keys, h), net(keys, h), net.legacy(h)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)

    original = h[: len(library())].clone()
    original[:, :16] = machine.bank.keys[:-1]
    assert torch.equal(machine.routed(original), old.machine.routed(original))
    direct = frame(machine, {0: a, 1: b}, program=[I("zip", 4, 1, 0, "sub")])
    assert torch.equal(machine(direct), old.machine(direct))
    direct[:, 17] += 0.5
    assert torch.equal(machine.routed(direct), direct)


def test_cap_margin_and_bad_queries_do_not_write(net):
    keys = net.reader.weights
    tape = net.recall(keys)
    noise = torch.randn(
        keys.shape, generator=torch.Generator().manual_seed(72), dtype=keys.dtype
    )
    assert torch.equal(
        net.recall(keys + 0.59 * noise / noise.norm(dim=1, keepdim=True)), tape
    )
    corrupted = keys.clone()
    corrupted[:, :6].neg_()
    assert torch.equal(net.recall(corrupted), tape)
    corrupted[:, 6].neg_()
    assert not net.recall(corrupted).any()
    assert not net.recall(keys + keys.roll(1, 0)).any()
    assert torch.equal(net.recall(0.25 * keys), tape)
    assert not net.recall(0.249 * keys).any()

    bad = torch.stack(
        (
            keys[0] * 0.0,
            keys[3] * 0.01,
            keys[7] + keys[2],
            keys[0] * torch.nan,
            keys[0] * torch.inf,
        )
    )
    h = frame(net.machine, {0: torch.eye(3)}, program=library()["row_max"]).repeat(
        len(bad), 1
    )
    h[:, 16] = 1.0
    for out in (net(bad, h), net.routed(bad, h)):
        assert not out[:, 16 : net.prefix].any()
        assert torch.equal(out[:, net.prefix :], h[:, net.prefix :])


def test_append_unions_masks_aliases_and_compaction():
    m = frozen_machine()
    union = [
        I("union", 0, 0, 1, "sub", mask=0, valued=True, complement=True, replace=True)
    ]
    repeated = [
        I("mxv", 1, 0, 1, "add", "min", accum="min", repeat=0),
        I("zip", 2, 1, 1, "one"),
    ]
    cpu = RecurrentCPU(m, [union, repeated])
    old = cpu.reader.weights.clone()
    wave = [I("mxm", 3, 0, 1, "wave", ta=True)]
    key = cpu.append(wave)
    assert torch.equal(old, cpu.reader.weights[:-1])
    assert torch.equal(key, cpu.reader.weights[-1])
    assert cpu.machine is m
    with pytest.raises(ValueError, match="Duplicate"):
        cpu.append(wave)
    with pytest.raises(ValueError, match="Register"):
        cpu.append([I("zip", 6, 0, 1)])
    assert torch.equal(cpu.recall(key[None]), assemble(wave).reshape(1, -1))

    model = reload_cpu(cpu)
    n = 4
    a = torch.eye(n, dtype=torch.double) * 0.2
    a[0, 0] = 0.0
    p = torch.eye(n, dtype=torch.bool)
    b = torch.full_like(a, 0.3)
    chain = torch.diag(torch.ones(n - 1), -1)
    head = p[:, :1].expand(-1, n)
    samples = [
        frame(m, {0: (chain, chain), 1: (a * 0, head)}, program=repeated),
        frame(m, {0: a, 1: b * 9.0}, program=wave),  # abort while other examples run
        frame(m, {0: (a, p), 1: b}, program=union),
        frame(m, {0: a, 1: b}, program=wave),
        frame(m, {0: (chain, chain), 1: a * 0}, program=repeated),  # stationary
    ]
    h = torch.cat(samples)
    cues = model.reader.weights[[1, 2, 0, 2, 1]]
    for out in (model(cues, h), model.routed(cues, h)):
        ok, x, present = unpack(m, out)
        assert ok.tolist() == [1, 0, 1, 1, 1]
        assert torch.equal(out[1], h[1])
        assert present[[0, 4], 1:3].all()
        assert (x[[0, 4], 2] == 1).all()
        expected = torch.where(p, a - b, b).masked_fill(a != 0.0, 0.0)
        assert torch.equal(x[2, 0], expected)
        assert torch.equal(present[2, 0], a == 0.0)
        u, v = a.T[:, :, None], b[None, :, :]
        terms = torch.cos(1.2 * u * v + 0.25 * v) * torch.exp(-0.35 * (u**2 + v**2))
        torch.testing.assert_close(x[3, 3], terms.sum(1), atol=1e-10, rtol=0.0)


def test_indexed_sparse_mixed_topologies(net):
    m = net.machine
    n, d = 5, 2
    edge = torch.tensor([[0, 1], [2, 0], [2, 3], [4, 1], [0, 3]])
    indices = torch.stack((edge, edge.roll(1, 0), edge.roll(2, 0)))
    a = torch.arange(n * d, dtype=torch.double).reshape(n, d) / 20.0
    b = torch.linspace(0.1, 0.5, n, dtype=torch.double)[:, None].expand(n, d)
    support = torch.ones_like(a, dtype=torch.bool)
    support[2] = False
    h = frame(m, {0: (a, support), 1: b}, key=m.bank.keys[15], neighbors=edge).repeat(
        3, 1
    )
    cues = net.reader.weights[[8, 0, 9]]  # survival, unsupported mxm, nonlinear_walk
    out = net.sparse(cues, h, indices)
    ok, x, p = unpack(m, out, edge)
    assert ok.tolist() == [1, 0, 1]
    assert torch.equal(out[1, m.prefix :], h[1, m.prefix :])
    y = b[indices[0], 0]
    expected = torch.log1p(-0.2 * a * y).masked_fill(~support, 0.0).sum(1)
    torch.testing.assert_close(x[0, 2, :, 0], expected, rtol=0.0, atol=1e-10)
    assert torch.equal(p[0, 2], support)
    direct = net.enter(cues, h)
    torch.testing.assert_close(out, m.sparse(direct, indices), rtol=0.0, atol=1e-10)


def test_fixed_schedule_and_structural_validation(monkeypatch):
    m = frozen_machine()
    model = RecurrentCPU(m, library())
    h = frame(m, {0: torch.eye(2)}, key=m.bank.keys[0])
    q = model.reader.weights[:1]
    for cue, data in (
        (q.float(), h),
        (q[:, :16], h),
        (q, h.float()),
        (q, h[:, :-1]),
        (q, h.repeat(2, 1)),
    ):
        with pytest.raises(ValueError):
            model(cue, data)
    with pytest.raises(ValueError):
        model.sparse(q, h, torch.zeros(1, 2, 2))

    calls = []
    original = m._tick

    def record(*args):
        calls.append(args[-2])
        return original(*args)

    def fail(*args):
        raise AssertionError("Unexpected host read or pruning on the fixed schedule")

    monkeypatch.setattr(m, "_tick", record)
    monkeypatch.setattr(torch.Tensor, "__bool__", fail)
    monkeypatch.setattr(torch.Tensor, "item", fail)
    monkeypatch.setattr(torch, "nonzero", fail)
    for cue in (q, q * 0.0, model.reader.weights[12:13]):
        calls.clear()
        model(cue, h)
        assert calls == [False] * 4
