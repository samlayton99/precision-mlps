"""Run fresh inputs against a rebuilt compiler and serialized selectors."""
import io

import numpy as np
import pytest
import torch

from experiments.quill_machine.stress.catalog import encode, reference, synthetic
from experiments.quill_machine.stress.depth import pendulum
from experiments.quill_machine.stress.keys import Guarded
from experiments.quill_machine.stress.protected import separated_signs
from experiments.quill_machine.stress.suite import check
from experiments.quill_machine.stress.workloads import cases
from src.quill_machine import frame, library, unpack
from src.quill_machine.compact import build_machine
from src.quill_ops.dynamics import oracle


def frozen(net):
    buf = io.BytesIO()
    torch.jit.save(torch.jit.script(net.eval()), buf)
    buf.seek(0)
    return torch.jit.load(buf)


@pytest.fixture(scope="module")
def net():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield frozen(build_machine())
    finally:
        torch.set_num_threads(old)


@torch.inference_mode()
def test_all_named_additions_on_new_data(net):
    tasks = list(cases(5, 443315))
    assert len({t.name for t in tasks}) == 26
    programs = [*library().values(), *(t.program for t in tasks)]
    catalog = frozen(encode(net, programs))
    assert len(catalog.signs) == 41
    h = torch.cat([frame(net, t.data, key=key/4.)
                   for t, key in zip(tasks, catalog.signs[len(library()):], strict=True)])
    explicit = torch.cat([frame(net, t.data, program=t.program) for t in tasks])
    assert torch.equal(catalog.enter(h), explicit)
    y = catalog(h)
    torch.testing.assert_close(y, net.routed(explicit), rtol=0., atol=1e-10)
    ok, x, p = unpack(net, y)
    for j, task in enumerate(tasks):
        assert check(task, bool(ok[j]), x[j], p[j])[0] == "correct", task.name
    with pytest.raises(ValueError, match="Duplicate"):
        encode(net, programs[:1]*2)


@torch.inference_mode()
def test_error_correcting_queries_and_rejection(net):
    signs = separated_signs()
    assert signs.shape == (2048,16)
    assert (signs @ signs.T).fill_diagonal_(-16).max() == 8
    book, _ = synthetic(net, len(signs))
    candidate = Guarded(net, book.dictionary, book.words)
    candidate.signs.copy_(signs)
    guarded = frozen(candidate)
    key = signs[0:1]/4.
    flips = key.repeat(16, 1)
    flips.diagonal().neg_()
    assert torch.equal(guarded.recall(flips), guarded.recall(key).expand(16, -1))
    pairs = torch.triu_indices(16, 16, offset=1)
    doubles = key.repeat(120, 1)
    doubles[torch.arange(120),pairs[0]] *= -1
    doubles[torch.arange(120),pairs[1]] *= -1
    assert not guarded.match(doubles).any()
    missing = key[0].clone()
    missing[0] = 0
    h = frame(net, {0:np.eye(2)}, key=missing)
    out = guarded(h)
    assert out[0,16] == 0
    assert torch.equal(h[:,net.prefix:], out[:,net.prefix:])


@torch.inference_mode()
def test_synthetic_outputs(net):
    raw, digits = synthetic(net, 64)
    catalog = frozen(raw)
    for seed in (4, 332):
        data = np.random.default_rng(seed).uniform(-.85,.85,(5,4))
        inputs = {i:r.reshape(2,2) for i,r in enumerate(data)}
        h = frame(net, inputs, key=catalog.signs[0]/4).repeat(len(digits),1)
        h[:,:16] = catalog.signs/4
        ok, values, support = unpack(net,catalog.routed(h))
        assert ok.all() and support[:,0].all()
        np.testing.assert_allclose(values[:,0].flatten(1).numpy(), reference(digits, data),
                                   atol=1e-9, rtol=0.)


def test_analytic_pendulum_reference():
    v = np.array([.13, -.42, .71, -.27])
    state = np.column_stack((np.zeros_like(v), v))
    for step in range(1, 9):
        state = oracle(state)
        np.testing.assert_allclose(np.column_stack(pendulum(v, step)), state,
                                   atol=1e-12, rtol=0.)
