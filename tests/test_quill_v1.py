"""V1's intended deployment envelope, controlled cues and silent-failure tests."""

import io

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.quill_v1.programs import LABELS, independent, targets
from src.quill_ops.compiler import box_points
from src.quill_v1.average import disk_average
from src.quill_v1.compiler import Compiler
from src.quill_v1.contraction import compress, factor
from src.quill_v1.layers import CapReader, SelectedPrograms
from src.quill_v1.library import Library
from src.quill_v1.memory import BilinearMemory, directions
from src.quill_v1.symmetry import OddFirst


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def library():
    return Library().build(targets, LABELS)


def portable(m):
    buf = io.BytesIO()
    torch.jit.save(torch.jit.script(m), buf)
    buf.seek(0)
    return torch.jit.load(buf)


def test_all_heads_and_mixed_noisy_cues(library):
    model = portable(library)
    t = torch.Generator().manual_seed(187)
    points = torch.rand((8, 32, 2), dtype=torch.double, generator=t) * 2 - 1
    points[:, 0] = torch.tensor([-1.0, 1.0])
    truth = torch.from_numpy(independent(points.flatten(0, 1).numpy())).reshape(
        8, 32, 8
    )
    q = model.reader.weights
    perturb = F.normalize(torch.randn(q.shape, dtype=q.dtype, generator=t))
    result, ok = model(q + 0.59 * perturb, points)
    assert ok.all()
    torch.testing.assert_close(
        result, truth.diagonal(dim1=0, dim2=2).T, atol=1e-9, rtol=0
    )
    torch.testing.assert_close(model.bank(points), truth, atol=1e-9, rtol=0)
    # Compare selecting a weight tensor first with selecting finished outputs.
    late = SelectedPrograms(library.bank, library.reader)
    torch.testing.assert_close(late(q, points)[0], result, atol=1e-11, rtol=0)


def test_controls_fail_closed(library):
    model = portable(library)
    a, b = library.reader.weights[:2]
    q = torch.stack([a, (a + b) * 0.5, -b, 0 * a, a * 0.05, a * float("nan"), a, a, b])
    x = torch.zeros(9, 2, 2, dtype=torch.double)
    x[-3, 1, 1] = float("nan")
    x[-2, 0, 0] = 1.001
    y, ok = model(q, x)
    assert ok.tolist() == [True] + [False] * 7 + [True]
    assert torch.isfinite(y).all() and not y[~ok].any()
    with pytest.raises(ValueError):
        library(q[:1], x)
    with pytest.raises(ValueError, match="Overlapping"):
        CapReader(torch.stack([a, a]))
    with pytest.raises(ValueError):
        CapReader(torch.stack([a, a * 0]))


def test_control_bound_and_sign_ambiguity():
    keys = directions(64)
    cap = CapReader(keys)
    v = keys.roll(1, 0)
    for r in (0.59999, 0.60001):
        x = (1 - r * r) * keys + r * np.sqrt(1 - r * r) * v
        if r < 0.6:
            assert torch.equal(cap(x), torch.eye(64, dtype=keys.dtype))
        else:
            assert not cap(x).any()
    for ridge in (None, 1e-4):
        model = BilinearMemory(keys, 256, ridge)
        assert torch.equal(model(keys), model(-keys))
    signed = BilinearMemory(keys, 256, 1e-4, linear_skip=True)
    assert not torch.equal(signed(keys), signed(-keys))
    assert torch.equal(signed(keys).argmax(1), torch.arange(64))
    # A sufficiently large perturbation is genuinely indistinguishable
    # from another key. No decoder can infer the lost intent.
    assert torch.equal(cap(0.25 * keys + 0.75 * v), cap(v))


def test_matrix_batch_with_independent_oracles(library):
    m = portable(library)
    t = torch.Generator().manual_seed(123)
    a, b = [
        torch.rand(shape, generator=t, dtype=torch.double) * 2 - 1
        for shape in ((8, 3, 5), (8, 5, 4))
    ]
    cue = m.reader.weights
    y, ok = m.contract(cue, a, b)
    assert ok.all()
    pair = torch.stack(torch.broadcast_tensors(a[:, :, :, None], b[:, None, :, :]), -1)
    ref = independent(pair.reshape(-1, 2).numpy()).reshape(8, 3, 5, 4, 8)
    truth = np.stack([ref[i, :, :, :, i].sum(axis=1) for i in range(8)])
    np.testing.assert_allclose(y.numpy(), truth, rtol=0.0, atol=2e-9)
    b[1, 2, 0] = float("inf")
    y, ok = m.contract(cue, b.new_zeros((8, 3, 5)), b)
    assert not ok[1] and not y[1].any() and int(ok.sum()) == 7


def test_install_and_precision_checks(library):
    new = Library().append(library, lambda z: z[:, 0] * z[:, 1], "product")
    assert torch.equal(new.reader.weights[:-1], library.reader.weights)
    assert torch.equal(new.bank.left[:-1], library.bank.left)
    assert torch.equal(new.bank.right[:-1], library.bank.right)
    x = torch.tensor(box_points(2, power=6, seed=19))[None]
    y, ok = new(new.reader.weights[-1:], x)
    assert ok.all()
    torch.testing.assert_close(y, x.prod(-1), rtol=0.0, atol=1e-9)
    with pytest.raises(ValueError, match="tolerance"):
        Library(rank=1).build(targets, LABELS)


def test_no_dynamic_gather(library):
    x = torch.rand(3, 7, 2, dtype=torch.double)
    cue = library.reader.weights[:3]
    graph = torch.export.export(library, (cue, x)).graph
    names = [str(node.target) for node in graph.nodes if node.op == "call_function"]
    assert sum("bmm" in name for name in names) == 2
    for forbidden in (
        "index_select",
        "gather",
        "nonzero",
        "topk",
        "argmax",
        "cond",
        "while_loop",
        "_local_scalar_dense",
    ):
        assert not any(forbidden in op for op in names)


def test_disk_transform_and_nonlinearity():
    # E[(x+u)^2+(y+v)^2] = x^2+y^2+r^2/2 on a disk of radius r.
    teacher = Compiler().compile(
        lambda z: (z * z).sum(axis=1, keepdims=True), ["energy"]
    )
    radius = 0.25
    avg = disk_average(teacher, radius, 24)
    assert torch.equal(teacher.first, avg.first) and torch.equal(
        teacher.shift, avg.shift
    )
    x = torch.tensor(box_points(2, power=7, seed=51)) * (1 - radius)
    torch.testing.assert_close(
        avg(x)[:, 0], x.square().sum(1) + radius**2 / 2, atol=1e-9, rtol=0.0
    )
    with pytest.raises(ValueError):
        disk_average(teacher, 0.5, 12)
    # Test parity for a whole line of zeroes, including both endpoints.
    odd = Compiler(31, 32).compile(
        lambda z: np.sin(z[:, 0] * (1 + 0.4 * z[:, 1]))[:, None], ["flux"]
    )
    model = portable(OddFirst(compress(factor(odd, width=24))))
    pairs = torch.stack(
        (torch.zeros(103), torch.linspace(-1.0, 1.0, 103)), dim=-1
    ).double()
    assert not model(pairs).count_nonzero()
    torch.testing.assert_close(
        model(x)[:, 0], torch.sin(x[:, 0] * (1 + 0.4 * x[:, 1])), atol=1e-9, rtol=0.0
    )
