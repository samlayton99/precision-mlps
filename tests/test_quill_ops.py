"""Regression and adversarial checks for the shared QI–Radon operators."""
import io

import numpy as np
import pytest
import torch

from src.quill_ops import Geometry, build, install
from src.quill_ops.dynamics import oracle, suite
from src.quill_ops.examples import laws
from src.quill_ops.fused import FusedCPU
from src.quill_ops.layers import GraphFlow, Pivot4


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


@pytest.fixture(scope="module")
def saved():
    model, report = suite()
    assert report["width"] == 3825
    buf = io.BytesIO()
    torch.jit.save(torch.jit.script(model), buf)
    buf.seek(0)
    net = torch.jit.load(buf)
    assert not list(net.parameters())
    ops = torch.jit.export_opnames(net)
    assert not any(any(t in op for t in ("linalg", "sin.", "cos.", "PythonOp", "exp.", "log."))
                   for op in ops)
    return net


@pytest.mark.parametrize("dim", (1, 2, 3, 4))
def test_emit_single_hidden_layer(dim):
    def fn(x):
        return .2+x[:, 0]**3-.7*x[:, -1]*x[:, 0]
    b, _ = build({"law": fn}, Geometry(dim, 3), tolerance=2e-11)
    x = torch.tensor(np.random.default_rng(117).uniform(-1, 1, (97, dim)))
    w = b.directions.repeat_interleave(len(b.shifts), 0)
    z = torch.tanh(x @ w.T + b.shifts.repeat(len(b.directions)))
    dense = z@b.readout+b.bias
    torch.testing.assert_close(b.all_values(x), dense, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(dense[:, 0], fn(x.numpy()), atol=1e-12, rtol=0.)


def test_install_no_geometry_change_or_target_callback():
    b, _ = build({"mul": lambda x:x[:,0]*x[:,1]}, Geometry(), slots=4)
    x = torch.tensor([[.3, -.4], [.6, .8]], dtype=torch.double)
    keys = b.keys[[0, 2]]
    old = {k: v.clone() for k,v in b.state_dict().items()}
    assert b(x, keys)[1] == 0
    calls = []
    def law(z):
        calls.append(len(z))
        return np.sin(z[:, 0]+.3*z[:, 1]**2)
    install(b, 2, law, Geometry(), tolerance=1e-10)
    calls.clear()
    assert b(x, keys)[1].item() == pytest.approx(np.sin(.6+.3*.8**2), abs=2e-12)
    assert not calls
    for key in ["keys", "directions", "shifts", "competition"]:
        assert torch.equal(old[key], b.state_dict()[key])
    assert torch.equal(b.readout[:, 0], old["readout"][:, 0])
    with pytest.raises(ValueError, match="geometry"):
        install(b, 1, law, Geometry(degree=20), tolerance=1e-9)
    assert b.occupied[1] == 0


def test_reject_underresolution_and_clipping():
    with pytest.raises(ValueError, match="error exceeds"):
        build({"hard": lambda x: np.sin(24*x[:,0])}, Geometry(2, 4), tolerance=1e-7)
    with pytest.raises(ValueError, match="selector bound"):
        build({"huge": lambda x: 20+0*x[:,0]})
    with pytest.raises(ValueError):
        Geometry(intervals=6)


def test_control_and_silent_cases(saved):
    b = saved.pair.bank
    flags = b.flags(b.keys)
    assert torch.equal(flags, torch.eye(16, dtype=torch.double))
    bad = torch.stack([b.keys[0]+b.keys[1], .7*b.keys[0]+.5*b.keys[1]+.5*b.keys[2]+.1*b.keys[3]])
    assert b.flags(bad).count_nonzero() == 0
    for t in (.68, .71875, np.nextafter(.71875, 1.), .8):
        gate = b.flags(t*b.keys[:1])
        assert ((gate == 0) | (gate == 1)).all()
    h = b.keys[:2] @ saved.query
    assert torch.equal(saved(h), h)


def test_mixed_flow_and_schedule(saved):
    a = np.array([[.2, .1], [.6, -.5], [.33, -.14], [.19, .21]])
    k = saved.pair.bank.keys
    h = torch.tensor(a) @ saved.reader + (k[8::2]+.09*k[0]) @ saved.query
    y = (saved(h)-h) @ saved.writer.T
    ref = np.vstack([oracle(a[i:i+1], i) for i in range(4)])
    np.testing.assert_allclose(y, ref, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(saved.evolve(torch.tensor(a), k[[8,12]]), a, atol=1e-12, rtol=0.)


def test_program_order_changes_result_with_same_weights(saved):
    a = torch.tensor([[.2, .4], [-.3, .1]], dtype=torch.double)
    x = torch.tensor([[.1], [.6]], dtype=torch.double)
    bank = saved.pair.bank
    weights = bank.readout.clone()
    answers = []
    for program in ([0, 4], [4, 0]):
        result = saved.pair.chain(a, x, bank.keys[program])
        ref = x.numpy()
        for slot in program:
            p, q = np.broadcast_arrays(a.numpy(), ref.T)
            z = np.stack((p, q), -1).reshape(-1, 2)
            ref = list(laws().values())[slot](z).reshape(2, 2).mean(1, keepdims=True)
        np.testing.assert_allclose(result, ref, atol=1e-11, rtol=0)
        answers.append(result)
    assert not torch.allclose(*answers)
    assert torch.equal(bank.readout, weights)


def test_ring_kick_and_flow(saved):
    x = np.array([[.5, .1], [-.2, .4], [.25, -.16]])
    def kick(z):
        q, v = z.T
        return np.column_stack((q, v+.0125*(np.roll(q,1)+np.roll(q,-1)-2*q)))
    got = saved.ring(torch.tensor(x), saved.pair.bank.keys[[8]])
    np.testing.assert_allclose(got, kick(oracle(kick(x))), atol=2e-12, rtol=0)


@pytest.mark.parametrize("mode", ["sum", "min", "max"])
def test_contraction_odd_tails(saved, mode):
    rng = np.random.default_rng(91)
    a = rng.uniform(-1,1,(33,5))
    b = rng.uniform(-1,1,(5,3))
    layer = saved.pair
    actual = layer.contract(torch.tensor(a), torch.tensor(b), layer.bank.keys[5:6], mode)
    z = np.stack(np.broadcast_arrays(a[:, :, None], b[None]), -1)
    expected = getattr(np, mode)(laws()["wave"](z.reshape(-1,2)).reshape(z.shape[:-1]),axis=1)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0.)


def test_binary_presence_and_isolated_vertices(saved):
    p = saved.pair
    val = torch.zeros((3,3), dtype=torch.double)
    present = torch.eye(3, dtype=torch.double)
    present[-1] = 0
    out = p.messages(val, present, val[0], p.bank.keys[4:5])
    np.testing.assert_allclose(out, [1.,1.,0.], atol=1e-12)
    src, dst = torch.tensor([0,2]), torch.tensor([1,1])
    graph = torch.jit.script(GraphFlow(p.bank, src, dst, 4, .2))
    x = torch.tensor([.4,.3,-.2,.1], dtype=torch.double)
    e = torch.tensor([.5,-.4], dtype=torch.double)
    ref = x.numpy().copy()
    for law in ["diffusion","phase"]:
        ref[1] += .2*laws()[law](np.stack(((ref[[0,2]]-ref[1])*.5,e.numpy()),1)).sum()
    np.testing.assert_allclose(graph(x,e,p.bank.keys[2:4]), ref, atol=1e-11,rtol=0.)


def test_schur_and_lu(saved):
    program = saved.pair
    code = program.bank.keys[1:2]
    a = torch.tensor(np.eye(9)+.03*np.random.default_rng(112).normal(size=(9,9)))
    out = program.pivot(a[1:,1:], a[1:,0], a[0,1:], a[0,0], code)
    expected = a[1:,1:] - a[1:,0:1]*a[:1,1:]/a[0,0]
    torch.testing.assert_close(out,expected,rtol=0,atol=1e-12)
    l,u = program.lu(a,code)
    torch.testing.assert_close(l@u,a,atol=1e-11,rtol=0.)
    assert torch.equal(l.triu(),torch.eye(9,dtype=torch.double))
    assert u.tril(-1).count_nonzero()==0


def test_programmable_four_input_sweep():
    functions={"sum":lambda x:x.mean(1), "update":lambda x:x[:,0]-x[:,1]*x[:,2]*x[:,3]}
    b,_=build(functions, Geometry(4,3), tolerance=2e-11)
    sweep=torch.jit.script(Pivot4(b))
    x=torch.tensor(np.arange(9).reshape(3,3)/20)
    ref=x.numpy().copy()
    for k in range(3):
        a, c, p = ref[:,k:k+1], ref[k:k+1,:], ref[k,k]
        ref = (ref+a+c+p)/4 if k!=1 else ref-a*c*p
    np.testing.assert_allclose(sweep.sweep(x,b.keys[[0,1,0]]), ref,rtol=0.,atol=1e-11)


def test_fused_cpu_tail_and_tiling(saved):
    b = saved.pair.bank
    fn = FusedCPU(b, workers=2)
    rng = np.random.default_rng(601)
    x = np.vstack((rng.uniform(-1,1,(29,2)),[1.,-1.],[-1.,1.]))
    np.testing.assert_allclose(fn(x), b.all_values(torch.tensor(x)),atol=2e-12,rtol=0.)
    with pytest.raises(ValueError):
        fn([[0.,1.2]])
    a = rng.uniform(-1,1,(9,3))
    c = rng.uniform(-1,1,(3,5))
    y = fn.contract(a,c,tile=4)
    np.testing.assert_allclose(y[...,0], a@c,atol=1e-12,rtol=0.)
    np.testing.assert_allclose(y[...,5],saved.pair.contract(torch.tensor(a),torch.tensor(c),b.keys[5:6]),
                               atol=1e-12,rtol=0.)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_triton(saved):
    pytest.importorskip("triton")
    from src.quill_ops.triton_pairs import prepare
    b = saved.pair.bank
    x = torch.tensor(np.random.default_rng(10).uniform(-1,1,(39,2)))
    torch.testing.assert_close(prepare(b)(x.cuda()).cpu(), b.all_values(x), rtol=0., atol=2e-11)
