"""Run from the repository root with python -m experiments.quill_ops.run."""
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
import torch

from src.quill_ops import Geometry, build
from src.quill_ops.compiler import box_points
from src.quill_ops.dynamics import suite, oracle
from src.quill_ops.examples import laws, pivot_laws
from src.quill_ops.fused import FusedCPU
from src.quill_ops.layers import GraphFlow, Pivot4
from .compare import compare

ROOT = Path(__file__).resolve().parents[2] / "results/quill_ops"


def measured(function, repeat=3):
    function()
    times = []
    for _ in range(repeat):
        start = perf_counter()
        value = function()
        times.append(perf_counter()-start)
    return value, median(times)


def error(y, truth):
    return float(np.max(np.abs(np.asarray(y)-np.asarray(truth))))


def save_script(module, name):
    path = ROOT/name
    torch.jit.save(torch.jit.script(module.eval()), str(path))
    model = torch.jit.load(str(path), map_location="cpu").eval()
    return model, dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       operators=torch.jit.export_opnames(model))


def applications(engine, rng):
    bank = engine.pair.bank
    keys = bank.keys
    out = {}
    x = box_points(2, power=12, seed=8923)
    values = bank.all_values(torch.from_numpy(x))
    out["heldout_scalar_max"] = {name:error(values[:, j], fn(x)) for j, (name, fn) in enumerate(laws().items())}
    # Same numerical inputs across four cues plus an unmatched control.
    small = torch.tensor(rng.uniform(-.55, .55, (128, 2)))
    h = torch.cat([small@engine.reader + (keys[i]+.05*keys[5])@engine.query
                   for i in (8, 10, 12, 14, 3)])
    y = engine(h)
    assert torch.equal(h[-128:], y[-128:])
    target = np.vstack([oracle(small.numpy(), j) for j in range(4)])
    out["mixed_residual_512"] = error(((y-h)@engine.writer.T)[:-128], target)
    # Each step checks its own physical domain in this harness only.
    state = small.numpy().copy()
    for _ in range(100):
        assert abs(state).max() < 1
        state = oracle(state)
    got = engine.evolve(small, keys[8].repeat(100, 1))
    out["flow_100_steps"] = error(got, state)
    # Adaptive solver vs symmetric operator split vs the neural split.
    n, kappa, steps = 64, .05, 12
    init = rng.uniform(-.25, .25, (n, 2))
    def lap(q):
        return np.roll(q, 1)+np.roll(q, -1)-2*q

    def rhs(t, raw):
        q, v = raw.reshape(n, 2).T
        return np.column_stack((v, -np.sin(q)+kappa*lap(q))).ravel()

    z = init.copy()
    for _ in range(steps):
        z[:, 1] += .25*kappa*lap(z[:, 0])
        assert abs(z).max() <= 1
        z = oracle(z)
        z[:, 1] += .25*kappa*lap(z[:, 0])
    full = solve_ivp(rhs, (0., steps*.5), init.ravel(), method="DOP853", rtol=3.e-14,
                     atol=1e-15)
    assert full.success
    actual = engine.ring(torch.tensor(init), keys[8].repeat(steps, 1))
    out["ring_vs_same_split"] = error(actual, z)
    out["ring_vs_continuous"] = error(actual, full.y[:, -1].reshape(n, 2))
    # A genuinely signed, non-polynomial matrix contraction, arbitrary masks.
    a, b = rng.uniform(-1, 1, (2, 24, 24))
    args = np.stack(np.broadcast_arrays(a[:, :, None], b[None, :, :]), -1)
    ref = laws()["wave"](args.reshape(-1, 2)).reshape(args.shape[:-1])
    out["wave_contraction"] = error(engine.pair.contract(torch.tensor(a), torch.tensor(b),
                                          keys[5:6]), ref.sum(1))
    schedule = [0, 4, 5, 7, 3]
    state = b[:, :4]
    got = engine.pair.chain(torch.tensor(a), torch.tensor(state), keys[schedule])
    for i in schedule:
        aa, xx = np.broadcast_arrays(a[:, :, None], state[None, :, :])
        assert abs(xx).max() <= 1
        fn = list(laws().values())[i]
        state = fn(np.column_stack((aa.ravel(), xx.ravel()))).reshape(xx.shape).mean(1)
    out["five_law_chain"] = error(got, state)
    mask = rng.integers(0, 2, a.shape).astype(float)
    msgs = engine.pair.messages(torch.tensor(a), torch.tensor(mask), torch.tensor(b[0]), keys[6:7])
    out["masked_log_survival"] = error(msgs, (np.log1p(-.2*a*b[0])*mask).sum(1))
    out["lu"] = {}
    for n in [8, 32, 64]:
        a = np.eye(n) + .035*rng.normal(size=(n,n))/np.sqrt(n)
        assert np.linalg.norm(a-np.eye(n), ord=2) < .1
        start = perf_counter()
        l, u = engine.pair.lu(torch.tensor(a), keys[1:2])
        out["lu"][n] = dict(seconds=perf_counter()-start, relative_frobenius=float(
            np.linalg.norm(l.numpy()@u.numpy()-a)/np.linalg.norm(a)))
    return out


def graph_check(engine, rng):
    vertices = 16384
    src = torch.arange(vertices).repeat(2)
    dst = torch.cat(((src[:vertices]+1)%vertices, (src[:vertices]-1)%vertices))
    graph = torch.jit.script(GraphFlow(engine.pair.bank, src, dst, vertices, .1))
    x = rng.uniform(-.6,.6, vertices)
    edge = rng.uniform(-1,1,len(src))
    ids = [2,3,2,3]
    t = perf_counter()
    got = graph(torch.tensor(x), torch.tensor(edge), engine.pair.bank.keys[ids])
    seconds = perf_counter()-t
    for i in ids:
        delta = (x[src.numpy()] - x[dst.numpy()])*.5
        fn = list(laws().values())[i]
        x += .1*np.bincount(dst.numpy(), weights=fn(np.column_stack((delta, edge))),
                            minlength=vertices)
    return dict(vertices=vertices, edges=len(src), steps=len(ids), seconds=seconds,
                max_abs=error(got, x))


def pivots(engine, rng):
    x = rng.uniform(-1, 1, (4096, 4))
    x[:, 0] *= .5
    truth = pivot_laws()["elimination"](x)
    z = torch.tensor(x)
    values = engine.pair.bank
    def evaluate(s):
        return values(torch.stack((s, z[:,3]),1), values.keys[1:2])
    actual = z[:,0]-evaluate((z[:,1]+z[:,2])*.5)+evaluate((z[:,1]-z[:,2])*.5)
    out = {"two_ridge_inputs": dict(width=values.readout.size(0), calls=2, max_abs=error(actual, truth))}
    for degree in (4, 6, 8):
        b, stats = build(pivot_laws(), Geometry(4, degree))
        out[degree] = dict(width=stats["width"], max_abs=error(b(z,b.keys[:1]),truth),
                           coupled=error(b(z,b.keys[1:]),pivot_laws()["coupled"](x)))
        if degree == 4:
            # Exclude the underresolved rational function from this export.
            fields = {"coupled": pivot_laws()["coupled"],
                      "relax": lambda v:.5*v[:,0]+.25*v[:,1]*v[:,2]+.125*v[:,3]**2}
            compact, _ = build(fields, Geometry(4,4), tolerance=1e-10)
            model, out["coupled_export"] = save_script(Pivot4(compact), "pivot4.pt")
            initial = .1*z[:4, :]
            schedule = [0, 1, 0, 1]
            got = model.sweep(initial, compact.keys[schedule])
            ref = initial.numpy()
            for k, index in enumerate(schedule):
                terms = np.stack(np.broadcast_arrays(ref, ref[:, k:k+1], ref[k:k+1, :], ref[k,k]), -1)
                ref = list(fields.values())[index](terms.reshape(-1,4)).reshape(4,4)
            out["sweep_max"] = error(got, ref)
            assert out["sweep_max"] < 1e-10
    return out


def scaling(engine, rng):
    b = engine.pair.bank
    fast = FusedCPU(b, 4)
    single = FusedCPU(b, 1)
    out = {}
    for n in (4096, 65536, 1048576):
        x = rng.uniform(-1,1,(n,2))
        y, dt = measured(lambda:fast(x), 1 if n>65536 else 3)
        row = dict(fused_4_cpu_s=dt, profiles_per_sec=n/dt)
        if n <= 65536:
            _, row["fused_1_cpu_s"] = measured(lambda:single(x))
            ref, row["torch_1_cpu_s"] = measured(lambda:b.all_values(torch.from_numpy(x)), 2)
            row["all_channels_max"] = error(y,ref)
        else:
            idx = rng.choice(n, 4096, replace=False)
            row["subsample_4096_max"] = error(y[idx],b.all_values(torch.from_numpy(x[idx])))
        out[n] = row
    n = 128
    x, y = rng.uniform(-1,1,(2,n,n))
    t = perf_counter()
    result = fast.contract(x, y)
    out["all_channel_contraction"] = dict(n=n, seconds=perf_counter()-t,
                                           product_error=error(result[:,:,0], x@y))
    # Independent nonlinear reference, separate from kernel timing.
    ref = np.zeros((n,n))
    for j in range(n):
        a, b0 = x[:, j:j+1], y[j:j+1,:]
        ref += np.cos(1.2*a*b0+.25*b0)*np.exp(-.35*(a*a+b0*b0))
    out["all_channel_contraction"]["wave_error"] = error(result[:,:,5],ref)
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261217)
    t = perf_counter()
    model, info = suite()
    info["build_and_check_s"] = perf_counter()-t
    engine, snapshot = save_script(model, "engine.pt")
    results = dict(construction=info, snapshot=snapshot, torch=torch.__version__)
    print("shared model", info, flush=True)
    for name, function in [("applications", applications), ("graph", graph_check),
                           ("pivots", pivots), ("scaling", scaling)]:
        results[name] = function(engine, rng)
        print(name, results[name], flush=True)
    results["controls"] = compare(engine.pair.bank)
    print("held-out flow", results["controls"]["direct"])
    path = ROOT/"measurements.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(path)


if __name__ == "__main__":
    main()
