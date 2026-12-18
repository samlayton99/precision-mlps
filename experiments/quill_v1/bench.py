"""CPU or CUDA evidence for the two programs of computation. No v0 writes."""

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.quill_machine import Instruction, frame, unpack
from src.quill_machine.native import accelerated
from src.quill_ops.compiler import box_points
from src.quill_v1.compiler import Compiler, fast_bank
from src.quill_v1.contraction import factor
from src.quill_v1.layers import CapReader, SelectedPrograms
from src.quill_v1.memory import directions

from . import LABELS, OUT
from .programs import flow, independent, normal_rule, targets

ROOT = Path(__file__).resolve().parents[2]
V0 = ROOT / "results/quill_machine"
SEED = 64135


def timing(device, fn, *args, times=21):
    # Latency per call including dispatch, excluding construction and packing.
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(3 if times >= 10 else 1):
        fn(*args)
    sync()
    us = []
    for _ in range(times):
        start = time.perf_counter_ns()
        result = fn(*args)
        sync()
        us.append((time.perf_counter_ns() - start) / 1e3)
    return result, {
        "median_us": float(np.median(us)),
        "p95_us": float(np.percentile(us, 95)),
        "calls": times,
    }


def err(y, z):
    e = float((y - z).abs().max())
    if not math.isfinite(e):
        raise ArithmeticError("Nonfinite test result")
    return e


def tensor_bytes(module):
    return sum(b.numel() * b.element_size() for b in module.buffers())


def export(model, name):
    p = OUT / (name + ".pt")
    torch.jit.script(model.eval()).save(str(p))
    return torch.jit.load(str(p)), {
        "archive": p.stat().st_size,
        "buffers": tensor_bytes(model),
    }


def direct_stats(xy, nodes, weights):
    z = 2 * xy[..., 0, None] + (0.625 + 0.375 * xy[..., 1, None]) * nodes
    p = torch.sigmoid(z)
    mean = p @ weights
    cond = (F.softplus(z) - z * p) @ weights
    ent = -(mean * mean.log() + (1 - mean) * torch.log1p(-mean))
    return torch.stack(
        [
            mean,
            (p - mean.unsqueeze(-1)).square() @ weights,
            ent,
            cond,
            ent - cond,
            F.softplus(-z) @ weights,
        ],
        -1,
    )


def compare_precision(device):
    points = box_points(2, 12, SEED)
    answer = torch.from_numpy(independent(points)).to(device)
    points = torch.from_numpy(points).to(device)
    report = {}
    for compiler in (
        Compiler(15, 16, torch.float32, 1e-5),
        Compiler(),
        Compiler(31, 32),
    ):
        bank = compiler.compile(targets, LABELS)
        label = str(bank.first.size(0))
        x = points.to(bank.first.dtype)
        result, tm = timing(device, bank.to(device), x)
        errors = (result - answer).abs().amax(0)
        report[label] = dict(
            **tm,
            bytes=tensor_bytes(bank),
            per_program=errors.tolist(),
            max_abs=float(errors.max()),
            dtype=str(x.dtype),
            samples=len(points),
        )
    for k in [8, 12, 16, 24, 32, 48, 64, 96]:
        nodes, weights = normal_rule(k)
        tensors = [torch.from_numpy(t).to(device) for t in (nodes, weights)]
        out, tm = timing(device, direct_stats, points, *tensors)
        report["quad" + str(k)] = dict(**tm, max_abs=err(out, answer[:, :6]))
    print(
        "accuracy",
        [
            (k, round(v["median_us"]), "{:.2g}".format(v["max_abs"]))
            for k, v in report.items()
        ],
        flush=True,
    )
    return report


def deployment(device):
    report = {}
    for label, bank in [
        ("high", Compiler().compile(targets, LABELS)),
        ("fast", fast_bank(targets, LABELS)),
    ]:
        reader = CapReader(directions(len(LABELS)).float())
        net = SelectedPrograms(bank, reader)
        snapshot, info = export(net, label)
        dtype = bank.first.dtype
        snapshot.to(device)
        x = torch.tensor([[0.25, -0.1]], dtype=dtype, device=device)
        info["ops"] = [
            str(n.target)
            for n in torch.export.export(
                net, (reader.weights[:1], x.cpu()[None])
            ).graph.nodes
            if n.op == "call_function"
        ]
        info["batch"] = []
        for n in (1, 32, 256, 4096):
            xy = x.expand(n, 1, 2).contiguous()
            q = snapshot.reader.weights[
                torch.arange(n, device=device) % len(LABELS)
            ].contiguous()
            (y, valid), tm = timing(
                device, snapshot, q, xy, times=61 if n < 256 else 21
            )
            assert valid.all() and torch.isfinite(y).all()
            z, alone = timing(device, snapshot.bank, xy)
            assert (
                err(y[:, 0], z[torch.arange(n), 0, torch.arange(n) % len(LABELS)])
                < 1e-5
            )
            info["batch"].append({"items": n, "full": tm, "bank": alone})
        report[label] = info
        print(
            label,
            info["archive"],
            [round(row["full"]["median_us"], 2) for row in info["batch"]],
            flush=True,
        )
    # New program with unchanged hidden layer, in this case a damped time map.
    compiler = Compiler()
    first = compiler.compile(targets, LABELS)
    added = compiler.append(
        first, lambda pts: flow(pts, drag=0.3)[:, 0], "damped_angle"
    )
    x = box_points(2, 11, 548)
    assert torch.equal(added.readout[:-1], first.readout)
    report["append"] = {
        "extra_bytes": tensor_bytes(added) - tensor_bytes(first),
        "old_delta": err(first(torch.tensor(x)), added(torch.tensor(x))[:, :8]),
        "new_error": err(
            added(torch.tensor(x))[:, 8], torch.tensor(flow(x, drag=0.3)[:, 0])
        ),
    }
    return report


def v0_comparison(device):
    # Normalize and prepare all inputs before timing either implementation.
    old = torch.jit.load(str(V0 / "stress/workloads.pt"))
    old_model = old.machine
    old_fast = accelerated(old_model, 4) if device == "cpu" else old_model.to(device)
    slot = json.loads((V0 / "stress/workloads.json").read_text())["catalog"][
        "names"
    ].index("pendulum (6)")
    bank = torch.jit.load(str(OUT / "high.pt")).bank.to(device)
    results = []
    for n in (8, 16, 32, 64):
        x = np.random.default_rng(SEED + n).uniform(-1, 1, (n, n, 2))
        data = {i: 0.45 * x[..., i] for i in range(2)}
        # Feed the exact same 12 instructions directly to v0, even omitting
        # v0's catalog overhead. v1 returns all eight program outputs.
        h = frame(old_model, data, key=old.signs[slot] / 4)
        packed = old.enter(h).to(device)
        xy = torch.tensor(x, device=device)
        ref = torch.tensor(flow(x.reshape(-1, 2)).reshape(n, n, 2), device=device)
        y0, t0 = timing(device, old_fast.routed, packed, times=5)
        ok, v, _ = unpack(old_model, y0)
        assert ok.item()
        z0 = v[0, :2].permute(1, 2, 0)
        v1, t1 = timing(device, bank, xy)
        z1 = v1[..., 6:]
        assert max(err(z1, ref), err(z0, ref)) < 1e-9
        results.append(
            {
                "n": n,
                "v0": t0,
                "v1": t1,
                "v0_err": err(z0, ref),
                "v1_err": err(z1, ref),
                "speedup": t0["median_us"] / t1["median_us"],
            }
        )
        print("pendulum", n, round(t0["median_us"]), round(t1["median_us"]), flush=True)
    return results


def contractions(device):
    # A survival kernel models the log probability of escaping every contact
    # given independent per-contact hazards .2*a_ik*b_kj.
    def combo(xy):
        return np.column_stack((targets(xy), np.log1p(-0.2 * xy[:, 0] * xy[:, 1])))

    high = Compiler(31, 32).compile(combo, LABELS + ("log_survival",))
    model, stat = export(factor(high), "sum_pairs")
    model.to(device)
    old = torch.jit.load(str(V0 / "matrix_machine.pt"))
    native = accelerated(old, 4) if device == "cpu" else old.to(device)
    rows = []
    for n in (16, 32, 64, 128, 256, 512):
        t = torch.Generator().manual_seed(SEED + n)
        a, b = [
            torch.rand((1, n, n), generator=t, dtype=torch.double).to(device)
            for _ in range(2)
        ]
        gates = torch.eye(9, device=device, dtype=a.dtype)[-1:]

        def ref(a, b):
            total = torch.zeros_like(a)
            for k in range(0, a.size(2), 16):
                total += torch.log1p(
                    -0.2 * a[:, :, k : k + 16, None] * b[:, None, k : k + 16, :]
                ).sum(2)
            return total

        reference, base = timing(device, ref, a, b, times=3)
        out, tm = timing(device, model, a, b, gates, times=11 if n <= 128 else 5)
        error = err(out, reference)
        assert error < 1e-8
        row = {"n": n, "structured": tm, "chunked_torch": base, "max_abs": error}
        if n <= 64:
            h = frame(
                native,
                {0: a[0], 1: b[0]},
                program=[Instruction("mxm", 2, 0, 1, "log_survival")],
            )
            y0, t0 = timing(device, native.routed, h, times=3)
            ok, z0, _ = unpack(native, y0)
            assert ok.item() and err(z0[0, 2], reference[0]) < 1e-8
            row.update(v0=t0, v0_error=err(z0[0, 2], reference[0]))
        rows.append(row)
        print(
            "contraction",
            n,
            round(tm["median_us"]),
            round(base["median_us"]),
            error,
            flush=True,
        )
    return dict(**stat, rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    device = parser.parse_args().device
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    result = {
        "torch": str(torch.__version__),
        "platform": platform.machine(),
        "device": device,
        "seed": SEED,
        "programs": LABELS,
    }
    for name, fn in [
        ("precision", compare_precision),
        ("deployment", deployment),
        ("pendulum", v0_comparison),
        ("contractions", contractions),
    ]:
        result[name] = fn(device)
        (OUT / (device + ".json")).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
