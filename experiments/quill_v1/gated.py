"""Measure gated inference, ablate the QUILL teacher and test program installation."""

import argparse
import json

import numpy as np
import torch

from src.quill_ops.compiler import box_points
from src.quill_v1.compiler import Compiler
from src.quill_v1.contraction import compress, extend, factor, fit_grid
from src.quill_v1.layers import CapReader, SelectedPrograms
from src.quill_v1.memory import directions

from .bench import OUT, SEED, V0, direct_stats, err, export, tensor_bytes, timing
from .programs import LABELS, flow, independent, normal_rule, targets

SETTINGS = {
    "accurate": (24, 2.8, 1e-13, 8, torch.double),
    "small": (16, 2.2, 1e-8, 4, torch.float32),
}


def distill(teacher, label):
    width, slope, cutoff, rank, dtype = SETTINGS[label]
    return compress(factor(teacher, width, slope, cutoff), rank).to(dtype)


def from_samples(evaluate, label, grid):
    width, slope, cutoff, rank, dtype = SETTINGS[label]
    t = np.cos(np.linspace(0, np.pi, grid))
    xy = np.stack(np.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)
    y = evaluate(xy).reshape(grid, grid, -1).transpose(2, 0, 1)
    return compress(fit_grid(y, t, width, slope, cutoff), rank, grid).to(dtype)


def preflight(bank, points, ref, tol):
    y = bank(points.to(bank.left.dtype))
    e = (y.double() - ref).abs().amax(0)
    if not torch.isfinite(e).all() or e.max() > tol:
        raise ValueError(f"Sampled tolerance exceeded: {e}")
    return e.tolist()


def test_programs(device):
    compiler = Compiler(31, 32)
    teacher = compiler.compile(targets, LABELS)
    x = torch.from_numpy(box_points(2, 13, 991))
    ref = torch.from_numpy(independent(x.numpy()))
    stats = {}
    for label, (_, _, _, rank, dtype) in SETTINGS.items():
        bank = distill(teacher, label)
        tol = 1e-9 if dtype == torch.double else 1e-5
        errors = preflight(bank, x, ref, tol)
        direct = {}
        for grid in (33, 65):
            alt = from_samples(targets, label, grid)
            direct[str(grid)] = err(alt(x.to(dtype)), ref)
        reader = CapReader(directions(bank.n_programs).float())
        model = SelectedPrograms(bank, reader)
        frozen, size = export(model, "gated_" + label)
        ops = torch.export.export(model, (reader.weights[:2], x[:2, None].to(dtype)))
        graph = [
            str(node.target) for node in ops.graph.nodes if node.op == "call_function"
        ]
        # All eight different requests in the same call, with cue noise.
        gen = torch.Generator().manual_seed(391)
        q = reader.weights
        q = q + 0.55 * torch.nn.functional.normalize(
            torch.randn(q.shape, dtype=q.dtype, generator=gen), dim=1
        )
        xy = x[: 8 * 256].reshape(8, 256, 2).to(dtype)
        out, ok = frozen(q, xy)
        truth = ref[: 8 * 256].reshape(8, 256, 8).diagonal(dim1=0, dim2=2).T
        assert ok.all() and err(out, truth) < tol
        # Append a ninth full program with a new address and no old row edits.
        fn = lambda a: flow(a, drag=0.3)[:, :1]
        add = distill(compiler.compile(fn, ["damped_angle"]), label)
        newer = extend(bank, add)
        updated = SelectedPrograms(newer, CapReader(directions(9).float()))
        assert torch.equal(updated.reader.weights[:8], reader.weights)
        old_shift = err(updated(q, xy)[0], out)
        new_err = err(
            newer(x[:512].to(dtype))[:, 8], torch.from_numpy(fn(x[:512].numpy())[:, 0])
        )
        assert max(old_shift, new_err) < tol
        # Compare all heads with the same six numerical integration references.
        frozen.to(device)
        rows = []
        for n in (1, 32, 256, 4096, 16384):
            points = x[torch.arange(n) % len(x)].to(device=device, dtype=dtype)
            cues = reader.weights[torch.arange(n) % 8].to(device)
            num = 61 if n <= 256 else 13
            _, bank_time = timing(device, frozen.bank, points, times=num)
            (_, ok), all_time = timing(device, frozen, cues, points[:, None], times=num)
            assert ok.all()
            tensors = [
                torch.tensor(t, device=device, dtype=dtype)
                for t in normal_rule(24 if dtype == torch.double else 12)
            ]
            yz, base = timing(device, direct_stats, points, *tensors, times=num)
            baseline_err = err(yz, ref[torch.arange(n) % len(ref), :6].to(device))
            rows.append(
                {
                    "n": n,
                    "bank": bank_time,
                    "full": all_time,
                    "quad": base,
                    "quad_error": baseline_err,
                }
            )
        stats[label] = dict(
            **size,
            validation=len(x),
            max_err=errors,
            alternative=direct,
            ops=graph,
            mixed_error=err(out, truth),
            old_shift=old_shift,
            new_error=new_err,
            install_bytes=tensor_bytes(updated) - tensor_bytes(model),
            rows=rows,
        )
        print(
            label, size, max(errors), direct, "append", old_shift, new_err, flush=True
        )
        for r in rows:
            print(
                r["n"],
                *(round(r[k]["median_us"], 2) for k in ("bank", "full", "quad")),
                flush=True,
            )
    return stats


def matrix_test(device):
    # Reuse the original compiled v0 weights. There is no analytic sampling in
    # this conversion. Analytic formulas below are used only for verification.
    from src.quill_v1.layers import ProgramBank

    legacy = torch.jit.load(str(V0 / "matrix_machine.pt")).bank
    original = ProgramBank(
        legacy.directions.repeat_interleave(32, 0),
        legacy.shifts.repeat(25),
        legacy.readout.T,
        legacy.bias,
    )
    low = distill(original, "accurate")
    x = torch.from_numpy(box_points(2, 12, 931))
    drift = (low(x) - original(x)).abs().amax(0)
    # Include the v0 compatibility comparison, and a high-value
    # nonlinear integral where the direct evaluation is not a single log1p.
    teacher = Compiler(31, 32).compile(targets, LABELS)
    stat = distill(teacher, "accurate")
    combo = extend(low, stat)
    frozen, size = export(combo, "matrix_gated")
    frozen.to(device)
    rows = []
    for n in (16, 32, 64, 128, 256, 512):
        gen = torch.Generator().manual_seed(SEED + n)
        a, b = [
            torch.rand((1, n, n), generator=gen, dtype=torch.double).to(device)
            for _ in range(2)
        ]
        gate = torch.eye(24, dtype=a.dtype, device=device)

        def reference(a, b):
            total = torch.zeros_like(a)
            for k in range(0, a.size(2), 16):
                total += torch.log1p(
                    -0.2 * a[:, :, k : k + 16, None] * b[:, None, k : k + 16, :]
                ).sum(2)
            return total

        base, tm = timing(device, reference, a, b, times=3)
        ans, t = timing(
            device, frozen.contract, a, b, gate[6:7], times=11 if n <= 128 else 5
        )
        e = err(ans, base)
        assert e < 1e-8
        row = {"n": n, "structured": t, "torch_chunked": tm, "err": e}
        if n <= 64:
            nodes, weights = [torch.tensor(t, device=device) for t in normal_rule(32)]

            def mutual_information(a, b, nodes=nodes, weights=weights):
                u, v = torch.broadcast_tensors(a[:, :, :, None], b[:, None, :, :])
                # Single-output optimized numerical quadrature baseline.
                z = 2 * u[..., None] + (0.625 + 0.375 * v[..., None]) * nodes
                p = torch.sigmoid(z)
                mean = p @ weights
                h = -(mean * mean.log() + (1 - mean) * torch.log1p(-mean))
                return (h - (torch.nn.functional.softplus(z) - z * p) @ weights).sum(2)

            mi, mi_time = timing(device, frozen.contract, a, b, gate[20:21])
            direct, tm2 = timing(device, mutual_information, a, b, times=3)
            row.update(information_gain=mi_time, quad32=tm2, mi_error=err(mi, direct))
            assert row["mi_error"] < 1e-8
        rows.append(row)
        print(
            n,
            round(t["median_us"]),
            round(tm["median_us"]),
            e,
            row.get("mi_error"),
            flush=True,
        )
    return dict(**size, old_drift=drift.tolist(), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    device = p.parse_args().device
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    report = {"programs": test_programs(device), "matrix": matrix_test(device)}
    (OUT / ("gated_" + device + ".json")).write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
