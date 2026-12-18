"""Time-shared and position-shared programs, installation and controlled noise."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.special import ellipj

from src.quill_machine import Instruction, frame, unpack
from src.quill_machine.native import accelerated
from src.quill_v1.compiler import Compiler
from src.quill_v1.contraction import AddressedBank, GatedBank
from src.quill_v1.layers import CapReader, SelectedPrograms
from src.quill_v1.memory import directions

from .bench import OUT, V0, err, export, timing
from .gated import distill


def catalog(device):
    """Different horizons of the same flow. They are not independent algorithms."""
    total = 256
    horizons = np.linspace(0.125, 3.0, total)

    def trajectory(pairs):
        def rhs(_, y):
            q, v = y.reshape(2, -1)
            return np.stack([v, -np.sin(q)]).ravel()

        solution = solve_ivp(
            rhs,
            (0.0, 3.0),
            (0.45 * pairs.T).ravel(),
            method="DOP853",
            rtol=3e-14,
            atol=1e-15,
            t_eval=horizons,
        )
        assert solution.success
        return solution.y[: len(pairs)]

    t = perf_counter()
    reference = Compiler(31, 32).compile(trajectory, [str(s) for s in horizons])
    bank = distill(reference, "accurate")
    construction = perf_counter() - t
    gen = torch.Generator().manual_seed(134)
    results = []
    for count in (8, 64, 256):
        # Use a range of horizons even in the smaller catalogs.
        ix = torch.linspace(0, total - 1, count).long()
        sub = GatedBank(bank.slope, bank.offsets, bank.left[ix], bank.right[ix])
        keys = directions(count, 128).float()
        reader = CapReader(keys, 0.8 if count <= 64 else 0.9)
        all_model = SelectedPrograms(sub, reader).to(device)
        one = AddressedBank(sub.cpu(), keys, reader.threshold)
        saved, info = export(one, "horizons_" + str(count))
        saved.to(device)
        all_model.to(device)
        # Independent elliptic solution for initial angle 0 and random velocity.
        v = torch.rand((count, 16), generator=gen, dtype=torch.double) * 2 - 1
        pairs = torch.stack([torch.zeros_like(v), v], dim=-1)
        sn = ellipj(horizons[ix.numpy(), None], (0.45 * v.numpy() / 2) ** 2)[0]
        truth = torch.tensor(2 * np.arcsin(0.45 * v.numpy() / 2 * sn), device=device)
        noise = torch.nn.functional.normalize(
            torch.randn(keys.shape, generator=gen, dtype=keys.dtype), dim=-1
        )
        cue = (keys + 0.4 * noise).to(device)
        out, ok = saved(cue, pairs.to(device))
        assert ok.all() and err(out, truth) < 1e-9
        info.update(count=count, max_err=err(out, truth), time=[])
        for batch, items in ((1, 1), (1, 256), (32, 32)):
            q = cue[torch.arange(batch, device=device) % count]
            xy = (
                torch.rand((batch, items, 2), generator=gen, dtype=torch.double).to(
                    device
                )
                * 2
                - 1
            )
            (x, ok1), ta = timing(device, all_model, q, xy)
            (y, ok2), ts = timing(device, saved, q, xy)
            assert ok1.all() and ok2.all() and err(x, y) < 1e-10
            info["time"].append(
                {"batch": batch, "items": items, "all_heads": ta, "select_first": ts}
            )
        print(
            "catalog",
            count,
            info["archive"],
            info["max_err"],
            [
                (
                    round(r["all_heads"]["median_us"]),
                    round(r["select_first"]["median_us"]),
                )
                for r in info["time"]
            ],
            flush=True,
        )
        results.append(info)
    return {
        "rows": results,
        "build_seconds": construction,
        "horizons": horizons.tolist(),
    }


def same_task(device):
    """Same operands, two angles/velocities or a matrix sum. Include cue checks."""
    old = torch.jit.load(str(V0 / "matrix_machine.pt"))
    native = accelerated(old, 4) if device == "cpu" else old.to(device)
    slot = json.loads((V0 / "stress/workloads.json").read_text())["catalog"][
        "names"
    ].index("pendulum (6)")
    commands = torch.jit.load(str(V0 / "stress/workloads.pt")).to(device)
    net = torch.jit.load(str(OUT / "gated_accurate.pt")).to(device)
    matrix = torch.jit.load(str(OUT / "matrix_gated.pt"))
    keys = directions(24).float()
    mx, _ = export(AddressedBank(matrix, keys), "matrix_addressed")
    mx.to(device)
    gen = torch.Generator().manual_seed(31529)
    result = []
    for n in (8, 16, 32, 64):
        x = torch.rand((n, n, 2), generator=gen, dtype=torch.double).to(device) * 2 - 1
        args = {i: 0.45 * x[..., i] for i in (0, 1)}
        h = commands.enter(frame(native, args, key=commands.signs[slot] / 4))
        y, t0 = timing(device, native.routed, h, times=7)
        ok, D, _ = unpack(native, y)
        # Two simultaneous requests, one for each output, inc. retrieval.
        q = net.reader.weights[6:8]
        xy = x.reshape(1, n * n, 2).expand(2, -1, -1).contiguous()
        (y, valid), t1 = timing(device, net, q, xy)
        e = err(y.reshape(2, n, n), D[0, :2])
        assert ok.all() and valid.all() and e < 1e-9
        a, b = (x[..., 0] + 1) / 2, (x[..., 1] + 1) / 2
        cmd = [Instruction("mxm", 2, 0, 1, "log_survival")]
        mh = frame(native, {0: a, 1: b}, program=cmd)
        my, m0 = timing(device, native.routed, mh, times=3)
        mok, D, _ = unpack(native, my)
        (out, valid), m1 = timing(
            device, mx.contract, keys[6:7].to(device), a[None], b[None]
        )
        e2 = err(out[0], D[0, 2])
        assert mok.all() and valid.all() and e2 < 1e-8
        result.append(
            {
                "n": n,
                "flow": {"v0": t0, "v1": t1, "max_abs": e},
                "survival": {"v0": m0, "v1": m1, "max_abs": e2},
            }
        )
        print(
            "matched", n, [round(t["median_us"]) for t in (t0, t1, m0, m1)], flush=True
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    device = parser.parse_args().device
    torch.set_num_threads(1)
    stats = {"matched": same_task(device), "catalog": catalog(device)}
    (OUT / ("scale_" + device + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
