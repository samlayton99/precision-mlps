"""Compare only matching outputs. Execute every model on exactly the same data."""

import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from src.quill_cpu.catalog import frozen_machine, resident
from src.quill_cpu.circuit import Circuit, Family
from src.quill_cpu.native import fused
from src.quill_cpu.pivot import PivotCircuit
from src.quill_cpu.standard import pair_laws, pair_programs
from src.quill_layer import catalog
from src.quill_machine import frame, unpack

from .cases import PAIRS, SEED, SYSTEMS, TOL, check, inputs, keys, system, truth

OUT = Path(__file__).resolve().parents[2] / "results/quill_layer"
V0 = OUT.parent / "quill_machine/stress/workloads.pt"
V0_SHA256 = "a992fdb0119c59b5151e89f2774b29918937fd75970002113f197cfc90c1c4d8"
OVERLAP = {
    "matmul": "plus_times",
    "min_plus": "min_plus",
    "boolean": "boolean",
    "reachability": "reachability",
    "apsp": "all_pairs",
    "row_max": "row_max",
    "widest": "widest paths",
    "reliable": "reliable paths",
    "lu": "lu",
}
PIVOTS = (
    "solve",
    "transpose_solve",
    "inverse_columns",
    "absorb",
    "expected_time",
    "discounted_reward",
)
CROSS = ("matmul", "solve", "apsp", "two_hop")


def timed(fn, args, repeats):
    for _ in range(2):
        fn(*args)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        actual = fn(*args)
        times.append(1000 * (perf_counter() - start))
    return actual, {"median_ms": median(times), "calls_ms": times}


def conventional_pairs(a, b):
    u, v = a[:, :, :, None], b[:, None, :, :]
    return torch.stack(
        (
            1 - (1 - 0.2 * u[0] * v[0]).prod(1),
            (1 + 0.16 * (u[1] - v[1]).square()).prod(1).reciprocal(),
            (-0.2 * (u[2] - v[2]).square().sum(1)).exp(),
            (a[3] @ b[3]).exp(),
        )
    )


def optional_affine_lu(a, expected, repeats):
    """This earlier specialization is kept locally on some machines only."""
    filename = f"affine_{a.size(1)}.pt"
    path = OUT.parent / "quill_lu" / filename
    if not path.is_file():
        return {"skipped": f"Missing optional results/quill_lu/{filename}"}
    affine = torch.jit.load(str(path), map_location="cpu")
    (lower, upper), info = timed(affine, (a[0],), repeats)
    packed = (lower.tril(-1) + upper)[None]
    torch.testing.assert_close(packed, expected, atol=TOL, rtol=0)
    return dict(**info, error=(packed - expected).abs().max().item())


class Prior:
    """Catch accidental v0 changes before benchmarking. Never overwrite old files."""

    def __init__(self):
        assert hashlib.sha256(V0.read_bytes()).hexdigest() == V0_SHA256
        self.stored = torch.jit.load(str(V0), map_location="cpu").eval()
        self.machine, self.programs = frozen_machine(), resident()
        self.pairs = fused(Family(self.machine, pair_programs(), laws=pair_laws()))
        self.fixed = fused(Circuit(self.machine, self.programs["plus_times"]))
        self.lu = fused(Circuit(self.machine, self.programs["lu"]))
        self.aps = Circuit(self.machine, self.programs["all_pairs"]).eval()

    def frames(self, names, data, stored):
        batch, outputs = [], []
        for name, a, b, p, q in zip(names, *data, strict=True):
            if stored:
                old = OVERLAP[name]
                cue = self.stored.signs[list(self.programs).index(old)] / 4
                outputs.append(self.programs[old][-1].dst)
            else:
                cue = self.machine.bank.keys[15]
                outputs.append(3)
            batch.append(frame(self.machine, {0: (a, p), 1: (b, q)}, key=cue))
        return torch.cat(batch), outputs

    def run(self, names, data, expected, repeats):
        a, b, *_ = data
        n = a.shape[1]
        row = {}

        def measure(label, fn, args, indices=None):
            out, info = timed(fn, args, repeats)
            if indices is not None:
                ok, y, mask = unpack(self.machine, out)
                idx = (torch.arange(len(indices)), indices)
                errors = check((y[idx], mask[idx].bool(), ok.bool()), expected)
                assert torch.equal(mask[idx], expected[1].double())
                assert (ok == 1).all()
            else:
                if isinstance(out, tuple):
                    out, det, ok = out
                    assert ok.all() and det.isfinite().all()
                torch.testing.assert_close(out, expected[0], atol=TOL, rtol=0)
                errors = [(out - expected[0]).abs().max().item()]
            row[label] = dict(**info, error=max(errors))

        if set(names) <= set(OVERLAP):
            h, indices = self.frames(names, data, True)
            if n <= 8:
                measure("v0_strict", self.stored, (h,), indices)
            if n <= 32:
                measure("v0_routed", self.stored.routed, (h,), indices)
            if names in (("matmul",), ("apsp",), ("lu",)):
                fixed = {"matmul": self.fixed, "apsp": self.aps, "lu": self.lu}[
                    names[0]
                ]
                traced = torch.jit.trace(fixed, (h,), check_trace=False)
                measure("v1_fixed", traced, (h,), indices)
                if names == ("matmul",):
                    measure("torch_bmm", torch.bmm, (a, b))
                elif names == ("lu",):
                    # Diagonally dominant fixtures never require a swap.
                    measure("torch_lu", lambda x: torch.linalg.lu_factor(x)[0], (a,))
                    if n in (8, 64):
                        row["affine_lu"] = optional_affine_lu(a, expected[0], repeats)
                else:
                    initial = a.masked_fill(data[2] == 0, torch.inf)

                    def floyd(x):
                        for k in range(n):
                            x = torch.minimum(
                                x, x[:, :, k : k + 1] + x[:, k : k + 1, :]
                            )
                        return torch.where(x.isfinite(), x, 0)

                    measure("torch_floyd_prepared", floyd, (initial,))
        elif names == PAIRS:
            h, indices = self.frames(names, data, False)
            measure("v1_pair_fused", self.pairs, (keys(self.pairs, names), h), indices)
            measure("torch_formulas", conventional_pairs, (a, b))
        elif names == SYSTEMS or names == ("solve",):
            layer = fused(PivotCircuit(n, rhs=n, gamma=0.4, machine=self.machine))
            cue = keys(layer, PIVOTS[: len(names)])
            measure("v1_pivot_fused", layer, (cue, a, b))
            systems = [system(*case) for case in zip(names, a, b, strict=True)]
            prepared = tuple(map(torch.stack, zip(*systems, strict=True)))
            measure("torch_solve_prepared", torch.linalg.solve, prepared)
        return row


def benchmark_row(model, prior, names, n, repeats=5):
    seed = SEED + 600 + n
    data = inputs(names, n, seed, sparse=names == tuple(OVERLAP))
    expected = truth(names, data)
    result = {"n": n, "names": names}
    args = (keys(model, names), *data)
    actual, times = timed(model, args, repeats)
    result["layer"] = dict(**times, error=max(check(actual, expected)))
    products = {p.name for p in catalog() if p.geometry == "product"}
    if set(names) <= products or set(names).isdisjoint(products):
        method = model.products if names[0] in products else model.pivots
        separate, times = timed(method, args, repeats)
        result[method.__name__] = dict(**times, error=max(check(separate, expected)))
    result.update(prior.run(names, data, expected, repeats))
    print(
        n,
        names[:2],
        {
            k: v["skipped"] if "skipped" in v else round(v["median_ms"], 4)
            for k, v in result.items()
            if isinstance(v, dict)
        },
        flush=True,
    )
    return result


@torch.no_grad()
def main():
    from .verify import reload_model

    torch.set_num_threads(1)
    model = reload_model(OUT / "layer.pt")
    prior = Prior()
    report = {
        "torch": torch.__version__,
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "v0_sha256": V0_SHA256,
        "layer_sha256": hashlib.sha256((OUT / "layer.pt").read_bytes()).hexdigest(),
        "v0_on_disk": V0.stat().st_size,
        "v0_tensor_bytes": sum(t.nbytes for t in prior.stored.state_dict().values()),
        "v0_comparison": OVERLAP,
        "v0_unmatched": sorted(set(prior.programs) - set(OVERLAP.values())),
        "unit": "ms per complete batch, CPU FP64, two warmups, input preparation and construction excluded",
        "rows": [],
    }
    # A prior pivot is 0.6 in this separate challenge, outside the older range.
    a, b, p, q = inputs(SYSTEMS, 4, SEED, sparse=False)
    legacy = fused(PivotCircuit(4, rhs=4, gamma=0.4, machine=prior.machine))
    old_ok = legacy(keys(legacy, PIVOTS), a, b)[2]
    assert not old_ok[-1]
    new = model(keys(model, SYSTEMS), a, b, p, q)
    check(new, truth(SYSTEMS, (a, b, p, q)))
    report["discounted_outside_v1_pivot"] = {
        "n": 4,
        "seed": SEED,
        "v1_accept": old_ok.tolist(),
        "layer_accept": new[2].tolist(),
    }
    for n in (4, 8, 16, 32, 64):
        groups = [("matmul",), ("apsp",), ("lu",), ("solve",), PAIRS, SYSTEMS, CROSS]
        if n <= 16:
            groups.append(tuple(OVERLAP))
        for names in groups:
            row = benchmark_row(model, prior, names, n, repeats=5 if n <= 32 else 3)
            report["rows"].append(row)
    (OUT / "timings.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
