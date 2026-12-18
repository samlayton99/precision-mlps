"""One-thread comparisons on the same tensors. Excludes installation and capture."""

import json
import platform
import statistics
import time

import torch

from experiments.quill_machine.stress.common import load, timed
from src.quill_cpu.catalog import frozen_machine, resident
from src.quill_cpu.circuit import Circuit
from src.quill_cpu.native import fused
from src.quill_cpu.standard import build_cpu
from src.quill_machine.native import accelerated

from .parity import OUT, fixtures


def measure(fn, args, ref, count=5):
    y, stats = timed(fn, *args, repeats=count)
    torch.testing.assert_close(y, ref, rtol=0, atol=1e-9)
    return stats["median_ms"]


def main():
    base = load()
    machine, programs = frozen_machine(), resident()
    native = accelerated(machine, threads=1)
    cpu = torch.jit.script(build_cpu())
    rows = []
    for n in (4, 8, 16, 32):
        inputs, _ = fixtures(machine, n, 1234 + n)
        for name in (
            "all_pairs",
            "plus_times",
            "survival",
            "lu",
            "commutator",
            "HMM forward",
            "nonlinear network (8)",
            "kernel_fold",
        ):
            if name == "kernel_fold" and n > 16:
                continue
            i = list(programs).index(name)
            h = inputs[i : i + 1]
            q = cpu.reader.weights[i : i + 1].clone()
            ref = base.routed(h)
            assert ref[0, 16] == 1
            fixed = Circuit(machine, programs[name]).eval()
            start = time.perf_counter()
            graph = torch.jit.trace(fixed, (h,), check_trace=False)
            trace_ms = 1000 * (time.perf_counter() - start)
            fast = torch.jit.trace(fused(fixed), (h,), check_trace=False)
            # Warm up both TorchScript plans before measurement.
            for _ in range(3):
                graph(h)
                fast(h)
                cpu.routed(q, h)
                native.routed(h)
            row = {
                "n": n,
                "program": name,
                "scalars": sum(p.numel() for p in fixed.buffers()),
                "trace_ms": trace_ms,
            }
            for label, model, args in (
                ("v0", base.routed, (h,)),
                ("native", native.routed, (h,)),
                ("cue", cpu.routed, (q, h)),
                ("fixed", graph, (h,)),
                ("fused", fast, (h,)),
            ):
                row[label] = measure(model, args, ref)
            row["gain"] = row["v0"] / row["fixed"]
            row["native_gain"] = row["native"] / row["fused"]
            rows.append(row)
            print(
                name,
                n,
                *(round(row[k], 3) for k in ("v0", "native", "cue", "fixed", "fused")),
                flush=True,
            )
    report = {
        "torch": torch.__version__,
        "cpu": platform.machine(),
        "threads": torch.get_num_threads(),
        "median_of": 5,
        "unit": "ms per frame",
        "rows": rows,
        "median_speedup": {
            k: statistics.median(row[k] for row in rows)
            for k in ("gain", "native_gain")
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with torch.no_grad():
        main()
