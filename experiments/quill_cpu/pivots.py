"""Run from the repository root with python -m experiments.quill_cpu.pivots."""

import json
import platform
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn.functional import normalize

from src.quill_cpu.pivot import PivotCircuit

SEED = 20261218
GAMMA = 0.3
REPEATS = 8
RHS = 2
CUE_RADIUS = 0.59
OUTPUT = Path(__file__).resolve().parents[2] / "results/quill_cpu/pivots.json"


def batch(net, generator):
    def rand(*dims):
        return torch.rand(*dims, generator=generator, dtype=torch.float64)

    n = net.n
    eye = torch.eye(n, dtype=torch.float64)
    matrix = 0.91 * eye + (0.1 * rand(n, n) - 0.05) / n
    b = 0.6 * rand(n, RHS) - 0.3
    p = rand(n, n) * (rand(n, n) > 0.55) + 0.05 * eye
    p = p / p.sum(1, keepdim=True)
    mass = 0.1 + 0.2 * rand(n, 1)
    q = mass * p
    exits = rand(n, RHS)
    exits = (1 - mass) * exits / exits.sum(1, keepdim=True)
    rewards = 2 * rand(n, RHS) - 1

    keys = net.keys
    noise = torch.randn(keys.shape, generator=generator, dtype=keys.dtype)
    args = (
        keys + CUE_RADIUS * normalize(noise),
        torch.stack((matrix, matrix, matrix, q, q, p)),
        torch.stack((b, b, b, exits, exits, rewards)),
    )
    # Construct all references outside the circuit and timed section.
    m = torch.stack((matrix, matrix.T, matrix, eye - q, eye - q, eye - GAMMA * p))
    columns = torch.eye(n, RHS, dtype=torch.float64)
    r = torch.stack((b, b, columns, exits, torch.ones_like(b), rewards))
    return args, m, r


def counts(net, graph):
    depth = {}
    ops = Counter()
    for node in graph.nodes:
        tanh = node.target == torch.ops.aten.tanh.default
        incoming = (depth[src] for src in node.all_input_nodes)
        depth[node] = int(tanh) + max(incoming, default=0)
        if node.op == "call_function":
            ops[str(node.target)] += 1
    n = net.n
    updates = sum(n * (k + net.rhs) for k in range(n))
    pairs = 2 * (updates + n - 1)
    calls = ops["aten.tanh.default"]
    assert calls == n + (n - 1).bit_length()
    assert ops["aten.linear.default"] == 2 * calls + 2
    return {
        "gate_fp64_scalars": sum(t.numel() for t in net.gate.buffers()),
        "total_fp64_scalars": sum(t.numel() for t in net.buffers()),
        "positions_updated_per_system": updates,
        "determinant_products_per_system": n - 1,
        "local_mlp_evaluations_per_system": pairs,
        "tanh_scalars_per_system": pairs * net.gate.first.shape[0],
        "scheduled_tanh_calls": calls,
        "longest_tanh_dependency_chain": max(depth.values()),
        "linear_calls_including_controls": ops["aten.linear.default"],
    }


def errors(x, det, m, r):
    fields = {
        "solution": (x - torch.linalg.solve(m, r)).abs().amax((1, 2)),
        "determinant": (det - torch.linalg.det(m)).abs(),
        "residual": (m @ x - r).abs().amax((1, 2)),
    }
    # Independent walk sum for the three graph tasks. Powers 0 through 40.
    transition = torch.eye(x.size(1), dtype=x.dtype) - m[3:]
    paths = r[3:]
    for _ in range(40):
        paths = r[3:] + transition @ paths
    result = {label: values.tolist() for label, values in fields.items()}
    result["walk_sum"] = (x[3:] - paths).abs().amax((1, 2)).tolist()
    result["exit_mass"] = [(x[3].sum(-1) - 1).abs().max().item()]
    return result


def run_size(n):
    generator = torch.Generator().manual_seed(SEED + n)
    net = PivotCircuit(n, rhs=RHS, gamma=GAMMA).eval()
    warmup, _, _ = batch(net, generator)
    program = torch.export.export(net, warmup)
    summary = counts(net, program.graph)
    run = program.module()
    for actual, expected in zip(run(*warmup), net(*warmup)):
        assert torch.equal(actual, expected)
    # Reuse this same export on a silent cue, an ambiguous cue, a nonfinite
    # ignored operand, a closed class, bad probability mass and a bad pivot.
    cues, a, b = [t.clone() for t in warmup]
    cues[0] = 0
    cues[1] = (net.keys[1] + net.keys[2]) / 2
    b[2, 0, 0] = float("nan")
    a[3] = torch.eye(n)
    b[3] = 0
    b[4] = 0
    cues[5] = net.keys[0]
    a[5, 0, 0] = 0.67
    x, det, ok = run(cues, a, b)
    assert not ok.any() and not x.any() and not det.any()

    elapsed, maxima = [], {}
    for _ in range(REPEATS):
        args, m, r = batch(net, generator)
        start = perf_counter()
        x, det, ok = run(*args)
        elapsed.append((perf_counter() - start) * 1000)
        assert ok.all()
        for field, values in errors(x, det, m, r).items():
            assert all(error < 1e-9 for error in values)
            previous = maxima.get(field, [0] * len(values))
            maxima[field] = [max(a, b) for a, b in zip(previous, values)]
    labels = {"walk_sum": net.names[3:], "exit_mass": ("absorb",)}
    return {
        "n": n,
        **summary,
        "accepted": REPEATS * len(net.names),
        "rejected_and_zeroed": len(net.names),
        "median_ms_per_mixed_batch": median(elapsed),
        "median_ms_per_system_amortized": median(elapsed) / len(net.names),
        "max_absolute_errors": {
            field: dict(zip(labels.get(field, net.names), values, strict=True))
            for field, values in maxima.items()
        },
    }


def main():
    torch.set_num_threads(1)
    report = {
        "seed_plus_n": SEED,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "dtype": "float64",
        "torch_threads": torch.get_num_threads(),
        "rhs": RHS,
        "discount": GAMMA,
        "batch_order": PivotCircuit.names,
        "cue_noise_l2": CUE_RADIUS,
        "timing": "CPU torch.export module, one warmup and one rejection batch excluded, no compile or reference time",
        "timed_batches_per_size": REPEATS,
        "results": [],
    }
    with torch.no_grad():
        for n in (2, 4, 8, 12, 16):
            record = run_size(n)
            report["results"].append(record)
            print(n, record["median_ms_per_mixed_batch"], flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
