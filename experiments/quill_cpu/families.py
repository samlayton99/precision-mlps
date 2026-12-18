"""Fresh pair laws, mixed programs, portable export audits and scaling checks."""

import json
from collections import Counter

import torch

from experiments.quill_machine.stress.common import timed
from src.quill_cpu.catalog import frozen_machine, resident
from src.quill_cpu.circuit import Circuit, Family
from src.quill_cpu.native import fused
from src.quill_cpu.pivot import PivotCircuit
from src.quill_cpu.standard import build_cpu, pair_laws, pair_programs
from src.quill_machine import Instruction as I
from src.quill_machine import frame, unpack
from src.quill_machine.compact import build_machine

from .parity import OUT, fixtures
from .pivots import batch, errors


def pair_family(machine):
    """Network reliability and three kernels in two shared nonlinear stages."""
    return Family(machine, pair_programs(), laws=pair_laws()).eval()


def pair_inputs(model, machine, n, seed):
    g = torch.Generator().manual_seed(seed)
    u, v = torch.rand(2, n, n, generator=g, dtype=torch.double) * (0.85 / n**0.5)
    h = frame(machine, {0: u, 1: v}, key=machine.bank.keys[15]).repeat(4, 1)
    h[:, : machine.prefix] = 0
    a, b = u[:, :, None], v[None, :, :]
    expected = torch.stack(
        (
            1.0 - (1.0 - 0.2 * a * b).prod(1),
            (1.0 + 0.16 * (a - b).square()).prod(1).reciprocal(),
            torch.exp(-0.2 * (a - b).square().sum(1)),
            torch.exp(u @ v),
        )
    )
    cues = model.keys
    cues[:, :6].neg_()
    return (cues, h), expected


def audit(program):
    """Trace constant-weight sources and exclude numerical shortcuts on the data."""
    graph = program.graph
    depth = {}
    operators = Counter()
    constants = set(program.graph_signature.inputs_to_buffers)
    for node in graph.nodes:
        op = str(node.target)
        depth[node] = int(op == "aten.tanh.default") + max(
            (depth[i] for i in node.all_input_nodes), default=0
        )
        if node.op != "call_function":
            continue
        operators[op] += 1
        if op == "aten.linalg_vector_norm.default" or op == "aten.div.Tensor":
            assert node.args[0].name == "cue"
            continue
        assert not any(
            bad in op
            for bad in (
                "linalg",
                "reciprocal",
                "nonzero",
                "gather",
                "index",
                "item.",
                "cond",
                "while_loop",
                "exp.",
                "log.",
                "pow.",
                "prod.",
                "bmm",
            )
        )
        if op.startswith("aten.mul."):
            assert type(node.args[1]) in (float, int)
        if op in ("aten.linear.default", "aten.matmul.default", "aten.mm.default"):
            weight = node.args[1]
            while weight.target in (
                torch.ops.aten.slice.Tensor,
                torch.ops.aten.numpy_T.default,
            ):
                weight = weight.args[0]
            assert weight.name in constants, weight.name
    return {"operators": dict(operators), "max_tanh_depth": max(depth.values())}


def circuit_audits(machine):
    programs = resident()
    frames, _ = fixtures(machine, 3, 312)
    result = {}
    for i, (name, program) in enumerate(programs.items()):
        net = Circuit(machine, program)
        h = frames[i : i + 1]
        graph = torch.export.export(net, (h,))
        result[name] = audit(graph)
        torch.testing.assert_close(graph.module()(h), net(h), rtol=0, atol=1e-12)
    return result


def measure_family(machine, full):
    net = pair_family(machine)
    native = fused(net)
    args, _ = pair_inputs(net, machine, 3, 38)
    graph = torch.export.export(net, args)
    check = audit(graph)
    assert check["max_tanh_depth"] == 2
    peak = 0.0
    for seed in range(8):
        args, expected = pair_inputs(net, machine, 3, seed)
        # Change the order after tracing. The model has no fixed example-to-program association.
        order = torch.tensor([(j + seed) % 4 for j in range(4)])
        y = graph.module()(args[0][order], args[1])
        ok, x, _ = unpack(machine, y)
        assert ok.all()
        peak = max(peak, float((x[:, 3] - expected[order]).abs().max()))
    rows = []
    for n in (4, 8, 16) if full else (4, 8, 16, 32, 64):
        args, expected = pair_inputs(net, machine, n, 100 + n)
        row = {"n": n}
        for label, layer in (("portable", net), ("native", native)):
            if n > 16 and label == "portable":
                continue
            y, t = timed(layer, *args, repeats=3)
            ok, x, _ = unpack(machine, y)
            assert ok.all()
            err = float((x[:, 3] - expected).abs().max())
            peak = max(peak, err)
            row[label] = {"ms_per_batch": t["median_ms"], "max_abs": err}
        rows.append(row)
    assert peak < 1e-9
    return {
        "names": net.names,
        "scalars": sum(t.numel() for t in net.buffers()),
        "width": net.features.last.shape[1],
        "max_error": peak,
        "graph": check,
        "rows": rows,
    }


def pivot_scale(machine):
    rows = []
    for n in (4, 8, 16, 32, 64):
        net = PivotCircuit(n, machine=machine)
        fast = fused(net)
        args, m, r = batch(net, torch.Generator().manual_seed(n))
        (x, det, ok), ts = timed(fast, *args, repeats=3)
        assert ok.all()
        worst = {label: max(values) for label, values in errors(x, det, m, r).items()}
        assert max(worst.values()) < 1e-9
        _, baseline = timed(torch.linalg.solve, m, r, repeats=5)
        rows.append(
            {
                "n": n,
                "errors": worst,
                "ms_per_six": ts["median_ms"],
                "torch_solve_ms_per_six": baseline["median_ms"],
                "gate_scalars": sum(t.numel() for t in net.gate.buffers()),
            }
        )
    return rows


def drift(machine):
    p = [I("zip", 0, 0, 1, "flux", repeat=0)] * 12
    original = torch.jit.script(machine)
    y = torch.ones(8, 8, dtype=torch.double)
    rows = []
    for x0 in (0.0, 1e-12, 0.001):
        x = torch.full_like(y, x0)
        h = frame(machine, {0: x, 1: y}, program=p)
        for _ in range(96):
            x = torch.sin(1.4 * x)
        row = {"x0": x0, "truth": float(x[0, 0])}
        for label, net in (
            ("release", original.routed),
            ("wired", Circuit(machine, p)),
            ("odd", Circuit(machine, p, odd=["flux"])),
        ):
            ok, values, _ = unpack(machine, net(h))
            assert ok.all()
            row[label] = float(values[0, 0, 0, 0])
        rows.append(row)
    assert rows[0]["odd"] == 0.0
    return rows


def mixed_installation(source, cpu):
    family = Family.from_cpu(source, pair_programs())
    fast = fused(family)
    report = []
    for n in (4, 8, 16):
        args, expected = pair_inputs(family, source.machine, n, 41 + n)
        row = {"n": n}
        for label, fn in (
            ("strict", cpu),
            ("routed", cpu.routed),
            ("family", family),
            ("fused", fast),
        ):
            if label == "strict" and n > 8:
                continue
            y, elapsed = timed(fn, *args, repeats=3)
            ok, x, _ = unpack(source.machine, y)
            assert ok.all()
            torch.testing.assert_close(x[:, 3], expected, atol=1e-9, rtol=0)
            row[label] = elapsed["median_ms"]
        report.append(row)
    return report


def main():
    torch.set_num_threads(1)
    machine = frozen_machine()
    OUT.mkdir(parents=True, exist_ok=True)
    source = build_cpu()
    cpu = torch.jit.script(source)
    report = {"torch": torch.__version__, "threads": 1, "drift": drift(machine)}
    h = fixtures(machine, 2, 83)[0][:2]
    q = cpu.reader.weights[:2].clone()
    graph = torch.export.export(source, (q, h))
    report["strict"] = audit(graph)
    torch.testing.assert_close(
        graph.module()(q.flip(0), h), cpu(q.flip(0), h), rtol=0, atol=1e-10
    )
    report["mixed_ms"] = mixed_installation(source, cpu)
    report["pivot_scale"] = pivot_scale(machine)
    print("pivot", report["pivot_scale"][-1], flush=True)
    for label, source in (("compact", machine), ("full", build_machine(full=True))):
        report[label] = measure_family(source, label == "full")
        print(label, report[label]["max_error"], flush=True)
    report["circuits"] = circuit_audits(machine)
    (OUT / "families.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with torch.no_grad():
        main()
