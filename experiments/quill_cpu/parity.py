"""Compare all v0 catalog entries to the frozen export. No v0 files are regenerated."""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.quill_machine.stress.common import load
from experiments.quill_machine.stress.suite import batches, check
from experiments.quill_machine.stress.workloads import cases
from src.quill_cpu.catalog import resident
from src.quill_cpu.circuit import Circuit
from src.quill_cpu.standard import build_cpu
from src.quill_machine import frame, library, unpack

OUT = Path(__file__).resolve().parents[2] / "results/quill_cpu"
TOL = 1e-9


def fixtures(machine, n, seed):
    rng = np.random.default_rng(seed)
    a = 0.94 * np.eye(n) + rng.uniform(0, 0.04, (n, n)) / n
    b = rng.uniform(0.01, 0.4, (n, n))
    mask = (np.ones((n, n)), rng.uniform(size=(n, n)) < 0.5)
    inputs = []
    for name, program in library().items():
        data = {0: a, 1: b, 3: mask}
        if name in (
            "distances",
            "reachability",
            "all_pairs",
            "boolean",
            "row_max",
            "intersection",
        ):
            data[0] = (a, rng.uniform(size=(n, n)) < 0.5)
        inputs.append(frame(machine, data, program=program))
    tasks = list(cases(n, seed))
    inputs += [frame(machine, t.data, program=t.program) for t in tasks]
    return torch.cat(inputs), tasks


def compare(machine, actual, ref, tasks, names):
    ok, x, p = unpack(machine, actual)
    ok0, x0, p0 = unpack(machine, ref)
    assert torch.equal(actual[:, : machine.prefix], ref[:, : machine.prefix])
    assert torch.equal(ok, ok0) and torch.equal(p, p0) and ok.all()
    diff = (x - x0).abs().amax((1, 2, 3))
    assert torch.isfinite(diff).all() and diff.max() < TOL, (
        names[int(diff.argmax())],
        float(diff.max()),
    )
    errors = []
    for i, t in enumerate(tasks, start=len(library())):
        assert names[i] == t.name
        status, err = check(t, bool(ok[i]), x[i], p[i])
        assert status == "correct", (status, t.name, err)
        errors.append(err)
    return {"max_delta": float(diff.max()), "max_reference_error": max(errors)}


@torch.inference_mode()
def main():
    model = load()
    net = build_cpu()
    machine = net.machine
    programs = resident()
    names = list(programs)
    cpu = torch.jit.script(net)
    circuits = [Circuit(machine, p) for p in programs.values()]
    rows = []
    for n, seeds in batches():
        for seed in seeds:
            h, tasks = fixtures(machine, n, seed)
            ref = model.routed(h)
            # Prove the caller supplies no correct program metadata.
            blank = h.clone()
            blank[:, : machine.prefix] = 0
            cues = cpu.reader.weights[: len(programs)].clone()
            cues[:, :6] *= -1
            actual = {
                "wired": torch.cat(
                    [c(row) for c, row in zip(circuits, blank.split(1), strict=True)]
                ),
                "routed": cpu.routed(cues, blank),
            }
            if n <= 3:
                actual["strict"] = cpu(cues, blank)
            for path, y in actual.items():
                stats = compare(machine, y, ref, tasks, names)
                rows.append(dict(n=n, seed=seed, path=path, **stats))
        print(n, rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "names": names,
        "torch": torch.__version__,
        "tolerance": TOL,
        "rows": rows,
    }
    (OUT / "parity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for mode in ("wired", "routed", "strict"):
        tests = [r for r in rows if r["path"] == mode]
        print(
            mode,
            len(tests) * len(names),
            max(r["max_delta"] for r in tests),
            max(r["max_reference_error"] for r in tests),
        )


if __name__ == "__main__":
    main()
