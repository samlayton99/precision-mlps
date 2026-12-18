"""Reproduce the v0 address stresses with higher-dimensional cap queries.

Run from the root with python -m experiments.quill_cpu.recall. Synthetic
programs use the same permutation, operations and four probes as v0.
"""

import io
import json
from time import perf_counter

import numpy as np
import torch

from experiments.quill_machine.stress.catalog import reference
from experiments.quill_machine.stress.common import SEED, digest, timed
from src.quill_cpu.catalog import ROOT, frozen_machine
from src.quill_cpu.recurrent import RecurrentCPU
from src.quill_machine import Instruction, frame, unpack

OUT = ROOT.parent / "quill_cpu" / "recall.json"


def scripted(model):
    buf = io.BytesIO()
    torch.jit.save(torch.jit.script(model.eval()), buf)
    size = buf.tell()
    buf.seek(0)
    return torch.jit.load(buf), size


def counts(actual, expected):
    same = (actual == expected).all(1)
    blank = (actual == 0.0).all(1)
    return {
        "probes": len(actual),
        "correct": int(same.sum()),
        "rejected": int(blank.sum()),
        "wrong": int((~same & ~blank).sum()),
    }


def stress(cpu, keys, pages, generator):
    out = {}
    ids = torch.randint(len(keys), (4096,), generator=generator)
    q = keys[ids]
    noise = torch.randn(q.shape, generator=generator, dtype=q.dtype)
    noise /= noise.norm(dim=1, keepdim=True)
    for r in (0.12, 0.25, 0.5, 0.75):
        out[f"unit_noise_x_{r}"] = counts(cpu.recall(q + r * noise), pages[ids])
    # Test every possible single flip, plus contiguous bursts. All keys
    # have entries +/-1/8. A burst of d flips has cosine 1 - d/32.
    for d in (1, 2, 6, 7):
        faults = torch.arange(64)[:, None] - torch.arange(64)
        signs = 1.0 - 2.0 * (faults.remainder(64) < d).double()
        burst = (keys[:, None] * signs).flatten(0, 1)
        out[f"flip_{d}"] = counts(cpu.recall(burst), pages.repeat_interleave(64, 0))
    i, j = torch.triu_indices(len(keys), len(keys), 1)
    for name, perturbed in {
        "midpoint": (keys[i] + keys[j]) / 2.0,
        "tiny": keys * 0.249,
        "wrong_valid_cue": keys.roll(1, 0),
    }.items():
        out[name] = counts(
            cpu.recall(perturbed), pages[i] if name == "midpoint" else pages
        )
    hits = 0
    for _ in range(100):
        u = torch.randn(1000, 64, generator=generator, dtype=keys.dtype)
        hits += int(cpu.recall(u / u.norm(dim=1, keepdim=True)).any(1).sum())
    out["unrelated_unit"] = {"probes": 100000, "accepted": hits}
    return out


def named(machine):
    from src.quill_cpu.laws import encode
    from src.quill_cpu.standard import build_cpu
    from src.quill_cpu.standard import programs as catalog

    programs = catalog()
    source = build_cpu()
    net, size = scripted(source)
    keys = net.reader.weights
    pages = encode(source.machine, programs.values(), ())
    assert torch.equal(net.recall(keys), pages)
    old = torch.jit.load(str(ROOT / "stress" / "workloads.pt"))
    assert torch.equal(old.signs, net.legacy_signs[: len(old.signs)])
    assert torch.equal(net.recall(keys[: len(old.signs)]), old.recall(old.signs / 4))
    noise = stress(net, keys, pages, torch.Generator().manual_seed(SEED))
    for k in ("flip_1", "flip_2", "flip_6", "unit_noise_x_0.5"):
        assert noise[k]["correct"] == noise[k]["probes"]
    for k in ("flip_7", "midpoint", "tiny"):
        assert noise[k]["rejected"] == noise[k]["probes"]
    _, latency = timed(net.recall, keys[:1], repeats=9)
    return {
        "programs": len(keys),
        "bytes": size,
        "threshold": net.reader.threshold,
        "templates": len(net.dictionary),
        "decoded": len(pages),
        "stress": noise,
        "single_recall": latency,
    }


def capacity(machine, count, threshold):
    nums = np.random.default_rng(SEED + 1).permutation(65536)[:count]
    digits = (nums[:, None] >> (2 * np.arange(8))) & 3
    inst = [
        [Instruction("zip", 0, 0, j, f) for f in ("product", "heat", "wave", "flux")]
        for j in range(1, 5)
    ]
    programs = ([inst[i % 4][d] for i, d in enumerate(row)] for row in digits)
    model = RecurrentCPU(machine, programs, threshold=threshold)
    net, size = scripted(model)
    # Independent expected tape assembled once per unique stage/operand.
    commands = torch.tensor(
        [[i.encode(machine.registers) for i in row] for row in inst]
    )
    pages = torch.zeros(count, machine.capacity, machine.fields, dtype=torch.double)
    pages[:, :8] = commands[torch.arange(8) % 4, torch.from_numpy(digits)]
    x = np.random.default_rng(SEED + 25).uniform(-0.85, 0.85, (5, 4))
    ref = reference(digits, x)
    h = frame(
        machine,
        {i: v.reshape(2, 2) for i, v in enumerate(x)},
        key=machine.bank.keys[15],
    )
    keys = net.reader.weights
    _, latency = timed(net.recall, keys[:1], repeats=9)
    _, run_time = timed(net.routed, keys[:1], h, repeats=5)
    start = perf_counter()
    worst = 0.0
    for i in range(0, count, 128):
        cues = keys[i : i + 128].clone()
        cues[:, 0].neg_()
        out = net.routed(cues, h.expand(len(cues), -1))
        assert torch.equal(out[:, 17 : net.prefix], pages[i : i + len(cues)].flatten(1))
        ok, values, support = unpack(machine, out)
        assert (ok == 1.0).all() and support[:, 0].all()
        error = np.max(np.abs(values[:, 0].flatten(1).numpy() - ref[i : i + len(cues)]))
        assert error < 1e-9
        worst = max(worst, float(error))
    return {
        "programs": count,
        "bytes": size,
        "threshold": threshold,
        "one_flip_exact_tapes": count,
        "correct_executions": count,
        "worst_abs_error": worst,
        "all_seconds": perf_counter() - start,
        "single_recall": latency,
        "single_routed": run_time,
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    machine = frozen_machine()
    results = {
        "seed": SEED,
        "threads": 1,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "v0_sha256": digest(ROOT / "matrix_machine.pt"),
        "named": named(machine),
        "capacity": [],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for count, threshold in [(16, 0.8), (256, 0.85), (4096, 0.90), (65536, 0.92)]:
        row = capacity(machine, count, threshold)
        print(
            count, row["bytes"], row["all_seconds"], row["worst_abs_error"], flush=True
        )
        results["capacity"].append(row)
        OUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
