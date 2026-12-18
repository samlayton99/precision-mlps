"""Compare tied contractions with ordinary recurrences and the frozen v0."""

import json
import platform
from hashlib import sha256

import torch

from experiments.quill_machine.stress.workloads import cases
from src.quill_cpu.catalog import frozen_machine, resident
from src.quill_layer.temporal import Temporal
from src.quill_machine import frame, unpack

from .benchmark import V0, V0_SHA256, timed
from .cases import DT, SEED, TOL, keys
from .verify import OUT, noisy, reload_model


def data(n, steps, seed, *, rhs=1):
    rng = torch.Generator().manual_seed(seed)
    a = torch.rand(5, n, n, generator=rng, dtype=DT)
    h = torch.rand(5, n, rhs, generator=rng, dtype=DT)
    e = torch.rand(5, steps, n, rhs, generator=rng, dtype=DT)
    # For the two chain recurrences, column j is the next-state law
    # conditioned on the old state j.
    a[:2] /= a[:2].sum(1, keepdim=True)
    h[:3] /= h[:3].sum(1, keepdim=True)
    e[:2] = 0.05 + e[:2] * 0.9
    # Source-row transition matrix with continuation probability .75.
    a[2] *= 0.75 / a[2].sum(1, keepdim=True)
    e[2] *= 0.25 / e[2].sum(1, keepdim=True)
    # Every vertex is at most .8 from 0 by a direct edge.
    a[3] *= 0.8
    h[3] = 1
    h[3, 0] = 0
    e[3] = 0
    # Keep the accumulated log survival inside [-1,1].
    a[4] /= a[4].sum(1, keepdim=True)
    e[4] *= 0.1
    return a, h, e


def reference(a, h, e):
    """One analytical recurrence per example, independent of layer code."""
    forward, maximum, affine, distances, exposure = h.unbind(0)
    for emissions, scores, forcing, _, external in e.transpose(0, 1):
        forward = emissions * (a[0] @ forward)
        maximum = scores * (a[1, :, :, None] * maximum).amax(1)
        affine = a[2].T @ affine + forcing
        distances = torch.minimum(distances, (a[3, :, :, None] + distances).amin(1))
        survival = (1.0 - 0.2 * a[4, :, :, None] * exposure).prod(1)
        exposure = 1.0 - (1.0 - external) * survival
    return torch.stack((forward, maximum, affine, distances, exposure))


def check(actual, expected):
    value, present, valid = actual
    assert valid.all() and present.all()
    torch.testing.assert_close(value, expected, atol=TOL, rtol=0)
    return (value - expected).abs().flatten(1).amax(1).tolist()


def mixed(model, n, steps, repeats=5):
    args = data(n, steps, SEED + n)
    expected, conventional = timed(reference, args, repeats)
    result, timing = timed(model, (noisy(model.keys, 0.599), *args), repeats)
    errors = check(result, expected)
    assert torch.equal(result[0], model(model.keys, *args)[0])
    return {
        "n": n,
        "steps": steps,
        "names": model.names,
        "errors": errors,
        "tied": timing,
        "conventional": conventional,
    }


def historical(model, stored, machine, programs, n, repeats=5):
    groups = (
        (("HMM forward", "Viterbi scores"), (0, 1), 4),
        (("personalized PageRank (6)", "fixed-point solve (6)"), (2, 2), 6),
        (("distances",), (3,), n),
    )
    # Regenerate the actual original workload inputs and references.
    fixtures = {}
    for case in cases(n, SEED + 1000 + n):
        fixtures[case.name] = case
        if case.name == "fixed-point solve (6)":
            break
    rows = []
    for labels, ids, steps in groups:
        legacy, expected, examples = [], [], []
        for label, j in zip(labels, ids, strict=True):
            if label == "distances":
                a, h, e = data(n, steps, SEED + 1000 + n)
                expected.append(reference(a, h, e)[j])
                examples.append((a[j], h[j], e[j]))
                planes = {0: a[j], 1: h[j].expand(n, n)}
            else:
                case = fixtures[label]
                assert case.program == programs[label]
                planes = case.data
                a = torch.as_tensor(planes[0], dtype=DT)
                h = torch.as_tensor(planes[1][:, :1], dtype=DT)
                if j == 2:
                    # New affine convention is A transpose. V0 uses A.
                    a = a.T
                    plane = 3 if label == "fixed-point solve (6)" else 2
                    e = torch.as_tensor(planes[plane][:, :1], dtype=DT).expand(
                        steps, -1, -1
                    )
                else:
                    e = torch.stack(
                        [
                            torch.as_tensor(planes[k + 2][:, :1], dtype=DT)
                            for k in range(steps)
                        ]
                    )
                expected.append(torch.as_tensor(case.answers[1][:, :1], dtype=DT))
                examples.append((a, h, e))
            address = stored.signs[list(programs).index(label)] / 4
            legacy.append(frame(machine, planes, key=address))
        expected = torch.stack(expected)
        args = tuple(map(torch.stack, zip(*examples, strict=True)))
        cue = keys(model, [model.names[j] for j in ids])
        new, timing = timed(model, (cue, *args), repeats)
        errors = check(new, expected)
        old, prior = timed(stored.routed, (torch.cat(legacy),), repeats)
        valid, y, mask = unpack(machine, old)
        before = y[:, 1, :, :1]
        assert (valid == 1).all() and (mask[:, 1] == 1).all(), (
            labels,
            n,
            valid,
            mask[:, 1].sum((1, 2)),
        )
        torch.testing.assert_close(
            y[:, 1], expected.expand(-1, -1, n), atol=TOL, rtol=0
        )
        gap = (new[0] - before).abs().flatten(1).amax(1).tolist()
        rows.append(
            {
                "n": n,
                "steps": steps,
                "v0_names": labels,
                "tied": timing,
                "v0_routed": prior,
                "errors": errors,
                "max_abs_vs_v0": gap,
            }
        )
    return rows


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    path = OUT / "layer.pt"
    layer = reload_model(path)
    model = Temporal(layer)
    assert set(model.state_dict()) == {"layer." + k for k in layer.state_dict()}
    assert sha256(V0.read_bytes()).hexdigest() == V0_SHA256
    stored = torch.jit.load(str(V0), map_location="cpu").eval()
    machine, programs = frozen_machine(), resident()
    results = {
        "torch": torch.__version__,
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
        "v0_sha256": V0_SHA256,
        "additional_buffers": 0,
        "mixed_cue_noise_l2": 0.599,
        "seed": SEED,
        "tolerance": TOL,
        "unit": "CPU FP64 milliseconds per batch. Two warmups. Excludes model, input and frame preparation.",
        "convention": "Original v0 stress cases for HMM, Viterbi, PageRank and fixed point. Dense distance fixtures. Affine receives transpose of v0 plane 0.",
        "mixed": [mixed(model, n, 6) for n in (4, 8, 16, 32, 64)],
        "matched": [
            row
            for n in (4, 8, 16)
            for row in historical(model, stored, machine, programs, n)
        ],
    }
    (OUT / "temporal.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    for row in results["mixed"] + results["matched"]:
        print(
            row["n"],
            row.get("v0_names", "mixed"),
            max(row["errors"]),
            row["tied"]["median_ms"],
            (row.get("v0_routed") or row["conventional"])["median_ms"],
        )


if __name__ == "__main__":
    main()
