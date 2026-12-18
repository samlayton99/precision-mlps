"""Independent validation of an offline QUILL change of measure."""

import json
import time

import numpy as np
import torch
from scipy.special import roots_legendre

from src.quill_ops.compiler import box_points
from src.quill_v1.average import disk_average
from src.quill_v1.compiler import Compiler
from src.quill_v1.layers import CapReader, SelectedPrograms
from src.quill_v1.memory import directions

from .bench import OUT, err, export, tensor_bytes, timing
from .gated import distill
from .programs import LABELS, independent, targets


def polar(reference, x, radius, rings, angles):
    # Integrate uniformly over area via uniform squared radius and angle.
    u, w = roots_legendre(rings)
    theta = 2 * np.pi * np.arange(angles) / angles
    shifts = (
        radius
        * np.sqrt(0.5 * (1 + u))[:, None, None]
        * np.column_stack((np.cos(theta), np.sin(theta)))
    )
    points = x[:, None, None, :] + shifts
    answers = []
    for part in np.array_split(
        points.reshape(-1, 2), max(1, len(x) * rings * angles // 1024)
    ):
        answers.append(reference(part))
    values = np.concatenate(answers).reshape(len(x), rings, angles, -1)
    return (values.mean(2) * w[None, :, None]).sum(1) * 0.5


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    teacher = Compiler(31, 32).compile(targets, LABELS)
    results = []
    for r in (0.1, 0.2, 0.35):
        points = box_points(2, 6, 12) * (1 - r)
        x = torch.from_numpy(points)
        start = time.perf_counter()
        corrected = disk_average(teacher, r, 32)
        build_ms = 1000 * (time.perf_counter() - start)
        compact = distill(corrected, "accurate")
        ref = torch.from_numpy(polar(independent, points, r, 6, 24))
        check = torch.from_numpy(polar(targets, points, r, 4, 16))
        delta = err(check, ref)
        assert delta < 1e-8 and err(compact(x), ref) < 1e-8
        assert torch.equal(teacher.first, corrected.first)
        assert tensor_bytes(corrected) == tensor_bytes(teacher)
        row = {
            "radius": r,
            "centers": len(x),
            "original_to_expectation": err(teacher(x), ref),
            "transformed": err(corrected(x), ref),
            "gated": err(compact(x), ref),
            "check_ref": delta,
            "transform_ms": build_ms,
            "bytes": tensor_bytes(compact),
        }
        if r == 0.2:
            model = SelectedPrograms(
                compact, CapReader(directions(len(LABELS)).float()), 1 - r
            )
            frozen, info = export(model, "disk_020")
            row["export"] = info
            cue = frozen.reader.weights[:1]
            assert frozen(cue, x[None])[1].item()
            assert not frozen(cue, x.new_full((1, 1, 2), 0.81))[1].item()
            row["original_time"] = timing("cpu", teacher, x)[1]
            row["new_time"] = timing("cpu", corrected, x)[1]
            row["gated_time"] = timing("cpu", compact, x)[1]
        print(row, flush=True)
        results.append(row)
    (OUT / "average.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
