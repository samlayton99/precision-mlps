"""Separate the value of the QUILL teacher from the value of the final architecture."""

import json

import numpy as np
import torch

from experiments.expJ12_adaptive_polynomial_qi.compiler import (
    gegenbauer,
    polynomial_profiles,
)
from src.quill_ops.compiler import box_points
from src.quill_v1.compiler import Compiler

from . import LABELS, OUT
from .bench import err, timing
from .programs import independent, targets


def ablate():
    # Keep oracle points, directions, shifts and readout size identical.
    results = {}
    points = box_points(2, 12, 2319)
    reference = independent(points)
    for degree, centers in ((23, 24), (31, 32)):
        sampled = []

        def observe(x, sampled=sampled):
            sampled.append(x)
            return targets(x)

        source = polynomial_profiles(
            observe, 2, degree, coordinate_matrix=np.eye(2) / np.sqrt(2)
        )
        bank = Compiler(degree, centers).compile(targets, LABELS)
        t = np.cos(np.pi * np.arange(257) / 256)
        grid = gegenbauer(t, degree, 2) - gegenbauer([0.0], degree, 2)
        coeff = source.coefficients * source.angular_weights[None, :, None]
        fields = grid @ coeff.reshape(degree + 1, -1)
        # Directly fit the directional polynomials to compact shifts,
        # bypassing the intermediate 153-center scalar QI encoder.
        shifts = bank.shift[:centers].numpy()
        phi = np.tanh(2.8 * t[:, None] + shifts) - np.tanh(shifts)
        raw = np.linalg.lstsq(phi, fields, rcond=1e-14)[0]
        weights = (
            raw.reshape(centers, degree + 1, -1)
            .transpose(1, 0, 2)
            .reshape(-1, len(LABELS))
        )
        bias = source.origin - np.tanh(bank.shift.numpy()) @ weights
        activation = bank.features(torch.tensor(points)).numpy()
        direct = activation @ weights + bias
        x = np.concatenate(sampled)
        design = np.column_stack(
            (bank.features(torch.tensor(x)).numpy(), np.ones(len(x)))
        )
        val = np.column_stack((activation, np.ones(len(points))))
        labels = targets(x)
        global_fit = {}
        for cutoff in (1e-8, 1e-10, 1e-12, 1e-14):
            fitted = np.linalg.lstsq(design, labels, rcond=cutoff)[0]
            global_fit[str(cutoff)] = float(np.max(np.abs(val @ fitted - reference)))
        original = bank(torch.tensor(points)).numpy()
        results[str(degree)] = {
            "fit_samples": len(x),
            "independent_points": len(points),
            "full": float(np.max(abs(original - reference))),
            "no_scalar_qi": float(np.max(abs(direct - reference))),
            "full_vs_skip": float(np.max(abs(direct - original))),
            "global_least_squares": global_fit,
        }
    return results


def series(a, b):
    # Strong task-specific alternative on [0,1]. Reuse successive powers.
    # |R| <= 512 * .2^17 / (17 * .8) < 5e-11.
    x, y = a, b
    answer = torch.zeros_like(a)
    for i in range(1, 17):
        answer.addmm_(x, y, alpha=-(0.2**i) / i)
        if i < 16:
            x, y = x * a, y * b
    return answer


def specialized():
    model = torch.jit.load(str(OUT / "matrix_addressed.pt"))
    results = []
    for n in (64, 128, 256, 512):
        gen = torch.Generator().manual_seed(31541 + n)
        a, b = [torch.rand((n, n), generator=gen, dtype=torch.double) for _ in range(2)]
        truth = sum(
            torch.log1p(-0.2 * a[:, k : k + 1] * b[k : k + 1, :]) for k in range(n)
        )
        (ours, ok), tm = timing(
            "cpu", model.contract, model.reader.weights[6:7], a[None], b[None], times=5
        )
        baseline, bt = timing("cpu", series, a, b, times=5)
        assert ok.item() and err(ours[0], truth) < 1e-8 and err(baseline, truth) < 1e-9
        results.append(
            {
                "n": n,
                "series": bt,
                "gated": tm,
                "series_err": err(baseline, truth),
                "gated_err": err(ours[0], truth),
            }
        )
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {"compiler": ablate(), "analytic": specialized()}
    print(results)
    (OUT / "ablations.json").write_text(json.dumps(results, indent=2) + "\n")
