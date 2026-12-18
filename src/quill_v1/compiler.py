"""Compile complete two-input programs before deployment using the v0 QUILL path."""

from dataclasses import dataclass

import numpy as np
import torch

from src.quill_machine.compact import compact
from src.quill_ops.compiler import Geometry, box_points, build_vector

from .layers import ProgramBank


@dataclass(frozen=True)
class Compiler:
    degree: int = 23
    centers: int = 24
    dtype: torch.dtype = torch.float64
    tolerance: float = 1e-9

    def compile(self, evaluate, labels):
        """evaluate is a vectorized offline oracle on the radius sqrt(2) disk.

        Only the ordinary two-layer MLP is needed at inference. The same
        fixed first layer supports a variable number of readout rows.
        """
        if self.degree < 1 or self.centers < 2 or self.tolerance <= 0:
            raise ValueError("Invalid geometry or tolerance")
        count = len(labels)
        raw, _ = build_vector(
            evaluate,
            list(labels),
            Geometry(degree=self.degree),
            bound=float(np.finfo(float).max),
        )
        source = compact(raw, centers=self.centers)
        first = source.directions.repeat_interleave(self.centers, dim=0)
        shifts = source.shifts.repeat(len(source.directions))
        bank = ProgramBank(
            first, shifts, source.readout[:, :count].T, source.bias[:count]
        ).to(self.dtype)
        # Check the *deployed* graph, including first-layer expansion and rounding.
        points = box_points(2, power=11, seed=918)
        truth = np.asarray(evaluate(points))
        result = bank(torch.tensor(points, dtype=self.dtype)).double().numpy()
        if truth.shape != result.shape:
            raise ValueError("Expected one column of outputs per label")
        error = np.max(np.abs(result - truth), axis=0)
        if not np.isfinite(error).all() or error.max() > self.tolerance:
            raise ValueError(f"Program outside sampled tolerance: {error}")
        return bank

    def append(self, bank, fn, name):
        """Pure update. Install one function by compiling just its readout row."""
        new = self.compile(lambda x: np.asarray(fn(x)).reshape(len(x), 1), [name])
        if (
            bank.first.dtype != self.dtype
            or not torch.equal(bank.first, new.first)
            or not torch.equal(bank.shift, new.shift)
        ):
            raise ValueError(
                "Append requires matching CPU feature geometry and precision"
            )
        return ProgramBank(
            bank.first,
            bank.shift,
            torch.cat([bank.readout, new.readout]),
            torch.cat([bank.bias, new.bias]),
        )


def fast_bank(evaluate, labels, degree=15, centers=16):
    """A smaller FP32 candidate for workloads that tolerate about 1e-5 error."""
    return Compiler(degree, centers, torch.float32, 1e-5).compile(evaluate, labels)
