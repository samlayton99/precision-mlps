"""Compile and extend a bounded library of complete two-coordinate programs."""

from dataclasses import dataclass

import numpy as np
import torch

from src.quill_ops.compiler import box_points

from .compiler import Compiler
from .contraction import AddressedBank, compress, extend, factor
from .memory import directions


@dataclass(frozen=True)
class Library:
    """CPU construction API. Keep the same address width and geometry on append.

    Example: lib.build(lambda x: x[:,:1]*x[:,1:], ["product"]).
    Labels must be saved by the caller in insertion order. They are metadata
    only and never enter the forward call.
    """

    width: int = 24
    rank: int = 8
    slope: float = 2.8
    cutoff: float = 1e-13
    dtype: torch.dtype = torch.float64
    tolerance: float = 1e-9
    key_dim: int = 64
    threshold: float = 0.8

    def _compile(self, evaluate, labels):
        teacher = Compiler(31, 32).compile(evaluate, labels)
        layer = compress(
            factor(teacher, self.width, self.slope, self.cutoff), self.rank
        ).to(self.dtype)
        # Teacher validation need not survive truncation or dtype conversion.
        points = box_points(2, 12, 192)
        truth = np.asarray(evaluate(points))
        prediction = layer(torch.tensor(points, dtype=self.dtype)).double().numpy()
        errors = np.max(abs(prediction - truth), axis=0)
        if not np.isfinite(errors).all() or not np.all(errors <= self.tolerance):
            raise ValueError(f"Final sampled error exceeds tolerance: {errors}")
        return layer

    def build(self, evaluate, labels):
        bank = self._compile(evaluate, labels)
        keys = directions(bank.n_programs, self.key_dim).float()
        return AddressedBank(bank, keys, self.threshold)

    def append(self, current: AddressedBank, fn, name):
        """An append leaves the old library intact and returns an extended one."""
        bank = current.bank
        keys = directions(bank.n_programs + 1, self.key_dim).float()
        if (
            current.domain != 1.0
            or current.reader.threshold != self.threshold
            or not torch.equal(current.reader.weights, keys[:-1])
        ):
            raise ValueError("Mismatched domain or key configuration")
        extra = self._compile(lambda x: np.asarray(fn(x)).reshape(len(x), 1), [name])
        return AddressedBank(extend(bank, extra), keys, self.threshold)
