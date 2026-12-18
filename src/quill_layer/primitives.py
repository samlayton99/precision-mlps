"""Shared QUILL profiles for a bounded pivot or contraction layer.

The constructor projects scalar functions on [-1, 1] and uses the original
complex-shift QI with endpoint corrections. Compact mode refits those QI
profiles on a shorter common tanh grid. At deployment we express the same
weights using sigmoid activations. No oracle survives construction.

The caller checks the domain and supplies [batch, laws] selection weights.
All examples, including mixed selections, execute the same dense graph.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor, nn

from src.quill_machine.compact import compact
from src.quill_ops.compiler import Geometry, box_points, build

SCALAR_NAMES = ("reciprocal", "exp", "failure_complement", "log_pivot")
PAIR_NAMES = ("product", "log_survival", "log_cauchy", "log_rbf", "js")
Profile = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class PairLaw:
    """Sum of scalar functions on the named projections, all in [-1, 1].

    mean and difference use (x+y)/2 and (x-y)/2. Each function takes a
    vector and returns a vector. The product argument is itself a QUILL MLP.
    """

    name: str
    x: Profile | None = None
    y: Profile | None = None
    mean: Profile | None = None
    difference: Profile | None = None
    product: Profile | None = None


def periodic_law() -> PairLaw:
    """A log periodic kernel with period two in the original coordinates."""
    return PairLaw("periodic", difference=lambda t: -0.1 * (1 - np.cos(2 * np.pi * t)))


def _compile(profiles, centers):
    """The full 153-center QI and compact re-encoding share this compiler."""
    bank, _ = build(
        {name: (lambda z, f=f: f(z[:, 0])) for name, f in profiles.items()},
        Geometry(dimension=1, degree=28),
        tolerance=1e-10,
        bound=np.finfo(float).max,
    )
    if centers is not None:
        bank = compact(bank, centers=centers)
    points = torch.linspace(-1, 1, 4097, dtype=torch.double)
    values = bank.all_values(points[:, None])
    for j, (name, f) in enumerate(profiles.items()):
        target = torch.as_tensor(f(points.numpy()))
        if (
            target.shape != points.shape
            or not (values[:, j] - target).abs().max() <= 1e-10
        ):
            raise ValueError(f"{name} failed sampled scalar tolerance")
    return bank


def _dot(features: Tensor, coeff: Tensor) -> Tensor:
    """Batch-specific linear functional, shared across all remaining axes."""
    b = coeff.shape[0]
    return torch.bmm(
        features.reshape(b, -1, coeff.shape[1]), coeff.unsqueeze(-1)
    ).reshape(features.shape[:-1])


def _sigmoid_readout(source):
    """Fold tanh(a) = 2 sigmoid(2a) − 1 into the two affine maps."""
    return 2 * source.readout, source.bias - source.readout.sum(0)


class ScalarBank(nn.Module):
    """At t=2(p−1), the reciprocal and log outputs use p in [0.5,1.5]."""

    names = SCALAR_NAMES

    def __init__(self, slope, shifts, readout, bias):
        super().__init__()
        self.register_buffer("slope", slope)
        self.register_buffer("shifts", shifts)
        self.register_buffer("readout", readout)
        self.register_buffer("bias", bias)

    def _features(self, x):
        return torch.sigmoid(x.unsqueeze(-1) * self.slope + self.shifts)

    def forward(self, x: Tensor) -> Tensor:
        return self._features(x) @ self.readout.T + self.bias

    def select(self, x: Tensor, w: Tensor) -> Tensor:
        offset = (w @ self.bias).reshape(-1, *([1] * (x.ndim - 1)))
        return _dot(self._features(x), w @ self.readout) + offset


class PairBank(nn.Module):
    """One shared sigmoid basis, a square readout and a bank of final rows.

    Final row layout: x, y, mean, difference, optional extra projections,
    product features, then the scalar product itself. Only the final row
    changes with the cue. Selection happens before the per-entry readout.
    """

    def __init__(
        self, names, centers, slope, shifts, directions, square, readout, bias
    ):
        super().__init__()
        self.names = names
        self.centers = centers
        self.register_buffer("slope", slope)
        self.register_buffer("shifts", shifts)
        self.register_buffer("directions", directions)
        self.register_buffer("square", square)
        self.register_buffer("readout", readout)
        self.register_buffer("bias", bias)

    def _features(self, t):
        return torch.sigmoid(t.unsqueeze(-1) * self.slope + self.shifts)

    def _polarize(self, fields):
        # The two instances of the square readout have opposite biases.
        return (fields[..., 0, :] - fields[..., 1, :]) @ self.square

    def product(self, x: Tensor, y: Tensor) -> Tensor:
        """The same two square profiles used in every pair evaluation."""
        points = torch.stack(torch.broadcast_tensors(x, y), dim=-1)
        return self._polarize(self._features(points @ self.directions[:2].T))

    def _joint(self, x, y, directions):
        points = torch.stack(torch.broadcast_tensors(x, y), dim=-1)
        fields = self._features(points @ directions.T)
        z = self._polarize(fields)
        return torch.cat((fields.flatten(-2), self._features(z), z.unsqueeze(-1)), -1)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        h = self.shifts.numel()
        return (
            self._features(x) @ self.readout[:, :h].T
            + self._features(y) @ self.readout[:, h : 2 * h].T
            + self._joint(x, y, self.directions) @ self.readout[:, 2 * h :].T
            + self.bias
        )

    def select(self, x: Tensor, y: Tensor, w: Tensor) -> Tensor:
        return self._selected(x, y, w, self.directions, self.readout)

    def supported(self, w: Tensor) -> Tensor:
        """[B] flags for rows independent of the 25 optional 2D spokes."""
        h = self.shifts.numel()
        return ((w @ self.readout[:, 4 * h : -h - 1]) == 0).all(-1)

    def select_compact(self, x: Tensor, y: Tensor, w: Tensor) -> Tensor:
        """A fixed narrower graph. The caller must apply supported(w)."""
        h = self.shifts.numel()
        rows = torch.cat((self.readout[:, : 4 * h], self.readout[:, -h - 1 :]), dim=1)
        return self._selected(x, y, w, self.directions[:2], rows)

    def _selected(self, x, y, w, directions, readout):
        # Preserve row and column broadcasting for the two univariate fields.
        coeff = w @ readout
        h = self.shifts.numel()
        offset = (w @ self.bias).reshape(-1, *([1] * (max(x.ndim, y.ndim) - 1)))
        return (
            _dot(self._features(x), coeff[:, :h])
            + _dot(self._features(y), coeff[:, h : 2 * h])
            + _dot(self._joint(x, y, directions), coeff[:, 2 * h :])
            + offset
        )

    def _check_name(self, name):
        if not isinstance(name, str) or not name or name in self.names:
            raise ValueError("Expected a new nonempty law name")
        if self.shifts.device.type != "cpu" or self.shifts.dtype != torch.double:
            raise ValueError("Append offline using the CPU float64 bank")

    def _extend(self, name, row, bias):
        new = deepcopy(self)
        new.names += (name,)
        new.readout = torch.cat((self.readout, row.unsqueeze(0)), 0)
        new.bias = torch.cat((self.bias, bias.reshape(1)))
        return new

    def append(self, law: PairLaw) -> PairBank:
        """Install one extra readout offline, preserving all prior weights."""
        self._check_name(law.name)
        slots = {"x": 0, "y": 1, "mean": 2, "difference": 3, "product": -1}
        profiles = {
            key: getattr(law, key) for key in slots if getattr(law, key) is not None
        }
        source = _compile(profiles, self.centers)
        readout, bias = _sigmoid_readout(source)
        row = torch.zeros_like(self.readout[0])
        grid = row[:-1].view(-1, self.shifts.numel())
        for j, key in enumerate(profiles):
            grid[slots[key]] = readout[:, j]
        return self._extend(law.name, row, bias[: len(profiles)].sum())

    def append_radon(self, name: str, function: Profile) -> PairBank:
        """Install f([samples,2]) on the radius-sqrt(2) disk via QI–Radon.

        The first such law adds 25 spokes to *every* pair evaluation.
        Further laws share those spokes. Every generated row is checked on
        withheld box samples. This is a rejection test, not a certificate.
        """
        self._check_name(name)
        source, _ = build(
            {name: function}, Geometry(), tolerance=1e-10, bound=np.finfo(float).max
        )
        if self.centers is not None:
            source = compact(source, centers=self.centers)
        if not torch.equal(2 * source.shifts, self.shifts):
            raise ValueError("Incompatible scalar grid")
        readout, bias = _sigmoid_readout(source)
        base = deepcopy(self)
        h = self.shifts.numel()
        if len(base.directions) == 2:
            base.directions = torch.cat(
                (base.directions, 2 * source.directions / self.slope)
            )
            empty = self.readout.new_zeros(len(self.names), source.readout.shape[0])
            base.readout = torch.cat(
                (self.readout[:, : 4 * h], empty, self.readout[:, 4 * h :]), 1
            )
        row = torch.zeros_like(base.readout[0])
        row[4 * h : -h - 1] = readout[:, 0]
        new = base._extend(name, row, bias[0])
        points = box_points(2, power=12, seed=233)
        target = torch.as_tensor(function(points))
        x, y = torch.from_numpy(points).T
        error = (new(x, y)[:, -1] - target).abs().max()
        if not error <= 1e-10:
            raise ValueError(f"{name} failed sampled pair tolerance")
        return new


@lru_cache(maxsize=4)
def _build(centers):
    def entropy(t):
        return (1 + 0.5 * t) * np.log1p(0.5 * t)

    profiles = {
        "reciprocal": lambda t: 1 / (1 + 0.5 * t),
        "exp": np.exp,
        "log_pivot": lambda t: np.log1p(0.5 * t),
        "square": lambda t: t**2,
        "log_survival": lambda t: np.log1p(-0.2 * t),
        "log_cauchy": lambda t: -np.log1p(0.64 * t**2),
        "entropy": entropy,
    }
    source = _compile(profiles, centers)
    slope = 2 * source.directions[0, 0]
    shifts = 2 * source.shifts
    h = len(shifts)
    readout, b = _sigmoid_readout(source)
    weights = readout.T.contiguous()
    # Share the exponential fit for 1−exp as well. Both can be selected
    # in a single batch without an extra nonlinear pass.
    scalar = ScalarBank(
        slope,
        shifts,
        torch.stack((weights[0], weights[1], -weights[1], weights[2])),
        torch.stack((b[0], b[1], 1 - b[1], b[2])),
    )
    # x, y, (x+y)/2, (x−y)/2, xy, then the residual xy.
    readout = weights.new_zeros(len(PAIR_NAMES), 5 * h + 1)
    grid = readout[:, :-1].view(len(PAIR_NAMES), 5, h)
    bias = b.new_zeros(len(PAIR_NAMES))
    readout[0, -1] = 1
    grid[1, 4], bias[1] = weights[4], b[4]
    grid[2, 3], bias[2] = weights[5], b[5]
    grid[3, 3], bias[3] = -0.8 * weights[3], -0.8 * b[3]
    grid[4, :2], grid[4, 2] = 0.5 * weights[6], -weights[6]
    directions = weights.new_tensor([[0.5, 0.5], [0.5, -0.5]])
    pair = PairBank(
        PAIR_NAMES,
        centers,
        slope,
        shifts,
        directions,
        weights[3].clone(),
        readout,
        bias,
    )
    return scalar, pair


def build_banks(*, centers: int | None = 32) -> tuple[ScalarBank, PairBank]:
    """Independent frozen float64 modules. None preserves all 153 QI shifts."""
    return deepcopy(_build(centers))
