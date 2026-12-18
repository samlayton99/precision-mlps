"""Offline finite-ball QI–Radon construction for a shared family of local laws."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Mapping

import numpy as np
from scipy.stats import qmc

from experiments.expJ12_adaptive_polynomial_qi.compiler import (
    encode_profiles, polynomial_profiles,
)
from .bank import Bank


@dataclass(frozen=True)
class Geometry:
    """Each physical coordinate lies in [-1,1]. Scale other boxes affinely first."""
    dimension: int = 2
    degree: int = 24
    intervals: int = 112
    halo: int = 20
    bandwidth: float = .25

    def __post_init__(self):
        if self.dimension not in (1, 2, 3, 4) or self.degree < 1:
            raise ValueError("Need dimension 1 to 4 and positive degree")
        if not (.2 <= self.bandwidth <= .3 and self.intervals*self.bandwidth >= 8*np.pi
                and self.halo*self.bandwidth >= 2*np.log(2) and self.halo >= 7):
            raise ValueError("Increase intervals or halo for the scalar QI geometry")


def box_points(dim, power=10, seed=181):
    """A deterministic diagnostic set. This is not a uniform error certificate."""
    interior = qmc.Sobol(dim, scramble=True, seed=seed).random_base2(power)
    return np.vstack((2*interior-1, list(product((-1., 0., 1.), repeat=dim))))


def build(laws: Mapping[str, Callable], geometry=Geometry(), *, slots=None,
          bound=8., tolerance=None, seed=181):
    """Compile Python callables once. Each takes [samples,d] and returns [samples].

    Jointly project all outputs, including for non-polynomial functions. In the
    latter case the ball projection is an approximation. A function must be
    defined on the whole enclosing ball of radius sqrt(d), also outside the box.
    """
    if not laws or not all(isinstance(n, str) and n for n in laws):
        raise ValueError("Provide at least one named scalar function")
    def evaluate(x):
        y = np.column_stack([fn(x) for fn in laws.values()])
        return y
    return build_vector(evaluate, list(laws), geometry, slots=slots, bound=bound,
                        tolerance=tolerance, seed=seed)


def build_vector(function, names, geometry=Geometry(), *, slots=None, bound=8.,
                 tolerance=None, seed=181):
    """Share source evaluations for vector-valued laws such as time evolution."""
    g = geometry
    dim = g.dimension
    if not names or len(names) != len(set(names)):
        raise ValueError("Need unique output names")

    def evaluate(x):
        y = np.asarray(function(x), dtype=np.float64)
        if y.shape != (len(x), len(names)) or not np.isfinite(y).all():
            raise ValueError("Expected one finite scalar per sample per law")
        return y

    # The source nodes and all profile weights are acquired without fitting W1.
    profiles = polynomial_profiles(evaluate, dim, g.degree,
                                   coordinate_matrix=np.eye(dim)/np.sqrt(dim))
    net = encode_profiles(profiles, scalar_intervals=g.intervals, lam=g.bandwidth,
                          halo_width=2*g.halo/g.intervals)
    bank = Bank(net.directions @ net.coordinate_matrix, net.gamma, net.centers,
                net.readouts, net.bias, slots=slots, bound=bound)
    x = box_points(dim, seed=seed)
    y = evaluate(x)
    # Use the emitted tensor implementation, not an ideal profile evaluator.
    import torch
    with torch.no_grad():
        got = bank.all_values(torch.from_numpy(x)).numpy()[:, :len(names)]
    err = np.max(np.abs(got-y), axis=0)
    if not np.isfinite(got).all() or np.max(np.abs(got)) >= bound:
        raise ValueError("Nonfinite field or insufficient selector bound")
    if tolerance is not None and not (err <= tolerance).all():
        raise ValueError(f"Sampled error exceeds {tolerance}: {dict(zip(names, err.tolist()))}")
    report = dict(names=list(names), directions=len(net.directions), centers=len(net.centers),
                  width=net.neurons, source_samples=profiles.diagnostics["polynomial_evaluation_points"],
                  validation_points=len(x), max_abs=err.tolist(),
                  readout_l1=np.abs(net.readouts).sum(axis=(0, 1)).tolist())
    return bank, report


def install(bank, slot, law, geometry, *, tolerance, seed=181):
    """Replace just a readout offline after checking its geometry and accuracy."""
    import torch
    if not 0 <= slot < bank.readout.size(1):
        raise IndexError("Invalid slot")
    candidate, report = build({"candidate": law}, geometry, bound=bank.bound,
                              tolerance=tolerance, seed=seed)
    if not (torch.equal(bank.directions.cpu(), candidate.directions)
            and torch.equal(bank.shifts.cpu(), candidate.shifts)):
        raise ValueError("New profile must use the installed feature geometry")
    with torch.no_grad():
        bank.readout[:, slot].copy_(candidate.readout[:, 0])
        bank.bias[slot].copy_(candidate.bias[0])
        bank.occupied[slot] = 1
    return report
