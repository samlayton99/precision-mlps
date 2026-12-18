"""Convert a compiled bank to an expectation over a disk, offline."""

import numpy as np
import torch
from scipy.special import roots_chebyu

from .layers import ProgramBank


def disk_average(bank: ProgramBank, radius: float, centers: int, order: int = 24):
    """Return a new bank for E[f(x + U)] with U uniform on a disk of given radius.

    All directions in a QUILL bank have equal norm and the same offsets.
    Projecting a 2-D uniform disk onto any unit direction gives a semicircle
    distribution. Compute the resulting 1-D shift transform *once*, then
    multiply all readout columns by it. No f evaluations or new directions.

    Only claim the original physical domain when |x_i| <= 1 - radius.
    This transform changes the mathematical target. It cannot undo noise.
    """
    if not 0 <= radius < 1 or centers < 2 or order < 2:
        raise ValueError("Check radius and basis dimensions")
    if bank.first.device.type != "cpu" or bank.first.dtype != torch.double:
        raise ValueError("Transform the CPU float64 teacher before rounding")
    if bank.first.size(0) % centers:
        raise ValueError("Mismatched center grid")
    directions = bank.first.numpy().reshape(-1, centers, 2)
    shifts = bank.shift.numpy().reshape(-1, centers)
    norm = np.linalg.norm(directions[0, 0])
    if (
        not np.allclose(directions, directions[:, :1], rtol=1e-13, atol=1e-14)
        or not np.allclose(shifts, shifts[0], rtol=1e-13, atol=1e-14)
        or not np.allclose(
            np.linalg.norm(directions[:, 0], axis=1), norm, rtol=1e-13, atol=1e-14
        )
    ):
        raise ValueError("Need a shared shift grid and equal-norm directions")
    t = np.cos(np.linspace(0.0, np.pi, 257)) * np.sqrt(2.0) * norm
    z = t[:, None] + shifts[0]
    nodes, w = roots_chebyu(order)
    averaged = sum(
        (2 / np.pi) * wi * np.tanh(z + radius * norm * xi) for xi, wi in zip(nodes, w)
    )
    phi = np.column_stack((np.ones(len(t)), np.tanh(z)))
    transform = np.linalg.lstsq(phi, averaged, rcond=1e-14)[0]
    weights = bank.readout.T.numpy().reshape(-1, centers, bank.n_programs)
    readout = (transform[1:] @ weights).reshape(-1, bank.n_programs).T
    bias = bank.bias.numpy() + (transform[0] @ weights).sum(0)
    return ProgramBank(
        bank.first, bank.shift, torch.from_numpy(readout), torch.from_numpy(bias)
    )
