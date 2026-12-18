"""Offline compression of an existing QI–Radon bank. No target samples."""
import numpy as np
from scipy.linalg import lstsq
import torch

from src.quill_ops.bank import Bank


def compact(bank, *, centers=32, slope=2.8, extent=1.6):
    """Re-encode the original bounded directional profiles on a shorter tanh grid.

    The original bank folds a box into the unit ball. Work on each normalized
    projection t in [-1,1], sharing a single small linear solve across directions
    and channels. Move constant profiles into the bias before fitting.
    """
    directions, shifts, flat, bias = [
        t.detach().cpu().numpy() for t in
        (bank.directions, bank.shifts, bank.readout, bank.bias)]
    norm = np.linalg.norm(directions, axis=1)
    scale = norm[0]*np.sqrt(directions.shape[1])
    if not np.allclose(norm, norm[0]) or scale == 0 or centers < 2 or slope <= 0:
        raise ValueError("Need a uniform spherical bank and a positive grid")
    d, k, s = len(directions), len(shifts), len(bias)
    weights = flat.reshape(d, k, s)
    base = np.tanh(shifts)
    origin = bias + np.einsum("j,djf->f", base, weights)
    t = np.cos(np.arange(257)*np.pi/256)
    fields = (np.tanh(t[:,None]*scale+shifts)-base) @ weights.transpose(1,0,2).reshape(k,-1)
    centers_new = np.linspace(extent,-extent,centers)
    offset = np.tanh(-centers_new*slope)
    phi = np.tanh((t[:,None]-centers_new)*slope)-offset
    w = lstsq(phi, fields, cond=1e-14, lapack_driver="gelsd")[0]
    w = w.reshape(centers,d,s).transpose(1,0,2)
    b = origin - np.einsum("j,djf->f", offset, w)
    result = Bank(directions/scale, slope, centers_new, w, b, bound=bank.bound)
    result.occupied.copy_(bank.occupied)
    result.keys.copy_(bank.keys)
    return result


def build_machine(*, full=False):
    from src.quill_ops.dynamics import suite
    from .core import Machine
    model, _ = suite()
    bank = model.pair.bank
    return Machine(bank if full else compact(bank))


def replace_law(machine, slot, fn, *, tolerance=1e-10):
    """Install a scalar field offline, keeping hidden weights and all other columns."""
    from src.quill_ops.compiler import build, box_points
    if not 0 <= slot < 16:
        raise ValueError("Invalid operator column")
    source, _ = build({"replacement":fn}, tolerance=tolerance)
    bank = machine.bank
    if bank.shifts.numel() == 32:
        source = compact(source)
    if not (torch.equal(bank.directions.cpu(),source.directions)
            and torch.equal(bank.shifts.cpu(),source.shifts)):
        raise ValueError("Incompatible bank geometry")
    z = box_points(2, power=12, seed=4028)
    y = source.all_values(torch.tensor(z))[:,0].numpy()
    error = float(np.max(abs(y-fn(z))))
    if not error <= tolerance or abs(y).max() >= bank.bound:
        raise ValueError("Replacement failed sampled tolerance or range")
    with torch.no_grad():
        bank.readout[:,slot].copy_(source.readout[:,0])
        bank.bias[slot].copy_(source.bias[0])
    return error
