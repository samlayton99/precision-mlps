"""Fixed data, independent evaluation, and explicit non-neural controls."""
import numpy as np
import torch
from scipy.linalg import lstsq

from experiments.expJ12_adaptive_polynomial_qi.compiler import (
    polynomial_profiles, projection_geometry, gegenbauer,
)
from src.quill_ops.compiler import Geometry, box_points, build_vector
from src.quill_ops.dynamics import flow_targets


def source_points(degree):
    theta, _, radii, *_ = projection_geometry(2, degree, degree + 1)
    return np.concatenate([np.zeros((1, 2))] + [
        np.vstack((theta, -theta))*(r*np.sqrt(2)) for r in radii])


def evaluate(bank, x):
    return bank.all_values(torch.from_numpy(x)).numpy()[:, 8:]


def errors(y, target):
    delta = y-target
    return dict(max_abs=float(np.max(abs(delta))), rms=float(np.mean(delta**2)**.5))


def compare(bank):
    """All 8 scalar flow outputs, identical source locations and sample counts."""
    degree = 24
    x = source_points(degree)
    y = flow_targets(x)
    hold = box_points(2, power=12, seed=3791)
    ref = flow_targets(hold)
    slopes = bank.directions.numpy()
    shifts = bank.shifts.numpy()
    results = dict(source=len(x), test=len(hold), width=bank.readout.shape[0])
    results["direct"] = errors(evaluate(bank, hold), ref)
    results["degree_sweep"] = {}
    for p in (8, 12, 16, 20, 24):
        model, desc = build_vector(flow_targets, list(range(8)), Geometry(degree=p))
        actual = model.all_values(torch.from_numpy(hold)).numpy()
        results["degree_sweep"][p] = dict(width=desc["width"], **errors(actual, ref))

    # Does the ball projection alone suffice if polynomial evaluation is allowed?
    def design(z):
        return np.polynomial.chebyshev.chebvander2d(
            z[:, 0]/np.sqrt(2), z[:, 1]/np.sqrt(2), (degree, degree)
        ).reshape(len(z), degree+1, degree+1)[:, np.add.outer(
            np.arange(degree+1), np.arange(degree+1)) <= degree]

    coeff, _, rank, _ = lstsq(design(x), y, cond=1e-13)
    results["polynomial_ls"] = dict(rank=int(rank), **errors(design(hold)@coeff, ref))
    # Retain the true Radon projection, replace only the analytic QUILL
    # profile encoder by oversampled 1D LS on the same neuron grid.
    prof = polynomial_profiles(flow_targets, 2, degree, coordinate_matrix=np.eye(2)/np.sqrt(2))
    t = np.cos(np.arange(513)*np.pi/512)
    gamma = np.linalg.norm(slopes[0])*np.sqrt(2)
    h = np.column_stack((np.tanh(t[:, None]*gamma + shifts), np.ones(len(t))))
    w, _, rank, _ = lstsq(h, gegenbauer(t, degree, 2), cond=1e-14)
    radon = np.einsum("cn,nqf,q->qcf", w, prof.coefficients, prof.angular_weights)
    M = radon[:, :-1, :].reshape(-1, 8)
    bias = radon[:, -1, :].sum(0)

    def grid(z):
        return np.tanh((z@slopes.T)[:, :, None] + shifts).reshape(len(z), -1)
    results["radon_profile_ls"] = dict(rank=int(rank), **errors(grid(hold)@M+bias, ref))

    # Same total hidden width and same measurements. Include a free bias.
    # No winner selection on the held-out set. Report every control.
    def fit(phi):
        train = np.column_stack((phi(x), np.ones(len(x))))
        # One SVD for multiple cutoffs including more aggressive inversion.
        from scipy.linalg import svd
        U, s, vh = svd(train, full_matrices=False)
        out = {}
        test = phi(hold)
        for cutoff in (1e-11, 1e-13, 1e-15):
            keep = s > cutoff*s[0]
            c = vh[keep].T @ ((U[:, keep].T @ y)/s[keep, None])
            out[str(cutoff)] = dict(rank=int(sum(keep)), **errors(test@c[:-1]+c[-1], ref))
        return out

    results["same_features_ls"] = fit(grid)
    results["random_tanh_ls"] = {}
    for seed in (11, 29, 47):
        rng = np.random.default_rng(seed)
        width = bank.readout.shape[0]
        a, b = rng.normal(size=(2, width)), rng.uniform(-1.4, 1.4, width)
        results["random_tanh_ls"][seed] = {
            scale: fit(lambda z: np.tanh((z@a+b)*scale)) for scale in (.25, .5, 1., 4.)}
    return results
