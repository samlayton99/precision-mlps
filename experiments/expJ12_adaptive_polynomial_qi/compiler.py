"""Compile a learned ordinary polynomial into an explicit tanh network.

No observations or target oracle enter this module.  ``evaluate`` is the learned
polynomial.  Geometry-only quadrature obtains its orthogonal components on a
ball, whose Gegenbauer ridge profiles feed the endpoint-corrected scalar QI.
The represented polynomial is global; the ball fixes the representation, not
a claim that an arbitrary polynomial has an integrable whole-space Radon image.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import mpmath as mp
from scipy.special import eval_jacobi, expit

from experiments.expJ04_modal_qi_holdout.basis import construction
from experiments.expJ09_multidimensional_sampling.geometry import harmonics, radial_rule
from experiments.expJ05_sequential_qi_learning.common import legendre_rule_mp
from experiments.expJ10_4d_precision.precise_geometry import sphere_rule_4d


def gegenbauer(z, degree: int, dimension: int):
    """C_0,...,C_degree with parameter dimension/2; real or complex z."""
    z = np.asarray(z)
    lam = dimension / 2
    result = np.empty(z.shape + (degree + 1,), dtype=np.result_type(z, float))
    result[..., 0] = 1
    if degree:
        result[..., 1] = 2 * lam * z
    for n in range(1, degree):
        result[..., n + 1] = (2 * (n + lam) * z * result[..., n]
                              - (n + 2 * lam - 1) * result[..., n - 1]) / (n + 1)
    return result


@lru_cache(maxsize=24)
def scalar_encoder(degree: int, dimension: int, intervals: int, lam: float,
                   halo_width: float, projection_radius: float):
    """The original scalar QI formula, allowing its existing halo parameter."""
    g = construction.geometry(intervals, r=halo_width, lam=lam)
    h, tau, gamma = g['h'], g['tau'], g['gamma']

    def profile(z):
        return gegenbauer(np.asarray(z) / projection_radius, degree, dimension)

    def density(z):
        return (profile(z + 1j * tau) - profile(z - 1j * tau)) / (2j * tau)

    weights = np.real(h / 2 * density(g['centers'].astype(complex)))
    y, qw, ell, sigma = g['y'], g['quad_weights'], g['ell'], g['sigma']
    length = g['length']
    for endpoint, sign in [(g['centers'][0] - h / 2, 1),
                           (g['centers'][-1] + h / 2, -1)]:
        fy = profile(endpoint + 1j * tau * y) - profile(endpoint + 0j)
        mu = np.real((np.exp(sign * 1j * np.pi * ell[:, None] * y) * qw) @ fy)
        rho = density(endpoint + 1j * sigma * y)
        nu = 2 * sigma * np.imag((np.exp(sign * 2j * ell[:, None] * gamma * sigma * y)
                                 * qw * expit(-2 * np.pi * sigma * y / h)) @ rho)
        nu *= ((-1.) ** ell)[:, None]
        correction = g['correction_map'] @ (mu - nu)
        if sign == 1:
            weights[:length] += correction / 2
        else:
            weights[-length:] -= correction[::-1] / 2
    # Preserve exact parity and the exact constant null column.
    weights = .5 * (weights + (-1.) ** (np.arange(degree + 1) + 1) * weights[::-1])
    weights[:, 0] = 0
    return weights, g


@lru_cache(maxsize=8)
def _sphere_rule(dimension: int, order: int):
    """Refine target-independent sphere geometry, then round it to float64."""
    if dimension == 1:
        return np.ones((1, 1)), np.ones(1)
    if dimension == 4:
        return sphere_rule_4d(order)
    with mp.workdps(50):
        angles = [mp.pi * j / order for j in range(order)]
        if dimension == 2:
            return (np.array([[float(mp.cos(phi)), float(mp.sin(phi))] for phi in angles]),
                    np.full(order, 1 / order))
        nodes, weights = legendre_rule_mp(order)
        theta, alpha = [], []
        for node, weight in zip(nodes, weights):
            z = 2 * node - 1
            radius = mp.sqrt(1 - z * z)
            for phi in angles:
                theta.append([float(radius * mp.cos(phi)), float(radius * mp.sin(phi)), float(z)])
                alpha.append(float(weight / order))
        return np.array(theta), np.array(alpha)


@lru_cache(maxsize=8)
def projection_geometry(dimension: int, degree: int, angular_order: int):
    """Probability quadrature exact for all ball polynomials through 2*degree."""
    if dimension not in (1, 2, 3, 4):
        raise ValueError('The ball compiler supports intrinsic dimensions 1 through 4.')
    if degree < 0 or angular_order <= degree:
        raise ValueError('Need nonnegative degree and angular_order >= degree + 1.')
    theta, alpha = _sphere_rule(dimension, angular_order)
    r, qr = radial_rule(max(2, (degree + 2) // 2), dimension)
    Y = (harmonics(theta, degree) if dimension > 1 else
         [np.ones((1, 1)) if ell < 2 else np.empty((1, 0))
          for ell in range(degree + 1)])
    blocks = []
    for ell in range(degree + 1):
        n = np.arange(ell, degree + 1, 2)
        normal = np.sqrt((2 * n + dimension) / dimension)
        radial = np.column_stack([
            r ** ell * eval_jacobi(k, 0, ell + dimension / 2 - 1, 2 * r * r - 1)
            for k in range(len(n))])
        blocks.append((n, normal, radial))
    return theta, alpha, r, qr, Y, blocks


def _as_columns(values, count):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or len(values) != count or not np.all(np.isfinite(values)):
        raise ValueError('Polynomial evaluator must return finite shape (points,) or (points, outputs).')
    return values


@dataclass
class PolynomialProfiles:
    dimension: int
    degree: int
    theta: np.ndarray
    angular_weights: np.ndarray
    coefficients: np.ndarray  # degree x direction x output
    origin: np.ndarray
    center: np.ndarray
    coordinate_matrix: np.ndarray
    projection_radius: float
    diagnostics: dict | None = None

    def predict(self, x, block=128):
        """Evaluate the polynomial's ridge decomposition, before scalar QI."""
        z = (np.asarray(x) - self.center) @ self.coordinate_matrix.T
        result = np.empty((len(z), self.coefficients.shape[-1]))
        for start in range(0, len(z), block):
            profiles = gegenbauer(z[start:start + block] @ self.theta.T / self.projection_radius,
                                   self.degree, self.dimension)
            result[start:start + block] = np.einsum('pqn,nqf,q->pf', profiles,
                                                   self.coefficients, self.angular_weights,
                                                   optimize=True)
        return result


def polynomial_profiles(evaluate: Callable, dimension: int, degree: int, *,
                        angular_order=None, center=None, coordinate_matrix=None,
                        projection_radius=1., batch_size=2048):
    """Project a learned polynomial; ``evaluate`` takes physical coordinates.

    ``z = (x-center) @ coordinate_matrix.T`` defines encoder coordinates.  The
    input domain of interest should be inside ||z|| <= 1.  The center and matrix
    may be selected using training locations, but no new labels are requested.
    """
    dimension, degree = int(dimension), int(degree)
    angular_order = max(2, degree + 1) if angular_order is None else int(angular_order)
    matrix = np.eye(dimension) if coordinate_matrix is None else np.asarray(coordinate_matrix, dtype=float)
    center = np.zeros(matrix.shape[1]) if center is None else np.asarray(center, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != dimension or center.shape != (matrix.shape[1],):
        raise ValueError('matrix rows must match intrinsic dimension and columns match center size.')
    if np.linalg.matrix_rank(matrix) < dimension:
        raise ValueError('coordinate_matrix must have independent rows.')
    if projection_radius <= 0:
        raise ValueError('projection_radius must be positive.')
    inverse = np.linalg.pinv(matrix)
    origin = _as_columns(evaluate(center[None]), 1)[0]
    fields = len(origin)
    if degree == 0:
        theta = np.zeros((1, dimension)); theta[0, 0] = 1.
        diagnostics = dict(projection_polynomial_max_abs=np.abs(origin).tolist(),
                           ridge_coefficient_max_abs=np.abs(origin).tolist(),
                           polynomial_evaluation_points=1)
        return PolynomialProfiles(dimension, degree, theta, np.ones(1),
                                  origin[None, None, :], origin, center, matrix,
                                  float(projection_radius), diagnostics)
    theta, alpha, r, qr, Y, blocks = projection_geometry(dimension, degree, angular_order)
    angular = [np.empty((len(r), v.shape[1], fields)) for v in Y]
    largest_values = np.abs(origin).copy()
    for ri, radius in enumerate(r):
        query = np.vstack((theta, -theta)) * (radius * projection_radius)
        query = query @ inverse.T + center
        values = np.vstack([_as_columns(evaluate(query[lo:lo + batch_size]),
                                       len(query[lo:lo + batch_size]))
                            for lo in range(0, len(query), batch_size)])
        largest_values = np.maximum(largest_values, np.max(np.abs(values), axis=0))
        plus, minus = np.split(values, 2)
        for ell, harmonic in enumerate(Y):
            parity = .5 * (plus + (-1.) ** ell * minus)
            angular[ell][ri] = harmonic.T @ (alpha[:, None] * parity)
    A = np.zeros((degree + 1, len(theta), fields))
    for ell, (degrees, normal, radial) in enumerate(blocks):
        # One normal factor comes from the projection; the second from p_n(theta).
        coefficients = np.einsum('rk,r,rhf->khf', radial, qr, angular[ell], optimize=True)
        A[degrees] += np.einsum('khf,qh,k->kqf', coefficients, Y[ell], normal ** 2,
                               optimize=True)
    diagnostics = dict(projection_polynomial_max_abs=largest_values.tolist(),
                       ridge_coefficient_max_abs=np.max(np.abs(A), axis=(0,1)).tolist(),
                       polynomial_evaluation_points=1+2*len(r)*len(theta))
    return PolynomialProfiles(dimension, degree, theta, alpha, A, origin,
                              center, matrix, float(projection_radius), diagnostics)


@dataclass
class PolynomialNetwork:
    directions: np.ndarray
    centers: np.ndarray
    gamma: float
    readouts: np.ndarray  # direction x center x output
    bias: np.ndarray
    center: np.ndarray
    coordinate_matrix: np.ndarray
    metadata: dict

    @property
    def neurons(self):
        return int(len(self.directions) * len(self.centers))

    def dense_parameters(self):
        """Return W1, b1, W2, b2 for tanh(X @ W1.T + b1) @ W2 + b2.

        Materializing this form is optional; prediction normally keeps the
        repeated directions factored to avoid width-times-dimension storage.
        """
        directional = self.directions @ self.coordinate_matrix
        first = self.gamma * np.repeat(directional, len(self.centers), axis=0)
        hidden_bias = -self.gamma * (directional @ self.center)[:, None] - self.gamma * self.centers
        return first, hidden_bias.ravel(), self.readouts.reshape(self.neurons, len(self.bias)), self.bias.copy()

    def predict(self, x, point_block=128, direction_block=16):
        z = (np.asarray(x) - self.center) @ self.coordinate_matrix.T
        result = np.zeros((len(z), len(self.bias)))
        correction = np.zeros_like(result)
        for start in range(0, len(self.directions), direction_block):
            th = self.directions[start:start + direction_block]
            W = self.readouts[start:start + direction_block].reshape(-1, len(self.bias))
            for lo in range(0, len(z), point_block):
                activation = np.tanh(self.gamma * (z[lo:lo + point_block] @ th.T)[:, :, None]
                                     - self.gamma * self.centers)
                contribution = activation.reshape(len(activation), -1) @ W
                fixed = contribution - correction[lo:lo + len(activation)]
                updated = result[lo:lo + len(activation)] + fixed
                correction[lo:lo + len(activation)] = (updated - result[lo:lo + len(activation)]) - fixed
                result[lo:lo + len(activation)] = updated
        return result + self.bias

    def save(self, path):
        np.savez_compressed(path, directions=self.directions, centers=self.centers,
                            gamma=self.gamma, readouts=self.readouts, bias=self.bias,
                            center=self.center, coordinate_matrix=self.coordinate_matrix,
                            metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key] for key in ['directions', 'centers', 'readouts', 'bias',
                                                'center', 'coordinate_matrix']}
            return cls(gamma=float(data['gamma']), metadata=json.loads(str(data['metadata'])), **values)


def encode_profiles(profiles: PolynomialProfiles, *, scalar_intervals=320, lam=.25,
                    halo_width=.5):
    if profiles.degree == 0:
        metadata = dict(dimension=profiles.dimension, degree=0, angular_directions=0,
                        scalar_intervals=0, absolute_readout_mass=[0.]*len(profiles.origin),
                        constant_polynomial=True, projection_diagnostics=profiles.diagnostics,
                        source='Learned constant polynomial; bias only, no target queries.')
        return PolynomialNetwork(np.empty((0, profiles.dimension)), np.empty(0), 1.,
                                 np.empty((0, 0, len(profiles.origin))), profiles.origin.copy(),
                                 profiles.center, profiles.coordinate_matrix, metadata)
    E, geometry = scalar_encoder(profiles.degree, profiles.dimension, int(scalar_intervals),
                                 float(lam), float(halo_width), profiles.projection_radius)
    weights = np.einsum('jn,nqf,q->qjf', E, profiles.coefficients,
                        profiles.angular_weights, optimize=True)
    at_zero = np.tanh(-geometry['gamma'] * geometry['centers'])
    anchor = np.array([math.fsum((weights[:, :, f] * at_zero).ravel())
                       for f in range(len(profiles.origin))])
    metadata = dict(dimension=profiles.dimension, degree=profiles.degree,
                    angular_directions=len(profiles.theta), scalar_intervals=int(scalar_intervals),
                    lam=float(lam), halo_width=float(halo_width),
                    projection_radius=profiles.projection_radius,
                    geometry_precomputation_digits=50,
                    absolute_readout_mass=np.sum(np.abs(weights),axis=(0,1)).tolist(),
                    projection_diagnostics=profiles.diagnostics,
                    source='Learned polynomial evaluations only; no target queries.')
    return PolynomialNetwork(profiles.theta, geometry['centers'], geometry['gamma'],
                             weights, profiles.origin - anchor, profiles.center,
                             profiles.coordinate_matrix, metadata)


def compile_polynomial(evaluate: Callable, dimension: int, degree: int, *,
                       center=None, coordinate_matrix=None, projection_radius=1.,
                       angular_order=None, scalar_intervals=320, lam=.25, halo_width=.5):
    profiles = polynomial_profiles(evaluate, dimension, degree, center=center,
                                   coordinate_matrix=coordinate_matrix,
                                   projection_radius=projection_radius, angular_order=angular_order)
    return encode_profiles(profiles, scalar_intervals=scalar_intervals,
                            lam=lam, halo_width=halo_width)
