import numpy as np
import pytest
from scipy.integrate import quad

pytest.importorskip("jax")
pytest.importorskip("optax")

from experiments.expD06_fixed_center_scales.phase_space_bandwidth import (
    BANDWIDTH_FACTOR, derivative_response, mode_weights, overlap_matrix,
)


def test_derivative_bandwidth_matches_fourier_quadrature_and_scaling():
    # Integrate in physical x after mapping x=center+u/gamma; include center phase.
    for gamma in (.7, 3., 100.):
        for fraction in (.05, .5, 1., 3.):
            frequency = fraction*BANDWIDTH_FACTOR*gamma
            center = .271
            real = quad(lambda u: .5/np.cosh(u)**2 * np.cos(2*np.pi*frequency*(center+u/gamma)),
                        -35, 35, epsabs=1e-12)[0]
            imag = quad(lambda u: .5/np.cosh(u)**2 * np.sin(2*np.pi*frequency*(center+u/gamma)),
                        -35, 35, epsabs=1e-12)[0]
            np.testing.assert_allclose(derivative_response(frequency, gamma), np.hypot(real, imag), atol=2e-12)
        np.testing.assert_allclose(derivative_response(BANDWIDTH_FACTOR*gamma, -gamma), .5, atol=1e-13)
    np.testing.assert_allclose(derivative_response(np.array([0., 1.]), 1e-315), [1., 0.])


def test_projection_overlap_distinguishes_shared_and_disjoint_neurons():
    # Two frequency pairs on the same neurons, with opposite signs and phases.
    shared = np.array([[1., -2., 0.], [0., 0., 0.], [0., 0., 0.], [-3., 6., 0.]])
    weights = mode_weights(shared)
    np.testing.assert_allclose(overlap_matrix(weights), np.ones((2, 2)))
    disjoint = np.array([[1., -1., 0.], [0., 0., 4.], [0., 0., 0.], [0., 0., 0.]])
    np.testing.assert_allclose(overlap_matrix(mode_weights(disjoint)), np.eye(2))
    # Magnitude accounting deliberately preserves cancelling contributions.
    assert shared[0].sum() == -1 and weights[0, 0] > 0
    np.testing.assert_allclose(overlap_matrix(mode_weights(shared[:, ::-1])), np.ones((2, 2)))
