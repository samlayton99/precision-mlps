import jax
import jax.numpy as jnp
import numpy as np

from experiments.adam_ssbroyden_baselines.theorem_svd import (
    RCOND, construct, geometry, scaled_svd)
from experiments.adam_ssbroyden_baselines.run import predict, target
from experiments.expD06_fixed_center_scales.core import geometry as reference_geometry

jax.config.update("jax_enable_x64", True)


def test_theorem_geometry_and_scaling_match_existing_implementation():
    for width in (64, 128, 256, 512, 1024):
        n, radius, centers = geometry(width)
        assert len(centers) == n+2*radius+1 == width
    n, _, centers = geometry(128)
    expected = reference_geometry(n)
    x = jnp.linspace(-1., 1., 256)
    saved, info = construct("sine", 128, .25, x, target("sine", x))
    np.testing.assert_array_equal(centers, expected.centers)
    np.testing.assert_allclose(saved["scales"], expected.d, rtol=3e-15)
    assert saved["parameters"].dtype == np.float64
    # Ensure the scaled solution exports the actual physical network, bias last.
    c = saved["scales"]*saved["native_coefficients"]
    p = saved["parameters"]
    np.testing.assert_array_equal(p[256:384], c[1:])
    assert p[-1] == c[0] and info["rank"] <= 129
    error = np.linalg.norm(predict(p, x)-target("sine", x))/np.linalg.norm(target("sine", x))
    assert error < 1e-10


def test_full_spectrum_retains_sub_epsilon_mode_only_above_requested_cutoff():
    matrix = np.diag([1., 1e-15, 1e-18])
    scales = np.array([2., 3., 4.])
    coefficients, native, singular, rank = scaled_svd(matrix, np.ones(3), scales)
    assert RCOND == 2.**-53 and len(singular) == 3 and rank == 2
    np.testing.assert_allclose(matrix @ coefficients, [1., 1., 0.], atol=1e-15)
    np.testing.assert_allclose(coefficients, scales*native)


def test_invalid_envelopes_are_not_silently_used():
    x = jnp.linspace(-1., 1., 128)
    saved, info = construct("runge", 64, .25, x, target("runge", x))
    assert saved is None and info["status"] == "invalid_envelope_pole_distance"


def test_paper_small_widths_count_halo_and_record_unavailable_construction():
    from experiments.adam_ssbroyden_baselines.paper_study import WIDTHS, TARGETS
    from experiments.adam_ssbroyden_baselines.theorem_svd import BANDWIDTHS
    x = jnp.linspace(-1., 1., 64)
    for width in WIDTHS:
        assert len(geometry(width)[2]) == width
    for name in TARGETS:
        for width in (8, 12, 16):
            for bandwidth in BANDWIDTHS:
                saved, info = construct(name, width, bandwidth, x, target(name, x))
                assert saved is None and info["status"] == "invalid_envelope_pole_distance"
    for bandwidth in BANDWIDTHS:
        saved, _ = construct("runge", 24, bandwidth, x, target("runge", x))
        assert saved is None
