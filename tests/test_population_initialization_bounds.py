"""Check the experiment against the existing theorem code and exact Jacobian."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.expD34_readout_race import population_initialization_bounds as audit
from experiments.expD34_readout_race import population_concentration as pc
from experiments.expD34_readout_race import mechanism_persistence_kernel as kernel
from experiments.expD34_readout_race import targets


def test_paper_initialization_matches_upstream_and_contrasts_are_paired():
    hidden, bias = targets.initial(128, 24, 30)
    base = audit.initial(177, 128, 30, 'xavier')
    np.testing.assert_array_equal(base, np.r_[hidden.ravel(), bias])
    for family, gain in (('gain_5_3', 5/3), ('gain_2', 2), ('gain_4', 4)):
        np.testing.assert_array_equal(audit.initial(177, 128, 30, family), gain*base)
    concentrated = audit.initial(177, 128, 30, 'concentrated')
    assert np.linalg.norm(concentrated) == pytest.approx(np.linalg.norm(base), rel=1e-14)
    assert np.count_nonzero(np.linalg.norm(concentrated[:-1].reshape(3, -1), axis=0)) == 11
    fan = audit.initial(177, 128, 30, 'fan_in')[:-1].reshape(3, -1)
    assert np.max(np.abs(fan[:2])) <= 1
    assert np.max(np.abs(fan[2])) <= 1/np.sqrt(177)


@pytest.mark.parametrize('family', audit.FAMILIES)
def test_reduced_computation_matches_existing_decomposition_and_bound(family):
    p = jnp.array(audit.initial(17, 12, 31, family))
    x, y, constants, target = audit.data(65, 'smooth_step')
    s = audit.state(p, jnp.asarray(x), jnp.asarray(y))
    exact = kernel.decomposition(p, jnp.asarray(x), jnp.asarray(y))
    for key in ('g', 'F', 'R'):
        np.testing.assert_allclose(s[key], exact[key], atol=5e-14, rtol=5e-13)
    _, autograd = audit.loss_gradient(p, jnp.asarray(x), jnp.asarray(y))
    np.testing.assert_allclose(s['g'], autograd, atol=5e-14, rtol=5e-13)
    row = dict(width=17, **pc.population_shape(p))
    for factor in (1, 1.2):
        radius = factor*np.sqrt(row['M'])
        speeds, capacity = audit.bounds(radius, s['chi'], 17, constants, float(s['error']))
        existing = pc.bounds(radius, row, target, float(s['error']))
        np.testing.assert_allclose(speeds, [existing[k] for k in audit.MODELS], rtol=3e-14)
        assert float(capacity) == pytest.approx(existing['capacity'], rel=3e-14)


def test_native_steps_and_bounds_match_independent_loop():
    p = .3*jnp.array(audit.initial(17, 12, 31, 'xavier'))
    x, y, constants, target = audit.data(65, 'mixed_sine')
    xx, yy = jnp.asarray(x), jnp.asarray(y)
    trace = jax.device_get(audit.continuation(p, xx, yy, constants, .002, steps=15))
    radius = np.full(3, np.linalg.norm(p[:-1]))
    e0 = float(trace['error'][0])
    for n in range(16):
        exact = kernel.decomposition(p, xx, yy)
        row = dict(width=17, **pc.population_shape(p))
        np.testing.assert_allclose(trace['radius'][n], radius, rtol=2e-14)
        assert np.sqrt(row['M']) <= min(radius)+1e-13
        assert np.max(trace['floor'][n]) <= trace['error'][n]+1e-13
        radius += .002*np.array([pc.bounds(b, row, target, e0)[model]+np.linalg.norm(exact['R'])
                                for b, model in zip(radius, audit.MODELS)])
        p = p-.002*exact['g']


def test_vacuous_initial_output_bound_is_recorded_at_zero():
    x, y, constants, _ = audit.data(65, 'mixed_sine')
    p = jnp.array(audit.initial(177, 128, 30, 'fan_in'))
    trace = jax.device_get(audit.continuation(p, jnp.asarray(x), jnp.asarray(y), constants, .002, steps=2))
    assert not np.any(trace['active'])
    assert np.all(trace['floor'] == 0)
    assert np.all(np.isfinite(trace['error']))
