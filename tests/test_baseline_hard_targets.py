import jax
import jax.numpy as jnp
import numpy as np

from experiments.adam_ssbroyden_baselines.run import HARD_TARGETS, target
from experiments.adam_ssbroyden_baselines import theorem_svd

jax.config.update("jax_enable_x64", True)


def test_hard_targets_match_declared_functions():
    x = np.random.default_rng(7).uniform(-1, 1, 173)
    expected = {f"chirp{a}": np.sin(a*np.pi*(x+1)**2) for a in (4,8,16)}
    expected.update({f"ripple{k}": np.sin(2*np.pi*x)+1e-3*np.sin(2*np.pi*k*x) for k in (10,20,40)})
    expected["chirp8_ripple20"] = expected["chirp8"]+1e-3*np.sin(40*np.pi*x)
    assert set(expected) == set(HARD_TARGETS)
    for name, values in expected.items():
        actual = target(name, jnp.asarray(x))
        assert actual.dtype == jnp.float64
        np.testing.assert_allclose(actual, values, rtol=0, atol=3e-14)


def test_shared_svd_preserves_independent_solves_and_grid_key(monkeypatch):
    original = theorem_svd.svd
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(theorem_svd, "svd", counted)
    x = jnp.linspace(-1., 1., 256)
    cache = {}
    shared = [theorem_svd.construct(name, 64, .5, x, target(name,x), factor_cache=cache)
              for name in ("chirp8", "ripple20")]
    assert len(calls) == 1
    for name, (saved, row) in zip(("chirp8", "ripple20"), shared):
        independent, info = theorem_svd.construct(name, 64, .5, x, target(name,x))
        np.testing.assert_array_equal(saved["parameters"], independent["parameters"])
        assert row == info
    theorem_svd.construct("chirp8",64,.5,x+.0001,target("chirp8",x+.0001),factor_cache=cache)
    assert len(calls) == 4
