import jax
import jax.numpy as jnp
import numpy as np

from experiments.adam_ssbroyden_baselines.campaign_references import (
    QI,load_module,target_numpy,qi_geometry,construct)
from experiments.adam_ssbroyden_baselines.run import target,predict

jax.config.update("jax_enable_x64",True)


def test_reference_targets_and_derivatives_match_training():
    grid=np.linspace(-1,1,31)
    for name in ("sine","sine_mixture","runge"):
        np.testing.assert_allclose(target_numpy(name,grid),target(name,jnp.asarray(grid)),atol=1e-15)
        derivative=jax.vmap(jax.grad(lambda x:target(name,x)))(jnp.asarray(grid))
        np.testing.assert_allclose(target_numpy(name,grid,True),derivative,rtol=3e-15,atol=3e-14)


def test_qi_counts_halo_and_never_exceeds_requested_width(tmp_path):
    qi=load_module(QI,"test_campaign_qi")
    assert qi_geometry(64,qi) is None
    for width in (128,256,512,1024):
        n,halo=qi_geometry(width,qi)
        assert n+2*halo+1 == width and halo >= qi.default_halo(n,lambda_star=.30)
    p,info=construct("explicit-qi","sine",128,128,tmp_path)
    assert p.dtype == np.float64 and p.size == 385 and not info["fitted_to_samples"]


def test_quills_fit_is_a_separate_physical_fp64_model(tmp_path):
    p,info=construct("quills","sine",64,128,tmp_path)
    assert info["fitted_to_samples"] and p.dtype == np.float64 and p.size == 193
    grid=jnp.linspace(-1.,1.,128)
    error=np.linalg.norm(np.asarray(predict(jnp.asarray(p),grid)-target("sine",grid)))
    assert error < 1e-4
