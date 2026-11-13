import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.boosting import (
    VARIANTS, correction, ensemble, initialize, merge_tanh, normalize_residual,
    parameter_count, spectral_diagnostics, spectrum, squared_norm)
from experiments.adam_ssbroyden_baselines.run import predict, problem

jax.config.update("jax_enable_x64", True)


def test_training_residual_scale_and_exact_zero():
    r = np.array([1.,-2.,3.])*1e-140
    scale, normalized = normalize_residual(r)
    np.testing.assert_allclose(np.mean(normalized**2),1.,rtol=1e-15)
    np.testing.assert_allclose(scale*normalized,r,rtol=1e-15,atol=0)
    assert normalize_residual(np.zeros(4))[0] == 0


def test_fft_modes_amplitudes_and_physical_phase():
    x = np.linspace(-1.,1.,4096)
    r = 1.7*np.cos(7*np.pi*x+.31)+.2*np.cos(4*np.pi*x-.7)
    spec = spectrum(r,x)
    np.testing.assert_array_equal(spec["modes"][:2],[7,4])
    np.testing.assert_allclose(spec["amplitudes"][:2],[1.7,.2],rtol=1e-14)
    recovered = np.cos(x[:,None]*spec["frequency"][:2]+spec["phase"][:2]) @ spec["amplitudes"][:2]
    np.testing.assert_allclose(recovered,r,rtol=0,atol=2e-14)
    assert spec["frequency_std"] == 7*np.pi
    dc = spectrum(np.ones_like(x),x)
    assert dc["frequency_std"] == 1. and dc["dominant_mode"] == 0


@pytest.mark.parametrize("kind,count",[("tanh",49),("sine",321),("fourier",297),("spectral",321)])
def test_models_have_declared_parameters_fp64_gradients_and_deterministic_keys(kind,count):
    x = jnp.linspace(-1.,1.,65)
    residual = jnp.sin(5*jnp.pi*x)
    p,fixed,_ = initialize(kind,16,residual,x,20,1)
    repeated = initialize(kind,16,residual,x,20,1)[0]
    different = initialize(kind,16,residual,x,20,2)[0]
    assert p.size == count and p.dtype == jnp.float64
    np.testing.assert_array_equal(p,repeated)
    assert not np.array_equal(p,different)
    loss = lambda p:squared_norm(correction(kind,p,x,fixed)-residual,10 if kind == "spectral" else 2)
    value,gradient = jax.jit(jax.value_and_grad(loss))(p)
    assert np.isfinite(value) and np.all(np.isfinite(gradient)) and np.linalg.norm(gradient)>0


def test_merged_tanh_is_same_function_with_frozen_parent_and_scaled_readouts():
    parent,_,x,_ = problem("sine",4,1,61)
    original = np.asarray(parent).copy()
    stages=[]
    for i in range(1,4):
        p,fixed,_ = initialize("tanh",4,np.sin(x),x,20,i)
        stages.append(dict(parameters=p,scale=jnp.asarray(10.**-i),fixed=fixed))
    merged = merge_tanh(parent,stages)
    expected = predict(parent,x)+sum(s["scale"]*predict(s["parameters"],x) for s in stages)
    np.testing.assert_allclose(predict(merged,x),expected,rtol=3e-14,atol=1e-15)
    np.testing.assert_allclose(ensemble(parent,stages,"tanh",x,True),expected,rtol=3e-14,atol=1e-15)
    np.testing.assert_array_equal(parent,original)
    assert merged.size == 3*16+1


def test_l10_is_not_mse_and_remains_finite_near_fp64_floor():
    error = jnp.array([1.,2.,3.])*1e-14
    expected = jnp.mean(jnp.abs(error)**10)**.2
    np.testing.assert_allclose(squared_norm(error,10),expected,rtol=2e-14)
    assert squared_norm(error,10)>squared_norm(error,2)
    f = lambda e:jnp.log(squared_norm(e,10))
    assert np.isfinite(f(error)) and np.all(np.isfinite(jax.grad(f)(error)))
    assert squared_norm(jnp.zeros(3),10) == 0
    np.testing.assert_array_equal(jax.grad(lambda e:squared_norm(e,10))(jnp.zeros(3)),np.zeros(3))


def test_declared_width_and_parameter_budgets():
    assert sum(v["stages"] for v in VARIANTS.values())*9 == 117
    for v in VARIANTS.values():
        if v["kind"] == "tanh":
            assert v["parent_width"]+v["stages"]*v["width"] == 512
        else:
            n = 297 if v["kind"] == "fourier" else 321
            assert 3*v["parent_width"]+1+v["stages"]*n < 1537


def test_rectangular_spectral_layer_and_legacy_default_are_consistent():
    x=jnp.linspace(-1.,1.,129);r=jnp.sin(6*jnp.pi*x)
    old=initialize("spectral",16,r,x,20,1)
    explicit=initialize("spectral",16,r,x,20,1,hidden_width=16)
    np.testing.assert_array_equal(old[0],explicit[0])
    p,fixed,_=initialize("spectral",32,r,x,20,1,hidden_width=16)
    assert p.size==parameter_count("spectral",32,16)==609
    f=lambda p:jnp.mean(correction("spectral",p,x,fixed,width=32,hidden_width=16)**2)
    value,g=jax.jit(jax.value_and_grad(f))(p)
    assert np.isfinite(value) and np.all(np.isfinite(g)) and np.linalg.norm(g)>0
    assert 385+3*(parameter_count("spectral",32,16)+32+1)==3*(128+3*214)+1
    assert abs(385+3*(parameter_count("spectral",16,16)+16+1)-(3*(128+3*113)+1))==3


def test_spectral_coverage_accounts_for_dc_and_omitted_modes():
    x=np.linspace(-1.,1.,257)
    r=2+sum(np.cos(k*np.pi*x) for k in range(1,33))
    d=spectral_diagnostics(r)
    np.testing.assert_allclose(d["energy_fraction_16"],8/20,rtol=1e-14)
    np.testing.assert_allclose(d["energy_fraction_32"],16/20,rtol=1e-14)
    np.testing.assert_allclose(d["nonconstant_energy_fraction_16"],.5,rtol=1e-14)
    np.testing.assert_allclose(d["dc_energy_fraction"],4/20,rtol=1e-14)
    assert all(np.isfinite(v) for v in spectral_diagnostics(np.zeros_like(x)).values())
