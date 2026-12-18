"""Independent polynomial identities and actual-network checks for the compiler."""
import math

import numpy as np
import pytest

from experiments.expJ12_adaptive_polynomial_qi.compiler import (
    PolynomialNetwork, compile_polynomial, encode_profiles, gegenbauer,
    polynomial_profiles, scalar_encoder,
)
from experiments.expJ04_modal_qi_holdout.basis import construction
from experiments.expJ09_multidimensional_sampling.data import uniform_ball


def polynomial(x):
    return np.column_stack((1 + .3*x[:,0] - .7*x[:,1]*x[:,0] + .2*np.sum(x*x,axis=1),
                            x[:,0]**4 - .2*x[:,1]**3))


@pytest.mark.parametrize('d',[2,3,4])
def test_ball_ridge_identity_and_neural_reconstruction(d):
    x=uniform_ball(83,d,535)
    profiles=polynomial_profiles(polynomial,d,4)
    np.testing.assert_allclose(profiles.predict(x),polynomial(x),atol=3e-13,rtol=3e-13)
    model=encode_profiles(profiles,scalar_intervals=256,halo_width=.125)
    np.testing.assert_allclose(model.predict(x),polynomial(x),atol=3e-13,rtol=3e-13)
    assert model.neurons==5**(d-1)*289


def test_scalar_formula_matches_original_encoder():
    degree,d,n=8,3,112
    actual,_=scalar_encoder(degree,d,n,.25,.5,1.)
    expected,_=construction.encode(lambda z:gegenbauer(z,degree,d),n,lam=.25)
    expected=.5*(expected+(-1.)**(np.arange(degree+1)+1)*expected[::-1])
    expected[:,0]=0
    np.testing.assert_allclose(actual,expected,rtol=2e-14,atol=2e-13)


def test_compiler_linearity_and_serialization(tmp_path):
    f=lambda x:x[:,0]**3+.2*x[:,1]
    g=lambda x:1.-.4*x[:,0]*x[:,1]
    h=lambda x:2*f(x)-3*g(x)
    kwargs=dict(dimension=2,degree=3,scalar_intervals=112)
    F,G,H=[compile_polynomial(v,**kwargs) for v in (f,g,h)]
    np.testing.assert_allclose(H.readouts,2*F.readouts-3*G.readouts,atol=3e-14,rtol=1e-12)
    np.testing.assert_allclose(H.bias,2*F.bias-3*G.bias,atol=3e-14,rtol=1e-12)
    path=tmp_path/'network.npz';H.save(path);recovered=PolynomialNetwork.load(path)
    x=uniform_ball(19,2,35)
    np.testing.assert_array_equal(recovered.predict(x),H.predict(x))
    W1,b1,W2,b2=H.dense_parameters()
    np.testing.assert_allclose(np.tanh(x@W1.T+b1)@W2+b2,H.predict(x),atol=5e-14,rtol=5e-14)


def test_affine_thin_region_and_intrinsic_rank_one():
    center=np.array([.2,-.1]);matrix=np.diag([1.,9.])
    f=lambda x:polynomial((x-center)@matrix.T)
    model=compile_polynomial(f,2,4,center=center,coordinate_matrix=matrix,
                             scalar_intervals=256,halo_width=.125)
    x=uniform_ball(43,2,42)@np.linalg.inv(matrix).T+center
    np.testing.assert_allclose(model.predict(x),f(x),atol=3e-13,rtol=3e-13)
    intrinsic=np.array([[.6,.8]])
    line_function=lambda x:1+.3*((x-center)@intrinsic.T)**3
    line=compile_polynomial(line_function,1,3,center=center,coordinate_matrix=intrinsic,
                            scalar_intervals=112)
    np.testing.assert_allclose(line.predict(x),line_function(x),atol=3e-13,rtol=3e-13)


def test_moderate_degree_analytic_polynomial():
    degree=20
    coefficients=np.array([1/math.factorial(j) for j in range(degree+1)])
    direction=np.array([.6,.8])
    f=lambda x:np.polynomial.polynomial.polyval(x@direction,coefficients)
    model=compile_polynomial(f,2,degree,scalar_intervals=256,halo_width=.125)
    x=.8*uniform_ball(79,2,94)
    actual=model.predict(x)[:,0]
    assert np.linalg.norm(actual-f(x))/np.linalg.norm(f(x))<1e-12
    assert model.metadata['absolute_readout_mass'][0]<10


def test_constant_is_bias_only_and_roundtrips(tmp_path):
    calls=[]
    def constant(x):
        calls.append(len(x))
        return np.tile([1.5,-.25,0.],(len(x),1))
    model=compile_polynomial(constant,3,0)
    assert calls==[1]
    assert model.neurons==0
    assert model.metadata['constant_polynomial']
    x=uniform_ball(17,3,84)
    expected=np.tile([1.5,-.25,0.],(len(x),1))
    np.testing.assert_array_equal(model.predict(x),expected)
    W1,b1,W2,b2=model.dense_parameters()
    assert W1.shape==(0,3) and b1.shape==(0,) and W2.shape==(0,3)
    np.testing.assert_array_equal(np.tanh(x@W1.T+b1)@W2+b2,expected)
    path=tmp_path/'constant.npz';model.save(path)
    np.testing.assert_array_equal(PolynomialNetwork.load(path).predict(x),expected)


@pytest.mark.parametrize('d',[2,3,4])
def test_minimal_angular_order_for_mixed_parity_degree_seven(d):
    degree=7
    f=lambda x:np.column_stack((x[:,0]**7+x[:,0]*x[:,1]**6,
                               np.sum(x*x,axis=1)**3+.3*x[:,1]**5))
    profiles=polynomial_profiles(f,d,degree,angular_order=degree+1)
    x=uniform_ball(53,d,119)
    np.testing.assert_allclose(profiles.predict(x),f(x),atol=2e-13,rtol=2e-13)
    assert len(profiles.theta)==(degree+1)**(d-1)
