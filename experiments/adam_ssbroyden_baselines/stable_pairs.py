"""FP64 evaluation of cancelling tanh pairs in physical parameter coordinates."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment


def sech_squared(x):
    q = jnp.exp(-2*jnp.abs(x))
    return 4*q/(1+q)**2


@jax.custom_jvp
def stable_tanh(x):
    return jnp.tanh(x)


@stable_tanh.defjvp
def _tanh_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    return stable_tanh(x), sech_squared(x)*dx


def logcosh(x):
    return jnp.abs(x)+jnp.log1p(jnp.exp(-2*jnp.abs(x)))-jnp.log(2.)


def _difference_scale(u, v, delta):
    return jnp.exp(jnp.abs(delta)-logcosh(u)-logcosh(v)-jnp.log(2.))


@jax.custom_jvp
def tanh_difference(u, v, delta):
    """sinh(delta)/(cosh(u)cosh(v)); supply delta before rounding the logits."""
    return jnp.sign(delta)*(-jnp.expm1(-2*jnp.abs(delta)))*_difference_scale(u, v, delta)


@tanh_difference.defjvp
def _difference_jvp(primals, tangents):
    u, v, delta = primals
    du, dv, dd = tangents
    value = tanh_difference(u, v, delta)
    cosine_ratio = (1+jnp.exp(-2*jnp.abs(delta)))*_difference_scale(u, v, delta)
    derivative = cosine_ratio*dd-value*(stable_tanh(u)*du+stable_tanh(v)*dv)
    return value, derivative


def make_pairing(parameters, grid):
    """Frozen, target-independent minimum-distance matching of opposite readouts."""
    p = np.asarray(parameters)
    width = (p.size-1)//3
    signs = np.where(p[:width] < 0, -1., 1.)
    features = np.asarray(jnp.tanh(grid[:, None]*p[:width]+p[width:2*width]))*signs
    readout = signs*p[2*width:3*width]
    positive, negative = np.flatnonzero(readout > 0), np.flatnonzero(readout < 0)
    pairs = np.empty((0, 2), dtype=np.int64)
    if positive.size and negative.size:
        # Direct differences retain distances between nearly identical columns.
        cost = np.stack([np.mean((features[:, i, None]-features[:, negative])**2, axis=0)
                         for i in positive])
        left, right = linear_sum_assignment(cost)
        pairs = np.column_stack((positive[left], negative[right])).astype(np.int64)
    single = np.setdiff1d(np.arange(width, dtype=np.int64), pairs.ravel())
    return dict(signs=signs, pairs=pairs, single=single)


def paired_predict(parameters, grid, pairing):
    width = (parameters.size-1)//3
    signs = jnp.asarray(pairing["signs"])
    w, b, a = (parameters[i*width:(i+1)*width]*signs for i in range(3))
    left, right = jnp.asarray(pairing["pairs"]).T
    single = jnp.asarray(pairing["single"])
    u = grid[:, None]*w[left]+b[left]
    v = grid[:, None]*w[right]+b[right]
    delta = grid[:, None]*(w[left]-w[right])+(b[left]-b[right])
    terms = (a[left]+a[right])*stable_tanh(v)+a[left]*tanh_difference(u, v, delta)
    unpaired = stable_tanh(grid[:, None]*w[single]+b[single])*a[single]
    return jnp.sum(terms, axis=1)+jnp.sum(unpaired, axis=1)+parameters[-1]
