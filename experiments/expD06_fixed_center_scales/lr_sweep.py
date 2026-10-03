"""Constant physical-rate Xavier sweeps with fixed or trainable centers."""
from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import core

WIDTHS = {256: 225, 512: 467, 1024: 961}
TARGETS = ("sine", "mixed", "runge")
BASE = {"gd": .01, "adam": .001}
STEPS = 20_000
TAIL = 2_000
EPSILON = 1e-8
CENTER_POWERS = {"frozen": None, "h": 1., "sqrt_h": .5, "one": 0.}
PRESCRIPTIONS = (
    ("raw", "one", 0),
    ("sqrt_h_inv_h", "sqrt_h", 1),
    ("h_inv_h", "h", 1),
    ("sqrt_h_inv_h2", "sqrt_h", 2),
    ("h_inv_h2", "h", 2),
    ("sqrt_alpha_inv_h", "sqrt_alpha", 1),
    ("alpha_inv_h", "alpha", 1),
    ("sqrt_alpha_inv_h2", "sqrt_alpha", 2),
    ("alpha_inv_h2", "alpha", 2),
)
TRACE = ("mse", "delta_c_over_alpha_rms", "delta_lambda_rms", "lambda_path",
         "gradient_c_rms", "gradient_gamma_rms", "direction_c_rms",
         "direction_gamma_rms", "epsilon_c_fraction", "epsilon_gamma_fraction")
CENTER_TRACE = ("delta_center_over_h_rms", "center_path_over_h", "gradient_center_rms",
                "direction_center_rms", "epsilon_center_fraction")


def center_rate(g, optimizer, factor):
    power = CENTER_POWERS[factor]
    return 0. if power is None else BASE[optimizer]*g.h**power


def trace_columns(params):
    return TRACE + CENTER_TRACE if "centers" in params else TRACE


def target(x, name, xp=jnp):
    if name == "runge":
        rms = math.sqrt(1 / 52 + math.atan(5) / 10)
        return 1 / ((1 + 25 * x*x) * rms)
    if name not in TARGETS:
        raise ValueError(name)
    return core.target(x, name, xp)


def rates(g, optimizer, prescription):
    """Return physical prefactors, including ordinary-rate bias matching."""
    _, readout, slope_power = next(p for p in PRESCRIPTIONS if p[0] == prescription)
    eta = BASE[optimizer]
    if readout == "one":
        ordinary, relative = 1., np.ones(g.width)
    else:
        power = .5 if readout.startswith("sqrt") else 1.
        ordinary = g.h**power
        relative = ((g.alpha[1:] / g.ordinary_alpha)**power
                    if "alpha" in readout else np.ones(g.width))
    return np.r_[eta * ordinary, eta * ordinary * relative], eta * g.h**(-slope_power)


def manifest(seeds=(0,), center_factors=("frozen",)):
    rows = []
    for width, name, optimizer, seed, factor in itertools.product(WIDTHS, TARGETS, BASE, seeds, center_factors):
        g = core.geometry(WIDTHS[width])
        for index, (prescription, readout, power) in enumerate(PRESCRIPTIONS, 1):
            rc, rg = rates(g, optimizer, prescription)
            eta_c = BASE[optimizer]
            if "alpha" in readout:
                eta_c *= (g.h / g.ordinary_alpha)**(.5 if "sqrt" in readout else 1.)
            suffix = "" if factor == "frozen" else f"_centers_{factor}"
            rows.append(dict(run_id=f"W{width}_{name}_{optimizer}_{prescription}_s{seed}{suffix}",
                width=width, n=g.n, h=g.h, target=name, optimizer=optimizer,
                row=index, prescription=prescription, readout_factor=readout,
                slope_power=power, seed=seed, initialization="xavier_a_reference",
                samples=16*g.n+1, steps=STEPS, tail=TAIL, eta_c=eta_c,
                eta_gamma=BASE[optimizer], rate_c_ordinary=float(rc[0]),
                rate_c_min=float(rc[1:].min()), rate_c_max=float(rc[1:].max()),
                rate_bias=float(rc[0]), rate_gamma=float(rg), epsilon=EPSILON,
                placement="post_optimizer", schedule="constant", dtype="float64",
                center_factor=factor, rate_center=center_rate(g, optimizer, factor)))
    return rows


def setup(width, name, samples_per_cell=16, seed=0, center_factor="frozen"):
    g = core.geometry(WIDTHS[width])
    assert g.width == width
    c, gamma = core.initial_physical(g, seed, "xavier_a_reference")
    params = {"c": jnp.asarray(c), "gamma": jnp.asarray(gamma)}
    if center_factor not in CENTER_POWERS:
        raise ValueError(center_factor)
    if center_factor != "frozen":
        params["centers"] = jnp.asarray(g.centers)
    x = jnp.linspace(-1., 1., samples_per_cell*g.n+1)
    return g, params, x, target(x, name)


def prediction(params, x, centers):
    centers = params.get("centers", centers)
    return params["c"][0] + core.tanh((x[:, None]-centers)*params["gamma"]) @ params["c"][1:]


def loss(params, x, y, centers):
    return .5*jnp.mean((prediction(params, x, centers)-y)**2)


def initial_state(params, x, y, centers):
    value, gradient = jax.value_and_grad(loss)(params, x, y, centers)
    zeros = jax.tree.map(jnp.zeros_like, params)
    state = dict(params=params, m=zeros, v=zeros, gradient=gradient, mse=2*value,
                step=jnp.array(0, jnp.int32), failed_at=jnp.array(0, jnp.int32),
                lambda_path=jnp.array(0., jnp.float64))
    if "centers" in params:
        state["center_path_over_h"] = jnp.array(0., jnp.float64)
    return state


def make_step(optimizer, g, x, y):
    """Cached physical gradients give one new loss/gradient evaluation per update."""
    centers = jnp.asarray(g.centers)
    allowances = jnp.asarray(g.alpha[1:])
    rms = lambda a: jnp.sqrt(jnp.mean(a*a))

    def step(state, rate_c, rate_gamma, rate_center=0.):
        gradient = state["gradient"]
        age = state["step"] + 1
        if optimizer == "adam":
            m = jax.tree.map(lambda m, v: .9*m + .1*v, state["m"], gradient)
            v = jax.tree.map(lambda v, a: .999*v + .001*a*a, state["v"], gradient)
            denominators = jax.tree.map(lambda a: jnp.sqrt(a/(1-.999**age)), v)
            direction = jax.tree.map(lambda a, d: (a/(1-.9**age))/(d+EPSILON), m, denominators)
            eps_c = jnp.mean(denominators["c"] <= EPSILON)
            eps_g = jnp.mean(denominators["gamma"] <= EPSILON)
        elif optimizer == "gd":
            m, v, direction = state["m"], state["v"], gradient
            eps_c = eps_g = jnp.array(0.)
        else:
            raise ValueError(optimizer)
        delta = {"c": -rate_c*direction["c"], "gamma": -rate_gamma*direction["gamma"]}
        moving = "centers" in state["params"]
        if moving:
            delta["centers"] = -rate_center*direction["centers"]
        params = jax.tree.map(lambda p, d: p+d, state["params"], delta)
        value, next_gradient = jax.value_and_grad(loss)(params, x, y, centers)
        travel = rms(g.h*delta["gamma"])
        path = state["lambda_path"] + travel
        finite = jnp.isfinite(value) & jnp.isfinite(path)
        if moving:
            center_travel = rms(delta["centers"]/g.h)
            center_path = state["center_path_over_h"] + center_travel
            finite &= jnp.isfinite(center_path)
        for leaf in jax.tree.leaves((params, m, v, next_gradient)):
            finite &= jnp.all(jnp.isfinite(leaf))
        active = state["failed_at"] == 0
        valid = active & finite
        new = dict(params=params, m=m, v=v, gradient=next_gradient, mse=2*value,
                   lambda_path=path)
        if moving:
            new["center_path_over_h"] = center_path
        new = {k: jax.tree.map(lambda a, b: jnp.where(valid, a, b), value, state[k])
               for k, value in new.items()}
        new.update(step=age, failed_at=jnp.where(active & ~finite, age, state["failed_at"]))
        trace = jnp.array([2*value, rms(delta["c"][1:]/allowances), travel, path,
                          rms(gradient["c"]), rms(gradient["gamma"]),
                          rms(direction["c"]), rms(direction["gamma"]), eps_c, eps_g])
        if moving:
            eps_center = jnp.mean(denominators["centers"] <= EPSILON) if optimizer == "adam" else 0.
            trace = jnp.concatenate([trace, jnp.array([center_travel, center_path,
                rms(gradient["centers"]), rms(direction["centers"]), eps_center])])
        return new, jnp.where(valid, trace, jnp.nan)
    return step


def make_chunk(optimizer, g, x, y, length=200):
    step = jax.vmap(make_step(optimizer, g, x, y))

    @jax.jit
    def chunk(state, rate_c, rate_gamma, rate_center=None):
        if rate_center is None:
            return jax.lax.scan(lambda s, _: step(s, rate_c, rate_gamma), state, None, length=length)
        return jax.lax.scan(lambda s, _: step(s, rate_c, rate_gamma, rate_center), state, None, length=length)
    return chunk


def tail_score(mse):
    mse = np.asarray(mse)
    if mse.shape != (STEPS,):
        raise ValueError("Scoring requires all 20,000 post-update MSE values")
    return float(mse[-TAIL:].mean()) if np.all(np.isfinite(mse)) else None
