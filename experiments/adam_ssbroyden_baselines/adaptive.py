"""FP64 Adam, native-layer Muon, and SOAP for the scalar tanh experiment.

SOAP follows nikhilvyas/SOAP's projected moments, QR refresh, and variance
permutation (MIT, see LICENSE.soap), with no FP32 casts. Muon's polynomial
uses the pinned Optax implementation; only the hidden weight matrix uses it.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from optax.contrib._muon import orthogonalize_via_newton_schulz

from .optimizers import initial_state, retain_best


@dataclass(frozen=True)
class AdaptiveRecipe:
    method: str = "adam"
    learning_rate: float = 1e-3
    b1: float = .9
    b2: float = .999
    eps: float = 1e-8
    eps_root: float = 0.
    schedule: str = "constant"
    horizon: int = 200000
    end_factor: float = 1e-4
    covariance_beta: float = .95
    precondition_frequency: int = 10
    precondition_1d: bool = False
    covariance_ridge: float = 1e-30
    muon_momentum: float = .95
    muon_adam_ratio: float = .1
    nesterov: bool = True
    polar_refinements: int = 0


def unpack(p):
    """Physical layer shapes; do not give a flat vector an invented matrix shape."""
    width = (p.size-1)//3
    return p[:width, None], p[width:2*width], p[2*width:3*width][None, :], p[-1:]


def pack(blocks):
    return jnp.concatenate([x.ravel() for x in blocks])


def learning_rate(step, multiplier, cfg):
    factor = jnp.array(1., dtype=jnp.float64)
    if cfg.schedule == "cosine":
        progress = jnp.minimum(step/cfg.horizon, 1.)
        factor = cfg.end_factor+(1-cfg.end_factor)*(1+jnp.cos(jnp.pi*progress))/2
    return cfg.learning_rate*multiplier*factor


def adam_direction(g, m, v, count, cfg):
    m = cfg.b1*m+(1-cfg.b1)*g
    v = cfg.b2*v+(1-cfg.b2)*g*g
    # Explicit epsilon placement follows Optax Adam, including bias correction.
    direction = (m/(1-cfg.b1**count))/(jnp.sqrt(v/(1-cfg.b2**count)+cfg.eps_root)+cfg.eps)
    return direction, m, v


def muon_direction(g, momentum, cfg):
    momentum = cfg.muon_momentum*momentum+(1-cfg.muon_momentum)*g
    update = cfg.muon_momentum*momentum+(1-cfg.muon_momentum)*g if cfg.nesterov else momentum
    coeffs = jnp.array([3.4445, -4.7750, 2.0315], dtype=g.dtype)
    update = orthogonalize_via_newton_schulz(update, coeffs, ns_steps=5, eps=cfg.eps)
    transposed = update.shape[0] > update.shape[1]
    q = update.T if transposed else update
    for _ in range(cfg.polar_refinements):
        q = 1.5*q-.5*(q @ q.T) @ q
    update = q.T if transposed else q
    return update*max(1., g.shape[0]/g.shape[1])**.5, momentum


def project(g, bases, reverse=False):
    for q in bases:
        g = jnp.tensordot(g, q, axes=((0,), (1 if reverse else 0,)))
    return g


def gram_matrices(g):
    return tuple(jnp.tensordot(g, g, axes=(tuple(i for i in range(g.ndim) if i != axis),)*2)
                 for axis in range(g.ndim))


def soap_initial(g, cfg):
    if g.ndim == 1 and not cfg.precondition_1d:
        return dict(m=jnp.zeros_like(g), v=jnp.zeros_like(g), covariance=(), bases=())
    covariance = tuple((1-cfg.covariance_beta)*m for m in gram_matrices(g))
    bases = tuple(jnp.linalg.eigh((m+m.T)*.5+cfg.covariance_ridge*jnp.eye(m.shape[0], dtype=g.dtype))[1][:, ::-1]
                  for m in covariance)
    return dict(m=jnp.zeros_like(g), v=jnp.zeros_like(g), covariance=covariance, bases=bases)


def refresh_bases(covariance, bases, variance):
    updated = []
    for axis, (c, q) in enumerate(zip(covariance, bases)):
        estimate = jnp.diag(q.T @ c @ q)
        order = jnp.argsort(estimate)[::-1]
        variance = jnp.take(variance, order, axis=axis)
        updated.append(jnp.linalg.qr(c @ q[:, order])[0])
    return tuple(updated), variance


def soap_direction(g, state, count, cfg):
    if not state["bases"]:
        m = cfg.b1*state["m"]+(1-cfg.b1)*g
        v = cfg.b2*state["v"]+(1-cfg.b2)*g*g
        direction = m/(jnp.sqrt(v+cfg.eps_root)+cfg.eps)*jnp.sqrt(1-cfg.b2**count)/(1-cfg.b1**count)
        return direction, dict(state, m=m, v=v)
    gp = project(g, state["bases"])
    m = cfg.b1*state["m"]+(1-cfg.b1)*gp
    v = cfg.b2*state["v"]+(1-cfg.b2)*gp*gp
    # Match SOAP's uncorrected-denominator convention; its epsilon is not Adam's.
    direction = project(m/(jnp.sqrt(v+cfg.eps_root)+cfg.eps), state["bases"], reverse=True)
    direction *= jnp.sqrt(1-cfg.b2**count)/(1-cfg.b1**count)
    covariance = tuple(cfg.covariance_beta*c+(1-cfg.covariance_beta)*new
                       for c, new in zip(state["covariance"], gram_matrices(g)))
    bases, v = jax.lax.cond(count % cfg.precondition_frequency == 0,
        lambda _: refresh_bases(covariance, state["bases"], v),
        lambda _: (state["bases"], v), None)
    m = project(project(m, state["bases"], reverse=True), bases)
    return direction, dict(m=m, v=v, covariance=covariance, bases=bases)


def make_adaptive_solver(loss, parameters, cfg):
    if parameters.dtype != jnp.float64:
        raise ValueError("Adaptive baselines require FP64 parameters")
    if cfg.method not in ("adam", "muon", "soap"):
        raise ValueError(cfg.method)
    if cfg.eps <= 0 or cfg.eps_root < 0 or cfg.learning_rate <= 0 or cfg.precondition_frequency < 1:
        raise ValueError("Invalid adaptive optimizer settings")
    if cfg.schedule not in ("constant", "cosine", "plateau") or cfg.horizon < 1:
        raise ValueError("Invalid learning-rate schedule")
    if not all(0 <= beta < 1 for beta in (cfg.b1, cfg.b2, cfg.covariance_beta, cfg.muon_momentum)):
        raise ValueError("Moment coefficients must be in [0,1)")
    fg = jax.value_and_grad(loss)
    state = initial_state(parameters, fg, {})
    if cfg.method == "soap":
        opt = tuple(soap_initial(g, cfg) for g in unpack(state["g"]))
    else:
        opt = dict(m=jnp.zeros_like(parameters), v=jnp.zeros_like(parameters))
    state = dict(state, opt=opt, rate_multiplier=jnp.array(1.), lr_reductions=jnp.array(0), moment_steps=jnp.array(0))

    @jax.jit
    def step(st):
        count = st["moment_steps"]+1
        rate = learning_rate(st["steps"], st["rate_multiplier"], cfg)
        if cfg.method == "soap":
            blocks = [soap_direction(g, s, count, cfg) for g, s in zip(unpack(st["g"]), st["opt"])]
            direction, opt = pack([d for d, _ in blocks]), tuple(s for _, s in blocks)
        else:
            direction, m, v = adam_direction(st["g"], st["opt"]["m"], st["opt"]["v"], count, cfg)
            if cfg.method == "muon":
                width = (parameters.size-1)//3
                hidden, momentum = muon_direction(st["g"][:width, None], st["opt"]["m"][:width, None], cfg)
                direction = (direction*cfg.muon_adam_ratio).at[:width].set(hidden.ravel())
                m = m.at[:width].set(momentum.ravel())
            opt = dict(m=m, v=v)
        xn = st["x"]-rate*direction
        fn, gn = fg(xn)
        finite = jnp.isfinite(fn) & jnp.all(jnp.isfinite(xn)) & jnp.all(jnp.isfinite(gn))
        finite &= jnp.all(jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(opt)]))
        moved = jnp.any(xn != st["x"])
        accepted = finite & moved
        out = retain_best(st, xn, fn, 1)
        return dict(out, x=jnp.where(accepted, xn, st["x"]), f=jnp.where(accepted, fn, st["f"]),
            g=jnp.where(accepted, gn, st["g"]),
            opt=jax.tree.map(lambda a,b:jnp.where(accepted, a,b), opt, st["opt"]),
            steps=st["steps"]+accepted, moment_steps=st["moment_steps"]+accepted, calls=st["calls"]+1,
            status=jnp.where(~finite, 1, jnp.where(~moved, 3, 0)), alpha=rate, trial_x=xn, trial_f=fn)
    return state, step
