"""Physical Adam with readout-dependent slope rules; centers use ordinary gradients."""
import jax
import jax.numpy as jnp

from . import core, lr_sweep as original

RULES = ("ordinary", "hard_pre", "soft_pre", "soft_post", "frozen_pre", "frozen_post")
TAU = .1
TRACE = original.TRACE + original.CENTER_TRACE + (
    "slope_signal_rms", "slope_moment_input_rms", "slope_applied_gain_rms",
    "slope_applied_gain_max", "readout_below_floor_fraction", "mean_abs_readout")


def evaluate(params, x, y, centers):
    value, gradient = jax.value_and_grad(original.loss)(params, x, y, centers)
    displacement = x[:, None] - params["centers"]
    residual = original.prediction(params, x, centers) - y
    signal = jnp.mean(residual[:, None] * displacement *
                      core.sech_squared(displacement * params["gamma"]), axis=0)
    return value, gradient, signal


def soft_gain(c, alpha, tau=TAU):
    return 1 / jnp.hypot(c, tau * alpha)


def moment_input(gradient, signal, c, alpha, initial_gain, rule):
    if rule == "hard_pre":
        slope = jnp.sign(c) * signal
    elif rule == "soft_pre":
        slope = (c * soft_gain(c, alpha)) * signal
    elif rule == "frozen_pre":
        slope = initial_gain * gradient["gamma"]
    else:
        slope = gradient["gamma"]
    return {**gradient, "gamma": slope}


def initial_state(params, x, y, g):
    state = original.initial_state(params, x, y, g.centers)
    _, _, signal = evaluate(params, x, y, g.centers)
    return {**state, "slope_signal": signal,
            "initial_gain": soft_gain(params["c"][1:], jnp.asarray(g.alpha[1:]))}


def make_step(g, x, y, rule):
    if rule not in RULES:
        raise ValueError(rule)
    alpha, centers = jnp.asarray(g.alpha[1:]), jnp.asarray(g.centers)
    rms = lambda a: jnp.sqrt(jnp.mean(a*a))

    def step(state, rate_c, rate_gamma, rate_center):
        physical = state["gradient"]
        c = state["params"]["c"][1:]
        supplied = moment_input(physical, state["slope_signal"], c, alpha,
                                state["initial_gain"], rule)
        age = state["step"] + 1
        m = jax.tree.map(lambda a, b: .9*a + .1*b, state["m"], supplied)
        v = jax.tree.map(lambda a, b: .999*a + .001*b*b, state["v"], supplied)
        denominators = jax.tree.map(lambda a: jnp.sqrt(a/(1-.999**age)), v)
        direction = jax.tree.map(lambda a, d: (a/(1-.9**age))/(d+original.EPSILON), m, denominators)
        gain = (soft_gain(c, alpha) if rule == "soft_post" else
                state["initial_gain"] if rule == "frozen_post" else jnp.ones_like(c))
        delta = dict(c=-rate_c*direction["c"],
                     gamma=-rate_gamma*gain*direction["gamma"],
                     centers=-rate_center*direction["centers"])
        params = jax.tree.map(lambda p, d: p+d, state["params"], delta)
        value, gradient, signal = evaluate(params, x, y, centers)
        slope_travel, center_travel = rms(g.h*delta["gamma"]), rms(delta["centers"]/g.h)
        path = state["lambda_path"] + slope_travel
        center_path = state["center_path_over_h"] + center_travel
        finite = jnp.isfinite(value) & jnp.isfinite(path) & jnp.isfinite(center_path)
        for leaf in jax.tree.leaves((params, m, v, gradient, signal)):
            finite &= jnp.all(jnp.isfinite(leaf))
        active = state["failed_at"] == 0
        valid = active & finite
        updated = dict(params=params, m=m, v=v, gradient=gradient, slope_signal=signal,
                       mse=2*value, lambda_path=path, center_path_over_h=center_path)
        updated = {k: jax.tree.map(lambda a, b: jnp.where(valid, a, b), value, state[k])
                   for k, value in updated.items()}
        updated.update(initial_gain=state["initial_gain"], step=age,
                       failed_at=jnp.where(active & ~finite, age, state["failed_at"]))
        trace = jnp.array([2*value, rms(delta["c"][1:]/alpha), slope_travel, path,
            rms(physical["c"]), rms(physical["gamma"]), rms(direction["c"]),
            rms(direction["gamma"]), jnp.mean(denominators["c"] <= original.EPSILON),
            jnp.mean(denominators["gamma"] <= original.EPSILON), center_travel, center_path,
            rms(physical["centers"]), rms(direction["centers"]),
            jnp.mean(denominators["centers"] <= original.EPSILON),
            rms(state["slope_signal"]), rms(supplied["gamma"]), rms(gain), jnp.max(gain),
            jnp.mean(jnp.abs(c) < TAU*alpha), jnp.mean(jnp.abs(c))])
        return updated, jnp.where(valid, trace, jnp.nan)
    return step


def make_chunk(g, x, y, rule, length=200):
    step = jax.vmap(make_step(g, x, y, rule))

    @jax.jit
    def chunk(state, rate_c, rate_gamma, rate_center):
        return jax.lax.scan(lambda s, _: step(s, rate_c, rate_gamma, rate_center),
                            state, None, length=length)
    return chunk
