"""Physical scalar Adam and explicitly projected Adam for unit directions."""
import jax
import jax.numpy as jnp

EPSILON = 1e-8
GROUPS = ("c", "gamma", "centers", "u", "b")
TRACE = ("train_mse", "slope_step_rms", "center_step_rms", "direction_step_angle_rms",
         "readout_step_rms", "weight_step_rms", "abs_slope_step_rms") + tuple(
    f"{group}_{quantity}" for group in GROUPS
    for quantity in ("gradient_rms", "update_rms", "epsilon_fraction"))


def tangent(u, vector):
    return vector - jnp.sum(u * vector, axis=-1, keepdims=True) * u


def prediction(params, x):
    z = (x @ params["u"].T - params["centers"]) * params["gamma"]
    return params["b"] + jnp.tanh(z) @ params["c"]


def loss(params, x, y):
    return .5 * jnp.mean((prediction(params, x) - y)**2)


def evaluate(params, x, y, learned_direction):
    """Analytic physical gradients, with a stable sech-squared evaluation."""
    displacement = x @ params["u"].T - params["centers"]
    z = displacement * params["gamma"]
    features = jnp.tanh(z)
    residual = params["b"] + features @ params["c"] - y
    e = jnp.exp(-2 * jnp.abs(z))
    derivative = 4 * e / (1 + e)**2
    factor = (residual[:, None] / len(x)) * derivative * params["c"]
    gamma_gradient = jnp.sum(factor * displacement, axis=0)
    centers_gradient = -params["gamma"] * jnp.sum(factor, axis=0)
    u_gradient = (factor.T @ x) * params["gamma"][:, None] if learned_direction else jnp.zeros_like(params["u"])
    gradients = dict(c=features.T @ residual / len(x), gamma=gamma_gradient,
                     centers=centers_gradient, u=tangent(params["u"], u_gradient), b=jnp.mean(residual))
    return jnp.mean(residual**2), gradients


def initial_state(params, x, y, learned_direction):
    params = jax.tree.map(jnp.asarray, params)
    mse, gradient = evaluate(params, x, y, learned_direction)
    zeros = jax.tree.map(jnp.zeros_like, params)
    return dict(params=params, m=zeros, v=zeros, gradient=gradient, mse=mse,
                step=jnp.array(0, dtype=jnp.int64), failed_at=jnp.array(0, dtype=jnp.int64))


def make_step(x, y, learned_direction):
    rms = lambda a: jnp.sqrt(jnp.mean(a*a))

    def step(state, rate_c, rate_gamma):
        params, age = state["params"], state["step"] + 1
        supplied = {**state["gradient"], "gamma": jnp.where(rate_gamma == 0, 0., state["gradient"]["gamma"])}
        if not learned_direction:
            supplied["u"] = jnp.zeros_like(params["u"])
        m = jax.tree.map(lambda a, b: .9*a + .1*b, state["m"], supplied)
        v = jax.tree.map(lambda a, b: .999*a + .001*b*b, state["v"], supplied)
        denominators = jax.tree.map(lambda a: jnp.sqrt(a / (1-.999**age)), v)
        directions = jax.tree.map(lambda a, b: (a / (1-.9**age)) / (b + EPSILON), m, denominators)
        rates = dict(c=rate_c, gamma=rate_gamma, centers=.001, u=.001, b=rate_c)
        updated = {k: params[k] - rates[k] * directions[k] for k in GROUPS}
        if learned_direction:
            u = params["u"] - .001 * tangent(params["u"], directions["u"])
            updated["u"] = u / jnp.linalg.norm(u, axis=1, keepdims=True)
        else:
            updated["u"] = params["u"]
        delta = jax.tree.map(lambda a, b: a-b, updated, params)
        # Chord-to-angle is accurate for small steps, unlike arccos near one.
        angles = 2*jnp.arcsin(jnp.minimum(jnp.linalg.norm(delta["u"], axis=1)/2, 1.))
        weight_delta = updated["gamma"][:, None]*updated["u"] - params["gamma"][:, None]*params["u"]
        mse, gradient = evaluate(updated, x, y, learned_direction)
        finite = jnp.array(True)
        for leaf in jax.tree.leaves((updated, m, v, gradient, mse)):
            finite &= jnp.all(jnp.isfinite(leaf))
        active = state["failed_at"] == 0
        valid = active & finite
        candidate = dict(params=updated, m=m, v=v, gradient=gradient, mse=mse)
        result = {k: jax.tree.map(lambda a, b: jnp.where(valid, a, b), value, state[k])
                  for k, value in candidate.items()}
        result.update(step=age, failed_at=jnp.where(active & ~finite, age, state["failed_at"]))
        trace = [mse, rms(delta["gamma"]), rms(delta["centers"]), rms(angles),
                 rms(delta["c"]), rms(weight_delta), rms(jnp.abs(updated["gamma"])-jnp.abs(params["gamma"]))]
        for group in GROUPS:
            trace.extend((rms(supplied[group]), rms(delta[group]), jnp.mean(denominators[group] <= EPSILON)))
        return result, jnp.where(valid, jnp.array(trace), jnp.nan)
    return step


def make_chunk(x, y, learned_direction, length):
    step = jax.vmap(make_step(x, y, learned_direction))

    @jax.jit
    def chunk(state, rate_c, rate_gamma):
        return jax.lax.scan(lambda s, _: step(s, rate_c, rate_gamma), state, None, length=length)
    return chunk
