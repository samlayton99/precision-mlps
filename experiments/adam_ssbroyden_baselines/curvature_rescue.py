"""Exact-loss-Hessian flat-subspace descent, with a matched gradient control."""
import jax
import jax.numpy as jnp

from .optimizers import initial_state, retain_best


def hessian_matrix(loss, parameters, batch_size=16):
    _, product = jax.linearize(jax.grad(loss), parameters)
    count = parameters.size
    indices = jnp.arange(((count+batch_size-1)//batch_size)*batch_size).reshape(-1, batch_size)
    rows = jax.lax.map(lambda ids: jax.vmap(product)(
        jax.nn.one_hot(ids, count, dtype=parameters.dtype)), indices)
    raw = rows.reshape(-1, count)[:count].T
    scale = jnp.linalg.norm(raw)
    asymmetry = jnp.linalg.norm(raw-raw.T)/jnp.maximum(scale, jnp.finfo(parameters.dtype).tiny)
    return (raw+raw.T)*.5, asymmetry


def logarithmic_search(loss, x, f, direction):
    """Four 15-point searches in step norm; retain the unchanged model as baseline."""
    initial = (jnp.array(-16.), jnp.array(2.), jnp.array(0.), f, x, jnp.array(False))

    def refine(_, carry):
        lo, hi, alpha, best_f, best_x, representable = carry
        logs = jnp.linspace(lo, hi, 15)
        alphas = 10.**logs
        candidates = x+alphas[:, None]*direction
        # Keep scalar forward arithmetic, rather than changing GEMV to a batched GEMM.
        values = jax.lax.map(loss, candidates)
        changed = jnp.any(candidates != x, axis=1)
        valid = jnp.isfinite(values) & jnp.all(jnp.isfinite(candidates), axis=1) & changed
        scores = jnp.where(valid, values, jnp.inf)
        index = jnp.argmin(scores)
        better = scores[index] < best_f
        return (logs[jnp.maximum(index-1, 0)], logs[jnp.minimum(index+1, 14)],
                jnp.where(better, alphas[index], alpha), jnp.minimum(scores[index], best_f),
                jnp.where(better, candidates[index], best_x), representable | jnp.any(changed))

    _, _, alpha, best_f, best_x, representable = jax.lax.fori_loop(0, 4, refine, initial)
    return best_x, best_f, alpha, representable


def make_rescue_solver(loss, parameters, method, cutoff=1e-6, relative=True):
    if method not in ("gradient", "low-curvature"):
        raise ValueError(method)
    fg = jax.value_and_grad(loss)
    state = initial_state(parameters, fg, {})
    state = dict(state, hessian_evaluations=jnp.array(0),
        spectrum=jnp.zeros(parameters.size), gradient_coefficients=jnp.zeros(parameters.size),
        gradient_norm=jnp.array(0.), projected_norm=jnp.array(0.), retained_modes=jnp.array(0),
        cutoff_value=jnp.array(0.), hessian_asymmetry=jnp.array(0.))

    @jax.jit
    def step(st):
        g = st["g"]
        if method == "low-curvature":
            H, asymmetry = hessian_matrix(loss, st["x"])
            values, vectors = jnp.linalg.eigh(H)
            threshold = cutoff*jnp.max(jnp.abs(values)) if relative else jnp.asarray(cutoff)
            keep = jnp.abs(values) < threshold
            coefficients = vectors.T @ g
            projected = vectors @ jnp.where(keep, coefficients, 0.)
        else:
            values, coefficients = jnp.zeros_like(g), jnp.zeros_like(g)
            threshold, asymmetry = jnp.array(0.), jnp.array(0.)
            keep, projected = jnp.ones(g.size, dtype=bool), g
        norm = jnp.linalg.norm(projected)
        direction = -projected/jnp.where(norm > 0, norm, 1.)
        finite_direction = jnp.all(jnp.isfinite(direction)) & jnp.all(jnp.isfinite(g))
        finite_direction &= jnp.all(jnp.isfinite(values)) & jnp.isfinite(asymmetry) & jnp.isfinite(st["f"])
        descent = finite_direction & (direction @ g < 0)
        xn, _, alpha, representable = jax.lax.cond(descent,
            lambda _: logarithmic_search(loss, st["x"], st["f"], direction),
            lambda _: (st["x"], st["f"], jnp.array(0.), jnp.array(False)), None)
        fn, gn = fg(xn)
        finite = jnp.isfinite(fn) & jnp.all(jnp.isfinite(gn))
        accepted = descent & finite & (fn < st["f"]) & jnp.any(xn != st["x"])
        status = jnp.where(~finite_direction | ~finite, 1, jnp.where(~descent, 4,
            jnp.where(~representable, 3, jnp.where(accepted, 0, 2))))
        x, f, gradient = (jnp.where(accepted, new, old) for new, old in
                          ((xn, st["x"]), (fn, st["f"]), (gn, st["g"])))
        out = retain_best(st, x, f, 1)
        return dict(out, x=x, f=f, g=gradient, steps=st["steps"]+accepted, status=status,
            calls=st["calls"]+jnp.where(descent, 61, 1), alpha=alpha, trial_x=xn, trial_f=fn,
            hessian_evaluations=st["hessian_evaluations"]+(method == "low-curvature"),
            spectrum=values, gradient_coefficients=coefficients, gradient_norm=jnp.linalg.norm(g),
            projected_norm=norm, retained_modes=jnp.sum(keep), cutoff_value=threshold,
            hessian_asymmetry=asymmetry)
    return state, step
