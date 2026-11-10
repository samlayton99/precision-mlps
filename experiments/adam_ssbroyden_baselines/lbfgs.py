"""Limited-memory BFGS with FP64 guards, evaluated Wolfe steps, and bounded resets."""
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from .optimizers import Recipe, initial_state, retain_best


@dataclass(frozen=True)
class LBFGSRecipe:
    history_size: int = 100
    initial_metric: str = "secant"
    reset_on_failure: bool = True
    search: Recipe = Recipe(line_search="approx-wolfe")


def empty_memory(parameters, size):
    return dict(s=jnp.zeros((size, parameters.size), dtype=parameters.dtype),
                y=jnp.zeros((size, parameters.size), dtype=parameters.dtype),
                rho=jnp.zeros(size, dtype=parameters.dtype), cursor=jnp.array(0), filled=jnp.array(0))


def inverse_product(g, memory, scale):
    size = memory["s"].shape[0]
    def backward(i, carry):
        q, alphas = carry
        index = (memory["cursor"]-1-i) % size
        a = jnp.where(i < memory["filled"], memory["rho"][index]*(memory["s"][index] @ q), 0.)
        return q-a*memory["y"][index], alphas.at[index].set(a)
    q, alphas = jax.lax.fori_loop(0, size, backward, (g, jnp.zeros(size, dtype=g.dtype)))
    def forward(i, r):
        index = (memory["cursor"]-memory["filled"]+i) % size
        beta = memory["rho"][index]*(memory["y"][index] @ r)
        factor = jnp.where(i < memory["filled"], alphas[index]-beta, 0.)
        return r+factor*memory["s"][index]
    return jax.lax.fori_loop(0, size, forward, scale*q)


def store_pair(memory, s, y, threshold):
    sy = s @ y
    good = jnp.isfinite(sy) & (sy > threshold) & jnp.isfinite(1/jnp.where(sy > 0, sy, 1.))
    def insert(m):
        i = m["cursor"]
        return dict(s=m["s"].at[i].set(s), y=m["y"].at[i].set(y), rho=m["rho"].at[i].set(1/sy),
                    cursor=(i+1) % m["s"].shape[0], filled=jnp.minimum(m["filled"]+1, m["s"].shape[0]))
    return jax.lax.cond(good, insert, lambda m:m, memory), good


def search_step(fg, st, direction, cfg):
    slope = direction @ st["g"]
    descent = jnp.isfinite(slope) & (slope < 0)
    if cfg.line_search == "legacy":
        carry = (st, jnp.array(cfg.initial_step), jnp.array(jnp.inf), jnp.array(False),
                 jnp.array(False), st["x"], st["f"], st["g"], jnp.array(0))
        def trial(c):
            out, alpha, previous, have_previous, _, _, _, _, count = c
            alpha = jnp.clip(alpha, cfg.min_step, cfg.max_step)
            xn = st["x"]+alpha*direction
            fn, gn = fg(xn)
            out = dict(retain_best(out, xn, fn, 2), trial_x=xn, trial_f=fn, alpha=alpha, calls=out["calls"]+1)
            finite = jnp.isfinite(fn) & jnp.all(jnp.isfinite(gn))
            armijo = finite & (fn <= st["f"]+cfg.c1*alpha*slope) & ~(have_previous & (fn >= previous))
            accepted = armijo & (jnp.abs(gn @ direction) <= cfg.c2*jnp.abs(slope))
            shrink = ~armijo
            next_alpha = jnp.where(shrink | (gn @ direction >= 0), alpha*.5, alpha*1.1)
            return out, next_alpha, jnp.where(shrink, fn, previous), have_previous | shrink, accepted, xn, fn, gn, count+1
        out, _, _, _, accepted, xn, fn, gn, _ = jax.lax.while_loop(
            lambda c:descent & ~c[4] & (c[8] < cfg.max_search), trial, carry)
    else:
        from optimistix import FunctionInfo
        from optimistix._solver.zoom import PointEvalGrad, Zoom
        search = Zoom(c1=cfg.c1, c2=cfg.c2, c3=1e-6 if cfg.line_search == "approx-wolfe" else None,
            min_stepsize=cfg.min_step, max_stepsize=cfg.max_step, min_interval_length=cfg.min_step,
            line_search_max_steps=cfg.max_search)
        info = FunctionInfo.EvalGrad(st["f"], st["g"])
        alpha = jnp.asarray(cfg.initial_step, dtype=st["x"].dtype)
        zs = search._actual_init(PointEvalGrad(st["x"], info), alpha, st["x"]+alpha*direction)
        zs = eqx.tree_at(lambda z:(z.descent_direction,z.slope_init,z.slope_lo,z.current_slope),
                         zs, (direction,slope,slope,slope))
        carry = (st, zs, alpha, st["x"], st["f"], st["g"], jnp.array(False), jnp.array(0))
        def trial(c):
            out, zs, alpha, _, _, _, _, count = c
            xn = st["x"]+alpha*direction
            fn, gn = fg(xn)
            out = dict(retain_best(out, xn, fn, 2), trial_x=xn, trial_f=fn, alpha=alpha, calls=out["calls"]+1)
            zs = eqx.tree_at(lambda z:z.y_eval_stepsize, zs, alpha)
            _, zs = search._regular_step(st["x"], xn, info, FunctionInfo.EvalGrad(fn, gn), zs)
            accepted = jnp.isfinite(fn) & jnp.all(jnp.isfinite(gn))
            accepted &= search.decrease_condition_with_approx(alpha, fn, gn @ direction, st["f"], slope)
            accepted &= search.curvature_condition(gn @ direction, slope)
            proposed = jnp.clip(search.propose_stepsize(zs), cfg.min_step, cfg.max_step)
            zs = eqx.tree_at(lambda z:z.failed, zs, zs.failed | (~accepted & (proposed == alpha)))
            return out, zs, proposed, xn, fn, gn, accepted, count+1
        out, _, _, xn, fn, gn, accepted, _ = jax.lax.while_loop(
            lambda c:descent & ~c[6] & ~c[1].failed & (c[7] < cfg.max_search), trial, carry)
    finite = jnp.isfinite(fn) & jnp.all(jnp.isfinite(gn)) & jnp.all(jnp.isfinite(xn))
    status = jnp.where(~finite, 1, jnp.where(~descent, 4,
             jnp.where(jnp.all(xn == st["x"]), 3, jnp.where(~accepted, 2, 0))))
    return out, xn, fn, gn, status


def make_lbfgs_solver(loss, parameters, cfg):
    if parameters.dtype != jnp.float64 or cfg.history_size < 1:
        raise ValueError("L-BFGS requires FP64 parameters and positive memory size")
    if cfg.initial_metric not in ("identity", "secant", "gradient-scaled"):
        raise ValueError(cfg.initial_metric)
    if cfg.search.line_search not in ("legacy", "zoom", "approx-wolfe"):
        raise ValueError(cfg.search.line_search)
    fg = jax.value_and_grad(loss)
    state = initial_state(parameters, fg, empty_memory(parameters, cfg.history_size))
    state = dict(state, resets=jnp.array(0), zero_progress_resets=jnp.array(0), reset_step=jnp.array(0),
                 last_failure=jnp.array(0), search_evaluations=jnp.array(0))

    @eqx.filter_jit
    def step(st):
        m = st["opt"]
        scale = jnp.array(1.)
        if cfg.initial_metric != "identity":
            scale = 1/jnp.maximum(jnp.linalg.norm(st["g"]), cfg.search.scalar_guard)
            if cfg.initial_metric == "secant":
                last = (m["cursor"]-1) % cfg.history_size
                sy, yy = m["s"][last] @ m["y"][last], m["y"][last] @ m["y"][last]
                scale = jnp.where((m["filled"] > 0) & (yy > 0), sy/jnp.where(yy > 0, yy, 1.), scale)
        direction = -inverse_product(st["g"], m, scale)
        out, xn, fn, gn, status = search_step(fg, st, direction, cfg.search)
        accepted = status == 0
        memory, good = store_pair(m, xn-st["x"], gn-st["g"], cfg.search.curvature)
        steps = st["steps"]+accepted
        failed = status > 0
        zero_progress = (st["resets"] > 0) & (steps == st["reset_step"])
        streak = jnp.where(failed & zero_progress, st["zero_progress_resets"]+1,
                          jnp.where(accepted, 0, st["zero_progress_resets"]))
        out = dict(out, x=jnp.where(accepted,xn,st["x"]), f=jnp.where(accepted,fn,st["f"]),
            g=jnp.where(accepted,gn,st["g"]), opt=jax.tree.map(lambda a,b:jnp.where(accepted,a,b),memory,m),
            steps=steps, status=status, guards=st["guards"]+(accepted & ~good),
            curvature=(xn-st["x"]) @ (gn-st["g"]), last_failure=status,
            zero_progress_resets=streak, search_evaluations=out["calls"]-st["calls"],
            best_kind=jnp.where(accepted & jnp.all(out["best_x"] == xn), 1, out["best_kind"]))
        if cfg.reset_on_failure:
            can_reset = failed & (streak < 3) & jnp.all(jnp.isfinite(out["g"])) & (jnp.linalg.norm(out["g"]) > 0)
            out = jax.lax.cond(can_reset, lambda s:dict(s, opt=empty_memory(parameters,cfg.history_size),
                status=jnp.array(0), resets=s["resets"]+1, reset_step=s["steps"]), lambda s:s, out)
        return out
    return state, step
