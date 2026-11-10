"""FP64 dense quasi-Newton updates with checked custom and Optimistix searches.

Custom algebra/search adapted from HazyResearch/continuous-mlps 0ed1aeb,
Copyright 2025 HazyResearch, Apache-2.0. Changes: consistent search endpoints,
positive curvature, explicit failures/guards, and best evaluated model retention.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import types

import equinox as eqx
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Recipe:
    implementation: str = "custom"
    curvature: float = 1e-32
    scalar_guard: float = 1e-50
    min_step: float = 1e-50
    max_step: float = 1e6
    initial_step: float = 1.0
    c1: float = 1e-4
    c2: float = .9
    max_search: int = 80
    init_scale: bool = False
    integration: str = "accepted_step"
    line_search: str = "legacy"
    update_rule: str = "ssbroyden"


STATUS = {0: "active", 1: "nonfinite", 2: "search_failed", 3: "no_representable_step",
          4: "non_descent", 5: "plateau"}
SOURCE_SHA = "8487b31d74e4dc78b35519c103d1fb158394f4661b69a3a38c1434bd672e7d05"


def retain_best(state, x, f, kind):
    better = jnp.isfinite(f) & jnp.all(jnp.isfinite(x)) & (f < state["best_f"])
    return dict(state, best_x=jnp.where(better, x, state["best_x"]),
                best_f=jnp.where(better, f, state["best_f"]),
                best_kind=jnp.where(better, kind, state["best_kind"]))


def initial_state(x, fg, opt):
    f, g = fg(x)
    return dict(x=x, f=f, g=g, opt=opt, best_x=x, best_f=f,
                best_kind=jnp.array(0), steps=jnp.array(0), calls=jnp.array(1),
                status=jnp.array(0), curvature=jnp.array(0.), guards=jnp.array(0),
                trial_x=x, trial_f=f, alpha=jnp.array(0.))


def bfgs_update(H, s, y, cfg):
    """Ordinary inverse BFGS in quadratic work/storage, without self scaling."""
    sy = s @ y
    def update(_):
        Hy = H @ y
        scaled_s = s / sy
        candidate = H - jnp.outer(Hy, scaled_s) - jnp.outer(scaled_s, Hy)
        candidate += (1 + (y @ Hy) / sy) * jnp.outer(s, scaled_s)
        return (candidate + candidate.T) * .5, jnp.array(False)
    return jax.lax.cond(jnp.isfinite(sy) & (sy > cfg.curvature), update,
                        lambda _: (H, jnp.array(True)), None)


def custom_update(H, s, y, g, alpha, last_sqrt, cfg):
    """Dense inverse update, with scalar guards separate from curvature units."""
    if cfg.update_rule == "bfgs":
        candidate, guarded = bfgs_update(H, s, y, cfg)
        return candidate, last_sqrt, guarded
    sy = s @ y
    def update(_):
        Hy = H @ y
        yHy = y @ Hy
        h = yHy / sy
        b = -alpha * (s @ g) / sy
        a = b * h - 1
        raw = jnp.abs(a / (1 + a))
        valid = jnp.isfinite(raw) & (raw <= 2)
        root = jnp.where(valid, raw, last_sqrt)
        rho = jnp.minimum(1., h * (1 - jnp.sqrt(root)))
        theta = jnp.maximum((rho - 1) / a, jnp.minimum(1 / rho, (1 - b) / b))
        cap = jnp.minimum(1., 1 / b)
        sigma = 1 + theta * a
        power = jnp.abs(sigma) ** (1 / (1 - s.size))
        tau = jnp.where(theta <= 0, jnp.minimum(cap * power, sigma),
                        cap * jnp.minimum(power, 1 / theta))
        v = s / sy - Hy / yHy
        phi = (1 - theta) / (1 + a * theta)
        candidate = (H - jnp.outer(Hy, Hy) / yHy + phi * yHy * jnp.outer(v, v)) / tau
        candidate += jnp.outer(s, s) / sy
        guarded = (jnp.abs(a) < cfg.scalar_guard) | (jnp.abs(b) < cfg.scalar_guard)
        guarded |= (jnp.abs(rho) < cfg.scalar_guard) | (yHy <= 0)
        # Nonfinite unguarded updates are failures, not hidden metric replacements.
        return jnp.where(guarded, H, candidate), root, guarded
    return jax.lax.cond(sy > cfg.curvature, update,
                        lambda _: (H, last_sqrt, jnp.array(True)), None)


def custom_solver(loss, x, cfg):
    if cfg.line_search != "legacy":
        return zoom_solver(loss, x, cfg)
    fg = jax.value_and_grad(loss)
    H = jnp.eye(x.size, dtype=x.dtype)
    if cfg.init_scale:
        H /= jnp.maximum(jnp.linalg.norm(fg(x)[1]), cfg.scalar_guard)
    state = initial_state(x, fg, dict(H=H, root=jnp.array(.5)))

    def step(st):
        p = -st["opt"]["H"] @ st["g"]
        slope = p @ st["g"]
        # A change of direction requires a separate metric-reset run.
        descent = jnp.isfinite(slope) & (slope < 0)
        carry = (st, jnp.array(cfg.initial_step), jnp.array(jnp.inf),
                 jnp.array(False), jnp.array(False), st["x"], st["f"], st["g"],
                 jnp.array(0.), jnp.array(0))
        def body(c):
            out, alpha, prev, have_prev, accepted, xn, fn, gn, used, it = c
            alpha = jnp.clip(alpha, cfg.min_step, cfg.max_step)
            xn = st["x"] + alpha * p
            fn, gn = fg(xn)
            out = retain_best(out, xn, fn, 2)
            out = dict(out, trial_x=xn, trial_f=fn, calls=out["calls"] + 1)
            finite = jnp.isfinite(fn) & jnp.all(jnp.isfinite(gn))
            armijo = finite & (fn <= st["f"] + cfg.c1 * alpha * slope)
            violation = have_prev & (fn >= prev)
            armijo &= ~violation
            accepted = armijo & (jnp.abs(gn @ p) <= cfg.c2 * jnp.abs(slope))
            shrink = ~armijo | violation
            next_alpha = jnp.where(shrink | (gn @ p >= 0), alpha * .5, alpha * 1.1)
            return (out, next_alpha, jnp.where(shrink, fn, prev), have_prev | shrink,
                    accepted, xn, fn, gn, alpha, it + 1)
        out, _, _, _, accepted, xn, fn, gn, alpha, _ = jax.lax.while_loop(
            lambda c: descent & ~c[4] & (c[9] < cfg.max_search), body, carry)
        s, y = xn - st["x"], gn - st["g"]
        H, root, guard = custom_update(st["opt"]["H"], s, y, st["g"], alpha,
                                       st["opt"]["root"], cfg)
        finite = jnp.all(jnp.isfinite(H)) & jnp.isfinite(fn) & jnp.all(jnp.isfinite(gn))
        status = jnp.where(~descent, 4, jnp.where(~finite, 1,
                 jnp.where(~accepted, 2, jnp.where(jnp.all(s == 0), 3, 0))))
        ok = status == 0
        out = dict(out, x=jnp.where(ok, xn, st["x"]), f=jnp.where(ok, fn, st["f"]),
                   g=jnp.where(ok, gn, st["g"]),
                   opt=dict(H=jnp.where(ok, H, st["opt"]["H"]),
                            root=jnp.where(ok, root, st["opt"]["root"])),
                   steps=st["steps"] + ok, status=status, curvature=s @ y,
                   guards=st["guards"] + (guard & ok), alpha=alpha)
        # If the winning trial was accepted, mark its provenance accordingly.
        return dict(out, best_kind=jnp.where(ok & jnp.all(out["best_x"] == xn), 1,
                                             out["best_kind"]))
    return state, eqx.filter_jit(step)


def zoom_solver(loss, x, cfg):
    """Pinned Zoom with a dense update; never accept its safe-step fallback."""
    from optimistix import FunctionInfo
    from optimistix._solver.zoom import PointEvalGrad, Zoom
    if cfg.line_search not in ("zoom", "approx-wolfe"):
        raise ValueError(cfg.line_search)
    search = Zoom(c1=cfg.c1, c2=cfg.c2,
                  c3=1e-6 if cfg.line_search == "approx-wolfe" else None,
                  min_stepsize=cfg.min_step, max_stepsize=cfg.max_step,
                  min_interval_length=cfg.min_step, line_search_max_steps=cfg.max_search)
    fg = jax.value_and_grad(loss)
    H = jnp.eye(x.size, dtype=x.dtype)
    if cfg.init_scale:
        H /= jnp.maximum(jnp.linalg.norm(fg(x)[1]), cfg.scalar_guard)
    state = initial_state(x, fg, dict(H=H, root=jnp.array(.5)))

    def step(st):
        direction = -st["opt"]["H"] @ st["g"]
        slope = direction @ st["g"]
        descent = jnp.isfinite(slope) & (slope < 0)
        info = FunctionInfo.EvalGrad(st["f"], st["g"])
        first = jnp.asarray(cfg.initial_step, dtype=x.dtype)
        zs = search._actual_init(PointEvalGrad(st["x"], info), first, st["x"] + first*direction)
        # The library reconstructs p from rounded x_trial-x. Retain the actual
        # direction used by SSB-II, including when the first displacement rounds away.
        zs = eqx.tree_at(lambda z: (z.descent_direction, z.slope_init, z.slope_lo,
                                   z.current_slope), zs, (direction, slope, slope, slope))
        carry = (st, zs, first, st["x"], st["f"], st["g"], jnp.array(False), jnp.array(0))

        def body(c):
            out, zs, alpha, _, _, _, _, n = c
            xn = st["x"] + alpha*direction
            fn, gn = fg(xn)
            out = retain_best(out, xn, fn, 2)
            out = dict(out, trial_x=xn, trial_f=fn, calls=out["calls"]+1, alpha=alpha)
            zs = eqx.tree_at(lambda z: z.y_eval_stepsize, zs, alpha)
            _, zs = search._regular_step(st["x"], xn, info, FunctionInfo.EvalGrad(fn, gn), zs)
            finite = jnp.isfinite(fn) & jnp.all(jnp.isfinite(gn))
            accepted = finite & search.decrease_condition_with_approx(alpha, fn, gn @ direction,
                                                                      st["f"], slope)
            accepted &= search.curvature_condition(gn @ direction, slope)
            proposed = jnp.clip(search.propose_stepsize(zs), cfg.min_step, cfg.max_step)
            zs = eqx.tree_at(lambda z: z.failed, zs, zs.failed | (~accepted & (proposed == alpha)))
            return out, zs, proposed, xn, fn, gn, accepted, n+1

        out, zs, _, xn, fn, gn, accepted, _ = jax.lax.while_loop(
            lambda c: descent & ~c[6] & ~c[1].failed & (c[7] < cfg.max_search), body, carry)
        alpha = out["alpha"]
        s, y = xn-st["x"], gn-st["g"]
        H, root, guard = jax.lax.cond(accepted,
            lambda _: custom_update(st["opt"]["H"], s, y, st["g"], alpha, st["opt"]["root"], cfg),
            lambda _: (st["opt"]["H"], st["opt"]["root"], jnp.array(False)), None)
        finite = jnp.all(jnp.isfinite(H)) & jnp.isfinite(fn) & jnp.all(jnp.isfinite(gn))
        status = jnp.where(~descent, 4, jnp.where(~finite, 1,
                 jnp.where(jnp.all(s == 0), 3, jnp.where(~accepted, 2, 0))))
        ok = status == 0
        return dict(out, x=jnp.where(ok, xn, st["x"]), f=jnp.where(ok, fn, st["f"]),
                    g=jnp.where(ok, gn, st["g"]),
                    opt=dict(H=jnp.where(ok, H, st["opt"]["H"]),
                             root=jnp.where(ok, root, st["opt"]["root"])),
                    steps=st["steps"]+ok, status=status, curvature=s@y,
                    guards=st["guards"]+(guard & ok),
                    best_kind=jnp.where(ok & jnp.all(out["best_x"] == xn), 1, out["best_kind"]))
    return state, eqx.filter_jit(step)


def library_module(source, cfg):
    path = Path(source) / "ssbrodyen_family.py"
    code = path.read_text()
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("SSBroyden source must match pinned revision 4c87785")
    code = code.replace("inner > jnp.finfo(inner.dtype).eps", "inner > CURVATURE")
    needle = "                state.hessian_update_state,\n                step_size,\n            )"
    if cfg.integration == "accepted_step":
        assert code.count(needle) == 1
        code = code.replace(needle, needle.replace("                step_size,", "                search_state.stepsize,"))
    name = "baseline_ssb_" + hashlib.sha256((code + repr(cfg)).encode()).hexdigest()[:12]
    module = types.ModuleType(name)
    module.CURVATURE = cfg.curvature
    sys.modules[name] = module
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module


def library_solver(loss, x, cfg, source):
    from optimistix import RESULTS
    from optimistix._solver.zoom import Zoom
    module = library_module(source, cfg)
    class Search(Zoom):
        def init_stepsize_from_previous(self, previous):
            return jnp.asarray(cfg.initial_step, dtype=previous.dtype)
    solver = module.SSBroyden(rtol=0., atol=0., search=Search(
        c1=cfg.c1, c2=cfg.c2, c3=1e-6, max_stepsize=cfg.max_step,
        min_stepsize=cfg.min_step, min_interval_length=cfg.min_step,
        line_search_max_steps=cfg.max_search))
    fg = jax.value_and_grad(loss)
    fn = lambda p, args: (loss(p), None)
    opt = solver.init(fn, x, None, {}, jax.ShapeDtypeStruct((), x.dtype), None, frozenset())
    if cfg.init_scale:
        opt = eqx.tree_at(lambda o: o.f_info.hessian_inv.pytree, opt,
                          opt.f_info.hessian_inv.pytree / jnp.maximum(jnp.linalg.norm(fg(x)[1]), cfg.scalar_guard))
    state = initial_state(x, fg, opt)
    def step(st):
        def body(carry):
            out, done, n = carry
            old = out["opt"]
            trial = old.y_eval
            ftrial = loss(trial)
            out = retain_best(out, trial, ftrial, 2)
            xn, opt, _ = solver.step(fn, out["x"], None, {}, old, frozenset())
            accepted = (opt.num_accepted_steps > old.num_accepted_steps) & ~old.first_step
            moved = jnp.any(xn != out["x"])
            finite = jnp.all(jnp.isfinite(opt.f_info.hessian_inv.pytree))
            finite &= jnp.all(jnp.isfinite(opt.f_info.grad)) & jnp.isfinite(opt.f_info.f)
            bad_search = opt.search_state.failed | (opt.result != RESULTS.successful)
            status = jnp.where(~finite, 1, jnp.where(bad_search, 2,
                     jnp.where(accepted & ~moved, 3, 0)))
            valid = status == 0
            sy = (xn - out["x"]) @ (opt.f_info.grad - out["g"])
            # Keep the last valid full state if the trial corrupts the solver.
            out = dict(out, x=jnp.where(valid, xn, out["x"]),
                       f=jnp.where(valid, opt.f_info.f, out["f"]),
                       g=jnp.where(valid, opt.f_info.grad, out["g"]),
                       opt=jax.tree.map(lambda new, old: jnp.where(valid, new, old), opt, old),
                       steps=out["steps"] + (accepted & valid), calls=out["calls"] + 2,
                       status=status, curvature=sy,
                       guards=out["guards"] + (accepted & valid & (sy <= cfg.curvature)),
                       trial_x=trial, trial_f=ftrial, alpha=opt.search_state.stepsize,
                       best_kind=jnp.where(accepted & valid & jnp.all(out["best_x"] == xn),
                                           1, out["best_kind"]))
            return out, accepted | (status != 0), n + 1
        out, done, _ = jax.lax.while_loop(lambda c: ~c[1] & (c[2] < cfg.max_search + 3),
                                         body, (st, jnp.array(False), jnp.array(0)))
        return dict(out, status=jnp.where(done, out["status"], 2))
    return state, eqx.filter_jit(step)


def make_solver(loss, x, cfg, source=None):
    if not jax.config.x64_enabled or x.dtype != jnp.float64:
        raise ValueError("This experiment requires JAX_ENABLE_X64=true and FP64 parameters")
    if cfg.update_rule not in ("ssbroyden", "bfgs"):
        raise ValueError(cfg.update_rule)
    if cfg.update_rule == "bfgs" and cfg.implementation != "custom":
        raise ValueError("Full BFGS requires the custom dense solver")
    if cfg.implementation == "custom":
        return custom_solver(loss, x, cfg)
    if cfg.implementation == "library":
        if cfg.line_search != "legacy":
            raise ValueError("Line-search add-ons apply to the custom SSB-II update")
        return library_solver(loss, x, cfg, source)
    raise ValueError(cfg.implementation)
