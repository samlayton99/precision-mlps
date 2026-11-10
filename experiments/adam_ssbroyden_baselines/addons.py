"""FP64 conditioning experiments around the existing custom SSB-II solver."""
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .optimizers import make_solver


def make_setup(handoff, grid, physical_loss, coordinates):
    p = np.asarray(handoff)
    width = (p.size-1)//3
    centers = np.divide(-p[width:2*width], p[:width],
                        out=np.full(width, np.inf), where=p[:width] != 0)
    order = np.lexsort((np.arange(width), np.abs(p[:width]), centers))
    signs = np.where(p[:width][order] < 0, -1., 1.)
    scales = np.ones(width)
    if coordinates == "neighbor-normalized":
        phi = np.tanh(np.asarray(grid)[:, None]*p[:width]+p[width:2*width])[:, order]*signs
        basis = np.column_stack((phi[:, :-1]-phi[:, 1:], phi[:, -1]))
        rms = np.sqrt(np.mean(basis*basis, axis=0))
        scales = 1/np.maximum(rms, 1e-12*float(rms.max())) if rms.max() > 0 else np.ones(width)
    return dict(anchor=p, order=order, signs=signs, scales=scales,
                reference_mse=np.asarray(jax.jit(physical_loss)(handoff)))


def coordinate_functions(setup, coordinates):
    anchor = jnp.asarray(setup["anchor"])
    if coordinates == "physical":
        return anchor, lambda z: z
    if coordinates not in ("neighbor", "neighbor-normalized"):
        raise ValueError(coordinates)
    width = (anchor.size-1)//3
    order, signs, scales = (jnp.asarray(setup[k]) for k in ("order", "signs", "scales"))
    initial = anchor.at[2*width:3*width].set(0.)

    def decode(z):
        q = z[2*width:3*width]*scales
        delta = signs*(q-jnp.concatenate((jnp.zeros(1, dtype=z.dtype), q[:-1])))
        readout = anchor[2*width:3*width].at[order].add(delta)
        return z.at[2*width:3*width].set(readout)
    return initial, decode


def encode_parameters(parameters, setup, coordinates):
    if coordinates == "physical":
        return parameters
    width = (parameters.size-1)//3
    order, signs, scales = (jnp.asarray(setup[k]) for k in ("order", "signs", "scales"))
    delta = (parameters[2*width:3*width]-jnp.asarray(setup["anchor"])[2*width:3*width])[order]*signs
    return parameters.at[2*width:3*width].set(jnp.cumsum(delta)/scales)


def transformed_loss(raw_loss, reference, objective):
    if objective == "mse":
        return raw_loss, 1.
    reference = float(reference)
    # A zero training residual is terminal; avoid constructing 1/0 or log(0).
    reference = reference if reference > 0 else 1.
    if objective not in ("normalized", "sqrt", "log"):
        raise ValueError(objective)

    def loss(z):
        value = raw_loss(z)/reference
        if objective == "normalized":
            return value
        transform = jnp.sqrt if objective == "sqrt" else jnp.log
        zero = 0. if objective == "sqrt" else jnp.finfo(jnp.float64).min
        return jax.lax.cond(value > 0, transform, lambda _: jnp.asarray(zero), value)
    return loss, (0.5 if objective == "sqrt" else 1.)/reference


def repair_metric(H, gradient, method, guard=1e-50):
    eye = jnp.eye(gradient.size, dtype=gradient.dtype)
    if method in ("none", "identity"):
        return eye
    if method == "gradient-scaled":
        return eye/jnp.maximum(jnp.linalg.norm(gradient), guard)
    if method == "diagonal":
        diagonal = jnp.abs(jnp.diag(H))
        scale = jnp.max(diagonal)
        return jnp.where(scale > 0, jnp.diag(jnp.maximum(diagonal, 1e-10*scale)), eye)
    if method == "eigen":
        values, vectors = jnp.linalg.eigh((H+H.T)*.5)
        scale = jnp.max(jnp.abs(values))
        fixed = (vectors*jnp.maximum(values, 1e-10*scale)) @ vectors.T
        return jnp.where(scale > 0, (fixed+fixed.T)*.5, eye)
    raise ValueError(method)


def build_training(handoff, grid, physical_loss, physical_validation, recipe,
                   objective="mse", coordinates="physical", recovery="none", setup=None):
    if recipe.implementation != "custom":
        raise ValueError("Conditioning add-ons require the custom SSB-II update")
    if setup is None:
        setup = make_setup(handoff, grid, physical_loss, coordinates)
    native, decode = coordinate_functions(setup, coordinates)
    raw_loss = lambda z: physical_loss(decode(z))
    validation_loss = lambda z: physical_validation(decode(z))
    objective_loss, multiplier = transformed_loss(raw_loss, setup["reference_mse"], objective)
    cfg = replace(recipe, curvature=recipe.curvature*multiplier)
    state, inner_step = make_solver(objective_loss, native, cfg)
    if recovery != "none":
        state["opt"]["H"] = repair_metric(state["opt"]["H"], state["g"], recovery, cfg.scalar_guard)
    raw = raw_loss(native)
    state = dict(state, objective_f=state["f"], objective_best_f=state["best_f"],
                 objective_trial_f=state["trial_f"], f=raw, best_f=raw, trial_f=raw,
                 resets=jnp.array(0), zero_progress_resets=jnp.array(0), reset_step=jnp.array(0),
                 last_failure=jnp.array(0), search_evaluations=jnp.array(0),
                 status=jnp.where(raw == 0, 5, state["status"]))

    def step(st):
        inner = dict(st, f=st["objective_f"], best_f=st["objective_best_f"],
                     trial_f=st["objective_trial_f"])
        out = inner_step(inner)
        raw = raw_loss(out["x"])
        best_raw = jax.lax.cond(jnp.all(out["best_x"] == out["x"]), lambda _: raw,
                               lambda _: raw_loss(out["best_x"]), None)
        trial_raw = jax.lax.cond(jnp.all(out["trial_x"] == out["x"]), lambda _: raw,
                                lambda _: raw_loss(out["trial_x"]), None)
        failed = (out["status"] > 0) & (out["status"] < 5)
        zero_progress = (st["resets"] > 0) & (out["steps"] == st["reset_step"])
        streak = jnp.where(failed & zero_progress, st["zero_progress_resets"]+1,
                          jnp.where(out["steps"] > st["steps"], 0, st["zero_progress_resets"]))
        out = dict(out, objective_f=out["f"], objective_best_f=out["best_f"],
                   objective_trial_f=out["trial_f"], f=raw, best_f=best_raw, trial_f=trial_raw,
                   last_failure=jnp.where(failed, out["status"], 0),
                   search_evaluations=out["calls"]-st["calls"], zero_progress_resets=streak,
                   status=jnp.where(best_raw == 0, 5, out["status"]))
        if recovery != "none":
            def reset(current):
                H = repair_metric(current["opt"]["H"], current["g"], recovery, cfg.scalar_guard)
                slope = current["g"] @ (-H @ current["g"])
                valid = jnp.all(jnp.isfinite(H)) & jnp.isfinite(slope) & (slope < 0)
                return dict(current, opt=dict(H=jnp.where(valid, H, current["opt"]["H"]),
                                             root=jnp.array(.5)),
                            status=jnp.where(valid, 0, current["status"]),
                            resets=current["resets"]+1, reset_step=current["steps"])
            out = jax.lax.cond(failed & (streak < 3) & (best_raw != 0), reset, lambda s: s, out)
        return out
    return state, eqx.filter_jit(step), raw_loss, validation_loss, decode, setup
