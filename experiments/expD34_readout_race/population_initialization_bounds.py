"""Initialization audit of QUILL Appendix F, using every native GD update.

Run with JAX_ENABLE_X64=true. This direct experiment writes evidence, not prose.
The comparison uses measured moment/tracking allowances along each trajectory;
it is a retrospective evaluation, not a prediction from initialization alone.
"""
from __future__ import annotations

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np

from experiments.expC05_geometry_interpolation.common import xavier_draw
from . import mechanism_persistence_kernel as kernel
from . import population_concentration as pc
from . import targets


FAMILIES = ('xavier', 'gain_5_3', 'gain_2', 'gain_4', 'fan_in', 'concentrated')
MODELS = ('generic', 'projected', 'target')
TARGETS = ('mixed_sine', 'smooth_step')
MOMENTS = (4, 6, 10, 14)


def initial(width, resolution, seed, family):
    """Paper draws, paired across gains and fan-in changes; output bias is zero."""
    a, b = xavier_draw(width, seed, resolution)
    rng = np.random.default_rng([seed, resolution, 24])
    c = rng.uniform(-np.sqrt(6/(width+1)), np.sqrt(6/(width+1)), width)
    hidden = np.stack((a, b, c))
    if family.startswith('gain_'):
        hidden *= {'gain_5_3': 5/3, 'gain_2': 2., 'gain_4': 4.}[family]
    elif family == 'fan_in':
        hidden[:2] *= np.sqrt((width+1)/6)  # Uniform [-1, 1].
        hidden[2] *= np.sqrt((width+1)/(6*width))  # Uniform +/-1/sqrt(W).
    elif family == 'concentrated':
        norm = np.linalg.norm(hidden)
        active = max(1, round(width/16))
        hidden[:, active:] = 0.
        hidden *= norm/np.linalg.norm(hidden)
    elif family != 'xavier':
        raise ValueError(family)
    return np.r_[hidden.ravel(), 0.]


def data(samples, name):
    x = targets.grid(samples)
    if name == 'mixed_sine':
        y = np.sin(2*np.pi*x)+.5*np.sin(6*np.pi*x)+.25*np.sin(14*np.pi*x)
    elif name == 'smooth_step':
        y = np.tanh(14*(x-.31))
    else:
        raise ValueError(name)
    y /= np.sqrt(np.mean(y*y))
    target = pc.target_structure(x, y)
    constants = np.array([target[k] for k in ('D3', 'B3', 'tau3', 'tau5', 'fine_norm', 'target_norm')])
    return x, y, constants, target


@jax.jit
def state(p, x, y):
    """Exact F+R split, reduced through its two affine coordinates."""
    a, b, c = p[:-1].reshape(3, -1)
    phi = jnp.tanh(x[:, None]*a+b)
    d = (1-phi*phi)*c
    q = phi@c+p[-1]
    e = q-y
    z = x/jnp.sqrt(jnp.mean(x*x))
    coarse = jnp.array([jnp.mean(e), jnp.mean(e*z)])
    eh = e-coarse[0]-z*coarse[1]

    def adjoint(v):
        return jnp.concatenate((jnp.mean(v[:, None]*d*x[:, None], axis=0),
                                jnp.mean(v[:, None]*d, axis=0),
                                jnp.mean(v[:, None]*phi, axis=0), jnp.atleast_1d(jnp.mean(v))))

    jc = jnp.stack((adjoint(jnp.ones_like(x)), adjoint(z)))
    gram = jc@jc.T
    raw = adjoint(eh)
    balance = jnp.linalg.solve(gram, jc@raw)
    force = raw-jc.T@balance
    tracking = jc.T@(coarse+balance)
    g = adjoint(e)
    r2 = a*a+b*b+c*c
    mass = jnp.sum(r2)
    chi = jnp.array([len(a)**(k/2-1)*jnp.sum(r2**(k/2))/mass**(k/2) for k in MOMENTS])
    qh = q-jnp.mean(q)-z*jnp.mean(q*z)
    return dict(g=g, F=force, R=tracking, mass=mass, chi=chi,
                rms_slope=jnp.sqrt(jnp.mean(a*a)), error=jnp.sqrt(jnp.mean(e*e)),
                fine_error=jnp.sqrt(jnp.mean(eh*eh)), fine_output=jnp.sqrt(jnp.mean(qh*qh)),
                coarse_error=jnp.linalg.norm(coarse), force=jnp.linalg.norm(force),
                tracking=jnp.linalg.norm(tracking), gram_min=jnp.linalg.eigvalsh(gram)[0])


def bounds(radius, chi, width, constants, e0):
    """JAX form of the existing population_concentration.bounds, Eqs. F.4-F.5."""
    d3, b3, tau3, tau5, _, _ = constants
    c4, c6, c10, c14 = chi
    s4, s6 = c4*radius**4/width, c6*radius**6/width**2
    r6 = jnp.sqrt(c6)*radius**3/width
    r10 = jnp.sqrt(c10)*radius**5/width**2
    r14 = jnp.sqrt(c14)*radius**7/width**3
    capacity = jnp.minimum(pc.A3*s4, b3*s4+pc.A5*s6)
    generic = pc.C3*e0*r6
    projected = jnp.minimum(generic, e0*(d3*r6+pc.C5*r10))
    cubic = d3*r6*(tau3+capacity)+pc.C5*e0*r10
    quintic = d3*r6*tau3+pc.C5*r10*tau5+(d3*r6+pc.C5*r10)*capacity+pc.C7*e0*r14
    refined = jnp.minimum(projected, jnp.minimum(cubic, quintic))
    return jnp.stack((generic, projected, refined)), capacity


loss_gradient = jax.jit(jax.value_and_grad(lambda p, x, y: jnp.mean((kernel.output(p, x)-y)**2)/2))


@partial(jax.jit, static_argnames=('steps',))
def warmup(p, x, y, eta, steps):
    def step(_, carry):
        p, peak, last, increase = carry
        loss, g = loss_gradient(p, x, y)
        return p-eta*g, jnp.maximum(peak, loss), loss, jnp.maximum(increase, loss-last)
    return jax.lax.fori_loop(0, steps, step, (p, 0., jnp.inf, 0.))


@partial(jax.jit, static_argnames=('steps',))
def continuation(p, x, y, constants, eta, steps):
    """Evaluate F.6 at every GD step; terminate each bound at its first zero floor."""
    e0 = jnp.sqrt(2*loss_gradient(p, x, y)[0])
    width = (len(p)-1)//3
    b0 = jnp.linalg.norm(p[:-1])

    def step(carry, _):
        p, radii, active = carry
        s = state(p, x, y)
        speed_matrix, capacity = bounds(radii, s['chi'], width, constants, e0)
        speeds = jnp.diag(speed_matrix)
        floors = jnp.maximum(0., constants[4]-capacity)/constants[5]
        active = active & (floors > 0)
        # Frozen inactive radii are bookkeeping only and never interpreted later.
        next_radii = jnp.where(active, radii+eta*(speeds+s['tracking']), radii)
        exact_speeds, actual_capacity = bounds(jnp.sqrt(s['mass']), s['chi'], width, constants, e0)
        record = {k: s[k] for k in ('mass', 'chi', 'rms_slope', 'error', 'fine_error',
                                    'fine_output', 'coarse_error', 'force', 'tracking', 'gram_min')}
        record.update(radius=jnp.where(active, radii, jnp.nan),
                      floor=jnp.where(active, floors, 0.), active=active,
                      speed=exact_speeds, capacity=actual_capacity,
                      radius_at_loss=radii,
                      gradient_split_error=jnp.linalg.norm(s['g']-s['F']-s['R']))
        return (p-eta*s['g'], next_radii, active), record

    final, trace = jax.lax.scan(step, (p, jnp.full(3, b0), jnp.ones(3, dtype=bool)), None, length=steps+1)
    # Trace includes both restart and requested endpoint. final advances one extra
    # update solely to keep scan uniform, and is not used as an experimental state.
    return trace


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshot(p, x, y, constants, target):
    s = jax.device_get(state(jnp.asarray(p), jnp.asarray(x), jnp.asarray(y)))
    e0, radius = float(s['error']), np.sqrt(float(s['mass']))
    row = dict(width=(len(p)-1)//3, **pc.population_shape(p))
    b = pc.bounds(radius, row, target, e0)
    return dict(mass=float(s['mass']), sqrt_chi6=float(np.sqrt(s['chi'][1])),
                rms_slope=float(s['rms_slope']), error=e0, fine_error=float(s['fine_error']),
                fine_output=float(s['fine_output']), capacity=b['capacity'],
                floor=max(0., target['fine_norm']-b['capacity'])/target['target_norm'],
                force=float(s['force']), tracking=float(s['tracking']),
                generic=b['generic'], projected=b['projected'], refined=b['target'],
                gram_min=float(s['gram_min']))


def run_static(args):
    rows = []
    for width, resolution in ((177, 128), (705, 512), (1409, 1024)):
        for seed in args.seeds:
            for family in FAMILIES:
                p = initial(width, resolution, seed, family)
                for name in TARGETS:
                    x, y, constants, target = data(args.samples, name)
                    rows.append(dict(width=width, seed=seed, family=family, target=name,
                                     **snapshot(p, x, y, constants, target)))
    write_csv(args.output/'initial_states.csv', rows)
    print(json.dumps(dict(static_states=len(rows))), flush=True)


def run_trajectories(args):
    rows = []
    for name in args.targets:
        x, y, constants, target = data(args.samples, name)
        xx, yy, cc = map(jnp.asarray, (x, y, constants))
        for seed in args.seeds:
            for family in args.families:
                started = time.monotonic()
                p0 = initial(args.width, args.resolution, seed, family)
                p, peak, last, increase = warmup(jnp.asarray(p0), xx, yy, args.eta, steps=args.warmup)
                p, peak, last, increase = jax.device_get((p, peak, last, increase))
                trace = jax.device_get(continuation(jnp.asarray(p), xx, yy, cc, args.eta, steps=args.steps))
                start = snapshot(p, x, y, constants, target)
                initial_state = snapshot(p0, x, y, constants, target)
                key = f'{name}_{family}_W{args.width}_s{seed}'
                np.savez_compressed(args.output/(key+'.npz'), initial=p0, restart=p, **trace)
                for index, model in enumerate(MODELS):
                    active = trace['active'][:, index]
                    bad = np.flatnonzero(~active)
                    valid = np.flatnonzero(active)
                    last_valid = int(valid[-1]) if len(valid) else None
                    count = int(bad[0]) if len(bad) else args.steps
                    radius_ratio = trace['radius'][:, index]/np.sqrt(trace['mass'])
                    floor_gap = trace['floor'][:, index]-trace['error']/target['target_norm']
                    row = dict(target=name, seed=seed, family=family, model=model,
                               width=args.width, samples=args.samples, warmup=args.warmup,
                               eta=args.eta, steps=args.steps, first_zero_floor=count,
                               censored=not len(bad), last_valid_step=last_valid,
                               initial_floor=initial_state['floor'], restart_floor=start['floor'],
                               initial_mass=initial_state['mass'], restart_mass=start['mass'],
                               final_mass=float(trace['mass'][-1]),
                               initial_error=initial_state['error'], restart_error=start['error'],
                               final_error=float(trace['error'][-1]),
                               restart_sqrt_chi6=start['sqrt_chi6'], restart_force=start['force'],
                               restart_tracking=start['tracking'],
                               restart_force_slack=float(trace['speed'][0, index]/trace['force'][0]),
                               final_radius_ratio=float(radius_ratio[-1]) if active[-1] else None,
                               last_valid_radius_ratio=float(radius_ratio[last_valid]) if len(valid) else None,
                               minimum_radius_slack=float(np.nanmin(radius_ratio)) if len(valid) else None,
                               maximum_floor_excess=float(np.max(floor_gap)),
                               minimum_force_slack=float(np.min(trace['speed'][:, index]/trace['force'])),
                               minimum_capacity_slack=float(np.min(trace['capacity']/trace['fine_output'])),
                               max_fine_residual_over_E0=float(np.max(trace['fine_error'])/start['error']),
                               max_loss_increase=max(float(increase), float(np.max(np.diff(trace['error']**2/2)))),
                               minimum_gram_eigenvalue=float(np.min(trace['gram_min'])),
                               maximum_gradient_split_error=float(np.max(trace['gradient_split_error'])),
                               seconds=time.monotonic()-started)
                    rows.append(row)
                write_csv(args.output/'continuations.csv', rows)
                print(json.dumps(dict(case=key, seconds=round(time.monotonic()-started, 2),
                                      restart_floor=start['floor'],
                                      target_horizon=rows[-1]['first_zero_floor'],
                                      censored=rows[-1]['censored'])), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('static', 'trajectories'), default='trajectories')
    parser.add_argument('--width', type=int, default=705)
    parser.add_argument('--resolution', type=int, default=512)
    parser.add_argument('--samples', type=int, default=512)
    parser.add_argument('--seeds', nargs='+', type=int, default=[30, 31, 32])
    parser.add_argument('--families', nargs='+', choices=FAMILIES,
                        default=['xavier', 'gain_5_3', 'gain_4', 'fan_in'])
    parser.add_argument('--targets', nargs='+', choices=TARGETS, default=list(TARGETS))
    parser.add_argument('--eta', type=float, default=.002)
    parser.add_argument('--warmup', type=int, default=25000)
    parser.add_argument('--steps', type=int, default=5000)
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        raise RuntimeError('Run with JAX_ENABLE_X64=true for the FP64 theorem audit')
    args.output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__)
    manifest = dict(vars(args), output=str(args.output),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    python=platform.python_version(), jax=jax.__version__, numpy=np.__version__,
                    devices=[str(d) for d in jax.devices()],
                    scope='Conditional FP64 evaluation at every GD iterate; no interval rounding certificate',
                    stop_rule='Each scalar comparison stops at its first zero output floor; training continues')
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if args.mode == 'static':
        run_static(args)
    else:
        run_trajectories(args)


if __name__ == '__main__':
    main()
