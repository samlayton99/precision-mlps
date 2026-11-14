"""Native Adam replay with loss/augmented-energy audits of net block updates."""
from functools import partial
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import gamma_budget as b
from .gamma_budget_run import load_checkpoint

BLOCKS = (1, 10, 50, 100)
ENERGIES = ('loss', 'momentum')
STARTS = (30000, 50000, 100000)
# Cauchy--Schwarz for the zero-initialized Adam moment sums, including bias
# corrections. Epsilon in the denominator only reduces this upper bound.
DIRECTION_BOUND = .1/np.sqrt(.001*(1-.9**2/.999))


def energies(state, eta):
    age = jnp.maximum(state['count'], 1)
    diagonal = 1/((1-.9**age)*(jnp.sqrt(state['v']/(1-.999**age))+1e-8))
    kinetic = .9*eta/(2*(1-.9))*jnp.sum(diagonal*state['m']**2)
    return jnp.stack((state['loss'], state['loss']+kinetic))


def start(state, eta):
    p = state['p']
    width = (len(p)-1)//3
    shape = (len(BLOCKS), len(ENERGIES))
    h = energies(state, eta)
    return dict(restart=state['count'], start_H=h, start_gamma2=p[:width]@p[:width],
        block_p=jnp.broadcast_to(p, (len(BLOCKS), len(p))),
        block_H=jnp.broadcast_to(h, shape), K=jnp.zeros(shape),
        c_min=jnp.full(shape, jnp.inf), bad=jnp.zeros(shape, jnp.int64),
        unknown=jnp.zeros(shape, jnp.int64), first_bad=jnp.full(shape, -1, jnp.int64),
        first_unknown=jnp.full(shape, -1, jnp.int64),
        checked=jnp.zeros(len(BLOCKS), jnp.int64),
        min_decrease_over_tolerance=jnp.full(shape, jnp.inf),
        max_identity=jnp.zeros(len(BLOCKS)),
        max_gamma2=p[:width]@p[:width])


def audit_endpoint(audit, state, eta):
    """Observe a native update; close each block at its prescribed endpoint."""
    p = state['p']
    width = (len(p)-1)//3
    h = energies(state, eta)
    due = (state['count']-audit['restart']) % jnp.array(BLOCKS) == 0
    direction = (audit['block_p']-p)/eta
    q = jnp.sum(direction**2, axis=1)
    stationary = jnp.all(direction == 0, axis=1)
    radial = jnp.maximum(-jnp.sum(audit['block_p'][:, :width]*direction[:, :width], axis=1), 0)
    difference = audit['block_H']-h
    scale = jnp.maximum(jnp.maximum(audit['block_H'], h), eta*q[:, None])
    tolerance = 64*jnp.finfo(p.dtype).eps*scale
    bad = difference < -tolerance
    unknown = ((~stationary[:, None]) & (jnp.abs(difference) <= tolerance)) | (
        (q == 0) & ~stationary)[:, None] | (
        stationary[:, None] & (difference < 0) & ~bad)
    denominator = jnp.where(q > 0, q, 1.)[:, None]
    k = jnp.sqrt(2*audit['block_H'])*radial[:, None]/denominator
    c = difference/(eta*denominator)
    active = due[:, None]
    gamma2 = p[:width]@p[:width]
    old_gamma2 = jnp.sum(audit['block_p'][:, :width]**2, axis=1)
    predicted = (-2*eta*jnp.sum(audit['block_p'][:, :width]*direction[:, :width], axis=1)
                 +eta**2*jnp.sum(direction[:, :width]**2, axis=1))
    identity = jnp.abs((gamma2-old_gamma2)-predicted)/jnp.maximum(1., gamma2+old_gamma2)
    return dict(audit, block_p=jnp.where(due[:, None], p, audit['block_p']),
        block_H=jnp.where(active, h, audit['block_H']),
        K=jnp.where(active, jnp.maximum(audit['K'], k), audit['K']),
        c_min=jnp.where(active & (q > 0)[:, None], jnp.minimum(audit['c_min'], c), audit['c_min']),
        bad=audit['bad']+(active & bad), unknown=audit['unknown']+(active & unknown),
        first_bad=jnp.where(active & bad & (audit['first_bad'] < 0), state['count'], audit['first_bad']),
        first_unknown=jnp.where(active & unknown & (audit['first_unknown'] < 0),
                                state['count'], audit['first_unknown']),
        checked=audit['checked']+due,
        min_decrease_over_tolerance=jnp.where(active & (tolerance > 0),
            jnp.minimum(audit['min_decrease_over_tolerance'], difference/jnp.where(tolerance > 0, tolerance, 1.)),
            audit['min_decrease_over_tolerance']),
        max_identity=jnp.where(due, jnp.maximum(audit['max_identity'], identity), audit['max_identity']),
        max_gamma2=jnp.maximum(audit['max_gamma2'], gamma2))


@partial(jax.jit, static_argnames=('steps',))
def advance(state, audit, x, yy, eta, steps):
    native = jax.vmap(b.one_step, in_axes=(0, None, 0, 0, None))
    observe = jax.vmap(audit_endpoint)

    def step(_, carry):
        state, audit = carry
        state = native(state, x, yy, eta, True)
        return state, observe(audit, state, eta)

    return jax.lax.fori_loop(0, steps, step, (state, audit))


def summaries(state, audit, cases):
    rows = []
    for i, case in enumerate(cases):
        width, eta = case['width'], case['eta']
        local = {k: v[i] for k, v in state.items()}
        age = max(int(local['count']), 1)
        diagonal = 1/((1-.9**age)*(np.sqrt(local['v']/(1-.999**age))+1e-8))
        kinetic = .9*eta/(2*(1-.9))*np.sum(diagonal*local['m']**2)
        final_h = np.array([local['loss'], local['loss']+kinetic])
        gamma = np.abs(local['p'][:width])
        restart, end = int(audit['restart'][i]), int(local['count'])
        for j, block in enumerate(BLOCKS):
            for e, energy in enumerate(ENERGIES):
                k, c = float(audit['K'][i, j, e]), float(audit['c_min'][i, j, e])
                h0, ht = float(audit['start_H'][i, e]), float(final_h[e])
                bad, unknown = int(audit['bad'][i, j, e]), int(audit['unknown'][i, j, e])
                checked = int(audit['checked'][i, j])
                complete = checked*block == end-restart
                finite = local['failed'] < 0 and np.isfinite(k) and np.isfinite(ht)
                valid = bool(complete and finite and not bad and not unknown and c > 0)
                radius = eta*(block//2)*DIRECTION_BOUND
                constant = endpoint = None
                if valid:
                    base = float(audit['start_gamma2'][i])/width
                    constant = np.sqrt(base+(2*k*np.sqrt(2*h0)+eta*h0)/(c*width))
                    endpoint = np.sqrt(max(0., base+(2*k*(np.sqrt(2*h0)-np.sqrt(2*ht))+eta*(h0-ht))/(c*width)))
                    # Both neighbouring block endpoints obey the same ceiling.
                    if np.sqrt(audit['max_gamma2'][i]/width) > endpoint+radius+1e-11:
                        raise AssertionError('The block bound missed an observed within-block slope')
                status = ('nonfinite' if not finite else 'premise_failed' if bad else
                          'unresolved' if unknown else 'valid' if valid else 'incomplete')
                rows.append(dict(**case, restart=restart, step=end, block=block, energy=energy,
                    status=status, bound_valid=valid, blocks_checked=checked, bad_blocks=bad,
                    unresolved_blocks=unknown, K=k, c_min=c,
                    first_bad=int(audit['first_bad'][i, j, e]),
                    first_unknown=int(audit['first_unknown'][i, j, e]),
                    min_decrease_over_tolerance=float(audit['min_decrease_over_tolerance'][i, j, e]),
                    H0=h0, H=ht, gamma0=float(np.sqrt(audit['start_gamma2'][i]/width)),
                    gamma_rms=float(np.sqrt(np.mean(gamma**2))), gamma_mean=float(np.mean(gamma)),
                    gamma_median=float(np.median(gamma)),
                    max_gamma_rms=float(np.sqrt(audit['max_gamma2'][i]/width)),
                    endpoint_constant=constant, endpoint_bound=endpoint,
                    excursion_allowance=radius,
                    ceiling_ratio=(constant+radius)/case['gamma_quill'] if valid else None,
                    endpoint_bound_ratio=(endpoint+radius)/case['gamma_quill'] if valid else None,
                    max_identity=float(audit['max_identity'][i, j])))
    return rows


def screen(root, width, seed, steps=1000):
    if not jax.config.x64_enabled or jax.default_backend() != 'gpu':
        raise RuntimeError('The replay requires FP64 on a GPU')
    folder = Path(root)/f'W{width}_s{seed}'
    manifest = json.loads((folder/'manifest.json').read_text())
    with np.load(folder/'inputs.npz') as f:
        x, yy = jnp.asarray(f['x']), f['y'].copy()
    records = []
    started = time.monotonic()
    for offset in range(0, len(manifest['cases']), manifest['batch_size']):
        cases = manifest['cases'][offset:offset+manifest['batch_size']]
        targets = jnp.asarray(np.stack([yy[c['target_index']] for c in cases]))
        eta = jnp.asarray([c['eta'] for c in cases])
        for restart in STARTS:
            state, _ = load_checkpoint(folder/f'batch_{offset:04d}'/f'step_{restart:07d}.npz')
            if not np.all(state['count'] == restart):
                raise ValueError('Saved optimizer ages do not match the requested restart')
            state = jax.tree.map(jnp.asarray, state)
            audit = jax.vmap(start)(state, eta)
            if offset == 0 and restart == STARTS[0]:
                # Compare the instrumented replay with the unchanged production
                # kernel on the same GPU and actual saved optimizer buffers.
                reference = b.advance(state, x, targets, eta, 100, True)
                check, _ = advance(state, audit, x, targets, eta, 100)
                for key in ('p', 'm', 'v', 'g', 'loss', 'count'):
                    np.testing.assert_allclose(check[key], reference[key], rtol=2e-10, atol=2e-12)
            state, audit = advance(state, audit, x, targets, eta, steps)
            state, audit = jax.device_get((state, audit))
            records.extend(summaries(state, audit, cases))
        print(json.dumps(dict(block_screen=folder.name, batch=offset, records=len(records),
                              elapsed=time.monotonic()-started)), flush=True)
    return dict(records=records, seconds=time.monotonic()-started,
                device=jax.devices()[0].device_kind, replay_verified=True)
