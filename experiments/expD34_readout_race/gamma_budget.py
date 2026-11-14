"""Every-update, FP64 slope-budget audit for native GD and Adam.

Only gamma is an outcome. Loss and full gradients evaluate the premises.
The two audit intervals start at steps 0 and 30,000; neither resets training.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import airy, j0

from . import adam_forces as af, effective_feedback_holdout as holdout, targets

WIDTHS = {196: (147, 24), 705: (512, 96), 1409: (1024, 192)}
INITS = ('default', 'hidden_2', 'hidden_4', 'xavier', 'xavier_5_3', 'xavier_4')
EXTRA = ('sine32', 'sine64', 'step40', 'step80', 'runge100', 'runge400',
         'gauss_narrow', 'airy8', 'bessel30')
TARGETS = (*af.TARGETS, *holdout.TARGETS, *EXTRA)
LONG_TARGETS = ('mixed_sine', 'moment9', 'runge', 'gauss_right', 'bump_right',
                'step_right', 'kink_abs', 'airy8')
RESTARTS = (0, 30000)


def raw_target(name, x):
    if name in af.TARGETS:
        return af.target_values(name, x, targets.polynomial_map(targets.grid(2048)))
    if name in holdout.TARGETS:
        return holdout.raw_values(name, x)
    if name.startswith('sine'):
        return np.sin(int(name[4:])*np.pi*x)
    if name.startswith('step'):
        return np.tanh(int(name[4:])*(x-.31))
    if name.startswith('runge'):
        return 1/(1+int(name[5:])*x*x)
    if name == 'gauss_narrow':
        return np.exp(-((x-.42)/.03)**2)
    if name == 'airy8':
        return airy(8*x)[0]
    if name == 'bessel30':
        return j0(30*x)
    raise ValueError(name)


def data(name, samples=1024):
    # Keep exactly the same target when doubling the training grid.
    scale = np.sqrt(np.mean(raw_target(name, targets.grid(1024))**2))
    x = targets.grid(samples)
    return x, raw_target(name, x)/scale, float(scale)


def initial(width, seed, family):
    if family in ('default', 'hidden_2', 'hidden_4'):
        # Generate genuine CPU nn.Linear defaults once, outside the GPU loop.
        import torch
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            hidden = torch.nn.Linear(1, width, dtype=torch.float64)
            readout = torch.nn.Linear(width, 1, dtype=torch.float64)
            p = np.concatenate([v.detach().numpy().ravel() for v in
                                (hidden.weight, hidden.bias, readout.weight, readout.bias)])
        if family != 'default':
            p[:2*width] *= int(family[-1])
        return p
    if family not in INITS:
        raise ValueError(family)
    resolution = WIDTHS[width][0]
    rng = np.random.default_rng([seed, resolution])
    readout_rng = np.random.default_rng([seed, resolution, 24])
    b = np.sqrt(6/(width+1))
    p = np.r_[rng.uniform(-b, b, 2*width), readout_rng.uniform(-b, b, width), 0.]
    p[:-1] *= {'xavier': 1., 'xavier_5_3': 5/3, 'xavier_4': 4.}[family]
    return p


def prediction(p, x):
    a, b, w = p[:-1].reshape(3, -1)
    return jnp.tanh(x[:, None]*a+b)@w+p[-1]


def loss(p, x, y):
    return .5*jnp.mean((prediction(p, x)-y)**2)


value_gradient = jax.value_and_grad(loss)


def start(p, x, y):
    l, g = value_gradient(p, x, y)
    width = (len(p)-1)//3
    a = p[:width]@p[:width]
    return dict(p=p, m=jnp.zeros_like(p), v=jnp.zeros_like(p), g=g, loss=l,
        count=jnp.array(0, jnp.int64), failed=jnp.array(-1, jnp.int64),
        K=jnp.zeros(2), C=jnp.zeros(2), k_step=jnp.full(2, -1, jnp.int64),
        first_bad=jnp.full(2, -1, jnp.int64), first_unknown=jnp.full(2, -1, jnp.int64),
        bad_count=jnp.zeros(2, jnp.int64), unknown_count=jnp.zeros(2, jnp.int64),
        strict_negative_count=jnp.zeros(2, jnp.int64), checked=jnp.zeros(2, jnp.int64),
        min_slack=jnp.full(2, jnp.inf), min_descent_ratio=jnp.full(2, jnp.inf),
        max_identity=jnp.zeros(2), max_gamma2=jnp.full(2, a),
        start_loss=jnp.array([l, jnp.nan]), start_gamma2=jnp.array([a, jnp.nan]),
        worst_p=jnp.stack((p, p)), bad_p=jnp.stack((p, p)), unknown_p=jnp.stack((p, p)))


def one_step(old, x, y, eta, adam):
    p, g, l, n = old['p'], old['g'], old['loss'], old['count']
    width = (len(p)-1)//3
    if adam:
        m = .9*old['m']+.1*g
        v = .999*old['v']+.001*g*g
        d = (m/(1-.9**(n+1)))/(jnp.sqrt(v/(1-.999**(n+1)))+1e-8)
    else:
        m, v, d = old['m'], old['v'], g
    pn = p-eta*d
    ln, gn = value_gradient(pn, x, y)
    gamma, dg = p[:width], d[:width]
    a, an = gamma@gamma, pn[:width]@pn[:width]
    inner = g@d
    radial = -(gamma@dg)
    dg2 = dg@dg
    stationary = jnp.all(d == 0)
    positive = inner > 0
    denom = jnp.where(positive, inner, 1.)
    k = jnp.where(positive, jnp.sqrt(2*l)*jnp.maximum(radial, 0)/denom,
                  jnp.where(stationary, 0., jnp.inf))
    c = jnp.where(positive, dg2/denom, jnp.where(stationary, 0., jnp.inf))
    if not adam:
        c = jnp.array(1., dtype=p.dtype)  # The note's conservative GD coefficient.
    decrease = l-ln
    slack = decrease-.5*eta*inner
    tolerance = 64*jnp.finfo(p.dtype).eps*jnp.maximum(jnp.maximum(l, ln), eta*jnp.abs(inner))
    underflow = (~positive)&jnp.any(g != 0)&(not adam)
    bad = (((~positive)&(~stationary)) | (slack < -tolerance)) & ~underflow
    unknown = ((jnp.abs(slack) <= tolerance)&(~stationary)) | underflow
    unknown &= ~bad
    identity = jnp.abs((an-a)-(2*eta*radial+eta*eta*dg2))/jnp.maximum(1., a+an)
    finite = jnp.isfinite(ln)&jnp.all(jnp.isfinite(pn))&jnp.all(jnp.isfinite(gn))
    active = old['failed'] < 0
    window = (n >= jnp.array(RESTARTS)) & active & finite
    newly_started = n == jnp.array(RESTARTS)
    new_peak = window & (k > old['K'])
    new_bad = window & bad & (old['first_bad'] < 0)
    new_unknown = window & unknown & (old['first_unknown'] < 0)
    new = dict(p=pn, m=m, v=v, g=gn, loss=ln, count=n+1,
        failed=jnp.where(active&~finite, n, old['failed']),
        K=jnp.where(window, jnp.maximum(old['K'], k), old['K']),
        C=jnp.where(window, jnp.maximum(old['C'], c), old['C']),
        k_step=jnp.where(new_peak, n, old['k_step']),
        first_bad=jnp.where(new_bad, n, old['first_bad']),
        first_unknown=jnp.where(new_unknown, n, old['first_unknown']),
        bad_count=old['bad_count']+(window&bad),
        unknown_count=old['unknown_count']+(window&unknown),
        strict_negative_count=old['strict_negative_count']+(window&(slack < 0)),
        checked=old['checked']+window,
        min_slack=jnp.where(window, jnp.minimum(old['min_slack'], slack), old['min_slack']),
        min_descent_ratio=jnp.where(window&positive,
            jnp.minimum(old['min_descent_ratio'], 2*decrease/(eta*denom)), old['min_descent_ratio']),
        max_identity=jnp.where(window, jnp.maximum(old['max_identity'], identity), old['max_identity']),
        max_gamma2=jnp.where(window, jnp.maximum(jnp.where(newly_started, a, old['max_gamma2']), an), old['max_gamma2']),
        start_loss=jnp.where(newly_started, l, old['start_loss']),
        start_gamma2=jnp.where(newly_started, a, old['start_gamma2']),
        worst_p=jnp.where(new_peak[:, None], p, old['worst_p']),
        bad_p=jnp.where(new_bad[:, None], p, old['bad_p']),
        unknown_p=jnp.where(new_unknown[:, None], p, old['unknown_p']))
    # A failed trajectory stays at its last finite state; its failure is durable.
    for key in ('p', 'm', 'v', 'g', 'loss'):
        new[key] = jnp.where(active&finite, new[key], old[key])
    return new


@partial(jax.jit, static_argnames=('steps', 'adam'))
def advance(state, x, yy, eta, steps, adam=False):
    step = jax.vmap(one_step, in_axes=(0, None, 0, 0, None))
    return jax.lax.fori_loop(0, steps, lambda _, s: step(s, x, yy, eta, adam), state)


def summaries(state, cases):
    """Scalar evidence, including failures; no report prose is generated here."""
    rows = []
    for i, case in enumerate(cases):
        width = case['width']
        for j, restart in enumerate(RESTARTS):
            if state['count'][i] <= restart:
                continue
            e0 = np.sqrt(2*state['start_loss'][i, j])
            en = np.sqrt(2*state['loss'][i])
            k, c = state['K'][i, j], state['C'][i, j]
            a0 = state['start_gamma2'][i, j]
            constant = np.sqrt((a0+4*k*e0+case['eta']*c*e0**2)/width)
            endpoint2 = (a0+4*k*(e0-en)+2*case['eta']*c*(state['start_loss'][i, j]-state['loss'][i]))/width
            complete = state['checked'][i, j] == state['count'][i]-restart
            valid = complete and state['bad_count'][i, j] == 0 and state['unknown_count'][i, j] == 0 and np.isfinite(constant)
            status = ('nonfinite' if state['failed'][i] >= 0 else
                      'premise_failed' if state['bad_count'][i, j] else
                      'unresolved' if state['unknown_count'][i, j] else 'valid')
            row = dict(**case, step=int(state['count'][i]), restart=restart, status=status,
                bound_valid=bool(valid), E0=float(e0), E=float(en), gamma0=float(np.sqrt(a0/width)),
                gamma=float(np.linalg.norm(state['p'][i, :width])/np.sqrt(width)),
                max_gamma=float(np.sqrt(state['max_gamma2'][i, j]/width)),
                K=float(k), C=float(c), ceiling=float(constant),
                endpoint_bound=float(np.sqrt(max(0., endpoint2))),
                ceiling_ratio=float(constant/case['gamma_quill']),
                max_gamma_ratio=float(np.sqrt(state['max_gamma2'][i, j]/width)/case['gamma_quill']),
                failed_step=int(state['failed'][i]))
            for key in ('k_step', 'first_bad', 'first_unknown', 'bad_count', 'unknown_count',
                        'strict_negative_count', 'checked', 'min_slack', 'min_descent_ratio', 'max_identity'):
                row[key] = state[key][i, j].item()
            rows.append(row)
    return rows
