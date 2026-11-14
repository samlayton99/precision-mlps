"""Exact target formulas from gamma-loss-budget revision c35ec6e4.

The source modules are targets.py, adam_forces.py,
effective_feedback_holdout.py, and gamma_budget.py. Preparation checks the
arrays against those original modules and archives their source and hashes.
"""
import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.special import airy, j0

BASE = ('sine', 'runge', 'moment3', 'moment5', 'moment9')
BLENDS = dict(blend_m010=-.1, blend_p001=.01, blend_p010=.1, blend_p030=.3)
FORCE = (*BASE, 'mixed_sine', 'localized_sine', 'chirp', 'moment4', *BLENDS)
HOLDOUT = ('exp_right', 'exp_left', 'gauss_left', 'gauss_right',
           'bump_left', 'bump_right', 'step_left', 'step_right', 'kink_abs', 'kink_relu')
EXTRA = ('sine32', 'sine64', 'step40', 'step80', 'runge100', 'runge400',
         'gauss_narrow', 'airy8', 'bessel30')
TARGETS = (*FORCE, *HOLDOUT, *EXTRA)


def grid(m):
    return -1 + 2 * (np.arange(m, dtype=np.float64) + .5) / m


def polynomial_map(x):
    _, r = np.linalg.qr(legvander(x, 9) / np.sqrt(len(x)))
    return np.linalg.solve(r, np.diag(np.sign(np.diag(r))))


def base_values(name, x, mapping):
    if name == 'sine':
        return np.sin(2 * np.pi * x)
    if name == 'runge':
        return 1 / (1 + 25 * x*x)
    coefficients = np.zeros(10)
    coefficients[[0, 1, int(name[6:])]] = [.3, .4, np.sqrt(.75)]
    return legvander(x, 9) @ (mapping @ coefficients)


def force_values(name, x, mapping):
    if name in BASE:
        return base_values(name, x, mapping)
    q = np.polynomial.legendre.legvander(x, 9) @ mapping
    if name == 'moment4':
        return .3*q[:, 0]+.4*q[:, 1]+np.sqrt(.75)*q[:, 4]
    if name in BLENDS:
        s = BLENDS[name]
        return .3*q[:, 0]+.4*q[:, 1]+np.sqrt(.75)*(s*q[:, 3]+np.sqrt(1-s*s)*q[:, 9])
    if name in ('mixed_sine', 'localized_sine'):
        value = np.sin(2*np.pi*x)+.5*np.sin(6*np.pi*x)+.25*np.sin(14*np.pi*x)
        return value if name == 'mixed_sine' else value*np.exp(-.5*(x/.4)**2)
    if name == 'chirp':
        u = (x+1)/2
        return np.sin(2*np.pi*(u+4*u*u))
    raise ValueError(name)


def holdout_values(name, x):
    x = np.asarray(x, dtype=np.float64)
    if name == 'exp_right':
        return np.exp(2*x)
    if name == 'exp_left':
        return np.exp(-4*x)
    if name == 'gauss_left':
        return np.exp(-((x+.35)/.22)**2)
    if name == 'gauss_right':
        return np.exp(-((x-.42)/.09)**2)
    if name in ('bump_left', 'bump_right'):
        u = (x+.30)/.40 if name == 'bump_left' else (x-.35)/.22
        y = np.zeros_like(x)
        inside = abs(u) < 1
        y[inside] = np.exp(1-1/(1-u[inside]**2))
        return y
    if name == 'step_left':
        return np.tanh(6*(x+.27))
    if name == 'step_right':
        return np.tanh(14*(x-.31))
    if name == 'kink_abs':
        return abs(x+.23)
    if name == 'kink_relu':
        return np.maximum(x-.37, 0)
    raise ValueError(name)


def raw_target(name, x):
    if name in FORCE:
        return force_values(name, x, polynomial_map(grid(2048)))
    if name in HOLDOUT:
        return holdout_values(name, x)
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
    scale = np.sqrt(np.mean(raw_target(name, grid(1024))**2))
    x = grid(samples)
    return x, raw_target(name, x)/scale, float(scale)


def base_initialization(width=196, seed=0):
    import torch
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        hidden = torch.nn.Linear(1, width, dtype=torch.float64)
        readout = torch.nn.Linear(width, 1, dtype=torch.float64)
        return np.concatenate([v.detach().numpy().ravel() for v in
                               (hidden.weight, hidden.bias, readout.weight, readout.bias)])
