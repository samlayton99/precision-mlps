"""Offline targets only. None of these functions execute in the deployed layer."""

from functools import cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import entr, expit, roots_hermitenorm

from . import LABELS


@cache
def normal_rule(order):
    u, w = roots_hermitenorm(order)
    return u, w / np.sqrt(2 * np.pi)


def uncertainty(xy, order=96):
    """Logit Z ~ Normal(2x, (.625 + .375y)^2). Logarithms are natural."""
    nodes, weights = normal_rule(order)
    x, y = xy.T
    z = 2 * x[:, None] + (0.625 + 0.375 * y[:, None]) * nodes
    p = expit(z)
    mean = p @ weights
    h = entr(mean) + entr(1 - mean)
    conditional = (entr(p) + entr(1 - p)) @ weights
    return np.column_stack(
        [
            mean,
            ((p - mean[:, None]) ** 2) @ weights,
            h,
            conditional,
            h - conditional,
            np.logaddexp(0.0, -z) @ weights,
        ]
    )


def flow(xy, duration=3.0, drag=0.0):
    """Collapse six half-unit time advances for q'' = -sin(q), optionally damped."""

    def rhs(_, state):
        q, v = state.reshape(2, -1)
        return np.stack((v, -np.sin(q) - drag * v)).ravel()

    s = solve_ivp(
        rhs,
        (0.0, duration),
        (0.45 * xy.T).ravel(),
        method="DOP853",
        rtol=3e-14,
        atol=1e-15,
        t_eval=[duration],
    )
    if not s.success:
        raise ArithmeticError(s.message)
    return s.y[:, -1].reshape(2, -1).T


def targets(xy):
    return np.column_stack((uncertainty(xy), flow(xy)))


def independent(xy):
    """Higher-order quadrature and the actual v0 six-step target integration."""
    from src.quill_ops.dynamics import oracle

    state = 0.45 * xy
    for _ in range(6):
        state = oracle(state)
    return np.column_stack((uncertainty(xy, 160), state))


assert len(LABELS) == 8
