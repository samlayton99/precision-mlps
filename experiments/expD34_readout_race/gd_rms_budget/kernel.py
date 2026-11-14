"""Pure FP64 GD; state step T always means exactly T completed updates.

Every diagnostic is evaluated in the compiled update, independent of storage.
No tolerance changes the raw sufficient-decrease premise.
"""
from functools import partial

import jax
import jax.numpy as jnp

QUILL = 18.375
EPS = 2.220446049250313e-16


def loss_residual(p, x, y):
    gamma, bias, readout = p[:-1].reshape(3, -1)
    r = jnp.tanh(x[:, None]*gamma+bias) @ readout+p[-1]-y
    return .5*jnp.mean(r*r), r


field = jax.value_and_grad(loss_residual, has_aux=True)


def start(p, x, y, origin=30000):
    (loss, r), g = field(p, x, y)
    width = (p.size-1)//3
    A = jnp.sum(p[:width]**2)
    f = lambda v: jnp.asarray(v, jnp.float64)
    i = lambda v: jnp.asarray(v, jnp.int64)
    state = dict(p=p, r=r, g=g, loss=loss, A=A, step=i(0), alive=jnp.asarray(True),
                 ref_A=jnp.where(origin == 0, A, f(jnp.nan)),
                 ref_L=jnp.where(origin == 0, loss, f(jnp.nan)),
                 K=f(0), C=f(jnp.inf), k=f(0), c=f(jnp.nan), G=jnp.sum(g*g),
                 delta=f(jnp.nan), radial=f(jnp.nan), B=f(jnp.nan), D=f(jnp.nan),
                 D_scaled=f(jnp.nan), bound_slack=f(jnp.nan),
                 decrease_valid=jnp.asarray(True), prefix_valid=jnp.asarray(True),
                 min_D=f(jnp.inf), min_D_scaled=f(jnp.inf), min_valid_D=f(jnp.inf),
                 min_bound_slack=f(jnp.inf), min_valid_bound_slack=f(jnp.inf),
                 D_inputs=jnp.full(8, jnp.nan), D_scaled_inputs=jnp.full(8, jnp.nan),
                 first_bad_inputs=jnp.full(5, jnp.nan), first_audit_inputs=jnp.full(8, jnp.nan),
                 first_bad_p=jnp.full_like(p, jnp.nan), first_audit_p=jnp.full_like(p, jnp.nan))
    for key in ('processed', 'nonzero', 'stationary', 'unresolved', 'bad', 'audit_failures',
                'stationary_total', 'unresolved_total', 'bad_total'):
        state[key] = i(0)
    for key in ('first_bad', 'first_unresolved', 'k_step', 'c_step', 'D_step',
                'D_scaled_step', 'first_audit', 'failed_step'):
        state[key] = i(-1)
    return reset_block(state)


def reset_block(s):
    s = dict(s)
    for key, value in (('block_K', -jnp.inf), ('block_C', jnp.inf),
                       ('block_min_D', jnp.inf), ('block_min_D_scaled', jnp.inf),
                       ('block_s_max', -jnp.inf), ('block_s_min', jnp.inf)):
        s[key] = jnp.full_like(s['loss'], value)
    s['block_s_max_step'] = jnp.full_like(s['step'], -1)
    s['block_c_step'] = jnp.full_like(s['step'], -1)
    return s


def one_step(old, x, y, eta, origin=30000):
    """Diagnostics at update n use theta_n, then audit theta_(n+1)."""
    p, g, r, n = old['p'], old['g'], old['r'], old['step']
    width = (p.size-1)//3
    G = jnp.sum(g*g)
    stationary = jnp.all(g == 0)
    E = jnp.sqrt(2*old['loss'])
    radial = jnp.sum(p[:width]*g[:width])
    k = jnp.where(stationary, 0., E*jnp.maximum(-radial, 0.)/G)
    pn = p-eta*g
    (ln, rn), gn = field(pn, x, y)
    delta = .5*jnp.mean((r-rn)*(r+rn))
    c = jnp.where(stationary, jnp.nan, delta/(eta*G))
    unchanged = jnp.all(pn == p)
    stationary_ok = stationary & unchanged & jnp.all(rn == r) & (ln == old['loss'])
    # The next gradient belongs to an unperformed update. A finite completed
    # update is decided from its own gradient, parameters, and next residual.
    finite = (jnp.all(jnp.isfinite(g)) & jnp.all(jnp.isfinite(pn))
              & jnp.all(jnp.isfinite(rn)) & jnp.isfinite(ln))
    active = old['alive'] & finite
    window = active & (n >= origin)
    unresolved = ((stationary & ~stationary_ok)
                  | (~stationary & (unchanged | (G == 0) | (eta*G == 0)
                                    | ~jnp.isfinite(G) | ~jnp.isfinite(k) | ~jnp.isfinite(c))))
    bad = ~stationary & (c < .5)
    unknown_count = old['unresolved']+(window & unresolved)
    decrease_valid = old['decrease_valid'] & ~(window & bad)
    valid = decrease_valid & (unknown_count == 0)
    K = jnp.where(window, jnp.maximum(old['K'], k), old['K'])
    C = jnp.where(window & ~stationary, jnp.minimum(old['C'], c), old['C'])
    An = jnp.sum(pn[:width]**2)
    En = jnp.sqrt(2*ln)
    A0, L0 = old['ref_A'], old['ref_L']
    E0 = jnp.sqrt(2*L0)
    B = jnp.sqrt((A0+4*K*E0+eta*E0**2)/width)
    term1, term2 = 4*K*(E0-En), 2*eta*(L0-ln)
    D = A0+term1+term2-An
    scale = jnp.maximum(1., jnp.abs(A0)+jnp.abs(term1)+jnp.abs(term2)+jnp.abs(An))
    D_scaled = D/scale
    slope = jnp.sqrt(An/width)
    bound_slack = B-slope
    audit_bad = window & valid & ((D < -128*EPS*scale)
                  | (bound_slack < -128*EPS*jnp.maximum(1., jnp.maximum(B, slope)))
                  | ~jnp.isfinite(D) | ~jnp.isfinite(B))
    inputs = jnp.array([A0, K, E0, En, eta, L0, ln, An])
    first_bad = window & bad & (old['first_bad'] < 0)
    first_audit = audit_bad & (old['first_audit'] < 0)
    min_D = window & (D < old['min_D'])
    min_D_scaled = window & (D_scaled < old['min_D_scaled'])
    new = dict(old)
    new.update(p=jnp.where(active, pn, p), r=jnp.where(active, rn, r),
               g=jnp.where(active, gn, g), loss=jnp.where(active, ln, old['loss']),
               A=jnp.where(active, An, old['A']), step=n+active,
               alive=old['alive'] & finite,
               failed_step=jnp.where(old['alive'] & ~finite, n, old['failed_step']),
               ref_A=jnp.where(active & (n+1 == origin), An, A0),
               ref_L=jnp.where(active & (n+1 == origin), ln, L0),
               K=K, C=C, k=k, c=c, G=G, delta=delta, radial=radial,
               B=jnp.where(window, B, old['B']), D=jnp.where(window, D, old['D']),
               D_scaled=jnp.where(window, D_scaled, old['D_scaled']),
               bound_slack=jnp.where(window, bound_slack, old['bound_slack']),
               processed=old['processed']+window,
               nonzero=old['nonzero']+(window & ~stationary),
               stationary=old['stationary']+(window & stationary_ok),
               unresolved=unknown_count, bad=old['bad']+(window & bad),
               stationary_total=old['stationary_total']+(active & stationary_ok),
               unresolved_total=old['unresolved_total']+(active & unresolved),
               bad_total=old['bad_total']+(active & bad),
               audit_failures=old['audit_failures']+audit_bad,
               decrease_valid=decrease_valid, prefix_valid=valid,
               k_step=jnp.where(window & (k > old['K']), n, old['k_step']),
               c_step=jnp.where(window & ~stationary & (c < old['C']), n, old['c_step']),
               first_bad=jnp.where(first_bad, n, old['first_bad']),
               first_unresolved=jnp.where(window & unresolved & (old['first_unresolved'] < 0),
                                          n, old['first_unresolved']),
               first_audit=jnp.where(first_audit, n+1, old['first_audit']),
               first_bad_inputs=jnp.where(first_bad, jnp.array([old['loss'], ln, G, delta, c]), old['first_bad_inputs']),
               first_bad_p=jnp.where(first_bad, p, old['first_bad_p']),
               first_audit_inputs=jnp.where(first_audit, inputs, old['first_audit_inputs']),
               first_audit_p=jnp.where(first_audit, p, old['first_audit_p']),
               min_D=jnp.where(min_D, D, old['min_D']),
               D_step=jnp.where(min_D, n+1, old['D_step']),
               D_inputs=jnp.where(min_D, inputs, old['D_inputs']),
               min_D_scaled=jnp.where(min_D_scaled, D_scaled, old['min_D_scaled']),
               D_scaled_step=jnp.where(min_D_scaled, n+1, old['D_scaled_step']),
               D_scaled_inputs=jnp.where(min_D_scaled, inputs, old['D_scaled_inputs']),
               min_valid_D=jnp.where(window & valid, jnp.minimum(old['min_valid_D'], D), old['min_valid_D']),
               min_bound_slack=jnp.where(window, jnp.minimum(old['min_bound_slack'], bound_slack), old['min_bound_slack']),
               min_valid_bound_slack=jnp.where(window & valid, jnp.minimum(old['min_valid_bound_slack'], bound_slack), old['min_valid_bound_slack']),
               block_K=jnp.where(window, jnp.maximum(old['block_K'], k), old['block_K']),
               block_C=jnp.where(window & ~stationary, jnp.minimum(old['block_C'], c), old['block_C']),
               block_c_step=jnp.where(window & ~stationary & (c < old['block_C']), n, old['block_c_step']),
               block_min_D=jnp.where(window, jnp.minimum(old['block_min_D'], D), old['block_min_D']),
               block_min_D_scaled=jnp.where(window, jnp.minimum(old['block_min_D_scaled'], D_scaled), old['block_min_D_scaled']),
               block_s_max=jnp.where(active, jnp.maximum(old['block_s_max'], slope), old['block_s_max']),
               block_s_min=jnp.where(active, jnp.minimum(old['block_s_min'], slope), old['block_s_min']),
               block_s_max_step=jnp.where(active & (slope > old['block_s_max']), n+1, old['block_s_max_step']))
    return jax.tree.map(lambda a, b: jnp.where(old['alive'], a, b), new, old)


def snapshot(state):
    omitted = {'p', 'r', 'g', 'first_bad_p', 'first_audit_p'}
    record = {k: v for k, v in state.items() if k not in omitted}
    width = (state['p'].shape[-1]-1)//3
    record.update(E=jnp.sqrt(2*state['loss']), slope=jnp.sqrt(state['A']/width),
                  ceiling_ratio=state['B']/QUILL,
                  applicable=state['prefix_valid'] & (state['processed'] > 0)
                     & (state['audit_failures'] == 0) & state['alive'] & jnp.isfinite(state['B']))
    return record


batch_start = jax.jit(jax.vmap(start, in_axes=(0, None, 0, None)), static_argnums=(3,))
batch_step = jax.vmap(one_step, in_axes=(0, None, 0, 0, None))


@partial(jax.jit, static_argnames=('steps', 'origin', 'trace'))
def advance(state, x, yy, eta, steps=500, origin=30000, trace=False):
    state = reset_block(state)

    def body(s, unused):
        new = batch_step(s, x, yy, eta, origin)
        record = snapshot(new)
        if trace:
            output = record
        else:
            eligible = record['applicable']
            output = jnp.array([jnp.max(new['K']),
                               jnp.max(jnp.where(new['alive'], record['slope'], -jnp.inf)),
                               jnp.max(jnp.where(eligible, new['B'], -jnp.inf)),
                               jnp.sum(eligible), jnp.sum(new['alive'])])
        return new, output

    return jax.lax.scan(body, state, None, length=steps)
