import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from experiments.expD34_readout_race import gamma_budget as b, gamma_budget_blocks as blocks
from experiments.expD34_readout_race.gamma_budget_recheck import value_gradient


def test_block_replay_matches_independent_numpy_and_keeps_moments():
    x = np.linspace(-1, 1, 25)
    y = np.sin(5*x)
    p = np.random.default_rng(92).normal(0, .3, 19)
    initial = b.start(jnp.asarray(p), jnp.asarray(x), jnp.asarray(y))
    for _ in range(17):
        initial = b.one_step(initial, jnp.asarray(x), jnp.asarray(y), .001, True)
    state = jax.tree.map(lambda v: v[None], initial)
    eta = jnp.array([.001])
    audit = jax.vmap(blocks.start)(state, eta)
    final, evidence = blocks.advance(state, audit, jnp.asarray(x), jnp.asarray(y[None]), eta, 200)
    partial, partial_audit = blocks.advance(state, audit, jnp.asarray(x), jnp.asarray(y[None]), eta, 53)
    resumed, resumed_audit = blocks.advance(partial, partial_audit, jnp.asarray(x), jnp.asarray(y[None]), eta, 147)
    for observed, expected in ((final, resumed), (evidence, resumed_audit)):
        for key in observed:
            np.testing.assert_allclose(observed[key], expected[key], atol=3e-12, rtol=3e-10, equal_nan=True)
    p, m, v = (np.asarray(initial[k]).copy() for k in ('p', 'm', 'v'))
    saved_p, saved_h = [p.copy()], []
    for age in range(17, 218):
        loss, g = value_gradient(p, x, y)
        kinetic = .9*.001/(2*(1-.9))*np.sum(m*m/((1-.9**age)*(np.sqrt(v/(1-.999**age))+1e-8)))
        saved_h.append([loss, loss+kinetic])
        if age == 217:
            break
        m, v = .9*m+.1*g, .999*v+.001*g*g
        direction = (m/(1-.9**(age+1)))/(np.sqrt(v/(1-.999**(age+1)))+1e-8)
        assert np.max(np.abs(direction)) <= blocks.DIRECTION_BOUND
        p -= .001*direction
        saved_p.append(p.copy())
    np.testing.assert_allclose(final['p'][0], p, atol=3e-12, rtol=3e-10)
    saved_p, saved_h = np.array(saved_p), np.array(saved_h)
    for j, size in enumerate(blocks.BLOCKS):
        previous, current = saved_p[:-size:size], saved_p[size::size]
        net = (previous-current)/.001
        q = np.sum(net*net, axis=1)
        h0, h1 = saved_h[:-size:size], saved_h[size::size]
        k = np.sqrt(2*h0)*np.maximum(-np.sum(previous[:, :6]*net[:, :6], axis=1), 0)[:, None]/q[:, None]
        c = (h0-h1)/(.001*q[:, None])
        np.testing.assert_allclose(evidence['K'][0, j], k.max(axis=0), atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(evidence['c_min'][0, j], c.min(axis=0), atol=1e-10, rtol=1e-8)
        assert evidence['checked'][0, j] == 200//size
    rows = blocks.summaries(*jax.device_get((final, evidence)), [dict(width=6, eta=.001, gamma_quill=1.)])
    assert len(rows) == 8 and all(r['bound_valid'] for r in rows)
    assert max(r['max_identity'] for r in rows) < 1e-14


def test_blocks_allow_reversals_but_reject_increasing_endpoints():
    state = b.start(jnp.array([.1, .1, .1, 0.]), jnp.linspace(-1, 1, 5), jnp.zeros(5))
    state['loss'] = jnp.array(100.)
    audit = blocks.start(state, .001)
    observe = jax.jit(blocks.audit_endpoint)
    for n in range(1, 201):
        state = dict(state, count=jnp.array(n, jnp.int64),
                     loss=jnp.array(100.-.1*n+(.2 if n % 2 else 0.)),
                     p=jnp.array([.1+.0001*n, .1, .1, 0.]))
        audit = observe(audit, state, .001)
    assert np.all(audit['bad'][0] == 100)
    assert np.all(audit['bad'][1:] == 0)
    assert np.all(audit['unknown'] == 0)
    # A complete reversal of parameters does not excuse an energy increase.
    state = dict(state, count=jnp.array(300, jnp.int64), loss=jnp.array(101.))
    audit = observe(audit, state, .001)
    assert audit['bad'][3, 0] == 1


def test_zero_update_and_roundoff_are_distinguished():
    x = jnp.linspace(-1, 1, 5)
    state = b.start(jnp.zeros(7), x, jnp.zeros_like(x))
    batched = jax.tree.map(lambda v: v[None], state)
    eta = jnp.array([.001])
    audit = jax.vmap(blocks.start)(batched, eta)
    final, evidence = blocks.advance(batched, audit, x, jnp.zeros((1, 5)), eta, 100)
    rows = blocks.summaries(*jax.device_get((final, evidence)), [dict(width=2, eta=.001, gamma_quill=1.)])
    assert all(r['bound_valid'] and r['endpoint_bound'] == 0 for r in rows)
    state['loss'] = jnp.array(1.)
    audit = blocks.start(state, .001)
    state = dict(state, count=jnp.array(1, jnp.int64), p=state['p'].at[0].set(1e-8))
    result = blocks.audit_endpoint(audit, state, .001)
    assert result['bad'][0, 0] == 0 and result['unknown'][0, 0] == 1


def test_selected_full_replay_packs_cases_and_reaches_requested_horizon(tmp_path):
    import json
    from experiments.expD34_readout_race.gamma_budget_run import save_checkpoint
    x = jnp.linspace(-1, 1, 25)
    y = jnp.sin(5*x)
    parameters = jnp.asarray(np.random.default_rng(92).normal(0, .3, (2, 19)))
    state = jax.vmap(b.start, in_axes=(0, None, None))(parameters, x, y)
    cases = [dict(target='test', initialization='default', optimizer='adam', width=6, seed=0,
                  eta=eta, samples=25, target_index=0, gamma_quill=1.) for eta in (.0001, .001)]
    folder = tmp_path/'W6_s0'
    (folder/'batch_0000').mkdir(parents=True)
    (folder/'manifest.json').write_text(json.dumps(dict(cases=cases, batch_size=2)))
    np.savez(folder/'inputs.npz', x=x, y=np.asarray(y)[None])
    save_checkpoint(folder/'batch_0000/step_0000000.npz', jax.device_get(state), {})
    request = dict(cases[1], block=100, energy='loss')
    result = blocks.full_replay(tmp_path, 6, 0, [request], end_step=200, restart=0, require_gpu=False)
    assert result['selected_cases'] == len(result['records']) == 1
    row = result['records'][0]
    assert row['full_interval_valid'] and row['step'] == row['requested_end'] == 200
    assert row['eta'] == .001 and row['blocks_checked'] == 2
    reference = b.advance(state, x, jnp.stack((y, y)), jnp.array([.0001, .001]), 200, True)
    np.testing.assert_allclose(row['gamma_rms'], np.sqrt(np.mean(np.asarray(reference['p'][1, :6])**2)), atol=1e-13)
