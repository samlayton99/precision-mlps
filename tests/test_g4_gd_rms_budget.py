import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from experiments.expD34_readout_race.gd_rms_budget import kernel as k, targets


def literal(p, x, y, eta):
    p = torch.tensor(p, dtype=torch.float64, requires_grad=True)
    xx, yy = torch.tensor(x), torch.tensor(y)
    gamma, bias, readout = p[:-1].reshape(3, -1)
    r = torch.tanh(xx[:, None]*gamma+bias) @ readout+p[-1]-yy
    loss = .5*(r*r).mean()
    loss.backward()
    g = p.grad.detach().numpy().copy()
    before = p.detach().numpy().copy()
    after = before-eta*g
    a, b, w = torch.tensor(after[:-1]).reshape(3, -1)
    rn = (torch.tanh(xx[:, None]*a+b) @ w+after[-1]-yy).numpy()
    rr = r.detach().numpy()
    G = np.sum(g*g)
    width = (len(before)-1)//3
    return dict(p=after, g=g, loss=loss.item(), r=rr, rn=rn,
                k=np.sqrt(2*loss.item())*max(-np.dot(before[:width], g[:width]), 0)/G,
                c=.5*np.mean((rr-rn)*(rr+rn))/(eta*G))


@pytest.mark.parametrize('eta,gain,name', [(1e-4, 1, 'sine'), (1e-3, 2, 'moment9'), (.01, 4, 'step80')])
def test_independent_fp64_gradient_and_update(eta, gain, name):
    p = targets.base_initialization(196, 0)
    p[:392] *= gain
    x, y, _ = targets.data(name)
    ref = literal(p, x, y, eta)
    s = k.start(jnp.array(p), jnp.array(x), jnp.array(y), 0)
    np.testing.assert_allclose(s['g'], ref['g'], rtol=2e-12, atol=2e-13)
    q = jax.jit(k.one_step, static_argnums=4)(s, jnp.array(x), jnp.array(y), eta, 0)
    for key in ('p', 'k', 'c'):
        np.testing.assert_allclose(q[key], ref[key], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(s['loss'], ref['loss'], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(k.snapshot(q)['slope'], np.sqrt(np.mean(ref['p'][:196]**2)), atol=2e-13)


def make_batch(origin=3):
    x = jnp.linspace(-1, 1, 31, dtype=jnp.float64)
    p = np.stack([targets.base_initialization(7, 0)]*3)
    p[1, :14] *= 2
    p[2, :14] *= 4
    y = jnp.array(np.stack([np.sin(3*np.array(x)), np.cos(2*np.array(x)), np.array(x)**2]))
    eta = jnp.array([.0001, .001, .01])
    return k.batch_start(jnp.array(p), x, y, origin), x, y, eta


def test_batched_independence():
    s, x, y, eta = make_batch(0)
    batch, _ = k.advance(s, x, y, eta, steps=9, origin=0)
    for i in range(3):
        single = jax.tree.map(lambda v: v[i:i+1], s)
        result, _ = k.advance(single, x, y[i:i+1], eta[i:i+1], steps=9, origin=0)
        for key in ('p', 'g', 'loss', 'K', 'C', 'min_D'):
            np.testing.assert_allclose(batch[key][i], result[key][0], rtol=2e-12, atol=2e-13)


def test_online_audit_against_every_step_offline():
    s, x, y, eta = make_batch(3)
    final, trace = k.advance(s, x, y, eta, steps=20, origin=3, trace=True)
    h = jax.device_get(trace)
    A0, L0 = h['A'][2], h['loss'][2]
    E0 = np.sqrt(2*L0)
    ks, cs = h['k'][3:], h['c'][3:]
    K = np.maximum.accumulate(ks, axis=0)
    C = np.minimum.accumulate(cs, axis=0)
    D = A0+4*K*(E0-np.sqrt(2*h['loss'][3:]))+2*np.array(eta)*(L0-h['loss'][3:])-h['A'][3:]
    B = np.sqrt((A0+4*K*E0+np.array(eta)*E0**2)/7)
    np.testing.assert_allclose(h['K'][3:], K, atol=1e-13)
    np.testing.assert_allclose(h['C'][3:], C, atol=1e-13)
    np.testing.assert_allclose(h['D'][3:], D, atol=1e-13)
    np.testing.assert_allclose(h['B'][3:], B, atol=1e-13)
    np.testing.assert_array_equal(h['prefix_valid'][3:], np.logical_and.accumulate(cs >= .5, axis=0))
    np.testing.assert_allclose(final['min_D'], D.min(axis=0), atol=1e-13)
    np.testing.assert_array_equal(final['D_step'], D.argmin(axis=0)+4)
    np.testing.assert_array_equal(final['processed'], [17]*3)
    assert np.all(np.array(final['audit_failures']) == 0)


def test_resume_storage_spacing_and_terminal_index(tmp_path):
    s, x, y, eta = make_batch(3)
    whole, _ = k.advance(s, x, y, eta, steps=20, origin=3)
    first, _ = k.advance(s, x, y, eta, steps=10, origin=3)
    saved_K = np.array(first['K']).copy()
    np.savez(tmp_path/'state.npz', **jax.device_get(first))
    with np.load(tmp_path/'state.npz') as z:
        restored = {key: jnp.array(z[key]) for key in z.files}
    resumed, _ = k.advance(restored, x, y, eta, steps=10, origin=3)
    for key in whole:
        if not key.startswith('block_'):
            np.testing.assert_array_equal(whole[key], resumed[key], err_msg=key)
    np.testing.assert_array_equal(first['K'], saved_K)
    np.testing.assert_array_equal(first['processed'], [7]*3)
    np.testing.assert_array_equal(first['ref_A'], resumed['ref_A'])
    # A very large unperformed terminal gradient diagnostic cannot change K(T).
    changed = dict(first, g=-100*jnp.ones_like(first['g']))
    np.testing.assert_array_equal(k.snapshot(changed)['K'], saved_K)


def test_stationary_and_decrease_failure():
    x = jnp.linspace(-1, 1, 16, dtype=jnp.float64)
    p = jnp.zeros(7, dtype=jnp.float64)
    s = k.start(p, x, jnp.zeros_like(x), 0)
    q = k.one_step(s, x, jnp.zeros_like(x), .001, 0)
    assert q['stationary'] == 1 and q['k'] == 0 and np.isnan(q['c'])
    assert q['prefix_valid'] and q['processed'] == 1
    np.testing.assert_array_equal(s['p'], q['p'])
    s = k.start(p, x, jnp.ones_like(x), 0)
    failed = k.one_step(s, x, jnp.ones_like(x), 3., 0)
    assert failed['c'] < .5 and failed['first_bad'] == 0 and not failed['prefix_valid']
    later = k.one_step(failed, x, jnp.ones_like(x), .01, 0)
    assert later['c'] >= .5 and not later['prefix_valid'] and later['first_bad'] == 0


def test_nonzero_rounded_update_and_underflow_are_not_stationary():
    x = jnp.array([-1., 1.])
    p = jnp.array([1., 1., 1., 1., 1., 1., 1.])
    y = jnp.zeros_like(x)
    s = k.start(p, x, y, 0)
    s['g'] = jnp.full_like(p, 1e-20)
    q = k.one_step(s, x, y, .001, 0)
    assert q['unresolved'] == 1 and q['stationary'] == 0 and not q['prefix_valid']
    s['g'] = jnp.full_like(p, 1e-200)
    q = k.one_step(s, x, y, .001, 0)
    assert q['unresolved'] == 1 and q['stationary'] == 0


def test_nonfinite_case_is_isolated():
    s, x, y, eta = make_batch(0)
    eta = eta.at[0].set(jnp.inf)
    q, envelope = k.advance(s, x, y, eta, steps=2, origin=0)
    np.testing.assert_array_equal(q['step'], [0, 2, 2])
    np.testing.assert_array_equal(q['alive'], [False, True, True])
    assert np.all(np.isfinite(np.array(envelope[:, 1])))
    np.testing.assert_array_equal(q['p'][0], s['p'][0])


def test_fixed_protocol_and_population_rms():
    config = json.loads((Path(k.__file__).parent/'config.json').read_text())
    assert config['seed'] == 0 and config['expected_runs'] == 288
    assert len(targets.TARGETS) == len(set(targets.TARGETS)) == 32
    for name in targets.TARGETS:
        _, y, _ = targets.data(name)
        np.testing.assert_allclose(np.mean(y*y), 1., atol=1e-14)
    base = targets.base_initialization()
    for gain in (1, 2, 4):
        p = base.copy()
        p[:392] *= gain
        np.testing.assert_array_equal(p[392:], base[392:])
        np.testing.assert_allclose(np.sqrt(np.mean(p[:196]**2)), gain*np.sqrt(np.mean(base[:196]**2)))


def test_runner_disk_resume_and_immutable_horizon(tmp_path):
    from experiments.expD34_readout_race.gd_rms_budget import run
    from experiments.expD34_readout_race.gd_rms_budget.prepare import atomic_json, atomic_npz, digest
    inputs = tmp_path/'inputs'
    inputs.mkdir()
    x = np.linspace(-1, 1, 31)
    base = targets.base_initialization(7, 0)
    atomic_npz(inputs/'inputs.npz', x=x, y=np.array([np.sin(3*x), x*x]), initial=base[None])
    config = dict(origin=10, horizons=[20, 40], record_every=5, checkpoint_every=10)
    cases = [dict(run_id=str(i), target_index=i, initial_index=0, eta=.001) for i in range(2)]
    atomic_json(inputs/'manifest.json', dict(config=config, runs=cases,
                provenance=dict(input_sha256=digest(inputs/'inputs.npz'), source_revision='test')))
    run.run_cases(inputs, tmp_path/'whole', [0, 1], 40, require_gpu=False, role='validation')
    run.run_cases(inputs, tmp_path/'resume', [0, 1], 20, require_gpu=False, role='validation')
    saved = (tmp_path/'resume/step_0000020.npz').read_bytes()
    run.run_cases(inputs, tmp_path/'resume', [0, 1], 40, require_gpu=False, role='validation')
    assert saved == (tmp_path/'resume/step_0000020.npz').read_bytes()
    a, ah, ae, ac = run.load_checkpoint(tmp_path/'whole/latest.npz')
    b, bh, be, bc = run.load_checkpoint(tmp_path/'resume/latest.npz')
    assert ac == bc == 40
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    for key in ah:
        np.testing.assert_array_equal(ah[key], bh[key], err_msg=key)
    np.testing.assert_array_equal(np.concatenate(ae), np.concatenate(be))
    np.testing.assert_array_equal(a['processed'], [30, 30])
    assert (tmp_path/'resume/step_0000010.npz').exists()
