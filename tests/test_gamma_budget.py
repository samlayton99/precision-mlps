import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from experiments.expD34_readout_race import gamma_budget as b


@pytest.mark.parametrize('adam', [False, True])
def test_native_updates_and_resume(adam):
    x = np.linspace(-1, 1, 31)
    y = np.sin(3*x)
    p = np.random.default_rng(1).normal(0, .2, 16)
    tensor = torch.tensor(p, dtype=torch.float64, requires_grad=True)
    opt = (torch.optim.Adam if adam else torch.optim.SGD)([tensor], lr=.001)
    xx = torch.tensor(x, dtype=torch.float64)
    yy = torch.tensor(y, dtype=torch.float64)
    for _ in range(17):
        opt.zero_grad()
        a, c, w = tensor[:-1].reshape(3, -1)
        l = .5*((torch.tanh(xx[:, None]*a+c)@w+tensor[-1]-yy)**2).mean()
        l.backward()
        opt.step()
    s = jax.vmap(b.start, in_axes=(0, None, 0))(jnp.array(p[None]), jnp.array(x), jnp.array(y[None]))
    whole = b.advance(s, jnp.array(x), jnp.array(y[None]), jnp.array([.001]), 17, adam)
    part = b.advance(s, jnp.array(x), jnp.array(y[None]), jnp.array([.001]), 7, adam)
    resumed = b.advance(part, jnp.array(x), jnp.array(y[None]), jnp.array([.001]), 10, adam)
    np.testing.assert_allclose(whole['p'][0], tensor.detach(), atol=2e-13, rtol=2e-12)
    for key in whole:
        np.testing.assert_allclose(whole[key], resumed[key], atol=2e-13, rtol=2e-12, equal_nan=True)
    assert whole['max_identity'][0, 0] < 1e-14
    assert whole['bad_count'][0, 0] == whole['unknown_count'][0, 0] == 0
    a0 = s['p'][0, :5]@s['p'][0, :5]
    a1 = whole['p'][0, :5]@whole['p'][0, :5]
    e0, e1 = np.sqrt(2*s['loss'][0]), np.sqrt(2*whole['loss'][0])
    assert a1 <= a0+4*whole['K'][0, 0]*(e0-e1)+.002*whole['C'][0, 0]*(s['loss'][0]-whole['loss'][0])+1e-13
    assert whole['max_gamma2'][0, 0] <= a0+4*whole['K'][0, 0]*(e0-e1)+.002*whole['C'][0, 0]*(s['loss'][0]-whole['loss'][0])+1e-13


def test_pairing_targets_and_reference_widths():
    assert len(b.TARGETS) == len(set(b.TARGETS)) == 32
    for name in b.TARGETS:
        x, y, scale = b.data(name)
        np.testing.assert_allclose(np.mean(y*y), 1., atol=1e-14)
        assert np.isfinite(scale) and scale > 0
    for width, (n, halo) in b.WIDTHS.items():
        assert width == n+2*halo+1
        p = b.initial(width, 0, 'default')
        for gain in (2, 4):
            q = b.initial(width, 0, f'hidden_{gain}')
            np.testing.assert_array_equal(q[:2*width], gain*p[:2*width])
            np.testing.assert_array_equal(q[2*width:], p[2*width:])


def test_stationary_and_failed_decrease():
    x = jnp.linspace(-1, 1, 16)
    p = jnp.zeros(7)
    s = b.start(p, x, jnp.zeros_like(x))
    q = b.one_step(s, x, jnp.zeros_like(x), .001, False)
    assert q['K'][0] == 0 and q['bad_count'][0] == 0 and q['unknown_count'][0] == 0
    s = b.start(p, x, jnp.ones_like(x))
    q = b.one_step(s, x, jnp.ones_like(x), 3., False)
    assert q['bad_count'][0] == 1 and q['first_bad'][0] == 0


def test_tiny_gradient_is_unresolved():
    x = jnp.linspace(-1, 1, 16)
    # At p=0, only the output bias moves; a large residual with tiny mean makes
    # the expected decrease smaller than FP64 resolution of its loss.
    y = x+1e-10
    s = b.start(jnp.zeros(7), x, y)
    q = b.one_step(s, x, y, .001, False)
    assert q['unknown_count'][0] == 1


def test_restart_uses_current_state_without_resetting_optimizer():
    x = jnp.linspace(-1, 1, 16)
    p = jnp.full(7, .2)
    s = b.start(p, x, x*x)
    s['count'] = jnp.array(30000, jnp.int64)
    s['m'] = jnp.full(7, .01)
    q = b.one_step(s, x, x*x, .001, True)
    np.testing.assert_allclose(q['start_loss'][1], s['loss'])
    assert q['checked'][1] == 1
    np.testing.assert_allclose(q['m'], .9*s['m']+.1*s['g'])


def test_every_update_maximum_against_numpy():
    x = np.linspace(-1, 1, 39)
    y = np.sin(5*x)
    p = np.random.default_rng(4).normal(0, .4, 13)
    initial = p.copy()
    maximum = 0.
    for _ in range(53):
        a, beta, w = p[:-1].reshape(3, -1)
        phi = np.tanh(x[:, None]*a+beta)
        e = phi@w+p[-1]-y
        scaled = e[:, None]*(1-phi**2)*w
        g = np.r_[np.mean(scaled*x[:, None], axis=0), np.mean(scaled, axis=0),
                  phi.T@e/len(x), e.mean()]
        maximum = max(maximum, np.sqrt(np.mean(e*e))*max(-a@g[:4], 0)/(g@g))
        p -= .001*g
    state = jax.vmap(b.start, in_axes=(0, None, 0))(
        jnp.array(initial[None]), jnp.array(x), jnp.array(y[None]))
    final = b.advance(state, jnp.array(x), jnp.array(y[None]), jnp.array([.001]), 53)
    np.testing.assert_allclose(final['K'][0, 0], maximum, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(final['p'][0], p, atol=1e-13, rtol=1e-12)
    assert final['checked'][0, 0] == 53


def test_independent_saved_state_diagnostic():
    from experiments.expD34_readout_race.gamma_budget_recheck import local_step, value_gradient
    x = np.linspace(-1, 1, 21)
    y = np.sin(7*x)
    p = np.random.default_rng(14).normal(0, .3, 19)
    loss, g = value_gradient(p, x, y)
    reference_loss, reference_g = b.value_gradient(jnp.asarray(p), jnp.asarray(x), jnp.asarray(y))
    np.testing.assert_allclose(g, reference_g, atol=1e-14)
    np.testing.assert_allclose(loss, reference_loss, atol=1e-14)
    result = local_step(p, x, y, .001, np.float64)
    assert result['resolved_positive']
    assert result['K'] >= 0


@pytest.mark.parametrize('age', [0, 17, 30000])
def test_adam_augmented_energy_matches_native_update(age):
    from experiments.expD34_readout_race.gamma_budget_recheck import adam_energy_step
    x = jnp.linspace(-1, 1, 25)
    y = jnp.sin(5*x)
    p = jnp.asarray(np.random.default_rng(27).normal(0, .3, 19))
    state = b.start(p, x, y)
    for _ in range(min(age, 17)):
        state = b.one_step(state, x, y, .001, True)
    state['count'] = jnp.array(age, dtype=jnp.int64)
    result = adam_energy_step(jax.device_get(state), x, y, .001)
    native = b.one_step(state, x, y, .001, True)
    diagonal = 1/((1-.9**(age+1))*(np.sqrt(np.asarray(native['v'])/(1-.999**(age+1)))+1e-8))
    native_energy = float(native['loss'])+.9*.001/(2*(1-.9))*np.sum(diagonal*np.asarray(native['m'])**2)
    np.testing.assert_allclose(result['next_H'], native_energy, atol=2e-14, rtol=2e-13)
    np.testing.assert_allclose(result['next_loss'], native['loss'], atol=2e-14, rtol=2e-13)
    assert result['relative_identity_error'] < 2e-14
    assert result['relative_gradient_error'] < 2e-14
    if age == 0:
        assert result['kinetic'] == 0
    else:
        assert result['kinetic'] > 0


def test_adam_energy_stationary_and_large_step_failure():
    from experiments.expD34_readout_race.gamma_budget_recheck import adam_energy_step
    x = jnp.linspace(-1, 1, 16)
    state = jax.device_get(b.start(jnp.zeros(7), x, jnp.zeros_like(x)))
    result = adam_energy_step(state, x, np.zeros(16), .001)
    assert result['energy_status'] == 'stationary'
    assert result['c_H'] is None and result['k_H'] is None
    assert result['identity_error'] == 0
    state = jax.device_get(b.start(jnp.zeros(7), x, jnp.ones_like(x)))
    result = adam_energy_step(state, x, np.ones(16), 3.)
    assert result['energy_status'] == 'negative' and result['c_H'] < 0
    assert result['relative_identity_error'] < 2e-14


def test_checkpoint_files_resume(tmp_path, monkeypatch):
    from experiments.expD34_readout_race import gamma_budget_run as run
    from experiments.expD34_readout_race import gamma_budget_analysis as analysis
    inputs = run.prepare(196, 0, 'gd')
    inputs['manifest']['cases'] = inputs['manifest']['cases'][:2]
    first = run.run_bundle(tmp_path/'W196_s0', inputs, 17, 120, require_gpu=False)
    second = run.run_bundle(tmp_path/'W196_s0', inputs, 40, 120, require_gpu=False)
    reference = run.run_bundle(tmp_path/'whole', inputs, 40, 120, require_gpu=False)
    assert first['complete'] and second['complete'] and reference['complete']
    a, _ = run.load_checkpoint(tmp_path/'W196_s0/batch_0000/latest.npz')
    c, _ = run.load_checkpoint(tmp_path/'whole/batch_0000/latest.npz')
    for key in a:
        np.testing.assert_allclose(a[key], c[key], atol=2e-12, rtol=2e-11, equal_nan=True)
    monkeypatch.setattr(analysis, 'HORIZONS', (40,))
    rows, progress = analysis.collect(tmp_path)
    reference = b.summaries(a, inputs['manifest']['cases'])
    assert len(rows) == 2 and progress[0]['step'] == 40
    selected_rows, _ = analysis.collect(tmp_path, bundle='W196_s0', case_filter={'eta': .001}, horizons=(40,))
    assert len(selected_rows) == 1 and selected_rows[0]['eta'] == .001
    for observed, expected in zip(rows, reference):
        for key in ('gamma', 'K', 'C', 'ceiling', 'endpoint_bound', 'ceiling_ratio', 'bound_valid'):
            np.testing.assert_allclose(observed[key], expected[key], rtol=2e-12, atol=1e-13)
    subset = dict(inputs, manifest=dict(inputs['manifest'], cases=inputs['manifest']['cases'][1:]))
    run.seed_continuation(tmp_path/'W196_s0', tmp_path/'selected', subset, expected_step=40)
    selected, history = run.load_checkpoint(tmp_path/'selected/batch_0000/latest.npz')
    for key in a:
        np.testing.assert_array_equal(selected[key], a[key][1:])
    assert history['step'][-1] == 40
    from experiments.expD34_readout_race.gamma_budget_finish import finish
    (tmp_path/'gd').mkdir()
    (tmp_path/'W196_s0').rename(tmp_path/'gd/W196_s0')
    summary, archive = finish(tmp_path, dict(gd=2, adam=2, long_gd=0, long_adam=0, grid_gd=0, grid_adam=0))
    assert summary['sections']['gd']['intervals']['0_40']['available'] == 2
    assert summary['sections']['adam']['expected_cases'] == 2
    assert summary['sections']['adam']['intervals'] == {}
    import zipfile
    with zipfile.ZipFile(archive) as packed:
        assert 'gd/intervals.csv' in packed.namelist() and 'summary.json' in packed.namelist()


@pytest.mark.parametrize(('cap', 'expected'), [(120., 7), (1.5, 2)])
def test_modal_queue_waits_and_limits_workers(tmp_path, monkeypatch, cap, expected):
    import asyncio
    import json
    from types import SimpleNamespace
    from experiments.expD34_readout_race import gamma_budget_modal as modal_run
    root = tmp_path/'campaign'
    root.mkdir()
    predecessor = root/'ledger_gd.json'
    predecessor.write_text(json.dumps(dict(attempts=[], reserved_usd=0)))
    active = peak = 0
    real_sleep = asyncio.sleep

    async def noop():
        pass

    async def finish_predecessor(seconds):
        assert seconds == 20 and active == 0
        predecessor.write_text(json.dumps(dict(finished=1, attempts=[], reserved_usd=0)))

    async def spawn(bundle, campaign, phase, finish, seconds):
        nonlocal active, peak
        assert json.loads(predecessor.read_text()).get('finished')
        active += 1
        peak = max(peak, active)
        async def get():
            nonlocal active
            await real_sleep(.01)
            active -= 1
            return dict(complete=True, cases=1, seconds=.01)
        return SimpleNamespace(object_id=str(bundle['manifest']['cases'][0]['seed']),
                               get=SimpleNamespace(aio=get))

    monkeypatch.setattr(modal_run, 'Path', lambda _: tmp_path)
    monkeypatch.setattr(modal_run, 'volume', SimpleNamespace(
        reload=SimpleNamespace(aio=noop), commit=SimpleNamespace(aio=noop)))
    monkeypatch.setattr(modal_run, 'worker', SimpleNamespace(spawn=SimpleNamespace(aio=spawn)))
    monkeypatch.setattr(modal_run, 'PHASE_CAPS', dict(adam=cap))
    monkeypatch.setattr(asyncio, 'sleep', finish_predecessor)
    bundles = [dict(manifest=dict(cases=[dict(optimizer='adam', width=196, seed=i)])) for i in range(7)]
    result = asyncio.run(modal_run.coordinate.local(bundles, 'campaign', 'adam', {196: 1e-6}))
    assert peak == min(4, expected) and active == 0
    assert len(result['attempts']) == 7
    assert sum(a['status'] == 'complete' for a in result['attempts']) == expected
    assert sum(a['status'] == 'budget_not_submitted' for a in result['attempts']) == 7-expected
    assert result['reserved_usd'] <= result['cap_usd']


@pytest.mark.parametrize('prior_status', ['complete', 'cancelled', 'running'])
def test_extension_recovery_preserves_charges_and_skips_live_calls(tmp_path, monkeypatch, prior_status):
    import asyncio
    import json
    from types import SimpleNamespace
    from experiments.expD34_readout_race import gamma_budget_modal as modal_run
    root = tmp_path/'campaign'
    root.mkdir()
    for phase, reserved in [('gd', 60.), ('adam', 70.)]:
        (root/f'ledger_{phase}.json').write_text(json.dumps(dict(phase=phase, finished=1,
            reserved_usd=reserved, attempts=[dict(width=196, status='complete',
                result=dict(seconds=1., cases=1))])))
    path = root/'ledger_extensions.json'
    original = dict(cap_usd=150., reserved_usd=10., attempts=[
        dict(study='long', optimizer='gd', width=196, seed=0, status='submitted', call_id='old'),
        dict(study='long', optimizer='gd', width=196, seed=1, status='complete')])
    path.write_text(json.dumps(original))
    spawned = []

    async def noop():
        pass

    async def old_result(timeout):
        assert timeout == 0
        if prior_status == 'running':
            raise modal_run.modal.exception.TimeoutError('still active')
        if prior_status == 'cancelled':
            raise modal_run.modal.exception.RemoteError('cancelled')
        return dict(complete=True, seconds=1., cases=1)

    async def spawn(bundle, campaign, phase, finish, seconds):
        seed = bundle['manifest']['cases'][0]['seed']
        spawned.append(seed)
        assert seconds == 7100 and finish == 1000000
        async def get():
            return dict(complete=True, cases=1, seconds=.01)
        return SimpleNamespace(object_id=f'new-{seed}', get=SimpleNamespace(aio=get))

    monkeypatch.setattr(modal_run, 'Path', lambda _: tmp_path)
    monkeypatch.setattr(modal_run, 'volume', SimpleNamespace(
        reload=SimpleNamespace(aio=noop), commit=SimpleNamespace(aio=noop)))
    monkeypatch.setattr(modal_run, 'worker', SimpleNamespace(spawn=SimpleNamespace(aio=spawn)))
    monkeypatch.setattr(modal_run.modal, 'FunctionCall', SimpleNamespace(
        from_id=lambda _: SimpleNamespace(get=SimpleNamespace(aio=old_result))))
    bundles = [dict(study='long', manifest=dict(cases=[dict(optimizer='gd', width=196, seed=i)]))
               for i in range(3)]
    task = modal_run.coordinate.local(bundles, 'campaign', 'extensions', {}, resume=True)
    if prior_status == 'running':
        with pytest.raises(modal_run.modal.exception.TimeoutError):
            asyncio.run(task)
        assert json.loads(path.read_text()) == original and spawned == []
    else:
        result = asyncio.run(task)
        assert sorted(spawned) == ([0, 2] if prior_status == 'cancelled' else [2])
        assert len(result['attempts']) == 2+len(spawned)
        assert result['reserved_usd'] == pytest.approx(10.+len(spawned)*7100*modal_run.GPU_RATE)
        assert result['reserved_usd'] <= result['cap_usd'] == 150.
