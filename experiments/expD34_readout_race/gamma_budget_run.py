"""Inputs and resumable, every-update gamma-budget batches; evidence only."""
import csv
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import gamma_budget as b


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def atomic_npz(path, **arrays):
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def prepare(width, seed, optimizer, samples=1024, long=False, grid=False):
    names = (('mixed_sine', 'step_right', 'airy8') if grid else
             b.LONG_TARGETS if long else b.TARGETS)
    rates = (1e-3,) if grid else (1e-4, 1e-3)
    x = b.targets.grid(samples)
    values = [b.data(name, samples) for name in names]
    yy = np.stack([v[1] for v in values])
    pp = np.stack([b.initial(width, seed, family) for family in b.INITS])
    cases = [dict(target=name, initialization=family, seed=seed, optimizer=optimizer,
                  width=width, samples=samples, eta=eta, gamma_quill=b.WIDTHS[width][0]/8,
                  normalizer=values[j][2], initial_index=i, target_index=j)
             for i, family in enumerate(b.INITS) for j, name in enumerate(names) for eta in rates]
    manifest = dict(cases=cases, input_sha256=array_hash(pp, x, yy),
        kernel_sha256=hashlib.sha256(Path(b.__file__).read_bytes()).hexdigest(),
        restarts=list(b.RESTARTS), target_names=list(names), beta1=.9, beta2=.999, epsilon=1e-8,
        loss='half_mean_squared_error', dtype='float64', batch_size=16,
        quill_N=b.WIDTHS[width][0], quill_halo=b.WIDTHS[width][1])
    return dict(initial=pp, x=x, y=yy, manifest=manifest)


HISTORY = ('loss', 'K', 'C', 'k_step', 'first_bad', 'first_unknown', 'bad_count',
           'unknown_count', 'checked', 'min_slack', 'min_descent_ratio', 'max_identity',
           'max_gamma2', 'start_loss', 'start_gamma2', 'failed')


def save_checkpoint(path, state, history):
    atomic_npz(path, **{'state_'+k: v for k, v in state.items()},
               **{'hist_'+k: np.asarray(v) for k, v in history.items()})


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as f:
        state = {k[6:]: f[k].copy() for k in f.files if k.startswith('state_')}
        history = {k[5:]: list(f[k]) for k in f.files if k.startswith('hist_')}
    return state, history


def seed_continuation(parent, destination, inputs, expected_step=200000):
    """Select the predetermined long cohort without resetting any optimizer/audit state."""
    from .gamma_budget_analysis import case_key
    parent, destination = Path(parent), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    original = json.loads((parent/'manifest.json').read_text())
    if original['kernel_sha256'] != inputs['manifest']['kernel_sha256']:
        raise ValueError('Continuation changed the numerical kernel')
    index = {case_key(c): i for i, c in enumerate(original['cases'])}
    cache = {}
    with np.load(parent/'inputs.npz') as source:
        np.testing.assert_array_equal(source['x'], inputs['x'])
        np.testing.assert_array_equal(source['initial'], inputs['initial'])
        for case in inputs['manifest']['cases']:
            old = original['cases'][index[case_key(case)]]
            np.testing.assert_array_equal(source['y'][old['target_index']], inputs['y'][case['target_index']])
    batch_size = inputs['manifest']['batch_size']
    original_batch = original['batch_size']
    for offset in range(0, len(inputs['manifest']['cases']), batch_size):
        selected = []
        for case in inputs['manifest']['cases'][offset:offset+batch_size]:
            position = index[case_key(case)]
            batch = position//original_batch*original_batch
            if batch not in cache:
                cache[batch] = load_checkpoint(parent/f'batch_{batch:04d}'/'latest.npz')
            state, history = cache[batch]
            local = position-batch
            if int(state['count'][local]) != expected_step:
                raise ValueError('The primary checkpoint has not reached the required horizon')
            selected.append((state, history, local))
        state = {k: np.stack([s[k][i] for s, _, i in selected]) for k in selected[0][0]}
        steps = np.asarray(selected[0][1]['step'])
        for _, history, _ in selected:
            np.testing.assert_array_equal(history['step'], steps)
        history = {k: (list(steps) if k == 'step' else
            list(np.stack([np.asarray(h[k])[:, i] for _, h, i in selected], axis=1)))
                   for k in selected[0][1]}
        folder = destination/f'batch_{offset:04d}'
        folder.mkdir(exist_ok=True)
        if (folder/'latest.npz').exists():
            raise FileExistsError('Do not overwrite a previously seeded continuation')
        save_checkpoint(folder/'latest.npz', state, history)
        save_checkpoint(folder/f'step_{expected_step:07d}.npz', state, history)
    atomic_json(destination/'continuation_ready.json', dict(parent=str(parent),
        parent_manifest_sha256=hashlib.sha256((parent/'manifest.json').read_bytes()).hexdigest(),
        step=expected_step, cases=len(inputs['manifest']['cases'])))


def run_bundle(directory, inputs, end_step, seconds, commit=lambda: None, require_gpu=True):
    if not jax.config.x64_enabled or (require_gpu and jax.default_backend() != 'gpu'):
        raise RuntimeError('Campaign training requires FP64 on a GPU')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = inputs['manifest']
    path = directory/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Resume input or numerical source changed')
    atomic_json(path, manifest)
    if not (directory/'inputs.npz').exists():
        atomic_npz(directory/'inputs.npz', initial=inputs['initial'], x=inputs['x'], y=inputs['y'])
    deadline = time.monotonic()+seconds-30
    started = time.monotonic()
    cases = manifest['cases']
    x = jnp.asarray(inputs['x'])
    summary = []
    incomplete = False
    for offset in range(0, len(cases), manifest['batch_size']):
        batch_cases = cases[offset:offset+manifest['batch_size']]
        folder = directory/f'batch_{offset:04d}'
        folder.mkdir(exist_ok=True)
        checkpoint = folder/'latest.npz'
        if checkpoint.exists():
            host, history = load_checkpoint(checkpoint)
            state = jax.tree.map(jnp.asarray, host)
        else:
            pp = np.stack([inputs['initial'][c['initial_index']] for c in batch_cases])
            yy = np.stack([inputs['y'][c['target_index']] for c in batch_cases])
            state = jax.jit(jax.vmap(b.start, in_axes=(0, None, 0)))(jnp.asarray(pp), x, jnp.asarray(yy))
            host = jax.device_get(state)
            history = {k: [] for k in (*HISTORY, 'step', 'gamma')}
            save_checkpoint(folder/'step_0000000.npz', host, history)
        yy = jnp.asarray(np.stack([inputs['y'][c['target_index']] for c in batch_cases]))
        eta = jnp.asarray([c['eta'] for c in batch_cases])
        adam = batch_cases[0]['optimizer'] == 'adam'
        width = batch_cases[0]['width']
        previous_bad = np.asarray(host['first_bad']).copy()
        while int(host['count'][0]) < end_step and time.monotonic() < deadline:
            count = min(1000, end_step-int(host['count'][0]))
            before = host
            state = b.advance(state, x, yy, eta, count, adam)
            host = jax.device_get(state)
            step = int(host['count'][0])
            for key in HISTORY:
                history[key].append(host[key].copy())
            history['step'].append(step)
            history['gamma'].append(np.linalg.norm(host['p'][:, :width], axis=1)/np.sqrt(width))
            new_bad = (previous_bad < 0)&(host['first_bad'] >= 0)
            if np.any(new_bad):
                atomic_npz(folder/f'failure_before_{step:07d}.npz', **before)
                atomic_npz(folder/f'failure_after_{step:07d}.npz', **host)
            previous_bad = host['first_bad'].copy()
            if step % 10000 == 0 or step == end_step:
                save_checkpoint(checkpoint, host, history)
                if step in (30000, 50000, 100000, 200000, 500000, 1000000):
                    save_checkpoint(folder/f'step_{step:07d}.npz', host, history)
                commit()
            if step % 50000 == 0 or step == end_step:
                print(json.dumps(dict(bundle=directory.name, batch=offset, step=step,
                    elapsed=time.monotonic()-started, bad=int(host['bad_count'][:, 1].sum()),
                    unresolved=int(host['unknown_count'][:, 1].sum()))), flush=True)
        save_checkpoint(checkpoint, host, history)
        summary.extend(b.summaries(host, batch_cases))
        if int(host['count'][0]) < end_step:
            incomplete = True
            break
    if summary:
        temporary = directory/'summary.tmp.csv'
        with temporary.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        temporary.replace(directory/'summary.csv')
    result = dict(complete=not incomplete, end_step=end_step, seconds=time.monotonic()-started,
                  cases=len(cases), cases_reported=len(summary)//2,
                  device=jax.devices()[0].device_kind)
    atomic_json(directory/'completion.json', result)
    commit()
    return result
