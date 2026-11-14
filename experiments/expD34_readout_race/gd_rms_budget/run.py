"""Resumable GPU batches and an end-to-end benchmark of the actual runner."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy

from . import kernel as k
from .prepare import atomic_json, atomic_npz, digest


def clean(value):
    if isinstance(value, dict):
        return {key: clean(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def environment(require_gpu=True):
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable JAX_ENABLE_X64=true before importing the runner')
    if require_gpu and jax.default_backend() != 'gpu':
        raise RuntimeError('GPU training may not fall back to CPU')
    if require_gpu and os.environ.get('SLURM_JOB_ID'):
        if not os.environ.get('CUDA_VISIBLE_DEVICES') or len(jax.devices()) != 1:
            raise RuntimeError('Require exactly the allocated single GPU in this Slurm step')
    return dict(python=sys.version, platform=platform.platform(), jax=jax.__version__,
                numpy=np.__version__, scipy=scipy.__version__, backend=jax.default_backend(),
                device=jax.devices()[0].device_kind,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),
                modal_task_id=os.environ.get('MODAL_TASK_ID'))


def save_checkpoint(path, state, history, envelopes, driver_step):
    atomic_npz(path, **{'state__'+key: value for key, value in state.items()},
               **{'hist__'+key: np.asarray(value) for key, value in history.items()},
               envelope=np.concatenate(envelopes) if envelopes else np.empty((0, 5)),
               driver_step=np.array(driver_step, dtype=np.int64))


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as z:
        state = {key[7:]: z[key].copy() for key in z.files if key.startswith('state__')}
        history = {key[6:]: list(z[key]) for key in z.files if key.startswith('hist__')}
        envelopes = [z['envelope'].copy()] if len(z['envelope']) else []
        step = int(z['driver_step'])
    return state, history, envelopes, step


def run_cases(inputs_dir, output_dir, indices, end_step=400000, backend='local',
              role='scientific', seconds=3600, require_gpu=True, commit=lambda: None):
    inputs_dir, output_dir = Path(inputs_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((inputs_dir/'manifest.json').read_text())
    config = manifest['config']
    cases = [manifest['runs'][i] for i in indices]
    assert len({c['run_id'] for c in cases}) == len(cases)
    env = environment(require_gpu)
    metadata = dict(cases=cases, indices=list(indices), role=role, backend=backend,
                    config=config, input_sha256=digest(inputs_dir/'inputs.npz'),
                    kernel_sha256=digest(Path(k.__file__)), runner_sha256=digest(Path(__file__)),
                    source_revision=manifest['provenance'].get('execution_revision',
                                                               manifest['provenance']['source_revision']))
    if metadata['input_sha256'] != manifest['provenance']['input_sha256']:
        raise ValueError('Input package hash differs from the frozen manifest')
    if (output_dir/'batch.json').exists():
        old = json.loads((output_dir/'batch.json').read_text())
        for key in ('indices', 'input_sha256', 'kernel_sha256', 'role'):
            if old[key] != metadata[key]:
                raise ValueError(f'Incompatible resume: {key}')
    atomic_json(output_dir/'batch.json', metadata)
    atomic_json(output_dir/'environment.json', env)
    with np.load(inputs_dir/'inputs.npz') as z:
        x = jnp.asarray(z['x'])
        yy = jnp.asarray(np.stack([z['y'][c['target_index']] for c in cases]))
        pp = jnp.asarray(np.stack([z['initial'][c['initial_index']] for c in cases]))
    eta = jnp.asarray([c['eta'] for c in cases], dtype=jnp.float64)
    latest = output_dir/'latest.npz'
    if latest.exists():
        host, history, envelopes, step = load_checkpoint(latest)
        state = jax.tree.map(jnp.asarray, host)
    else:
        state = k.batch_start(pp, x, yy, config['origin'])
        host = jax.device_get(state)
        history = {key: [np.asarray(value)] for key, value in jax.device_get(k.snapshot(state)).items()}
        history['driver_step'] = [np.asarray(0)]
        envelopes, step = [], 0
        save_checkpoint(output_dir/'step_0000000.npz', host, history, envelopes, 0)
    started = time.monotonic()
    start_step = step
    timings = []
    if (output_dir/'timings.json').exists():
        timings = json.loads((output_dir/'timings.json').read_text())
    first_chunk_seconds = None
    while step < end_step and np.any(host['alive']):
        if time.monotonic()-started > seconds-30:
            break
        count = min(config['record_every'], end_step-step)
        before_chunk = time.monotonic()
        state, envelope = k.advance(state, x, yy, eta, steps=count, origin=config['origin'])
        host, rec, envelope = jax.device_get((state, k.snapshot(state), envelope))
        if first_chunk_seconds is None:
            first_chunk_seconds = time.monotonic()-before_chunk
        step += count
        for key, value in rec.items():
            history[key].append(np.asarray(value))
        history['driver_step'].append(np.asarray(step))
        envelopes.append(envelope)
        checkpoint = step % config['checkpoint_every'] == 0 or step == end_step or not np.any(host['alive'])
        if checkpoint:
            if latest.exists():
                shutil.copyfile(latest, output_dir/'previous.npz')
            save_checkpoint(latest, host, history, envelopes, step)
            if step in (config['origin'], *config['horizons'], 31000, 90000):
                shutil.copyfile(latest, output_dir/f'step_{step:07d}.npz')
            elapsed = time.monotonic()-started
            timing = dict(step=step, start_step=start_step, elapsed=elapsed,
                          first_chunk_seconds=first_chunk_seconds)
            timings.append(timing)
            atomic_json(output_dir/'timings.json', timings)
            status = dict(role=role, backend=backend, driver_step=step,
                          run_ids=[c['run_id'] for c in cases],
                          state_steps=host['step'].tolist(), alive=host['alive'].tolist(),
                          bad=host['bad'].tolist(), unresolved=host['unresolved'].tolist(),
                          audit_failures=host['audit_failures'].tolist(), elapsed=elapsed,
                          device=env['device'], updated_unix=time.time())
            atomic_json(output_dir/'progress.json', status)
            commit()
            print(json.dumps(status), flush=True)
    save_checkpoint(latest, host, history, envelopes, step)
    if step == end_step:
        shutil.copyfile(latest, output_dir/f'step_{step:07d}.npz')
    snapshot = jax.device_get(k.snapshot(state))
    rows = []
    for i, case in enumerate(cases):
        row = dict(case, **{key: np.asarray(value)[i] for key, value in snapshot.items()},
                   backend=backend, role=role, hardware=env['device'])
        row['status'] = ('nonfinite' if not bool(host['alive'][i]) else
                         'complete' if int(host['step'][i]) == end_step else 'interrupted')
        rows.append(clean(row))
    result = dict(complete=all(r['status'] != 'interrupted' for r in rows),
                  role=role, backend=backend, requested_end_step=end_step,
                  elapsed=time.monotonic()-started, rows=rows, environment=env)
    atomic_json(output_dir/'result.json', result)
    commit()
    return result


def pilot(inputs_dir, output_dir, backend, require_gpu=True, commit=lambda: None):
    """Validation duplicates plus 3 timed 20k windows including checkpoint I/O."""
    inputs_dir, output_dir = Path(inputs_dir), Path(output_dir)
    manifest = json.loads((inputs_dir/'manifest.json').read_text())
    names = ('sine', 'moment9', 'step80')
    chosen = []
    for i, name in enumerate(names):
        for j, eta in enumerate(manifest['config']['learning_rates']):
            gain = manifest['config']['initialization_scales'][(i+j) % 3]
            chosen.append(next(n for n, c in enumerate(manifest['runs'])
                               if c['target'] == name and c['eta'] == eta
                               and c['initialization_scale'] == gain))
    validation = run_cases(inputs_dir, output_dir/'validation', chosen, 31000, backend,
                           'validation', require_gpu=require_gpu, commit=commit)
    assert validation['complete']
    indices = [i*19 for i in range(16)]
    bench = run_cases(inputs_dir, output_dir/'benchmark', indices, 90000, backend,
                     'benchmark', require_gpu=require_gpu, commit=commit)
    assert bench['complete']
    times = {r['step']: r['elapsed'] for r in json.loads((output_dir/'benchmark/timings.json').read_text())}
    windows = [times[t]-times[t-20000] for t in (50000, 70000, 90000)]
    result = dict(backend=backend, environment=bench['environment'], batch_size=16,
                  timed_updates_per_window=20000, seconds_per_window=windows,
                  median_seconds_per_case_update=float(np.median(windows)/20000/16),
                  validation_run_ids=[manifest['runs'][i]['run_id'] for i in chosen],
                  audit_failures=sum(r['audit_failures'] for r in validation['rows']),
                  new_instrumentation=True, includes_checkpoint_io=True)
    atomic_json(output_dir/'pilot.json', result)
    commit()
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', required=True)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--indices', help='Comma-separated indices into the immutable 288-case manifest')
    parser.add_argument('--end-step', type=int, default=400000)
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--assignment', type=Path)
    parser.add_argument('--task', type=int)
    args = parser.parse_args()
    if args.pilot:
        pilot(args.inputs, args.output, args.backend)
    else:
        if args.assignment:
            task = json.loads(args.assignment.read_text())['tasks'][args.task]
            indices = task['indices']
            output = args.output/task['task_id']
        else:
            indices = [int(i) for i in args.indices.split(',')]
            output = args.output
        run_cases(args.inputs, output, indices, args.end_step, args.backend, seconds=args.seconds)
