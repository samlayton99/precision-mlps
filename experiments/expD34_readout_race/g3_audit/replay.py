"""Replay only archived G.3 GD updates, retaining every-state diagnostics."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

FIELDS = ('C4', 'C6', 'C10', 'C14', 'tracking_norm', 'radius', 'fine_output',
          'slope_rms', 'residual_rms', 'fine_residual_rms', 'coarse_min', 'force_norm')


def functions(source):
    sys.path.insert(0, str(source))
    from experiments.expD34_readout_race import mechanism_persistence_kernel as kernel
    from experiments.expD34_readout_race import population_window as original

    def fields(p, x, y):
        state = kernel.decomposition(p, x, y)
        a, b, c = p[:-1].reshape(3, -1)
        width = len(a)
        mass = a@a+b@b+c@c
        r2 = a*a+b*b+c*c
        concentration = [width**(k/2-1)*jnp.sum(r2**(k/2))/mass**(k/2) for k in (4, 6, 10, 14)]
        rms = lambda v: jnp.sqrt(jnp.mean(v*v))
        values = jnp.array([*concentration, jnp.linalg.norm(state['R']),
                           jnp.linalg.norm(p[:-1]), rms(state['fH']),
                           jnp.linalg.norm(a)/jnp.sqrt(width), rms(kernel.output(p, x)-y),
                           rms(state['eH']), jnp.linalg.eigvalsh(state['gram'])[0],
                           jnp.linalg.norm(state['F'])])
        return state['g'], values

    @partial(jax.jit, static_argnames=('steps',))
    def advance(p, x, y, steps=1000):
        def step(p, _):
            gradient, values = fields(p, x, y)
            return p-.002*gradient, values
        return jax.lax.scan(step, p, None, length=steps)

    return original.advance, advance, jax.jit(lambda p, x, y: fields(p, x, y)[1])


def difference(actual, expected, atol, rtol):
    error = np.abs(np.asarray(actual)-np.asarray(expected))
    scale = atol+rtol*np.abs(expected)
    return dict(max_abs=float(np.max(error)), max_scaled=float(np.max(error/scale)),
                bitwise_equal=bool(np.array_equal(actual, expected)),
                passed=bool(np.all(error <= scale)))


def numpy_observe(p, x, y):
    """Independent NumPy construction of the five disputed diagnostics."""
    a, b, c = p[:-1].reshape(3, -1)
    h = np.tanh(x[:, None]*a+b)
    s = 1-h*h
    J = np.concatenate((s*c*x[:, None], s*c, h, np.ones((len(x), 1))), axis=1)
    q = np.stack((np.ones_like(x), x/np.sqrt(np.mean(x*x))), axis=1)
    jc = q.T@J/len(x)
    residual = h@c+p[-1]-y
    eh = residual-q@(q.T@residual/len(x))
    raw = J.T@eh/len(x)
    force = raw-jc.T@np.linalg.solve(jc@jc.T, jc@raw)
    tracking = J.T@residual/len(x)-force
    r2 = a*a+b*b+c*c
    mass = a@a+b@b+c@c
    return np.array([len(a)**(k/2-1)*np.sum(r2**(k/2))/mass**(k/2)
                     for k in (4, 6, 10, 14)]+[np.linalg.norm(tracking)])


def run(inputs, source, output, indices, end_step):
    if jax.default_backend() != 'gpu':
        raise RuntimeError('Replay requires an allocated GPU')
    manifest = json.loads((inputs/'manifest.json').read_text())
    native, advance, observe = functions(source)
    for name, expected in manifest['source_hashes'].items():
        assert hashlib.sha256((source/'experiments/expD34_readout_race'/name).read_bytes()).hexdigest() == expected
    output.mkdir(parents=True, exist_ok=True)
    for index in indices:
        case = manifest['cases'][index]
        run_id = case['run_id']
        if (output/f'{run_id}.json').exists():
            raise FileExistsError(output/f'{run_id}.json')
        begun = time.monotonic()
        with np.load(inputs/'inputs'/f'{run_id}.npz') as z:
            x, y, p = map(jnp.asarray, (z['x'], z['y'], z['p0']))
            archived = {5000: z['p30000'].copy(), 55000: z['p80000'].copy()}
            recorded, recording_steps = z['recorded'].copy(), z['steps'].copy()
            independent = numpy_observe(z['p0'], z['x'], z['y'])
        # Replay the original uninstrumented numerical implementation first.
        native_end = np.asarray(native(p, x, y, .002, 5000, 'gd'))
        native_check = difference(native_end, archived[5000], 1e-12, 1e-10)
        if not native_check['passed']:
            raise RuntimeError(f'Original replay mismatch: {run_id}: {native_check}')
        start_values = np.asarray(observe(p, x, y))
        independent_check = difference(start_values[:5], independent, 256*np.finfo(float).eps, 256*np.finfo(float).eps)
        if not independent_check['passed']:
            raise RuntimeError(f'Independent diagnostic mismatch: {run_id}: {independent_check}')
        chunks, checkpoints, checks = [], {}, {}
        for start in range(0, end_step, 1000):
            count = min(1000, end_step-start)
            p, values = advance(p, x, y, count)
            chunks.append(np.asarray(values))
            step = start+count
            if step in archived:
                saved = np.asarray(p)
                check = difference(saved, archived[step], 1e-12, 1e-10)
                checks[str(step+25000)] = check
                checkpoints[f'p{step+25000}'] = saved
                if not check['passed']:
                    raise RuntimeError(f'Instrumented replay mismatch: {run_id}, {step}: {check}')
            if step == 5000:
                comparison = difference(np.asarray(p), native_end, 1e-12, 1e-10)
                if not comparison['passed']:
                    raise RuntimeError(f'Instrumentation changed trajectory: {run_id}: {comparison}')
        actual = np.vstack([*chunks, np.asarray(observe(p, x, y))[None]])
        if not np.all(np.isfinite(actual)):
            raise RuntimeError(f'Nonfinite replay diagnostics: {run_id}')
        selected = recording_steps <= end_step
        archived_values = recorded[selected]
        actual_saved = actual[recording_steps[selected]]
        # Raw concentration/tracking plus independently measured state quantities.
        expected = np.column_stack((archived_values[:, :5], np.sqrt(archived_values[:, 5]),
            archived_values[:, 9], archived_values[:, 6]*archived_values[:, 7],
            np.sqrt(archived_values[:, 8]), archived_values[:, 10:12]))
        measured = actual_saved[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11]]
        diagnostic_check = difference(measured, expected, 1e-12, 1e-9)
        if not diagnostic_check['passed']:
            raise RuntimeError(f'Archived diagnostic mismatch: {run_id}: {diagnostic_check}')
        np.savez_compressed(output/f'{run_id}.npz', actual=actual,
                            final_parameters=np.asarray(p), **checkpoints)
        result = dict(**case, completed_updates=end_step, global_endpoint=25000+end_step,
                      fields=FIELDS, state_count=len(actual), native_replay=native_check,
                      instrumentation=comparison, parameter_checks=checks,
                      saved_diagnostics=diagnostic_check, independent_diagnostics=independent_check,
                      seconds=time.monotonic()-begun, device=jax.devices()[0].device_kind,
                      jax=jax.__version__, numpy=np.__version__,
                      parameter_tolerance=dict(atol=1e-12, rtol=1e-10),
                      saved_diagnostic_tolerance=dict(atol=1e-12, rtol=1e-9))
        (output/f'{run_id}.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--indices', required=True)
    parser.add_argument('--updates', type=int, default=100000)
    args = parser.parse_args()
    assert 5000 <= args.updates <= 100000
    run(args.inputs, args.source, args.output,
        [int(i) for i in args.indices.split(',')], args.updates)
