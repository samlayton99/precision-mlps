"""Modal GPU pilot and bounded gamma-only campaign."""
import json
import hashlib
import math
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[2]
CODE = Path('experiments/expD34_readout_race')
FILES = ('gamma_budget.py', 'gamma_budget_run.py', 'gamma_budget_analysis.py',
         'targets.py', 'adam_forces.py', 'effective_feedback_holdout.py')
app = modal.App('gamma-loss-budget')
image = (modal.Image.debian_slim(python_version='3.12')
    .pip_install('jax[cuda12]==0.11.1', 'numpy==2.5.1', 'scipy==1.18.0')
    .env({'PYTHONPATH': '/work', 'JAX_ENABLE_X64': 'true',
          'XLA_PYTHON_CLIENT_PREALLOCATE': 'false', 'OMP_NUM_THREADS': '1',
          'OPENBLAS_NUM_THREADS': '1'}))
for name in FILES:
    image = image.add_local_file(ROOT/CODE/name, str(Path('/work')/CODE/name))
volume = modal.Volume.from_name('gamma-loss-budget', create_if_missing=True, version=2)
# H100 + four physical CPU cores + 16 GiB RAM, per-second list prices.
GPU_RATE = .001097+4*.0000131+16*.00000222
PHASE_CAPS = {'gd': 120., 'adam': 120., 'extensions': 40.}


@app.function(image=image, cpu=(2, 2), memory=(4096, 4096), timeout=900,
              max_containers=1, retries=0, volumes={'/evidence': volume})
def collect(campaign, optimizer):
    from experiments.expD34_readout_race.gamma_budget_analysis import collect as read
    volume.reload()
    return read(Path('/evidence')/campaign/optimizer)


@app.function(image=image, gpu='H100', cpu=(4, 4), memory=(16384, 16384),
              timeout=7200, max_containers=4, retries=0, volumes={'/evidence': volume})
def worker(inputs, campaign, phase, end_step, seconds):
    from experiments.expD34_readout_race.gamma_budget_run import run_bundle
    case = inputs['manifest']['cases'][0]
    path = Path('/evidence')/campaign/phase/f"W{case['width']}_s{case['seed']}"
    return run_bundle(path, inputs, end_step, seconds, commit=volume.commit)


@app.function(image=image, cpu=(1, 1), memory=(2048, 2048), timeout=43200,
              max_containers=1, retries=0, volumes={'/evidence': volume})
async def coordinate(bundles, campaign, phase, timings, end_step=200000):
    import asyncio
    root = Path('/evidence')/campaign
    root.mkdir(parents=True, exist_ok=True)
    path = root/f'ledger_{phase}.json'
    if path.exists():
        raise ValueError('This phase already has a ledger; preserve it and reconcile before resubmission')
    ledger = dict(campaign=campaign, phase=phase, cap_usd=PHASE_CAPS[phase],
                  gpu_rate_usd_per_second=GPU_RATE, reserved_usd=0., attempts=[],
                  campaign_cap_usd=300., pilot_reserved_usd=10., analysis_reserved_usd=10.)
    lock, semaphore = asyncio.Lock(), asyncio.Semaphore(4)

    async def save():
        temporary = path.with_suffix('.tmp.json')
        temporary.write_text(json.dumps(ledger, indent=2)+'\n')
        temporary.replace(path)
        await volume.commit.aio()

    await save()

    async def submit(bundle):
        async with semaphore:
            case = bundle['manifest']['cases'][0]
            estimate = timings[case['width']]*len(bundle['manifest']['cases'])*end_step
            seconds = min(7100, max(600, math.ceil(1.45*estimate+180)))
            reservation = seconds*GPU_RATE
            async with lock:
                if ledger['reserved_usd']+reservation > ledger['cap_usd']:
                    ledger['attempts'].append(dict(width=case['width'], seed=case['seed'], status='budget_not_submitted'))
                    await save()
                    return
                item = dict(width=case['width'], seed=case['seed'], seconds=seconds,
                            reserved_usd=reservation, submitted=time.time(), status='submitted')
                ledger['reserved_usd'] += reservation
                ledger['attempts'].append(item)
                await save()
            call = await worker.spawn.aio(bundle, campaign, phase, end_step, seconds)
            async with lock:
                item['call_id'] = call.object_id
                await save()
            try:
                result = await call.get.aio()
                async with lock:
                    item.update(status='complete' if result['complete'] else 'checkpointed_incomplete',
                                result=result, finished=time.time())
                    await save()
            except Exception as exc:
                async with lock:
                    item.update(status='infrastructure_failed', error=str(exc), finished=time.time())
                    await save()
            print(json.dumps(item), flush=True)

    await asyncio.gather(*(submit(bundle) for bundle in bundles))
    ledger['finished'] = time.time()
    await save()
    return ledger


@app.function(image=image, gpu='H100', cpu=(4, 4), memory=(16384, 16384),
              timeout=600, max_containers=3, retries=0)
def pilot(pp, x, yy, rates):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from experiments.expD34_readout_race import gamma_budget as b
    if not jax.config.x64_enabled or jax.default_backend() != 'gpu':
        raise RuntimeError('The pilot requires FP64 on an allocated GPU')
    xx, ys, lr = map(jnp.asarray, (x, yy, rates))
    started = time.monotonic()
    state = jax.jit(jax.vmap(b.start, in_axes=(0, None, 0)))(jnp.asarray(pp), xx, ys)
    state = b.advance(state, xx, ys, lr, 1000)
    jax.block_until_ready(state)
    compile_seconds = time.monotonic()-started
    started = time.monotonic()
    final = b.advance(state, xx, ys, lr, 1000)
    jax.block_until_ready(final)
    seconds = time.monotonic()-started
    first = b.advance(state, xx, ys, lr, 400)
    resumed = b.advance(first, xx, ys, lr, 600)
    for key in final:
        np.testing.assert_allclose(final[key], resumed[key], atol=2e-12, rtol=2e-11, equal_nan=True)
    assert np.max(np.asarray(final['max_identity'])) < 1e-12
    assert not np.any(np.asarray(final['failed']) >= 0)
    return dict(width=(pp.shape[1]-1)//3, batch=len(pp), compile_seconds=compile_seconds,
        seconds_per_1000_updates=seconds, seconds_per_case_update=seconds/(1000*len(pp)),
        device=jax.devices()[0].device_kind, resume_verified=True,
        max_identity=float(np.max(np.asarray(final['max_identity']))),
        minimum_descent_ratio=float(np.min(np.asarray(final['min_descent_ratio'])[:, 0])))


@app.local_entrypoint()
def main(phase: str = 'pilot', campaign: str = 'gamma-20261113',
         output: str = 'results/checkpoint_D_optimizers/expD34_readout_race/gamma_loss_budget'):
    import numpy as np
    from . import gamma_budget as b
    from . import gamma_budget_run as run
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    if phase.startswith('collect_'):
        optimizer = phase.removeprefix('collect_')
        rows, progress = collect.remote(campaign, optimizer)
        from . import gamma_budget_analysis as analysis
        analysis.write_csv(destination/f'{optimizer}_intervals.csv', rows)
        run.atomic_json(destination/f'{optimizer}_progress.json', progress)
        print(json.dumps(dict(intervals=len(rows), batches=len(progress),
                              cases_at_200k=sum(p['cases'] for p in progress if p['step'] >= 200000))))
        return
    if phase != 'pilot':
        if phase not in ('gd', 'adam'):
            raise ValueError('Use pilot, gd, or adam')
        evidence = json.loads((destination/'pilot.json').read_text())
        timings = {r['width']: r['seconds_per_case_update']*(1.25 if phase == 'adam' else 1.) for r in evidence}
        # The same seed count is frozen for both optimizers, using the Adam allowance.
        seeds = next((n for n in (5, 3, 1) if sum(
            min(7100, max(600, math.ceil(1.45*r['seconds_per_case_update']*1.25*384*200000+180)))
            *GPU_RATE*n for r in evidence) <= 120), None)
        if seeds is None:
            raise RuntimeError('Even one complete seed round exceeds the allocated primary budget')
        bundles = [run.prepare(w, seed, phase) for seed in range(seeds) for w in b.WIDTHS]
        configuration = dict(campaign=campaign, phase=phase, seeds=list(range(seeds)),
            targets=list(b.TARGETS), widths=list(b.WIDTHS), initializations=list(b.INITS),
            learning_rates=[1e-4, 1e-3], steps=200000,
            total_cases=sum(len(v['manifest']['cases']) for v in bundles),
            sources={name: hashlib.sha256((ROOT/CODE/name).read_bytes()).hexdigest() for name in FILES})
        run.atomic_json(destination/f'configuration_{phase}.json', configuration)
        result = coordinate.remote(bundles, campaign, phase, timings)
        run.atomic_json(destination/f'ledger_{phase}.json', result)
        return
    cases = []
    for width in b.WIDTHS:
        pp = np.stack([b.initial(width, 0, b.INITS[i % 6]) for i in range(16)])
        yy = np.stack([b.data(b.TARGETS[i*2])[1] for i in range(16)])
        x = b.data('mixed_sine')[0]
        cases.append((pp, x, yy, np.array([1e-4, 1e-3]*8)))
    results = list(pilot.starmap(cases))
    (destination/'pilot.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))
