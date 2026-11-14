"""Modal GPU pilot and bounded gamma-only campaign."""
import json
import hashlib
import math
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[2]
CODE = Path('experiments/expD34_readout_race')
FILES = ('gamma_budget.py', 'gamma_budget_run.py', 'gamma_budget_analysis.py', 'gamma_budget_recheck.py', 'gamma_budget_finish.py', 'gamma_budget_blocks.py',
         'targets.py', 'adam_forces.py', 'effective_feedback_holdout.py')
app = modal.App('gamma-loss-budget')
image = (modal.Image.debian_slim(python_version='3.12')
    .pip_install('jax[cuda12]==0.11.1', 'numpy==2.5.1', 'scipy==1.18.0')
    .env({'PYTHONPATH': '/work', 'JAX_ENABLE_X64': 'true',
          'XLA_PYTHON_CLIENT_PREALLOCATE': 'false', 'OMP_NUM_THREADS': '1',
          'OPENBLAS_NUM_THREADS': '1'}))
analysis_image = image.pip_install('matplotlib==3.11.0').env({'MPLCONFIGDIR': '/tmp/gamma-mpl'})
for name in FILES:
    image = image.add_local_file(ROOT/CODE/name, str(Path('/work')/CODE/name))
    analysis_image = analysis_image.add_local_file(ROOT/CODE/name, str(Path('/work')/CODE/name))
volume = modal.Volume.from_name('gamma-loss-budget', create_if_missing=True, version=2)
# H100 + four physical CPU cores + 16 GiB RAM, per-second list prices.
GPU_RATE = .001097+4*.0000131+16*.00000222
PHASE_CAPS = {'gd': 120., 'adam': 120., 'extensions': 40.}


@app.function(image=image, cpu=(2, 2), memory=(4096, 4096), timeout=900,
              max_containers=1, retries=0, volumes={'/evidence': volume})
def collect(campaign, optimizer, case_study=False):
    from experiments.expD34_readout_race.gamma_budget_analysis import collect as read
    volume.reload()
    options = dict(bundle='W196_s1', case_filter=dict(target='moment5', eta=.001),
                   horizons=tuple(range(31000, 200001, 1000))) if case_study else {}
    return read(Path('/evidence')/campaign/optimizer, **options)


@app.function(image=image, cpu=(2, 2), memory=(4096, 4096), timeout=900,
              max_containers=1, retries=0, volumes={'/evidence': volume})
def recheck(campaign, requests):
    from experiments.expD34_readout_race.gamma_budget_recheck import recheck as read
    volume.reload()
    return read(Path('/evidence')/campaign/'gd', requests)


@app.function(image=image, cpu=(2, 2), memory=(4096, 4096), timeout=900,
              max_containers=3, retries=0, volumes={'/evidence': volume})
def energy_check(campaign, width):
    from experiments.expD34_readout_race.gamma_budget_recheck import adam_energy_recheck
    volume.reload()
    return adam_energy_recheck(Path('/evidence')/campaign/'adam', width)


@app.function(image=image, cpu=(2, 2), memory=(4096, 4096), timeout=900,
              max_containers=2, retries=0, volumes={'/evidence': volume})
def collect_population(campaign, optimizer):
    from experiments.expD34_readout_race.gamma_budget_analysis import population
    volume.reload()
    return population(Path('/evidence')/campaign/optimizer)


@app.function(image=image, gpu='H100', cpu=(4, 4), memory=(16384, 16384),
              timeout=600, max_containers=2, retries=0, volumes={'/evidence': volume})
def block_screen(campaign, width, seed):
    from experiments.expD34_readout_race.gamma_budget_blocks import screen
    volume.reload()
    return screen(Path('/evidence')/campaign/'adam', width, seed)


@app.function(image=image, gpu='H100', cpu=(4, 4), memory=(16384, 16384),
              timeout=1800, max_containers=2, retries=0, volumes={'/evidence': volume})
def block_full(campaign, width, seed, requests):
    from experiments.expD34_readout_race.gamma_budget_blocks import full_replay
    volume.reload()
    return full_replay(Path('/evidence')/campaign/'adam', width, seed, requests)


@app.function(image=analysis_image, cpu=(2, 2), memory=(4096, 4096), timeout=43200,
              max_containers=1, retries=0, volumes={'/evidence': volume})
def finalize(campaign, expected):
    from experiments.expD34_readout_race.gamma_budget_finish import finish
    root = Path('/evidence')/campaign
    while True:
        volume.reload()
        ledgers = {name: json.loads((root/f'ledger_{name}.json').read_text())
                   for name in ('gd', 'adam', 'extensions') if (root/f'ledger_{name}.json').exists()}
        if ledgers.get('extensions', {}).get('finished') or any(
            p.get('finished') and any(a['status'] != 'complete' for a in p['attempts']) for p in ledgers.values()):
            break
        time.sleep(20)
    summary, archive = finish(root, expected)
    volume.commit()
    return dict(summary=summary, archive=archive.read_bytes())


@app.function(image=image, cpu=(.125, .125), memory=(512, 512), timeout=43200,
              max_containers=1, retries=0, volumes={'/evidence': volume})
async def watch(campaign, phase):
    """External reservation deadline for an already running phase."""
    import asyncio
    cancelled = []
    path = Path('/evidence')/campaign/f'ledger_{phase}.json'
    while True:
        await volume.reload.aio()
        if path.exists():
            ledger = json.loads(path.read_text())
            for item in ledger['attempts']:
                if (item['status'] == 'submitted' and item.get('call_id')
                        and time.time() >= item['submitted']+item['seconds']-15
                        and item['call_id'] not in cancelled):
                    await modal.FunctionCall.from_id(item['call_id']).cancel.aio(terminate_containers=True)
                    cancelled.append(item['call_id'])
            if ledger.get('finished'):
                break
        await asyncio.sleep(20)
    return dict(cancelled=cancelled)


@app.function(image=image, gpu='H100', cpu=(4, 4), memory=(16384, 16384),
              timeout=7200, max_containers=4, retries=0, volumes={'/evidence': volume})
def worker(inputs, campaign, phase, end_step, seconds):
    from experiments.expD34_readout_race.gamma_budget_run import run_bundle, seed_continuation
    case = inputs['manifest']['cases'][0]
    study = inputs.get('study', 'primary')
    section = phase if study == 'primary' else f"{study}_{case['optimizer']}"
    path = Path('/evidence')/campaign/section/f"W{case['width']}_s{case['seed']}"
    if study == 'long' and not (path/'continuation_ready.json').exists():
        volume.reload()
        parent = Path('/evidence')/campaign/case['optimizer']/path.name
        seed_continuation(parent, path, inputs)
        volume.commit()
    return run_bundle(path, inputs, end_step, seconds, commit=volume.commit)


@app.function(image=image, cpu=(1, 1), memory=(2048, 2048), timeout=43200,
              max_containers=1, retries=0, volumes={'/evidence': volume})
async def coordinate(bundles, campaign, phase, timings, end_step=200000, resume=False):
    import asyncio
    await volume.reload.aio()
    root = Path('/evidence')/campaign
    root.mkdir(parents=True, exist_ok=True)
    path = root/f'ledger_{phase}.json'
    if path.exists() and not resume:
        raise ValueError('This phase already has a ledger; preserve it and reconcile before resubmission')
    if resume and (phase != 'extensions' or not path.exists()):
        raise ValueError('Recovery requires an existing extension ledger')
    cap = PHASE_CAPS[phase]
    ledger = dict(campaign=campaign, phase=phase, cap_usd=cap,
                  gpu_rate_usd_per_second=GPU_RATE, reserved_usd=0., attempts=[],
                  campaign_cap_usd=300., pilot_reserved_usd=10., analysis_reserved_usd=10.,
                  status='waiting_for_predecessor' if phase != 'gd' else 'running')
    if resume:
        ledger = json.loads(path.read_text())
        # Poll every outstanding call before touching the ledger or launching work.
        # A still-running call raises TimeoutError, preventing duplicate workers.
        for item in ledger['attempts']:
            if item['status'] != 'submitted':
                continue
            call = modal.FunctionCall.from_id(item['call_id'])
            try:
                result = await call.get.aio(timeout=0)
                item.update(status='complete' if result['complete'] else 'checkpointed_incomplete',
                            result=result, finished=time.time())
            except (modal.exception.RemoteError, modal.exception.FunctionTimeoutError) as exc:
                item.update(status='interrupted', error=str(exc), finished=time.time())
        ledger.pop('finished', None)
        ledger['resumed'] = time.time()
    completed = {(a.get('study', 'primary'), a.get('optimizer', phase), a['width'], a['seed'])
                 for a in ledger['attempts'] if a['status'] == 'complete'}
    lock, semaphore = asyncio.Lock(), asyncio.Semaphore(4)

    async def save():
        temporary = path.with_suffix('.tmp.json')
        temporary.write_text(json.dumps(ledger, indent=2)+'\n')
        temporary.replace(path)
        await volume.commit.aio()

    await save()
    predecessors = ('gd', 'adam') if phase == 'extensions' else ('gd',) if phase == 'adam' else ()
    previous = []
    for name in predecessors:
        while True:
            await volume.reload.aio()
            prior_path = root/f'ledger_{name}.json'
            prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
            if prior.get('finished'):
                if any(a['status'] != 'complete' for a in prior['attempts']):
                    raise ValueError(f'{name} has incomplete calls; reconcile them before more GPU work')
                previous.append(prior)
                break
            await asyncio.sleep(20)
    if phase == 'extensions':
        # Transfer only unreserved allocations; never refund reservations.
        ledger['cap_usd'] = 300-20-sum(p['reserved_usd'] for p in previous)
        for prior in previous:
            for width in {a['width'] for a in prior['attempts']}:
                values = [a['result']['seconds']/(a['result']['cases']*200000)
                          for a in prior['attempts'] if a['width'] == width]
                timings[f"{prior['phase']}_{width}"] = max(values)
    ledger['status'] = 'running'
    await save()

    async def submit(bundle):
        async with semaphore:
            case = bundle['manifest']['cases'][0]
            study = bundle.get('study', 'primary')
            if (study, case['optimizer'], case['width'], case['seed']) in completed:
                return
            finish = 1000000 if study == 'long' else end_step
            remaining = finish-(200000 if study == 'long' else 0)
            rate = timings.get(f"{case['optimizer']}_{case['width']}", timings.get(case['width']))
            estimate = rate*len(bundle['manifest']['cases'])*remaining*(2 if study == 'grid' else 1)
            seconds = min(7100, max(600, math.ceil(1.45*estimate+180)))
            if resume and study == 'long':
                # Initial reservations underestimated scheduling and cohort-copy time.
                # Charge fresh full reservations; retain every earlier charge.
                seconds = 7100
            reservation = seconds*GPU_RATE
            async with lock:
                if ledger['reserved_usd']+reservation > ledger['cap_usd']:
                    ledger['attempts'].append(dict(width=case['width'], seed=case['seed'], status='budget_not_submitted'))
                    await save()
                    return
                item = dict(width=case['width'], seed=case['seed'], optimizer=case['optimizer'], study=study, seconds=seconds,
                            reserved_usd=reservation, submitted=time.time(), status='submitted')
                ledger['reserved_usd'] += reservation
                ledger['attempts'].append(item)
                await save()
            call = await worker.spawn.aio(bundle, campaign, phase, finish, seconds)
            async with lock:
                item['call_id'] = call.object_id
                await save()
            try:
                result = await asyncio.wait_for(call.get.aio(), max(1, item['submitted']+seconds-time.time()-15))
                async with lock:
                    item.update(status='complete' if result['complete'] else 'checkpointed_incomplete',
                                result=result, finished=time.time())
                    await save()
            except asyncio.TimeoutError:
                await call.cancel.aio(terminate_containers=True)
                async with lock:
                    item.update(status='deadline_cancelled', finished=time.time())
                    await save()
            except Exception as exc:
                async with lock:
                    item.update(status='infrastructure_failed', error=str(exc), finished=time.time())
                    await save()
            print(json.dumps(item), flush=True)

    await asyncio.gather(*(submit(bundle) for bundle in bundles))
    ledger['finished'] = time.time()
    ledger['status'] = 'finished'
    await save()
    return ledger


@app.function(image=image, gpu='H100', cpu=(4, 4), memory=(16384, 16384),
              timeout=600, max_containers=3, retries=0)
def pilot(pp, x, yy, rates, adam=False):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from experiments.expD34_readout_race import gamma_budget as b
    if not jax.config.x64_enabled or jax.default_backend() != 'gpu':
        raise RuntimeError('The pilot requires FP64 on an allocated GPU')
    xx, ys, lr = map(jnp.asarray, (x, yy, rates))
    started = time.monotonic()
    state = jax.jit(jax.vmap(b.start, in_axes=(0, None, 0)))(jnp.asarray(pp), xx, ys)
    state = b.advance(state, xx, ys, lr, 1000, adam)
    jax.block_until_ready(state)
    compile_seconds = time.monotonic()-started
    started = time.monotonic()
    final = b.advance(state, xx, ys, lr, 1000, adam)
    jax.block_until_ready(final)
    seconds = time.monotonic()-started
    first = b.advance(state, xx, ys, lr, 400, adam)
    resumed = b.advance(first, xx, ys, lr, 600, adam)
    for key in final:
        np.testing.assert_allclose(final[key], resumed[key], atol=2e-12, rtol=2e-11, equal_nan=True)
    assert np.max(np.asarray(final['max_identity'])) < 1e-12
    assert not np.any(np.asarray(final['failed']) >= 0)
    return dict(width=(pp.shape[1]-1)//3, batch=len(pp), compile_seconds=compile_seconds,
        optimizer='adam' if adam else 'gd', steps=2000,
        runs_with_failed_premises=int(np.count_nonzero(np.asarray(final['bad_count'])[:, 0])),
        runs_with_unresolved_checks=int(np.count_nonzero(np.asarray(final['unknown_count'])[:, 0])),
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
    if phase == 'block_full':
        from .gamma_budget_analysis import write_csv
        from .gamma_budget_blocks import select_screen
        selection = select_screen(destination/'adam_block_screen.csv')
        ledger_path = destination/'ledger_block_full.json'
        if ledger_path.exists():
            raise ValueError('Preserve the existing full-replay ledger before any new submission')
        previous = json.loads((destination/'ledger_block_screen.json').read_text())
        if not previous.get('finished'):
            raise ValueError('Wait for the screen to finish')
        bundles = sorted({(r['width'], r['seed']) for r in selection})
        reservation = len(bundles)*1860*GPU_RATE
        prior = previous['prior_reserved_usd']+previous['reserved_usd']
        if prior+reservation > 300:
            raise ValueError('The full replay would exceed the existing campaign cap')
        ledger = dict(campaign=campaign, phase=phase, campaign_cap_usd=300,
            prior_reserved_usd=prior, reserved_usd=reservation, attempts=[],
            sources={name: hashlib.sha256((ROOT/CODE/name).read_bytes()).hexdigest() for name in FILES})
        run.atomic_json(ledger_path, ledger)
        run.atomic_json(destination/'adam_block_full_selection.json', selection)
        records = []
        for width, seed in bundles:
            requests = [r for r in selection if (r['width'], r['seed']) == (width, seed)]
            call = block_full.spawn(campaign, width, seed, requests)
            item = dict(width=width, seed=seed, call_id=call.object_id, status='submitted')
            ledger['attempts'].append(item)
            run.atomic_json(ledger_path, ledger)
            result = call.get()
            records.extend(result.pop('records'))
            item.update(status='complete', **result)
            run.atomic_json(ledger_path, ledger)
            write_csv(destination/'adam_block_full.csv', records)
        ledger['finished'] = time.time()
        run.atomic_json(ledger_path, ledger)
        print(json.dumps(dict(block_intervals=len(records), output=str(destination/'adam_block_full.csv'))))
        return
    if phase == 'block_screen':
        from .gamma_budget_analysis import write_csv
        from .gamma_budget_blocks import BLOCKS, STARTS
        ledger_path = destination/'ledger_block_screen.json'
        if ledger_path.exists():
            raise ValueError('Preserve the existing block-screen ledger before any new submission')
        previous = {name: json.loads(b''.join(volume.read_file(f'{campaign}/ledger_{name}.json')))
                    for name in ('gd', 'adam', 'extensions')}
        # Every original extension bundle must already have a reservation, so
        # its live coordinator cannot claim unallocated budget concurrently.
        latest = {(a.get('study', 'primary'), a.get('optimizer', 'extensions'), a['width'], a['seed']): a
                  for a in previous['extensions']['attempts']}
        expected = {(study, optimizer, width, seed)
                    for optimizer in ('gd', 'adam') for study in ('long', 'grid')
                    for width in ((196, 705, 1409) if study == 'long' else (196, 1409))
                    for seed in ((0, 1) if study == 'long' else (0,))}
        if set(latest) != expected or any(a['status'] not in ('complete', 'submitted') for a in latest.values()):
            raise ValueError('Reconcile extension reservations before the block screen')
        reservation = 9*660*GPU_RATE  # Function deadline plus startup allowance.
        previous_reservations = 20+sum(p['reserved_usd'] for p in previous.values())
        if previous_reservations+reservation > 300:
            raise ValueError('The screen would exceed the existing campaign cap')
        ledger = dict(campaign=campaign, phase=phase, campaign_cap_usd=300,
            prior_reserved_usd=previous_reservations, reserved_usd=reservation,
            starts=STARTS, steps=1000, blocks=BLOCKS, attempts=[],
            sources={name: hashlib.sha256((ROOT/CODE/name).read_bytes()).hexdigest() for name in FILES})
        run.atomic_json(ledger_path, ledger)
        # One bundle at a time while the original extension jobs finish.
        records = []
        for width in (196, 705, 1409):
            for seed in range(3):
                call = block_screen.spawn(campaign, width, seed)
                item = dict(width=width, seed=seed, call_id=call.object_id, status='submitted')
                ledger['attempts'].append(item)
                run.atomic_json(ledger_path, ledger)
                result = call.get()
                records.extend(result.pop('records'))
                item.update(status='complete', **result)
                run.atomic_json(ledger_path, ledger)
                write_csv(destination/'adam_block_screen.csv', records)
        ledger['finished'] = time.time()
        run.atomic_json(ledger_path, ledger)
        print(json.dumps(dict(block_windows=len(records), output=str(destination/'adam_block_screen.csv'))))
        return
    if phase == 'population':
        from .gamma_budget_analysis import write_csv
        calls = {name: collect_population.spawn(campaign, name) for name in ('gd', 'adam')}
        for name, call in calls.items():
            rows = call.get()
            write_csv(destination/f'{name}_population_200k.csv', rows)
            print(json.dumps(dict(optimizer=name, population_runs=len(rows), epoch=200000)))
        return
    if phase == 'energy_check_adam':
        from .gamma_budget_analysis import write_csv
        calls = [energy_check.spawn(campaign, width) for width in b.WIDTHS]
        results = [call.get() for call in calls]
        records = [r for result in results for r in result['records']]
        write_csv(destination/'adam_energy_checkpoints.csv', records)
        run.atomic_json(destination/'adam_energy_extended.json',
                        [r for result in results for r in result['extended_rechecks']])
        print(json.dumps(dict(states=len(records), negative=sum(r['energy_status'] == 'negative' for r in records))))
        return
    if phase == 'collect_case':
        from . import gamma_budget_analysis as analysis
        rows, _ = collect.remote(campaign, 'gd', case_study=True)
        analysis.write_csv(destination/'xavier_case_intervals.csv', rows)
        analysis.plot_case(rows, destination/'xavier_case.png')
        print(json.dumps(dict(intervals=len(rows), output=str(destination/'xavier_case.png'))))
        return
    if phase == 'finalize':
        import io
        import zipfile
        expected = {name: json.loads((destination/f'configuration_{name}.json').read_text())['total_cases']
                    for name in ('gd', 'adam')}
        expected.update(long_gd=576, long_adam=576, grid_gd=36, grid_adam=36)
        result = finalize.remote(campaign, expected)
        with zipfile.ZipFile(io.BytesIO(result['archive'])) as archive:
            archive.extractall(destination/'completed')
        print(json.dumps(dict(sections=list(result['summary']['sections']),
                              output=str(destination/'completed'))))
        return
    if phase == 'recheck_gd':
        from .gamma_budget_analysis import load_rows
        from .gamma_budget_recheck import select
        requests = select(load_rows(destination/'gd_intervals.csv'))
        result = recheck.remote(campaign, requests)
        run.atomic_json(destination/'gd_state_rechecks.json', result)
        print(json.dumps(dict(states=len(result),
            extended_positive=sum(r['extended_resolved_positive'] for r in result))))
        return
    if phase.startswith('watch_'):
        result = watch.remote(campaign, phase.removeprefix('watch_'))
        run.atomic_json(destination/f'{phase}.json', result)
        return
    if phase.startswith('collect_'):
        optimizer = phase.removeprefix('collect_')
        rows, progress = collect.remote(campaign, optimizer)
        from . import gamma_budget_analysis as analysis
        analysis.write_csv(destination/f'{optimizer}_intervals.csv', rows)
        run.atomic_json(destination/f'{optimizer}_progress.json', progress)
        print(json.dumps(dict(intervals=len(rows), batches=len(progress),
                              cases_at_200k=sum(p['cases'] for p in progress if p['step'] >= 200000))))
        return
    if phase in ('extensions', 'resume_extensions'):
        timings, bundles = {}, []
        for optimizer in ('gd', 'adam'):
            for width in sorted(b.WIDTHS, reverse=True):
                for seed in (0, 1):
                    bundle = run.prepare(width, seed, optimizer, long=True)
                    bundle['study'] = 'long'
                    bundles.append(bundle)
            for width in (196, 1409):
                bundle = run.prepare(width, 0, optimizer, samples=2048, grid=True)
                bundle['study'] = 'grid'
                bundles.append(bundle)
        result = coordinate.remote(bundles, campaign, 'extensions', timings,
                                   resume=phase == 'resume_extensions')
        run.atomic_json(destination/'ledger_extensions.json', result)
        return
    if phase not in ('pilot', 'pilot_adam'):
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
        # Longest width first keeps the final worker from becoming a long tail.
        bundles = [run.prepare(w, seed, phase) for w in sorted(b.WIDTHS, reverse=True) for seed in range(seeds)]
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
    # The Adam numerical pilot uses one GPU at a time, including when GD has
    # a free slot late in its queue. It never modifies the GD timing evidence.
    results = ([pilot.remote(*case, adam=True) for case in cases] if phase == 'pilot_adam'
               else list(pilot.starmap(cases)))
    (destination/f'{phase}.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))
