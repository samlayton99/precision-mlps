"""Replay the archived G.3 interval on Modal when Slurm is unavailable."""
import json
from pathlib import Path
import sys
import time
import zipfile

import modal

ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path('/work')
CODE = ROOT/'experiments/expD34_readout_race/g3_audit'
RESULTS = ROOT/'results/checkpoint_D_optimizers/expD34_readout_race/g3_every_update_audit'
app = modal.App('g3-every-update-audit')
volume = modal.Volume.from_name('g3-every-update-audit', create_if_missing=True, version=2)
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('jax[cuda12]==0.11.1', 'numpy==2.5.1', 'scipy==1.18.0')
         .env({'JAX_ENABLE_X64': 'true', 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
               'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}))
if modal.is_local():
    image = (image.add_local_dir(CODE, '/audit', ignore=['__pycache__'])
             .add_local_dir(RESULTS/'inputs', '/inputs/inputs')
             .add_local_file(RESULTS/'manifest.json', '/inputs/manifest.json')
             .add_local_file(RESULTS/'original_source.zip', '/inputs/original_source.zip'))


@app.function(image=image, gpu='H100', cpu=(4, 4), memory=(16384, 16384),
              timeout=1800, max_containers=4, retries=0, volumes={'/evidence': volume})
def execute(task):
    sys.path.insert(0, '/audit')
    import replay
    source = Path('/work/source')
    source.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile('/inputs/original_source.zip') as archive:
        archive.extractall(source)
    started = time.monotonic()
    try:
        replay.run(Path('/inputs'), source, Path('/evidence')/task['phase'],
                   task['indices'], task['updates'])
    finally:
        volume.commit()
    return dict(**task, seconds=time.monotonic()-started, complete=True)


@app.local_entrypoint()
def main(phase: str = 'pilot'):
    if phase == 'pilot':
        tasks = [dict(phase=phase, indices=[0, 4, 57], updates=5000)]
    elif phase == 'production':
        pilot = json.loads((RESULTS/'modal_pilot.json').read_text())
        assert all(t['complete'] for t in pilot)
        tasks = [dict(phase=phase, indices=list(range(i, min(i+10, 58))), updates=100000)
                 for i in range(0, 58, 10)]
    else:
        raise ValueError(phase)
    # Published resource rates checked 2026-11-15. Reserve full timeouts,
    # startup/idle allowance, and $2 for build, storage, and collection.
    ledger_path = RESULTS/'modal_budget.json'
    ledger = (json.loads(ledger_path.read_text()) if ledger_path.exists() else
              dict(cap_usd=20., reserved_usd=2., pricing_url='https://modal.com/pricing', entries=[]))
    rate = .001097+4*.0000131+16*.00000222
    reservation = len(tasks)*1860*rate
    if ledger['reserved_usd']+reservation > ledger['cap_usd']:
        raise RuntimeError('This launch would exceed the $20 audit cap')
    ledger['reserved_usd'] += reservation
    ledger['entries'].append(dict(phase=phase, tasks=len(tasks), reserved_usd=reservation))
    ledger_path.write_text(json.dumps(ledger, indent=2)+'\n')
    result = list(execute.map(tasks))
    (RESULTS/f'modal_{phase}.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
