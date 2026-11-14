"""Bounded Modal execution of the same runner used by Slurm."""
import io
import json
from pathlib import Path
import tarfile
import time

import modal

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path('experiments/expD34_readout_race/gd_rms_budget')
RESULTS = ROOT/'results/checkpoint_D_optimizers/expD34_readout_race/g4_gd_rms_seed0'
app = modal.App('g4-gd-rms-seed0')
# https://modal.com/pricing, checked 2026-11-14; include CPU and RAM ceilings.
RATE = .001097+4*.0000131+16*.00000222
volume = modal.Volume.from_name('g4-gd-rms-seed0', create_if_missing=True, version=2)
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('jax[cuda12]==0.11.1', 'numpy==2.5.1', 'scipy==1.18.0')
         .env({'PYTHONPATH': '/work', 'JAX_ENABLE_X64': 'true',
               'XLA_PYTHON_CLIENT_PREALLOCATE': 'false', 'OMP_NUM_THREADS': '1',
               'OPENBLAS_NUM_THREADS': '1'})
         .add_local_dir(ROOT/PACKAGE, '/work/'+str(PACKAGE), ignore=['__pycache__']))
for name in ('inputs.npz', 'manifest.json', 'config.json', 'provenance.json'):
    image = image.add_local_file(RESULTS/name, '/inputs/'+name)


@app.function(image=image, gpu='H100', cpu=(4, 4), memory=(16384, 16384),
              timeout=3600, max_containers=8, retries=0, volumes={'/evidence': volume})
def execute(task):
    from experiments.expD34_readout_race.gd_rms_budget.run import pilot, run_cases
    if task['role'] == 'pilot':
        return pilot('/inputs', '/evidence/pilots/modal', 'modal', commit=volume.commit)
    return run_cases('/inputs', '/evidence/runs/'+task['task_id'], task['indices'],
                     backend='modal', seconds=3300, commit=volume.commit)


@app.function(image=image, cpu=(1, 1), memory=(2048, 2048), timeout=900,
              volumes={'/evidence': volume})
def collect(section):
    root = Path('/evidence')
    volume.reload()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        archive.add(root/section, arcname=section)
    return buffer.getvalue()


@app.local_entrypoint()
def main(action: str = 'pilot', assignment: str = '', section: str = 'pilots/modal'):
    from .prepare import atomic_json
    RESULTS.mkdir(parents=True, exist_ok=True)
    ledger_path = RESULTS/'modal_budget.json'
    ledger = (json.loads(ledger_path.read_text()) if ledger_path.exists() else
              dict(cap_usd=100, reserved_usd=2., pricing_url='https://modal.com/pricing',
                   rate_per_second=RATE, entries=[dict(action='build_and_storage_allowance', usd=2.)]))

    def reserve(label, dollars):
        if ledger['reserved_usd']+dollars > ledger['cap_usd']:
            raise RuntimeError('Modal reservation would exceed the authorized $100 study cap')
        ledger['entries'].append(dict(action=label, usd=dollars, unix=time.time()))
        ledger['reserved_usd'] += dollars
        atomic_json(ledger_path, ledger)

    if action == 'pilot':
        reserve('pilot', RATE*3720)
        result = execute.remote(dict(role='pilot'))
        atomic_json(RESULTS/'modal_pilot.json', result)
    elif action == 'run':
        tasks = json.loads(Path(assignment).read_text())['tasks']
        tasks = [t for t in tasks if t['backend'] == 'modal']
        reserve('production_'+str(len(tasks))+'_tasks', RATE*3720*len(tasks))
        results = list(execute.map(tasks, order_outputs=True))
        atomic_json(RESULTS/'modal_completion.json', results)
    elif action == 'collect':
        reserve('collect_'+section, .25)
        payload = collect.remote(section)
        path = RESULTS/('modal_'+section.replace('/', '_')+'.tar.gz')
        path.write_bytes(payload)
        with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive:
            archive.extractall(RESULTS, filter='data')
        print(str(path))
    else:
        raise ValueError(action)
