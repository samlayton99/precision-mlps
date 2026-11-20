"""Run the saved-state Adam force probe on four small Modal CPU workers."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import modal


app = modal.App('quill-adam-slope-force')
archive = modal.Volume.from_name('gamma-loss-budget')
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('numpy==2.2.6', 'scipy==1.15.3', 'threadpoolctl==3.6.0')
         .env({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}))
if modal.is_local():
    CODE = Path(__file__).with_name('adam_slope_force_probe.py')
    image = image.add_local_file(CODE, '/probe/adam_slope_force_probe.py')


@app.function(image=image, cpu=(1, 1), memory=(2048, 2048), timeout=300,
              max_containers=4, retries=0, volumes={'/archive': archive})
def execute(offset):
    sys.path.insert(0, '/probe')
    from adam_slope_force_probe import run_batch
    return run_batch('/archive', offset)


@app.local_entrypoint()
def main():
    root = Path(__file__).resolve().parents[2]
    output = root/'output/diagnostics/adam_slope_force'
    verification = json.loads((output/'validation.json').read_text())
    assert verification['passed']
    result = list(execute.map([0, 16, 32, 48]))
    rows = [row for batch in result for row in batch.pop('rows')]
    assert len(rows) == 32*2*4*3
    keys = {(r['target'], r['eta'], r['step'], r['cutoff']) for r in rows}
    assert len(keys) == len(rows)
    with (output/'forces.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = dict(workers=result, volume='gamma-loss-budget', completed=True,
        snapshots=256, trajectories=64, rows=len(rows), cutoffs=[1e-10, 1e-12, 1e-14],
        steps=[30000, 50000, 100000, 200000],
        probe_sha256=hashlib.sha256(CODE.read_bytes()).hexdigest(),
        command='MODAL_PROFILE=kinematic-pretrain .venv/bin/python -m modal run experiments/expD34_readout_race/adam_slope_force_modal.py')
    (output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps({k:v for k,v in provenance.items() if k!='workers'}, indent=2))
