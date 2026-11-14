"""Prepare one immutable 288-run input package from the original registry."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

from . import targets

PACKAGE = Path(__file__).resolve().parent
ORIGINAL = Path('/private/tmp/precision-mlps-gamma-budget')
SOURCE_FILES = ('targets.py', 'adam_forces.py', 'effective_feedback_holdout.py', 'gamma_budget.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def atomic_npz(path, **data):
    path = Path(path)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **data)
    temporary.replace(path)


def prepare(destination, original=ORIGINAL):
    import torch
    destination, original = Path(destination), Path(original)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination/'manifest.json').exists():
        raise FileExistsError('Reuse the existing input package; do not regenerate its initialization')
    config = json.loads((PACKAGE/'config.json').read_text())
    source = original/'experiments/expD34_readout_race'
    for filename in SOURCE_FILES:
        if not (source/filename).is_file():
            raise FileNotFoundError(source/filename)
    script = '''import numpy as np, sys
from experiments.expD34_readout_race import gamma_budget as b
rows = [b.data(name, 1024) for name in b.TARGETS]
np.savez(sys.argv[1], x=rows[0][0], y=np.stack([r[1] for r in rows]),
         scales=np.array([r[2] for r in rows]), names=np.array(b.TARGETS),
         base=b.initial(196, 0, 'default'))
'''
    subprocess.run([sys.executable, '-c', script, str((destination/'original_inputs.npz').resolve())],
                   cwd=original, check=True)
    rows = [targets.data(name) for name in targets.TARGETS]
    x, y = rows[0][0], np.stack([r[1] for r in rows])
    scales = np.array([r[2] for r in rows])
    # The scientific base is generated once by the original initializer above.
    with np.load(destination/'original_inputs.npz') as reference:
        assert list(reference['names']) == list(targets.TARGETS)
        for key, value in (('x', x), ('y', y), ('scales', scales)):
            np.testing.assert_array_equal(reference[key], value)
        base = reference['base'].copy()
    np.testing.assert_allclose(np.mean(y*y, axis=1), 1., rtol=0, atol=1e-14)
    initial = np.stack([base.copy() for _ in config['initialization_scales']])
    for i, gain in enumerate(config['initialization_scales']):
        initial[i, :2*config['width']] *= gain
        np.testing.assert_array_equal(initial[i, 2*config['width']:], base[2*config['width']:])
    atomic_npz(destination/'inputs.npz', x=x, y=y, target_normalizers=scales, base=base, initial=initial)
    cases = []
    for lr_index, eta in enumerate(config['learning_rates']):
        for init_index, gain in enumerate(config['initialization_scales']):
            group = 3*lr_index+init_index
            for target_index, target in enumerate(targets.TARGETS):
                cases.append(dict(run_id=f'{target}__lr{eta:g}__init{gain}__s0',
                                  target=target, target_index=target_index, eta=eta,
                                  initialization_scale=gain, initial_index=init_index,
                                  seed=0, group=group, status='pending', backend=None,
                                  state_step=0, attempts=[]))
    assert len(cases) == config['expected_runs'] == 288
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PACKAGE, text=True).strip()
    original_revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=original, text=True).strip()
    provenance = dict(source_revision=revision, original_revision=original_revision,
                      source_hashes={name: digest(source/name) for name in SOURCE_FILES},
                      target_registry=list(targets.TARGETS), grid='-1 + 2*(arange(1024)+0.5)/1024',
                      domain=[-1, 1], polynomial_basis_grid=2048,
                      target_normalization='RMS on the 1024 training midpoints',
                      seed_provenance='Original gamma_budget_modal.py timing pilot uses seed 0',
                      python=sys.version, numpy=np.__version__, torch=torch.__version__,
                      source_array_equality='bitwise equality for all 32 targets and normalizers',
                      input_sha256=digest(destination/'inputs.npz'))
    with zipfile.ZipFile(destination/'registry_sources.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in SOURCE_FILES:
            archive.write(source/name, name)
    atomic_json(destination/'provenance.json', provenance)
    atomic_json(destination/'config.json', config)
    atomic_json(destination/'manifest.json', dict(config=config, provenance=provenance, runs=cases))
    print(json.dumps(dict(path=str(destination), runs=len(cases), seed=0, **provenance)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination', type=Path)
    parser.add_argument('--original', type=Path, default=ORIGINAL)
    args = parser.parse_args()
    prepare(args.destination, args.original)
