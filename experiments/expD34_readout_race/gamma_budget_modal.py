"""Modal GPU pilot and bounded gamma-only campaign."""
import json
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[2]
CODE = Path('experiments/expD34_readout_race')
FILES = ('gamma_budget.py', 'targets.py', 'adam_forces.py', 'effective_feedback_holdout.py')
app = modal.App('gamma-loss-budget')
image = (modal.Image.debian_slim(python_version='3.12')
    .pip_install('jax[cuda12]==0.11.1', 'numpy==2.5.1', 'scipy==1.18.0')
    .env({'PYTHONPATH': '/work', 'JAX_ENABLE_X64': 'true',
          'XLA_PYTHON_CLIENT_PREALLOCATE': 'false', 'OMP_NUM_THREADS': '1',
          'OPENBLAS_NUM_THREADS': '1'}))
for name in FILES:
    image = image.add_local_file(ROOT/CODE/name, str(Path('/work')/CODE/name))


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
def main(output: str = 'results/checkpoint_D_optimizers/expD34_readout_race/gamma_loss_budget/pilot.json'):
    import numpy as np
    from . import gamma_budget as b
    cases = []
    for width in b.WIDTHS:
        pp = np.stack([b.initial(width, 0, b.INITS[i % 6]) for i in range(16)])
        yy = np.stack([b.data(b.TARGETS[i*2])[1] for i in range(16)])
        x = b.data('mixed_sine')[0]
        cases.append((pp, x, yy, np.array([1e-4, 1e-3]*8)))
    results = list(pilot.starmap(cases))
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))
