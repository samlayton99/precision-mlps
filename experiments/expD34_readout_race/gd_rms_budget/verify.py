"""Independent artifact checks before launch and after completion."""
import argparse
import json
from pathlib import Path

import numpy as np

from .prepare import atomic_json


def load_state(path):
    with np.load(path, allow_pickle=False) as z:
        return {key[7:]: z[key].copy() for key in z.files if key.startswith('state__')}


def torch_field(p, x, y):
    import torch
    theta = torch.tensor(p, dtype=torch.float64, requires_grad=True)
    xx, yy = torch.tensor(x), torch.tensor(y)
    gamma, bias, readout = theta[:-1].reshape(3, -1)
    residual = torch.tanh(xx[:, None]*gamma+bias) @ readout+theta[-1]-yy
    loss = .5*(residual*residual).mean()
    loss.backward()
    return loss.item(), theta.grad.numpy()


def pilots(root):
    root = Path(root)
    states, metadata, reports = {}, {}, []
    with np.load(root/'inputs.npz') as z:
        x, y, initial = z['x'].copy(), z['y'].copy(), z['initial'].copy()
    for backend in ('modal', 'slurm'):
        folder = root/'pilots'/backend/'validation'
        metadata[backend] = json.loads((folder/'batch.json').read_text())
        state = load_state(folder/'step_0031000.npz')
        origin = load_state(folder/'step_0030000.npz')
        original = load_state(folder/'step_0000000.npz')
        np.testing.assert_array_equal(state['step'], 31000)
        np.testing.assert_array_equal(state['processed'], 1000)
        np.testing.assert_array_equal(state['ref_A'], origin['A'])
        np.testing.assert_array_equal(state['ref_L'], origin['loss'])
        np.testing.assert_array_equal(state['audit_failures'], 0)
        for i, case in enumerate(metadata[backend]['cases']):
            np.testing.assert_array_equal(original['p'][i], initial[case['initial_index']])
            loss, gradient = torch_field(state['p'][i], x, y[case['target_index']])
            np.testing.assert_allclose(state['loss'][i], loss, rtol=2e-12, atol=2e-13)
            np.testing.assert_allclose(state['g'][i], gradient, rtol=2e-12, atol=2e-13)
            reports.append(dict(backend=backend, run_id=case['run_id'],
                                loss_absolute_error=float(abs(state['loss'][i]-loss)),
                                gradient_max_absolute_error=float(np.max(abs(state['g'][i]-gradient)))))
        states[backend] = state
    for key in ('indices', 'input_sha256', 'kernel_sha256', 'runner_sha256', 'source_revision'):
        assert metadata['modal'][key] == metadata['slurm'][key], key
    differences = {}
    for key in ('p', 'g', 'loss', 'A', 'ref_A', 'ref_L', 'K', 'C', 'B', 'min_D', 'min_D_scaled'):
        a, b = states['modal'][key], states['slurm'][key]
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-11)
        differences[key] = float(np.max(abs(a-b)))
    for key in ('step', 'processed', 'prefix_valid', 'bad', 'unresolved', 'stationary', 'audit_failures'):
        np.testing.assert_array_equal(states['modal'][key], states['slurm'][key])
    result = dict(passed=True, duplicated_configurations=9, scientific_duplicates_counted=0,
                  state_step=31000, analysis_origin=30000,
                  cross_backend_max_absolute_differences=differences,
                  independent_torch_checks=reports, shared_source_revision=metadata['modal']['source_revision'])
    atomic_json(root/'validation.json', result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    pilots(args.root)
