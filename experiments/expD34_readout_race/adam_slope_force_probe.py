"""Matched-state slope forces in the archived default-init Adam cohort.

No training: evaluate the current gradient, cutoff-dependent SVD readout
refits, and the next native Adam direction with saved moments and clock.
The 200k direction is prospective, beyond the archived training horizon.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.linalg import svd
from threadpoolctl import threadpool_limits


STEPS = (30000, 50000, 100000, 200000)
CUTOFFS = (1e-10, 1e-12, 1e-14)
ARCHIVE = 'gamma-20261113/adam/W196_s0'
KERNEL_SHA256 = '81935d3b3aad9d6d2170aee6e414862b75438a25d32f2800cfaf397ef332958c'


def fields(p, x, y):
    gamma, bias, readout = p[:-1].reshape(3, -1)
    features = np.tanh(x[:, None]*gamma+bias)
    phi = np.column_stack((features, np.ones(len(x))))
    residual = phi @ np.r_[readout, p[-1]]-y
    derivative = (1-features**2)*readout
    gradient = np.r_[np.mean(residual[:, None]*derivative*x[:, None], axis=0),
                     np.mean(residual[:, None]*derivative, axis=0),
                     np.mean(residual[:, None]*features, axis=0), residual.mean()]
    return phi, residual, gradient


def slope_gradient(features, x, readout, residual):
    return np.mean(residual[:, None]*x[:, None]*(1-features**2)*readout, axis=0)


def cosine(u, v):
    denominator = np.linalg.norm(u)*np.linalg.norm(v)
    return float(u@v/denominator) if denominator != 0 else None


def relative(a, b):
    return float(a/b) if b != 0 else None


def adam_direction(g, m, v, count, manifest):
    b1, b2, eps = (manifest[k] for k in ('beta1', 'beta2', 'epsilon'))
    assert (b1, b2, eps) == (.9, .999, 1e-8)
    # Preserve the original JAX kernel's literal recurrence coefficients.
    mn = .9*m+.1*g
    vn = .999*v+.001*g*g
    denominator = np.sqrt(vn/(1-b2**(count+1)))+eps
    return mn/(1-b1**(count+1))/denominator, g/denominator


def probe(p, g, m, v, count, case, x, y, manifest):
    width = case['width']
    gamma, readout = p[:width], p[2*width:-1]
    phi, residual, recomputed_g = fields(p, x, y)
    # Cross-library FP64 check; raw diagnostic values are never modified.
    np.testing.assert_allclose(recomputed_g, g, rtol=1e-7, atol=5e-12)
    direction, preconditioned = adam_direction(g, m, v, count, manifest)
    eta = case['eta']
    a = gamma@gamma
    radial = float(-gamma@g[:width])
    adam_radial = float(-gamma@direction[:width])
    next_gamma = gamma-eta*direction[:width]
    measured_delta = float(next_gamma@next_gamma-a)
    predicted_delta = float(2*eta*adam_radial+eta**2*np.sum(direction[:width]**2))
    np.testing.assert_allclose(measured_delta, predicted_delta,
                               atol=128*np.finfo(float).eps*(1+a), rtol=1e-10)
    u, singular, vh = svd(phi, full_matrices=False, lapack_driver='gesdd')
    rms = float(np.sqrt(a/width))
    common = dict(target=case['target'], eta=eta, seed=case['seed'], width=width,
        initialization=case['initialization'], step=int(count), rms_slope=rms,
        training_mse=float(np.mean(residual**2)),
        trained_radial=radial, adam_radial=adam_radial,
        preconditioned_gradient_radial=float(-gamma@preconditioned[:width]),
        trained_rms_velocity=radial/(width*rms),
        adam_rms_velocity=adam_radial/(width*rms),
        trained_outward_cosine=cosine(-gamma, g[:width]),
        adam_outward_cosine=cosine(-gamma, direction[:width]),
        adam_gradient_cosine=cosine(direction[:width], g[:width]),
        next_adam_rms_change=float(np.linalg.norm(next_gamma)/np.sqrt(width)-rms),
        slope_update_identity_error=abs(measured_delta-predicted_delta),
        archived_gradient_max_abs_error=float(np.max(np.abs(recomputed_g-g))),
        archived_gradient_relative_norm_error=relative(np.linalg.norm(recomputed_g-g), np.linalg.norm(g)),
        trained_slope_gradient_norm=float(np.linalg.norm(g[:width])))
    rows = []
    for cutoff in CUTOFFS:
        keep = singular > cutoff*singular[0]
        ur = u[:, keep]
        coeff = vh[keep].T @ ((ur.T@y)/singular[keep])
        projected_residual = ur@(ur.T@y)-y
        # Evaluate the returned coefficients, rather than treating an SVD
        # projection residual as necessarily attainable in floating point.
        phild = phi.astype(np.longdouble)
        rld = phild@coeff.astype(np.longdouble)-y.astype(np.longdouble)
        refit_g = slope_gradient(phild[:, :-1], x.astype(np.longdouble),
                                coeff[:-1].astype(np.longdouble), rld)
        refit_radial = float(-gamma.astype(np.longdouble)@refit_g)
        projection_g = slope_gradient(phi[:, :-1], x, coeff[:-1], projected_residual)
        projection_radial = float(-gamma@projection_g)
        r64 = phi@coeff-y
        refit64_g = slope_gradient(phi[:, :-1], x, coeff[:-1], r64)
        # The split uses the trained readout in BOTH Jacobians. Reproject
        # the small perpendicular component once to suppress span leakage.
        perpendicular = residual-ur@(ur.T@residual)
        perpendicular -= ur@(ur.T@perpendicular)
        parallel = residual-perpendicular
        gp = slope_gradient(phi[:, :-1], x, readout, parallel)
        go = slope_gradient(phi[:, :-1], x, readout, perpendicular)
        rows.append(dict(common, cutoff=cutoff, retained_rank=int(keep.sum()),
            retained_condition=float(singular[0]/singular[keep][-1]),
            coefficient_l1=float(np.sum(np.abs(coeff))),
            refit_mse=float(np.mean(rld*rld)),
            refit_mse_float64=float(np.mean(r64*r64)),
            projection_mse=float(np.mean(projected_residual**2)),
            refit_radial=refit_radial, refit_projection_radial=projection_radial,
            refit_float64_radial=float(-gamma@refit64_g),
            refit_rms_velocity=refit_radial/(width*rms),
            refit_outward_cosine=cosine(-gamma.astype(np.longdouble), refit_g),
            refit_trained_gradient_cosine=cosine(g[:width].astype(np.longdouble), refit_g),
            refit_slope_gradient_norm=float(np.linalg.norm(refit_g)),
            refit_to_trained_gradient_norm=relative(np.linalg.norm(refit_g), np.linalg.norm(g[:width])),
            refit_evaluation_residual_difference=float(np.linalg.norm(rld-projected_residual)),
            refit_float64_residual_difference=float(np.linalg.norm(r64-rld)),
            refit_normal_equation_norm=float(np.linalg.norm(phild.T@rld)/len(x)),
            parallel_radial=float(-gamma@gp), perpendicular_radial=float(-gamma@go),
            parallel_gradient_norm=float(np.linalg.norm(gp)),
            perpendicular_gradient_norm=float(np.linalg.norm(go)),
            gradient_split_relative_error=relative(np.linalg.norm(gp+go-recomputed_g[:width]),
                                                   np.linalg.norm(recomputed_g[:width]))))
    return rows


def run_batch(root, offset, steps=STEPS):
    started = time.monotonic()
    directory = Path(root)/ARCHIVE
    manifest_file = directory/'manifest.json'
    input_file = directory/'inputs.npz'
    manifest = json.loads(manifest_file.read_text())
    assert manifest['kernel_sha256'] == KERNEL_SHA256
    with np.load(input_file) as z:
        x, yy = z['x'], z['y']
    assert x.shape == (1024,)
    cases = manifest['cases'][offset:offset+16]
    assert len(cases) == 16
    assert all((c['width'], c['seed'], c['initialization'], c['optimizer']) ==
               (196, 0, 'default', 'adam') for c in cases)
    files = [manifest_file, input_file]
    rows = []
    with threadpool_limits(limits=1):
        for step in steps:
            checkpoint = directory/f'batch_{offset:04d}'/f'step_{step:07d}.npz'
            files.append(checkpoint)
            with np.load(checkpoint) as z:
                np.testing.assert_array_equal(z['state_count'], step)
                assert np.all(z['state_failed'] < 0)
                for i, case in enumerate(cases):
                    state = [z['state_'+key][i] for key in ('p', 'g', 'm', 'v', 'count')]
                    sample = probe(*state, case, x, yy[case['target_index']], manifest)
                    np.testing.assert_allclose(sample[0]['training_mse'], 2*z['state_loss'][i],
                                               rtol=1e-8, atol=1e-20)
                    rows.extend(sample)
    return dict(rows=rows, offset=offset, seconds=time.monotonic()-started,
        source_files=[dict(path=str(f.relative_to(root)), sha256=hashlib.sha256(f.read_bytes()).hexdigest())
                      for f in files],
        software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      longdouble_bits=np.finfo(np.longdouble).nmant),
        machine=platform.machine(), processor=platform.processor())


def validate(local_root):
    """Independent autodiff/update and reduced-objective derivative checks."""
    import torch
    torch.set_num_threads(1)
    root = Path(local_root)
    manifest = json.loads((root/'adam/manifest.json').read_text())
    with np.load(root/'gd/inputs.npz') as z:
        x, yy = z['x'], z['y']
    checks = []
    with np.load(root/'adam/batch_0000/step_0200000.npz') as z:
        for i in (0, 3, 11):
            p, g, m, v = [z['state_'+key][i].copy() for key in ('p', 'g', 'm', 'v')]
            count = int(z['state_count'][i])
            case = manifest['cases'][i]
            y = yy[case['target_index']]
            t = torch.tensor(p, dtype=torch.float64, requires_grad=True)
            tx, ty = torch.tensor(x), torch.tensor(y)
            gamma, bias, a = t[:-1].reshape(3, -1)
            loss = .5*torch.mean((torch.tanh(tx[:, None]*gamma+bias)@a+t[-1]-ty)**2)
            loss.backward()
            _, _, analytic = fields(p, x, y)
            np.testing.assert_allclose(analytic, t.grad.numpy(), rtol=1e-7, atol=5e-12)
            np.testing.assert_allclose(analytic, g, rtol=1e-7, atol=5e-12)
            optimizer = torch.optim.Adam([t], lr=case['eta'], betas=(.9, .999), eps=1e-8,
                                         foreach=False, fused=False)
            optimizer.state[t] = dict(step=torch.tensor(float(count), dtype=torch.float64),
                                      exp_avg=torch.tensor(m), exp_avg_sq=torch.tensor(v))
            t.grad = torch.tensor(g)
            optimizer.step()
            direction, _ = adam_direction(g, m, v, count, manifest)
            np.testing.assert_allclose(t.detach().numpy(), p-case['eta']*direction, rtol=0, atol=5e-14)
            checks.append(dict(target=case['target'], eta=case['eta'],
                gradient_max_abs_error=float(np.max(np.abs(analytic-g))),
                adam_step_max_abs_error=float(np.max(np.abs(t.detach().numpy()-(p-case['eta']*direction))))))
    # Well-conditioned three-feature example: the refitted gradient must
    # equal the derivative of the fully minimized readout objective.
    x = np.linspace(-1, 1, 81)
    y = np.cos(3*x)+.1*x
    p = np.r_[[1.2, 2.1], [-.4, .7], [0., 0.], 0.]
    def reduced(q):
        phi, _, _ = fields(q, x, y)
        a = np.linalg.lstsq(phi, y, rcond=None)[0]
        r = phi@a-y
        return .5*np.mean(r*r), slope_gradient(phi[:, :-1], x, a[:-1], r)
    loss, gradient = reduced(p)
    finite_difference = []
    for j in range(2):
        h = 1e-5
        plus, minus = p.copy(), p.copy()
        plus[j] += h
        minus[j] -= h
        finite_difference.append((reduced(plus)[0]-reduced(minus)[0])/(2*h))
    np.testing.assert_allclose(gradient, finite_difference, rtol=1e-7, atol=1e-10)
    return dict(passed=True, archived_checks=checks,
        reduced_objective_gradient=gradient.tolist(), finite_difference=finite_difference,
        torch_version=torch.__version__, gradient_check_rtol=1e-7, gradient_check_atol=5e-12,
        adam_parameter_check_atol=5e-14)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.validate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
