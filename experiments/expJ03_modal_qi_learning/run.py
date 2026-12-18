"""Learn modal amplitudes from samples without a training linear-system solve.

The mode bank uses the existing corrected QI--Radon encoder. Training uses
analytic input modes, a checked proxy for their accurately encoded neural
representations. Validation uses the actual neural mode functions.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import time
import warnings

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.special import dawsn, roots_legendre
from scipy.stats import ncx2, qmc

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
SOURCE = ROOT/'formalization/QIRadon/empirical/construction.py'
spec = importlib.util.spec_from_file_location('construction', SOURCE)
construction = importlib.util.module_from_spec(spec)
spec.loader.exec_module(construction)
SCHEMES = ['iid', 'sobol', 'polar_midpoint', 'polar_gauss']
TARGET_NAMES = ['Centered Gaussian', 'Off-grid Gaussian', 'Signed three peaks']


def basis_centers():
    t = np.arange(-9, 10)
    xx, yy = np.meshgrid(t, t)
    centers = .1*np.column_stack((xx.ravel(), yy.ravel()))
    centers = centers[np.sum(centers**2, axis=1) <= .9**2+1e-14]
    order = [int(np.argmin(np.sum(centers**2, axis=1)))]
    distance = np.sum((centers-centers[order[0]])**2, axis=1)
    for _ in range(1, len(centers)):
        j = int(np.argmax(distance))
        order.append(j)
        distance = np.minimum(distance, np.sum((centers-centers[j])**2, axis=1))
    return centers[order]


def gaussian_values(x, centers, precision=100.):
    return np.exp(-precision*np.sum((x[:, None, :]-centers[None, :, :])**2, axis=-1))


def gaussian_gram(left, right, precision=100.):
    d2 = np.sum((left[:, None]-right[None, :])**2, axis=-1)
    midpoint = (left[:, None]+right[None, :])/2
    return (np.exp(-precision*d2/2)/(2*precision)
            * ncx2.cdf(4*precision, 2, 4*precision*np.sum(midpoint**2, axis=-1)))


def targets(x, precision=100.):
    centers = np.array([[0., 0.], [.23, -.17], [-.4, -.2], [.3, .2], [.1, -.4]])
    g = gaussian_values(x, centers, precision)
    return np.column_stack((g[:, 0], g[:, 1], g[:, 2]-.8*g[:, 3]+.5*g[:, 4]))


def polar_points(radial, angular, gauss):
    if gauss:
        t, w = roots_legendre(radial)
        s, weights = (t+1)/2, w/2
    else:
        s = (np.arange(radial)+.5)/radial
        weights = np.full(radial, 1/radial)
    angle = 2*np.pi*(np.arange(angular)+.5)/angular
    x = (np.sqrt(s)[:, None, None]*np.column_stack((np.cos(angle), np.sin(angle)))[None]).reshape(-1, 2)
    return x, np.repeat(weights/angular, angular)


def sample_points(scheme, count, shape, seed):
    if scheme.startswith('polar_'):
        assert np.prod(shape) == count
        return polar_points(*shape, gauss=scheme=='polar_gauss')
    if scheme=='iid':
        unit = np.random.default_rng(seed).random((count, 2))
    elif scheme=='sobol':
        # Power-of-two draw followed by truncation, with exact requested count.
        unit = qmc.Sobol(2, scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(count))))[:count]
    else:
        raise ValueError(scheme)
    radius, angle = np.sqrt(unit[:, 0]), 2*np.pi*unit[:, 1]
    return radius[:, None]*np.column_stack((np.cos(angle), np.sin(angle))), np.full(count, 1/count)


def build_bank(config, out):
    cache = out/'mode_bank.npz'
    if cache.exists():
        return dict(np.load(cache))
    centers = basis_centers()
    q, n, lam, precision = (config[k] for k in ['directions', 'scalar_intervals', 'lambda', 'gaussian_precision'])
    theta, alpha = construction.sphere_rule(2, q)
    geo = construction.geometry(n, lam=lam)
    count = len(centers)
    C = np.empty((1+len(theta)*len(geo['centers']), count))
    anchor = np.zeros(count)
    for lo in range(0, q, 8):
        th = theta[lo:lo+8]
        shift = th@centers.T
        def profile(z):
            z = np.asarray(z)
            t = np.sqrt(precision)*(z[..., None, None]-shift)
            values = 1-2*t*dawsn(t)
            return values.reshape(z.shape+(-1,))
        weights, _ = construction.encode(profile, n, lam=lam)
        weights = weights.reshape(len(geo['centers']), len(th), count)*alpha[None, lo:lo+8, None]
        C[1+lo*len(geo['centers']):1+(lo+len(th))*len(geo['centers'])] = weights.transpose(1, 0, 2).reshape(-1, count)
        anchor += np.einsum('c,cmf->f', np.tanh(-geo['gamma']*geo['centers']), weights)
        print(f'Encoder directions {lo+len(th)}/{q}', flush=True)
    C[0] = np.exp(-precision*np.sum(centers**2, axis=1))-anchor
    H = gaussian_gram(centers, centers, precision)
    # Use weighted QR, not an eigendecomposition of the Gram matrix, to avoid
    # squaring the input basis condition number during orthonormalization.
    bx, bq = polar_points(config['basis_quadrature_radial'],config['basis_quadrature_angular'],True)
    basis = np.sqrt(bq[:,None])*gaussian_values(bx,centers,precision)
    triangular = qr(basis,mode='r',overwrite_a=True,check_finite=False)[0][:count].copy()
    del basis
    print('Computing thin SVD', C.shape, flush=True)
    B = solve_triangular(triangular.T,C.T,lower=True,check_finite=False).T
    U, singular, Vh = np.linalg.svd(B, full_matrices=False)
    modes = solve_triangular(triangular,Vh.T,check_finite=False)
    # b_i = sigma_i u_i: each column is an encoded input singular mode.
    readouts = U*singular
    reconstruction_error = np.linalg.norm(B-readouts@Vh)/np.linalg.norm(B)
    assert reconstruction_error<1e-12
    bank = dict(centers=centers, theta=theta, neuron_centers=geo['centers'],
                gamma=geo['gamma'], singular_values=singular,
                input_mode_coefficients=modes, readout_modes=readouts,
                input_gram=H, coefficient_columns=C,
                svd_relative_residual=reconstruction_error)
    np.savez_compressed(cache, **bank)
    print('Saved mode bank', singular[[0,-1]], flush=True)
    return bank


def mode_values(x, bank, precision=100.):
    return gaussian_values(x, bank['centers'], precision)@bank['input_mode_coefficients']


def network_modes(x, bank):
    result = np.empty((len(x), len(bank['singular_values'])))
    for lo in range(0, len(x), 128):
        z = bank['gamma']*((x[lo:lo+128]@bank['theta'].T)[:, :, None]-bank['neuron_centers'])
        phi = np.tanh(z).reshape(len(z), -1)
        result[lo:lo+len(z)] = phi@bank['readout_modes'][1:] + bank['readout_modes'][0]
        if lo%2048==0:
            print(f'Neural validation {lo}/{len(x)}', flush=True)
    return result


def build_validation(config, bank, out):
    cache = out/'validation.npz'
    if cache.exists():
        return dict(np.load(cache))
    x, q = polar_points(config['validation_radial'], config['validation_angular'], True)
    Y = targets(x, config['gaussian_precision'])
    analytic = mode_values(x, bank, config['gaussian_precision'])
    neural = network_modes(x, bank)
    # A QR factor makes thousands of validation norms cheap without subtracting
    # nearly equal quadratic energies (which would lose accuracy near 1e-8).
    augmented = np.sqrt(q[:, None])*np.column_stack((neural, Y))
    R = qr(augmented, mode='r', overwrite_a=True, check_finite=False)[0][:augmented.shape[1]]
    norm = np.sqrt(np.sum(q[:, None]*Y**2, axis=0))
    mode_errors = np.sqrt(np.sum(q[:, None]*(neural-analytic)**2, axis=0))
    # Offline reference only: exact basis coordinates for the two controls,
    # and analytic L2 projection for the off-grid target. These coefficients
    # never enter either sample-based training procedure.
    beta = np.zeros((len(bank['centers']),3))
    for target,p0,amplitude in [(0,[0,0],1),(2,[-.4,-.2],1),(2,[.3,.2],-.8),(2,[.1,-.4],.5)]:
        j = np.argmin(np.sum((bank['centers']-p0)**2,axis=1))
        assert np.linalg.norm(bank['centers'][j]-p0)<1e-14
        beta[j,target] += amplitude
    cross = gaussian_gram(bank['centers'],np.array([[.23,-.17]]),config['gaussian_precision'])[:,0]
    beta[:,1] = np.linalg.solve(bank['input_gram'],cross)
    oracle = np.linalg.solve(bank['input_mode_coefficients'],beta)
    basis_floor = np.sqrt(np.sum(q[:, None]*(analytic@oracle-Y)**2, axis=0))/norm
    basis_floor[[0,2]] = 0.  # Exactly in the span by construction.
    neural_oracle = np.sqrt(np.sum(q[:, None]*(neural@oracle-Y)**2, axis=0))/norm
    result = dict(x=x, q=q, targets=Y, neural_modes=neural, qr_factor=R,
                  target_norms=norm, mode_representation_errors=mode_errors,
                  basis_floor=basis_floor, oracle_amplitudes=oracle,
                  neural_oracle_error=neural_oracle,
                  input_mode_orthogonality_error=np.linalg.norm(analytic.T@(q[:,None]*analytic)-np.eye(analytic.shape[1]),2))
    np.savez_compressed(cache, **result)
    print('Validation: max modal neural error', mode_errors.max(), 'basis floor',basis_floor,
          'oracle network', neural_oracle, flush=True)
    return result


def direct_paths(V, Y, q):
    amplitude = V.T@(q[:, None]*Y)
    k, functions = amplitude.shape
    paths = np.zeros((k, k, functions))
    for end in range(k):
        paths[end,:end+1] = amplitude[:end+1]
    return paths


def residual_paths(V, Y, q, sweeps=10):
    """Scalar coordinate updates in decreasing-singular-value order.

    G and rhs contain weighted sample sums only. No system is solved.
    Each prefix warm-starts from the preceding prefix, then uses `sweeps`
    cyclic passes over the retained modes.
    """
    G = V.T@(q[:, None]*V)
    rhs = V.T@(q[:, None]*Y)
    k, functions = rhs.shape
    coefficients = np.zeros_like(rhs)
    correlations = rhs.copy()
    paths = np.zeros((k, k, functions))
    diagonal = np.diag(G)
    assert np.all(diagonal>0)
    for end in range(k):
        for _ in range(sweeps):
            for j in range(end+1):
                delta = correlations[j]/diagonal[j]
                coefficients[j] += delta
                correlations -= G[:, j, None]*delta[None, :]
        # Recompute to avoid accumulating roundoff in the rank-one updates.
        correlations = rhs-G@coefficients
        paths[end] = coefficients
    return paths


def validation_errors(paths, val):
    steps, modes, functions = paths.shape
    R = val['qr_factor']
    result = np.empty((steps, functions))
    for j in range(functions):
        residual = R[:, modes+j, None]-R[:, :modes]@paths[:,:,j].T
        result[:,j] = np.linalg.norm(residual,axis=0)/val['target_norms'][j]
    return result


def run(config, out):
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    config_file = out/'config.json'
    if config_file.exists():
        assert json.loads(config_file.read_text()) == config, 'Existing run has different configuration'
    else:
        config_file.write_text(json.dumps(config,indent=2)+'\n')
    bank = build_bank(config, out)
    val = build_validation(config, bank, out)
    records = []
    for scheme in config['schemes']:
        seeds = config['random_seeds'] if scheme in ('iid','sobol') else [0]
        for count, shape in zip(config['sample_sizes'],config['polar_shapes']):
            for seed in seeds:
                run_file = out/f'{scheme}_n{count}_seed{seed}.npz'
                if run_file.exists():
                    result = dict(np.load(run_file))
                else:
                    x, q = sample_points(scheme,count,shape,seed)
                    Y = targets(x, config['gaussian_precision'])
                    V = mode_values(x, bank, config['gaussian_precision'])
                    direct = direct_paths(V,Y,q)
                    residual = residual_paths(V,Y,q,config['residual_sweeps_per_prefix'])
                    direct_error = validation_errors(direct,val)
                    residual_error = validation_errors(residual,val)
                    # Check final QR-based errors against explicit neural residuals.
                    for path, error in [(direct,direct_error),(residual,residual_error)]:
                        actual = val['neural_modes']@path[-1]-val['targets']
                        explicit = np.sqrt(np.sum(val['q'][:,None]*actual**2,axis=0))/val['target_norms']
                        assert np.max(np.abs(explicit-error[-1]))<5e-13
                    result = dict(direct_error=direct_error,residual_error=residual_error,
                                  direct_amplitudes=direct,residual_amplitudes=residual,
                                  direct_final_train_error=np.linalg.norm(np.sqrt(q[:,None])*(V@direct[-1]-Y),axis=0)/np.linalg.norm(np.sqrt(q[:,None])*Y,axis=0),
                                  residual_final_train_error=np.linalg.norm(np.sqrt(q[:,None])*(V@residual[-1]-Y),axis=0)/np.linalg.norm(np.sqrt(q[:,None])*Y,axis=0))
                    np.savez_compressed(run_file,**result)
                print(scheme,count,seed,'direct',result['direct_error'][-1],
                      'residual',result['residual_error'][-1],flush=True)
                records.append(dict(scheme=scheme,samples=count,seed=seed,
                                    direct_final=result['direct_error'][-1].tolist(),
                                    residual_final=result['residual_error'][-1].tolist()))
    report = dict(target_names=TARGET_NAMES, records=records,
                  mode_count=len(bank['singular_values']),neurons=len(bank['readout_modes'])-1,
                  singular_value_range=bank['singular_values'][[0,-1]].tolist(),
                  max_mode_representation_error=float(val['mode_representation_errors'].max()),
                  basis_floor=val['basis_floor'].tolist(),
                  neural_oracle_error=val['neural_oracle_error'].tolist(),
                  validation_points=len(val['x']),
                  source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  elapsed_seconds=time.time()-started,
                  training='Analytic input modes; exact weighted modal sums and scalar coordinate updates, no least-squares solve.',
                  validation='Actual neural mode functions on an independent polar Gauss grid; stable QR residual norm, checked explicitly at each final prefix.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='sampling_v2')
    args=parser.parse_args()
    config=json.loads((HERE/'config.json').read_text())
    run(config,ROOT/'results/checkpoint_J_dimension_reduction/expJ03_modal_qi_learning'/args.name)
