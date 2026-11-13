"""FP64 theorem dictionary and reference scaling, with a full dense SVD.

This measures numerical accuracy on the campaign grids; it does not certify
the theorem's sampling, backward-error, or recovery-budget inequalities.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import svd
from threadpoolctl import threadpool_limits

from experiments.expC10_scaled_readout_comparison.run import envelopes
from .campaign_references import evaluate, provenance
from .campaign_study import TARGETS, WIDTHS
from .run import HARD_TARGETS, digest_arrays, predict, target, write_json
from .stable_pairs import make_pairing

RCOND = 2.**-53
BANDWIDTHS = (.15, .175, .2, .225, .25, .275, .3, .35, .4, .5, .75, 1.)
DELTAS = dict(sine=.25, sine_mixture=.25, runge=.19)
DELTAS.update(dict.fromkeys(HARD_TARGETS, .25))


def geometry(width):
    """Count halo neurons in the plotted width; a_H=1 as in the note."""
    n = max(n for n in range(1, width) if n + 2*math.ceil(math.sqrt(n)) + 1 <= width)
    radius = math.ceil(math.sqrt(n))
    centers = -1 + (2/n)*np.arange(-radius, n+radius+1, dtype=np.float64)
    return n, radius, centers


def scaled_svd(matrix, labels, scales):
    """All min(M,n) singular triplets, retaining sigma > 2^-53 sigma_max.

    Economy-sized U avoids an unused M-by-M completion; this is a full-spectrum
    LAPACK SVD, not a randomized or partial decomposition. Everything is FP64.
    """
    matrix, labels, scales = (np.asarray(a, dtype=np.float64) for a in (matrix, labels, scales))
    normalizer = np.sqrt(matrix.shape[0])
    f = matrix*scales/normalizer
    u, singular, vt = svd(f, full_matrices=False, lapack_driver="gesvd")
    return apply_svd((u, singular, vt, normalizer), labels, scales)


def apply_svd(factors, labels, scales):
    """Apply shared FP64 factors to one target, preserving vector arithmetic."""
    u, singular, vt, normalizer = factors
    labels, scales = np.asarray(labels, dtype=np.float64), np.asarray(scales, dtype=np.float64)
    keep = singular > RCOND*singular[0]
    native = vt[keep].T @ ((u[:, keep].T @ (labels/normalizer))/singular[keep])
    coefficients = scales*native
    return coefficients, native, singular, int(keep.sum())


@jax.jit
def features(slopes, biases, x):
    return jnp.column_stack((jnp.ones_like(x), jnp.tanh(x[:, None]*slopes+biases)))


@jax.jit
def relative_error(p, x, y):
    return jnp.linalg.norm(predict(p, x)-y)/jnp.linalg.norm(y)


def construct(name, width, bandwidth, x, y, *, factor_cache=None):
    n, radius, centers = geometry(width)
    alpha = envelopes(n, radius, bandwidth, DELTAS[name])
    info = dict(target=name, width=len(centers), requested_width=width, N=n, halo=radius,
                bandwidth=bandwidth, delta=DELTAS[name], samples=len(x))
    if alpha is None:
        return None, dict(info, status="invalid_envelope_pole_distance")
    assert len(centers) == width
    gamma = bandwidth*n/2
    slopes = np.full(width, gamma, dtype=np.float64)
    biases = -gamma*centers
    scales = np.sqrt(alpha)
    if factor_cache is None:
        matrix = np.asarray(features(slopes, biases, x))
        coefficients, native, singular, rank = scaled_svd(matrix, np.asarray(y), scales)
    else:
        key = digest_arrays(slopes, biases, scales, np.asarray(x))
        if key not in factor_cache:
            matrix = np.asarray(features(slopes, biases, x))
            normalizer = np.sqrt(matrix.shape[0])
            u, singular, vt = svd(matrix*scales/normalizer, full_matrices=False, lapack_driver="gesvd")
            factor_cache[key] = (u, singular, vt, normalizer)
        coefficients, native, singular, rank = apply_svd(factor_cache[key], y, scales)
    p = np.r_[slopes, biases, coefficients[1:], coefficients[0]]
    assert p.dtype == np.float64 and np.isfinite(p).all()
    saved = dict(parameters=p, centers=centers, scales=scales, alpha=alpha,
                 native_coefficients=native, singular_values=singular)
    return saved, dict(info, status="complete", rank=rank, readout_dimension=width+1,
        singular_cutoff=float(RCOND*singular[0]), largest_singular_value=float(singular[0]),
        smallest_retained_singular_value=float(singular[rank-1]),
        coefficient_l1=float(np.abs(coefficients).sum()),
        scaled_coefficient_l2=float(np.linalg.norm(native)),
        required_extension=(radius+.5)*2/n,
        geometric_conditions=(bandwidth <= 1 and gamma*DELTAS[name] >= 4*np.pi
                              and bandwidth*radius >= 2*np.log(2) and n >= 16),
        full_certificate=False, parameter_hash=digest_arrays(p))


def run(output, widths=WIDTHS):
    jax.config.update("jax_enable_x64", True)
    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("Use one allocated GPU for the campaign's FP64 feature/evaluation arithmetic")
    output.mkdir(parents=True, exist_ok=True)
    candidates = []; selected = []
    x = jnp.linspace(-1., 1., 4096, dtype=jnp.float64)
    xv = -1+(jnp.arange(8192, dtype=jnp.float64)+.5)*2/8192
    with threadpool_limits(limits=2):
        for name in TARGETS:
            y, yv = target(name, x), target(name, xv)
            for width in widths:
                best = None
                for bandwidth in BANDWIDTHS:
                    start = time.monotonic()
                    saved, row = construct(name, width, bandwidth, x, y)
                    if saved is not None:
                        p = saved["parameters"]
                        row.update(train_l2re=float(relative_error(p, x, y)),
                                   validation_l2re=float(relative_error(p, xv, yv)))
                        filename = f"{name}-w{width}-lambda{bandwidth:g}.npz"
                        np.savez_compressed(output/filename, **saved)
                        row["model"] = filename
                        if best is None or row["validation_l2re"] < best["validation_l2re"]:
                            best = row.copy()
                    row["seconds"] = time.monotonic()-start
                    candidates.append(row)
                    print(json.dumps(row), flush=True)
                    write_json(output/"candidates.json", candidates)
                if best is None:
                    selected.append(dict(target=name, width=width,
                        status="invalid_envelope_pole_distance", selected=None))
                    write_json(output/"selected.json", selected)
                    continue
                # Selection is frozen before looking at the separate report grid.
                with np.load(output/best["model"]) as saved:
                    p = saved["parameters"]
                pairing = make_pairing(jnp.asarray(p), x)
                best.update(selected=evaluate(p, name, len(x), pairing))
                selected.append(best)
                write_json(output/"selected.json", selected)
                jax.clear_caches()
    source = provenance()
    root = Path(__file__).resolve().parents[2]
    for path in (Path(__file__), root/"experiments/expC10_scaled_readout_comparison/run.py",
                 root/"docs/appendix_notes/paper_v5_replacements/construction_appendix.tex"):
        source["files"][str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(output/"source.json", source)
    write_json(output/"protocol.json", dict(precision="float64", relative_svd_cutoff=RCOND, widths=widths,
        solver="scipy.linalg.svd gesvd; full singular spectrum", scaling="D_jj=sqrt(alpha_j)",
        halo="ceil(sqrt(N))", bandwidths=BANDWIDTHS, delta=DELTAS,
        selection="minimum standard validation L2RE across valid bandwidths",
        training="4096 uniform endpoint-inclusive samples",
        validation="8192 uniform midpoint samples", report="8192 uniform quarter-cell samples",
        certificate=False, certificate_limits=[
            "Measured implementation of the theorem dictionary and scaling, not a certified error bound.",
            "Shared 4096-point campaign training grid is not the theorem's N*s+1 core-cell grid.",
            "Some geometries do not satisfy the theorem's sufficient gamma*delta condition.",
            "The user-specified cutoff is not derived from the theorem's recovery budget."]))


def evaluate_pilot(root, verified, output):
    """Replay selected development models on the same report grid as the sweep."""
    jax.config.update("jax_enable_x64", True)
    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("Pilot replay requires one allocated GPU")
    winner = json.loads((root/"selection-finalists.json").read_text())["selected"][0]
    rows = json.loads(verified.read_text())
    rows = [r for r in rows if r["phase"] == "controls" or r["label"] == winner]
    assert len(rows) == 36 and len({(r["method"], r["target"], r["width"], r["seed"]) for r in rows}) == 36
    results = []
    for row in rows:
        with np.load(root/"development"/row["case"]/"best-validation.npz") as saved:
            p = saved["parameters"]
        assert digest_arrays(p) == row["selected_parameters_sha256"]
        x = jnp.linspace(-1., 1., row["samples"], dtype=jnp.float64)
        pairing = make_pairing(jnp.asarray(p), x)
        metrics = evaluate(p, row["target"], row["samples"], pairing)
        for key, value in row["metrics"].items():
            np.testing.assert_allclose(metrics[key], value, rtol=2e-5, atol=2e-14)
        results.append(dict(row, **metrics))
        write_json(output, results)
        print(row["case"], metrics["standard/report_l2re"], flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path)
    parser.add_argument("--pilot-verified", type=Path)
    args = parser.parse_args()
    if args.pilot_root:
        evaluate_pilot(args.pilot_root, args.pilot_verified, args.output)
    else:
        run(args.output)
