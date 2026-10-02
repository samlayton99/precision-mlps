"""Physical-coordinate update specification and CPU audit; no remote launcher.

Writes numerical evidence and a proposed run matrix, never report prose.
docs/fixed_center_physical_training.md defines the scientific protocol.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import core

WIDTH = 512
N = 467
HORIZON = 320_000
WINDOW = 20_000
EPSILON = 1e-8
GRIDS = {
    "gd": {"readout": (1e-5, 1e-4, 1e-3),
           "slope": (1e-2, 1., 1e2, 1e4),
           "shared": (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)},
    "adam": {"readout": (1e-6, 1e-5, 1e-4),
             "slope": (1e-2, 1e-1, 1., 10.),
             "shared": (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)},
}


def setup(seed):
    g = core.geometry(N)
    assert g.width == WIDTH
    c, gamma = core.initial_physical(g, seed, "envelope")
    params = {"c": jnp.asarray(c), "gamma": jnp.asarray(gamma)}
    x = jnp.linspace(-1., 1., 16 * N + 1)
    return g, params, x, core.target(x, "sine")


def prediction(params, x, centers):
    return params["c"][0] + core.tanh(
        (x[:, None] - centers) * params["gamma"]) @ params["c"][1:]


def loss(params, x, y, centers):
    return .5 * jnp.mean((prediction(params, x, centers) - y)**2)


def gradient_input(params, x, y, centers, policy="ordinary"):
    """s is evaluated directly, including at c=0; bias is the first c entry."""
    distances = x[:, None] - centers
    z = distances * params["gamma"]
    features = core.tanh(z)
    residual = params["c"][0] + features @ params["c"][1:] - y
    gc = jnp.concatenate((jnp.mean(residual)[None], features.T @ residual / x.size))
    signal = jnp.sum(residual[:, None] * distances * core.sech_squared(z), axis=0) / x.size
    if policy == "ordinary":
        factor = params["c"][1:]
    elif policy == "direct_sign":
        factor = jnp.sign(params["c"][1:])
    else:
        raise ValueError(policy)
    return {"c": gc, "gamma": factor * signal}


def transformation(optimizer):
    if optimizer == "gd":
        return optax.sgd(1.)
    if optimizer == "adam":
        return optax.adam(1., b1=.9, b2=.999, eps=EPSILON, eps_root=0.)
    raise ValueError(optimizer)


def make_step(optimizer, policy):
    tx = transformation(optimizer)

    @jax.jit
    def step(params, state, x, y, centers, readout_rate, slope_rate):
        gradient = gradient_input(params, x, y, centers, policy)
        direction, state = tx.update(gradient, state, params)
        new = {"c": params["c"] + readout_rate * direction["c"],
               "gamma": params["gamma"] + slope_rate * direction["gamma"]}
        return new, state

    return step


def run_matrix():
    rows = []
    for optimizer, grid in GRIDS.items():
        pairs = set(itertools.product(grid["readout"], grid["slope"]))
        pairs.update((rate, rate) for rate in grid["shared"])
        for policy, (rc, rg), seed in itertools.product(
                ("ordinary", "direct_sign"), sorted(pairs), (0, 1)):
            rows.append(dict(
                run_id=f"{optimizer}_{policy}_c{rc:g}_g{rg:g}_s{seed}",
                stage="coarse_selection", optimizer=optimizer, policy=policy,
                seed=seed, width=WIDTH, n=N, samples=16*N+1,
                initialization="envelope", start_update=0, end_update=HORIZON,
                rate_c=rc, rate_bias=rc, rate_gamma=rg,
                eligible_shared=(policy == "ordinary" and rc == rg),
                eligible_separate=True, train_mode="full_batch",
                schedule="constant", dtype="float64"))
    return rows


def tail_score(losses):
    """Input MSE has shape (selection seeds, 320000 post-update measurements)."""
    values = np.asarray(losses)
    if values.shape != (2, HORIZON):
        raise ValueError(f"Incomplete selection histories: {values.shape}")
    if not np.all(np.isfinite(values)):
        return float("inf")
    return float(np.mean(values[:, -WINDOW:]))


def digest(params):
    payload = b"".join(np.asarray(params[k], dtype="<f8").tobytes() for k in ("c", "gamma"))
    return hashlib.sha256(payload).hexdigest()


def relative_error(left, right):
    return float(np.linalg.norm(np.asarray(left)-np.asarray(right)) /
                 max(np.linalg.norm(np.asarray(right)), 1e-300))


def audit():
    if any(device.platform != "cpu" for device in jax.devices()):
        raise RuntimeError("This preparation audit is CPU-only; use JAX_PLATFORMS=cpu")
    starts, gradients = [], []
    for seed in range(5):
        g, params, x, y = setup(seed)
        repeated = setup(seed)[1]
        assert digest(params) == digest(repeated)
        c, gamma = np.asarray(params["c"]), np.asarray(params["gamma"])
        np.testing.assert_array_equal(np.abs(c[1:]), g.alpha[1:])
        assert c[0] == 0 and np.all(gamma >= 0)
        starts.append(dict(seed=seed, sha256=digest(params),
            core_readout_rms=float(np.sqrt(np.mean(c[1:][g.core]**2))),
            halo_readout_rms=float(np.sqrt(np.mean(c[1:][~g.core]**2))),
            whole_readout_rms=float(np.sqrt(np.mean(c[1:]**2))),
            slope_rms=float(np.sqrt(np.mean(gamma**2))),
            bandwidth_rms=float(g.h*np.sqrt(np.mean(gamma**2))),
            initial_mse=float(2*loss(params, x, y, g.centers))))
        if seed < 2:
            actual = gradient_input(params, x, y, g.centers)
            reference = jax.grad(loss)(params, x, y, g.centers)
            errors = {k: relative_error(actual[k], reference[k]) for k in params}
            for key in params:
                np.testing.assert_allclose(actual[key], reference[key], rtol=2e-11, atol=2e-13)
            gradients.append(dict(seed=seed, relative_errors=errors))

    g, params, x, y = setup(0)
    centers = jnp.asarray(g.centers)
    full_features = np.column_stack((np.ones(x.size),
        np.asarray(core.tanh((x[:, None]-centers)*params["gamma"]))))
    top = float(np.linalg.eigvalsh(full_features.T @ full_features / x.size)[-1])

    # Independent scalar-moment reference across multiple changing gradient inputs.
    update_checks = []
    for optimizer, policy in itertools.product(GRIDS, ("ordinary", "direct_sign")):
        step = make_step(optimizer, policy)
        current = params
        state = transformation(optimizer).init(current)
        first = {key: np.zeros_like(value) for key, value in params.items()}
        second = {key: np.zeros_like(value) for key, value in params.items()}
        maximum_error = 0.
        for age in range(1, 4):
            inp = gradient_input(current, x, y, centers, policy)
            expected = {}
            for key, rate in (("c", 1e-4), ("gamma", .1)):
                grad = np.asarray(inp[key])
                if optimizer == "adam":
                    first[key] = .9*first[key] + .1*grad
                    second[key] = .999*second[key] + .001*grad**2
                    direction = (first[key]/(1-.9**age)) / (
                        np.sqrt(second[key]/(1-.999**age)) + EPSILON)
                else:
                    direction = grad
                expected[key] = np.asarray(current[key]) - rate*direction
            current, state = step(current, state, x, y, centers, 1e-4, .1)
            for key in params:
                np.testing.assert_allclose(current[key], expected[key], rtol=2e-12, atol=2e-14)
                maximum_error = max(maximum_error, float(np.max(np.abs(current[key]-expected[key]))))
        np.testing.assert_array_equal(centers, g.centers)
        update_checks.append(dict(optimizer=optimizer, policy=policy,
            steps=3, max_absolute_state_error=maximum_error))

    # Local kernel timing is reported only as CPU timing, never as GPU throughput.
    step = make_step("gd", "ordinary")
    state = transformation("gd").init(params)
    jax.block_until_ready(step(params, state, x, y, centers, 1e-4, .1))
    begin = time.perf_counter()
    for _ in range(5):
        jax.block_until_ready(step(params, state, x, y, centers, 1e-4, .1))
    seconds = (time.perf_counter()-begin)/5
    return dict(status="passed", execution="local_CPU_verification_only",
        width=WIDTH, n=N, radius=g.radius, h=g.h, core_neurons=int(g.core.sum()),
        halo_neurons=int((~g.core).sum()), samples=x.size, dtype=str(params["c"].dtype),
        versions=dict(python=platform.python_version(), jax=jax.__version__,
                      optax=optax.__version__, numpy=np.__version__),
        initialization=starts, gradients=gradients, updates=update_checks,
        initial_readout_hessian_largest_eigenvalue=top,
        initial_frozen_readout_gd_stability_limit=2/top,
        readout_gd_sufficient_limit_all_slopes=2/(WIDTH+1),
        cpu_seconds_per_single_case_step=seconds,
        paid_training_launched=False)


def cost_scenarios(rows):
    # Sensitivity analysis, not observed GPU throughput or a performance forecast.
    base = len(rows)
    refinement_max = 4*8*2 + 2*2*2
    confirmation_max = 6*3
    total = base + refinement_max + confirmation_max
    gpu_second_price = .001097
    cpu_second_price = 2*.0000131
    memory_second_price = 16*.00000222
    result = []
    for throughput in (1000, 3000, 10000):
        compute_hours = total*HORIZON/throughput/3600
        allocated_hours = 1.2*compute_hours
        result.append(dict(assumed_aggregate_case_updates_per_gpu_second=throughput,
            gpu_hours_with_20_percent_overhead=allocated_hours,
            ideal_two_gpu_wall_hours=allocated_hours/2,
            gpu_cpu_memory_usd=allocated_hours*3600*(gpu_second_price+cpu_second_price+memory_second_price)))
    return dict(status="unmeasured_throughput_scenarios", gpu="H100",
        pricing_url="https://modal.com/pricing", pricing_checked="2026-10-02",
        gpu_usd_per_second=gpu_second_price, cpu_cores=2, memory_gib=16,
        coarse_runs=base, refinement_additional_runs_max=refinement_max,
        confirmation_runs_max=confirmation_max, total_runs_max=total,
        case_updates_max=total*HORIZON, boundary_expansion_included=False,
        startup_benchmark_included=False, scenarios=result)


def initial_step_scales(rows):
    inputs = {}
    for seed in (0, 1):
        g, params, x, y = setup(seed)
        for policy in ("ordinary", "direct_sign"):
            inputs[seed, policy] = params, gradient_input(params, x, y, g.centers, policy)
    result = []
    for row in rows:
        params, grad = inputs[row["seed"], row["policy"]]
        direction = {k: np.asarray(v) for k, v in grad.items()}
        if row["optimizer"] == "adam":
            direction = {k: v/(np.abs(v)+EPSILON) for k, v in direction.items()}
        dc = -row["rate_c"] * direction["c"]
        dg = -row["rate_gamma"] * direction["gamma"]
        core_rms = float(np.sqrt(np.mean(dc[1:][g.core]**2)))
        gamma_rms = float(np.sqrt(np.mean(dg[g.core]**2)))
        result.append(dict(run_id=row["run_id"], seed=row["seed"],
            delta_core_c_rms=core_rms, delta_halo_c_rms=float(np.sqrt(np.mean(dc[1:][~g.core]**2))),
            delta_bias=float(dc[0]), delta_core_gamma_rms=gamma_rms,
            delta_core_lambda_rms=g.h*gamma_rms,
            delta_core_c_over_initial_rms=core_rms/g.ordinary_alpha,
            delta_core_gamma_over_initial_rms=gamma_rms/float(np.sqrt(np.mean(np.asarray(params["gamma"])[g.core]**2)))))
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    rows = run_matrix()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("verification.json", result), ("cost_scenarios.json", cost_scenarios(rows))):
        (args.output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    write_csv(args.output/"run_matrix.csv", rows)
    write_csv(args.output/"initial_step_scales.csv", initial_step_scales(rows))
    g = core.geometry(N)
    geometry = [dict(neuron=j, center=t, reference_magnitude=g.alpha[j+1],
                    group="core" if g.core[j] else "corrected_halo" if g.corrected_halo[j] else "halo")
                for j, t in enumerate(g.centers)]
    write_csv(args.output/"geometry.csv", geometry)
    print(json.dumps(dict(status=result["status"], coarse_runs=len(rows), output=str(args.output))))


if __name__ == "__main__":
    main()
