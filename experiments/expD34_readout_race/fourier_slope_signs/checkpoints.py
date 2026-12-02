"""Test the common-slope sign predictions on existing FP64 GD checkpoints."""
import json
from pathlib import Path

import numpy as np

from experiments.expD06_fixed_center_scales.core import target as fixed_target
from .probe import OUTPUT, probe, rms, sech2, write_rows
from .sine_followup import sine_followup, transfer_to_other_targets


RESULTS = Path("results/checkpoint_D_optimizers")
FIXED = RESULTS/"expD06_fixed_center_scales/stall_analysis"
JOINT = RESULTS/"expD34_readout_race/g4_gd_rms_seed0"
SINE_K = {"sine": 2, "sine32": 32, "sine64": 64}


def inspect(z, stretch, coefficients, y, saved_r, saved_force, *, cosine=None, spectrum=None):
    ones = np.ones(len(y))
    def features_at(t):
        return np.column_stack((np.tanh(z + t*stretch), ones))

    phi = features_at(0)
    archive_error = np.max(abs(phi @ coefficients-y-saved_r))
    np.testing.assert_allclose(archive_error, 0., atol=3e-11)
    tangent = np.column_stack((sech2(z)*stretch, np.zeros_like(y)))
    row = probe(phi, tangent, coefficients, y, features_at, sine_cos=cosine, spectrum=spectrum)
    np.testing.assert_allclose(row["measured_net"], saved_force, rtol=1e-10, atol=3e-12)
    row.update(archived_force=saved_force, residual_reconstruction_error=archive_error)
    if cosine is not None:
        assert row["null_amplitude"] < 1e-11
    return row


def fixed_centers():
    rows = []
    with np.load(FIXED/"construction.npz") as construction:
        centers, h = construction["centers"], float(construction["h"])
    x = np.linspace(-1, 1, 8193)
    y = fixed_target(x, "sine", np)
    for method, eta in (("unscaled", .01), ("scaled", .01), ("scaled", .1)):
        for seed in (0, 1):
            name = f"gd_{method}_{eta}_s{seed}"
            with np.load(FIXED/f"{name}_history.npz") as hist, np.load(FIXED/f"{name}_diagnostics.npz") as diag:
                steps, hist_steps = diag["step"], hist["step"]
                np.testing.assert_array_equal(steps, [0, 100, 1000, 20000, 80000, 160000, 320000])
                slopes, readouts = hist["gamma"], hist["c"]
                residuals, gradients = diag["residual_train"], diag["gradient_lambda"]
            for i, step in enumerate(steps[1:], start=1):
                j, = np.flatnonzero(hist_steps == step)
                gamma, a = slopes[j], readouts[j]
                z = (x[:, None]-centers)*gamma
                row = inspect(z, z, np.r_[a[1:], a[0]], y, residuals[i],
                              -(h*gamma) @ gradients[i], cosine=np.cos(2*np.pi*x))
                rows.append(dict(run_id=name, target="sine", method=method, eta=eta, seed=seed,
                                 step=step, direction="center_fixed", gamma_rms=rms(gamma), **row))
    assert len(rows) == 36
    write_rows(OUTPUT/"fixed_center_states.csv", rows)


def joint_parameters():
    rows = []
    sine_rows = []
    transfer_rows = []
    with np.load(JOINT/"inputs.npz") as data:
        x, targets = data["x"], data["y"]
    dx = x[1]-x[0]
    np.testing.assert_allclose(x, -1+(np.arange(1024)+.5)*dx, atol=0, rtol=0)
    modes = (2, 8, 32, 64)
    probe_sines = np.sqrt(2)*np.sin(np.pi*np.outer(modes, x))
    assignment = json.loads((JOINT/"assignment.json").read_text())
    manifest = json.loads((JOINT/"manifest.json").read_text())["runs"]
    seen = set()
    for task in assignment["tasks"]:
        folder = JOINT/"runs"/task["task_id"]
        batch = json.loads((folder/"batch.json").read_text())
        assert task["role"] == batch["role"] == "scientific"
        cases = batch["cases"]
        assert [r["run_id"] for r in cases] == [manifest[i]["run_id"] for i in task["indices"]]
        for step in (30000, 200000, 400000):
            with np.load(folder/f"step_{step:07d}.npz") as state:
                np.testing.assert_array_equal(state["state__step"], step)
                assert state["state__alive"].all()
                params, grads, residuals = (state["state__"+k] for k in ("p", "g", "r"))
            for case, p, g, residual in zip(cases, params, grads, residuals, strict=True):
                key = case["run_id"], step
                assert key not in seen
                seen.add(key)
                gamma, bias, readout = p[:-1].reshape(3, -1)
                g_gamma, g_bias, _ = g[:-1].reshape(3, -1)
                gx = x[:, None]*gamma
                z = gx + bias
                y = targets[case["target_index"]]
                k = SINE_K.get(case["target"])
                cosine = None
                if k is not None:
                    wave = np.sin(k*np.pi*x)
                    np.testing.assert_allclose(y, wave/rms(wave), rtol=0, atol=2e-14)
                    cosine = np.cos(k*np.pi*x)
                raw_force = -gamma @ g_gamma
                for direction, stretch, force in (("bias_fixed", gx, raw_force),
                                                  ("center_fixed", z, raw_force - bias @ g_bias)):
                    row = inspect(z, stretch, np.r_[readout, p[-1]], y, residual, force,
                                  cosine=cosine, spectrum=(rms(gamma), dx))
                    meta = dict(run_id=case["run_id"], target=case["target"], seed=case["seed"],
                                eta=case["eta"], init=case["initialization_scale"], step=step,
                                direction=direction, gamma_rms=rms(gamma))
                    rows.append(dict(**meta, **row))
                    if k is not None:
                        extra = sine_followup(x, y, k, gamma, bias, readout, p[-1], direction)
                        np.testing.assert_allclose(extra["db"], row["amplitude_derivative"], atol=2e-13)
                        sine_rows.append(dict(**meta, **extra))
                    else:
                        extras = transfer_to_other_targets(x, probe_sines, z, stretch, gamma, bias,
                                                           readout, direction)
                        transfer_rows.extend(dict(**meta, mode=m, **v)
                                             for m, v in zip(modes, extras, strict=True))
        print(f"{task['task_id']} completed", flush=True)
    assert len(seen) == 864 and len(rows) == 1728
    assert {name for name, _ in seen} == {c["run_id"] for c in manifest}
    write_rows(OUTPUT/"joint_states.csv", rows)
    assert len(sine_rows) == 162
    write_rows(OUTPUT/"sine_endpoint_and_harmonic_checks.csv", sine_rows)
    assert len(transfer_rows) == 783*2*len(modes)
    write_rows(OUTPUT/"chord_transfer.csv", transfer_rows)


if __name__ == "__main__":
    fixed_centers()
    joint_parameters()
