"""Local Fourier tests on all 64 default-init trajectories in the archived Adam cohort."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.expD34_readout_race.adam_slope_force_probe import (
    ARCHIVE, KERNEL_SHA256, STEPS, adam_direction, fields,
)
from .adam_response import OUTPUT, Waveform, radial_motion
from .checkpoints import SINE_K
from .probe import rms, write_rows


ROOT = Path("output/diagnostics/adam_rms_curves")
MODES = (2, 8, 32, 64)


def torch_step(p, grad, m, v, count, eta, manifest):
    param = torch.tensor(p, requires_grad=True)
    opt = torch.optim.Adam([param], lr=eta, betas=(manifest["beta1"], manifest["beta2"]),
                           eps=manifest["epsilon"], foreach=False, fused=False)
    opt.state[param] = dict(step=torch.tensor(float(count), dtype=torch.float64),
                            exp_avg=torch.tensor(m), exp_avg_sq=torch.tensor(v))
    param.grad = torch.tensor(grad)
    opt.step()
    return param.detach().numpy()


def inspect(x, y, p, grad, m, v, step, case, manifest, saved_loss, next_1k):
    gamma, bias, readout = p[:-1].reshape(3, -1)
    gg, gb, _ = grad[:-1].reshape(3, -1)
    eta, target = case["eta"], case["target"]
    width = len(gamma)
    k = SINE_K.get(target)
    xx = np.r_[x, -1., 1.][:, None]
    gx = xx*gamma
    wave = Waveform(x, y, MODES, k, gx+bias, readout, p[-1])
    _, residual, recomputed = fields(p, x, y)
    np.testing.assert_allclose(grad, recomputed, rtol=1e-7, atol=5e-12)
    np.testing.assert_allclose(residual, wave.q[:-2]-y, atol=2e-13, rtol=0)
    np.testing.assert_allclose(np.mean(residual**2)/2, saved_loss, rtol=1e-8, atol=1e-20)

    applied, scaled_g = adam_direction(grad, m, v, int(step), manifest)
    delta = -eta*applied
    dg, db, da = delta[:-1].reshape(3, -1)
    following = torch_step(p, grad, m, v, step, eta, manifest)
    np.testing.assert_allclose(p+delta, following, rtol=0, atol=5e-14)
    motion = radial_motion(gamma, dg)
    meta = dict(target=target, eta=eta, seed=case["seed"], step=step, within_horizon=step<STEPS[-1])

    # Split radial motion conditional on the denominator actually used at this step.
    # The buffer contains the entire history before incorporating this gradient.
    b1, b2, eps = (manifest[key] for key in ("beta1", "beta2", "epsilon"))
    denom = np.sqrt((b2*v[:width]+.001*gg**2)/(1-b2**(int(step)+1))) + eps
    rate = eta/(1-b1**(int(step)+1))
    old = -rate*b1*(gamma @ (m[:width]/denom))
    current = -rate*.1*(gamma @ scaled_g[:width])
    np.testing.assert_allclose(old+current, motion["radial"], rtol=2e-10, atol=2e-16)
    raw = -gamma @ gg
    state = dict(**meta, **motion, raw_outward=raw, old_moment_radial=old,
                 current_gradient_radial=current, next_1k_rms_change=next_1k,
                 gradient_error=np.max(abs(grad-recomputed)),
                 torch_step_error=np.max(abs(p+delta-following)), loss=saved_loss)
    if k is not None:
        # The two residual components use the same trained readout and the
        # same actual Adam denominator. History receives its own term.
        b = wave.project[wave.target_index] @ wave.q[:-2]
        weighted = (wave.derivative[:-2]*gx[:-2]) @ (readout/denom)
        state["current_sine_radial"] = rate*.1*(1-b)*np.mean(y*weighted)
        state["current_rest_radial"] = -rate*.1*np.mean((wave.q[:-2]-b*y)*weighted)
        closure = abs(state["current_sine_radial"]+state["current_rest_radial"]-current)
        # Cross-library error can be amplified by the actual denominator.
        error_bound = rate*.1*np.sum(abs(gamma/denom)*(abs(recomputed[:width]-gg) +
                              128*np.finfo(float).eps*np.mean(abs(residual))*abs(readout)))
        assert closure <= error_bound + 1e-16, (case, step, closure, error_bound)
        state["current_split_error"] = closure
    zeros = np.zeros_like(readout)
    directions = (("uniform_bias", gx, zeros, 0., raw),
                  ("uniform_center", wave.z, zeros, 0., raw - bias @ gb),
                  ("adam_slopes", xx*dg, zeros, 0., -gg @ dg),
                  ("adam_full", xx*dg+db, da, delta[-1], -grad @ delta))
    rows, modes = [], []
    for key, dz, dw, dc, force in directions:
        stats, projections = wave.measure(dz, dw, dc, force, finite_step=key.startswith("adam"))
        rows.append(dict(**meta, direction=key, **stats))
        modes.extend(dict(**meta, direction=key, **row) for row in projections)
        if key == "adam_full":
            g1, b1_next, a1 = following[:-1].reshape(3, -1)
            next_q = np.tanh(x[:, None]*g1+b1_next) @ a1 + following[-1]
            exact_drop = np.mean((next_q-wave.q[:-2])*(y-(next_q+wave.q[:-2])/2))
            np.testing.assert_allclose(stats["finite_loss_decrease"], exact_drop,
                                       rtol=3e-8, atol=2e-13*rms(residual)+4e-20)
    return state, rows, modes


def main():
    archive = json.loads((OUTPUT/"joint_archive.json").read_text())
    assert archive["directory"] == ARCHIVE
    def verify(path, relative):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == archive["sha256"][relative]

    adam = ROOT/"adam"
    verify(adam/"manifest.json", "manifest.json")
    manifest = json.loads((adam/"manifest.json").read_text())
    assert manifest["kernel_sha256"] == KERNEL_SHA256
    verify(ROOT/"gd"/"inputs.npz", "inputs.npz")
    with np.load(ROOT/"gd"/"inputs.npz") as data:
        x, targets = data["x"], data["y"]
    np.testing.assert_array_equal(x, -1+(np.arange(1024)+.5)/512)
    np.testing.assert_allclose(np.mean(targets**2, axis=1), 1., atol=3e-15, rtol=0)
    states, directions, modes = [], [], []
    for offset in (0, 16, 32, 48):
        cases = manifest["cases"][offset:offset+16]
        folder = f"batch_{offset:04d}"
        for step in STEPS:
            rel = f"{folder}/step_{step:07d}.npz"
            verify(adam/rel, rel)
        with np.load(adam/folder/"step_0200000.npz") as final:
            history, ages = final["hist_gamma"], final["hist_step"]
            np.testing.assert_array_equal(ages, np.arange(1000, 200001, 1000))
        for step in STEPS:
            with np.load(adam/folder/f"step_{step:07d}.npz") as saved:
                np.testing.assert_array_equal(saved["state_count"], step)
                assert np.all(saved["state_failed"] < 0)
                arrays = [saved["state_"+s] for s in ("p","g","m","v","loss")]
            for i, (case, p, g, m, v, loss) in enumerate(zip(cases, *arrays, strict=True)):
                assert (case["width"],case["seed"],case["initialization"],case["optimizer"]) == (
                    196, 0, "default", "adam")
                idx = np.searchsorted(ages, step)
                np.testing.assert_allclose(rms(p[:196]), history[idx,i], rtol=1e-14, atol=0)
                next_1k = history[idx+1,i]-history[idx,i] if step < STEPS[-1] else None
                state, dirs, projections = inspect(x, targets[case["target_index"]], p, g, m, v,
                                                   step, case, manifest, loss, next_1k)
                states.append(state)
                directions.extend(dirs)
                modes.extend(projections)
        print(folder, flush=True)
    assert {(s["target"],s["eta"],s["step"]) for s in states} == {
        (t,e,n) for t in manifest["target_names"] for e in (.0001,.001) for n in STEPS}
    assert len(states)==256 and len(directions)==1024 and len(modes)==4096
    write_rows(OUTPUT/"joint_states.csv", states)
    write_rows(OUTPUT/"joint_directions.csv", directions)
    write_rows(OUTPUT/"joint_modes.csv", modes)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main()
