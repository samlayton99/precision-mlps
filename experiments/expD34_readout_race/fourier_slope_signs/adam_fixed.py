"""Matched fixed-center sine experiment, using the archive's physical Adam steps."""
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.expD06_fixed_center_scales.core import target
from .adam_response import OUTPUT, Waveform, radial_motion
from .checkpoints import FIXED
from .probe import write_rows


def main():
    with np.load(FIXED/"construction.npz") as data:
        centers, h = data["centers"], float(data["h"])
    x = np.linspace(-1, 1, 8193)
    y = target(x, "sine", np)
    distance = np.r_[x, -1., 1.][:, None]-centers
    rows = []
    for arm, eta in (("unscaled", .001), ("scaled", .001), ("scaled", .01)):
        for seed in (0, 1):
            name = f"adam_{arm}_{eta}_s{seed}"
            with np.load(FIXED/f"{name}_history.npz") as hist, np.load(FIXED/f"{name}_diagnostics.npz") as diag:
                hist_steps, gammas, readouts = (hist[k] for k in ("step", "gamma", "c"))
                steps, residuals, grad_l, grad_c, delta_l, delta_c = (
                    diag[k] for k in ("step", "residual_train", "gradient_lambda", "gradient_readout",
                                      "next_delta_lambda", "next_delta_readout"))
            np.testing.assert_array_equal(steps, [0, 100, 1000, 20000, 80000, 160000, 320000])
            np.testing.assert_array_equal(hist_steps[:2], [0, 1])
            np.testing.assert_allclose(gammas[0]+delta_l[0]/h, gammas[1], rtol=2e-15, atol=2e-15)
            np.testing.assert_allclose(readouts[0]+delta_c[0], readouts[1], rtol=2e-15, atol=2e-15)
            for i, step in enumerate(steps[1:], 1):
                j, = np.flatnonzero(hist_steps == step)
                gamma, c = gammas[j], readouts[j]
                wave = Waveform(x, y, (2,), 2, distance*gamma, c[1:], c[0])
                np.testing.assert_allclose(wave.q[:-2]-y, residuals[i], atol=3e-11, rtol=0)
                dg, dc = delta_l[i]/h, delta_c[i]
                zeros = np.zeros_like(c)
                meta = dict(run=name, arm=arm, eta=eta, seed=seed, step=step,
                            within_horizon=step < hist_steps[-1], **radial_motion(gamma, dg))
                for direction, slope, readout in (("uniform_center", gamma, zeros),
                                                  ("adam_slopes", dg, zeros),
                                                  ("adam_full", dg, dc)):
                    descent = -grad_l[i] @ (h*slope) - grad_c[i] @ readout
                    stats, modes = wave.measure(distance*slope, readout[1:], readout[0], descent,
                                                finite_step=direction != "uniform_center")
                    rows.append(dict(**meta, direction=direction, **stats, **modes[0]))
            print(name, flush=True)
    assert len(rows) == 108
    write_rows(OUTPUT/"fixed_sine.csv", rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
