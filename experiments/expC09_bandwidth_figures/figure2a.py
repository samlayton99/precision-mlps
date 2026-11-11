"""Regenerate paper Figure 2(a) with linear width and logarithmic error.

Run ``python -m experiments.expC09_bandwidth_figures.figure2a`` from the root.
The first run repeats the original FP64 protocol because the paper's raw
measurements are absent from this checkout. Later runs reuse the saved sweep.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_limits
import yaml

from experiments.expC09_bandwidth_figures import (
    analytic_packet, convergence, smooth_absolute,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/checkpoint_C_geometry/expC09_bandwidth_figures/figure2a_semilog"
LABELS = [
    r"$\sin(4\pi x)$",
    r"$\sin(24\pi x)$",
    r"$\sin(2\pi x)+10^{-3}\sin(40\pi x)$",
    r"$\sin\!\left(8\pi(x+1)^2\right)$",
    r"$1/(1+25x^2)$",
    r"$1/(1+100x^2)$",
    r"$\log(\cosh(10x))/10$",
    r"$e^{-8(x-0.2)^2}\sin(8\pi x)$",
]


def measure():
    """Repeat only the displayed widths, using the original independent solves."""
    config_path = Path(convergence.__file__).with_name("convergence_config.yaml")
    config = yaml.safe_load(config_path.read_text())
    rows = []
    with threadpool_limits(limits=1):
        for width in convergence.widths(config):
            if width > 1024:
                continue
            base, _ = convergence.measure(width, config)
            smooth, _ = smooth_absolute.measure(width, config)
            packet, _ = analytic_packet.measure(width, config)
            errors = [*base["relative_l2"][:6], smooth["relative_l2"], packet["relative_l2"]]
            assert np.all(np.isfinite(errors)) and np.all(np.asarray(errors) > 0)
            rows.append({key: base[key] for key in (
                "width", "N", "halo_per_side", "lambda", "gamma", "train_points", "eval_points",
            )} | {"relative_l2": errors})
            print(f"Measured W={width}", flush=True)
    sources = [Path(__file__), config_path, Path(convergence.__file__),
               Path(smooth_absolute.__file__), Path(analytic_packet.__file__),
               config_path.with_name("run.py"), config_path.with_name("targets.py")]
    return {
        "measurement_origin": "Recomputed from the original protocol; not the missing historical observations",
        "config": config,
        "plotted_targets": [*config["targets"][:6], "smooth_absolute", "analytic_packet"],
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
        "rows": rows,
    }


def draw(data):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/precisionmlps-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = data["rows"]
    widths = np.array([row["width"] for row in rows])
    errors = np.array([row["relative_l2"] for row in rows])
    assert errors.shape == (33, 8) and widths[0] == 64 and widths[-1] == 1024
    colors = ["#0072B2", "#E69F00", "#8B5FBF", "#D55E00", "#009E73", "#CC79A7", "#6B4C3B", "#444444"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
        for j, (label, color) in enumerate(zip(LABELS, colors)):
            ax.plot(widths, errors[:, j], color=color, lw=1.7, marker="o", ms=3.3,
                    mfc="white", mew=.85, markevery=2, label=label)
        ax.set(xscale="linear", yscale="log", xlim=(0, 1024), ylim=(3e-17, 10),
               xlabel=r"Total width $W$", ylabel=r"Relative $L^2$ error")
        ax.set_xticks([0, 256, 512, 768, 1024])
        ax.set_yticks([10.**k for k in range(-16, 1, 2)])
        ax.set_title("(a) Width scaling", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", which="major", color=".85", lw=.5)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", frameon=False, fontsize=9, labelspacing=.35)
        for extension in ("png", "pdf", "svg"):
            path = OUT / f"figure2a_semilog.{extension}"
            fig.savefig(path, dpi=600)
            print(path)
        plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data_path = OUT / "measurements.json"
    if data_path.exists():
        data = json.loads(data_path.read_text())
    else:
        data = measure()
        data_path.write_text(json.dumps(data, indent=2) + "\n")
    draw(data)
