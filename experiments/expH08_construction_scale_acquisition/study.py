"""The fixed 200-run matrix; there is no rate or checkpoint selection."""
import itertools
from pathlib import Path

from . import data

ROOT = Path("results/checkpoint_H_highdim/expH08_construction_scale_acquisition")
RUN = "construction-scale-direction-100k-v1"
SETTINGS = ("frozen", "equal", "sqrt_h_inv_h", "h_inv_h")
CONSTRUCTION = SETTINGS[2:]
FOCUSED = ((1,2.),(2,1.),(4,1.))
STAGES = ("reproduction", "main", "width", "local")


def manifest(stage=None):
    if stage is not None and stage not in STAGES:
        raise ValueError(stage)
    rows = []
    for current in STAGES:
        if stage is not None and current != stage:
            continue
        targets = ([(name,1,0.) for name in ("mixed","five_sine")] if current == "reproduction"
            else [(f"r{r}_k{k:g}".replace(".","p"),r,k) for r,k in
                  (itertools.product(data.RS,data.KAPPAS) if current == "main" else FOCUSED)])
        directions = ("oracle",) if current == "reproduction" else ("learned",) if current == "local" else ("learned","oracle")
        policies = ("global","local") if current == "local" else ("global",)
        settings = SETTINGS if current == "main" else CONSTRUCTION
        for (target,r,k),direction,seed in itertools.product(targets,directions,data.SEEDS):
            width = 1024 if current == "width" else 512
            group = f"{current}_W{width}_{target}_s{seed}_{direction}"
            for policy,setting in itertools.product(policies,settings):
                rows.append(dict(run_id=f"{group}_{policy}_{setting}", group=group,
                    stage=current,target=target,r=r,kappa=k,seed=seed,width=width,
                    direction=direction,mesh="halfgauss" if current == "local" else "uniform",
                    h_policy=policy,setting=setting,input_scale=1. if current == "reproduction" else 4.,
                    bundles=1 if current == "reproduction" else 4,steps=data.STEPS,
                    optimizer="projected_adam",dtype="float64",base_lr=data.BASE,epsilon=1e-8))
    return rows


def groups(rows):
    return [[r for r in rows if r["group"] == name] for name in dict.fromkeys(r["group"] for r in rows)]


def benchmark_rows():
    return [r for r in manifest() if r["stage"] in ("main","width") and
            (r["r"],r["kappa"],r["seed"],r["direction"]) == (2,1.,0,"learned")]
