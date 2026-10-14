"""The bounded matrix and validation-only selection rule."""
import itertools
from pathlib import Path

import numpy as np

from . import data

ROOT = Path("results/checkpoint_H_highdim/expH07_scale_acquisition")
RUN = "scale-direction-100k-v1"
READOUT_RATES = (.0001, .001, .01)
SLOPE_RATES = (0., .0001, .001, .01, .1)
DIRECTIONS = ("learned", "oracle")


def manifest(stage="discovery", selection=None):
    if stage not in ("discovery", "transfer"):
        raise ValueError(stage)
    if stage == "transfer" and selection is None:
        raise ValueError("Transfer requires a frozen selection record")
    if stage == "transfer" and selection["selected"] is None:
        return []
    targets = [(2, 1.)] if stage == "discovery" else [
        (r, k) for r, k in itertools.product(data.RS, data.KAPPAS) if (r, k) != (2, 1.)]
    readout_rates = READOUT_RATES if stage == "discovery" else (selection["selected"]["rate_c"],)
    rows = []
    for (r, kappa), direction, seed, rc in itertools.product(targets, DIRECTIONS, data.SEEDS, readout_rates):
        treatments = {rg: "frozen" if rg == 0 else "grid" for rg in SLOPE_RATES}
        if stage == "transfer":
            treatments = {0.: "frozen", rc: "equal"}
            rg = selection["selected"]["rate_gamma"]
            treatments[rg] = "equal|selected" if rg == rc else "selected"
        target = f"r{r}_k{kappa:g}".replace(".", "p")
        group = f"{stage}_{target}_s{seed}_{direction}_c{rc:.0e}"
        for rg, treatment in sorted(treatments.items()):
            rows.append(dict(run_id=f"{group}_g{rg:.0e}", group=group, stage=stage,
                target=target, r=r, kappa=kappa, seed=seed, direction=direction,
                treatment=treatment, rate_c=rc, rate_gamma=rg, rate_center=.001,
                rate_direction=.001 if direction == "learned" else 0.,
                width=data.WIDTH, dimension=data.D, steps=data.STEPS,
                optimizer="projected_adam", dtype="float64", epsilon=1e-8))
    return rows


def groups(rows):
    return [[r for r in rows if r["group"] == name] for name in dict.fromkeys(r["group"] for r in rows)]


def select(endpoints):
    expected = {r["run_id"] for r in manifest()}
    indexed = {r["run_id"]: r for r in endpoints}
    if set(indexed) != expected or len(endpoints) != len(expected):
        raise ValueError("Selection requires the complete 60-case rate study")
    candidates = []
    for rc, rg in itertools.product(READOUT_RATES, SLOPE_RATES[1:]):
        cases = [r for r in endpoints if r["direction"] == "learned" and r["rate_c"] == rc and r["rate_gamma"] == rg]
        assert len(cases) == 2 and {r["seed"] for r in cases} == {0, 1}
        scores = [r["validation_late_mean"] for r in sorted(cases, key=lambda r:r["seed"])]
        eligible = all(r["recorded_updates"] == data.STEPS and not r["failed_at"] and
                       r["validation_late_count"] == len(data.LATE_AGES) and
                       r["validation_late_mean"] is not None and np.isfinite(r["validation_late_mean"]) and
                       r["validation_late_mean"] >= 0 for r in cases)
        score = float(np.mean(np.log(np.maximum(scores, np.finfo(float).tiny)))) if eligible else None
        candidates.append(dict(rate_c=rc, rate_gamma=rg, eligible=eligible,
                               log_score=score, validation_seed_scores=scores))
    eligible = [r for r in candidates if r["eligible"]]
    chosen = min(eligible, key=lambda r:(r["log_score"], r["rate_c"], r["rate_gamma"])) if eligible else None
    return dict(selected=None if chosen is None else {k:chosen[k] for k in ("rate_c", "rate_gamma")},
                candidates=candidates, selection_ages=list(data.LATE_AGES),
                criterion="Mean log across seeds of late-checkpoint validation MSE; learned directions only",
                test_used=False, refits_used=False)
