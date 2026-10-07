"""Verified detached evidence and fixed comparisons for the cosine experiment."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path

import jax
import numpy as np
from scipy.linalg import svd

from . import cosine_readout_100k as study, diagnostics
from . import function_sweep_100k_analysis as previous
from .base_lr_100k_analysis import IDENTITY, block_prediction, scores, weighted_quantiles
from .lr_sweep_run import center_diagnostics, write_csv, write_json
from .phase_space_100k_analysis import CUTOFFS, mode_basis, refit_coefficients

COMPARISONS = (("early", "A"), ("early", "C"), ("late", "A"), ("late", "C"), ("early", "late"))
ARMS = ("A", "C", "early", "late")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def control_evidence(root, row):
    arm = row["setting"] if row["setting"] in ("A", "C") else "C"
    control = next(r for r in study.controls.manifest() if (r["target"], r["seed"], r["setting"])
                   == (row["target"], row["seed"], arm))
    old_root = Path(root).parent/"function_sweep_100k"
    folder = old_root/study.controls.RUN/control["group"]
    path = old_root/"analysis"/control["group"]
    evidence = json.loads(path.with_suffix(".json").read_text())
    assert evidence["provenance"] == dict(analysis_sha256=sha(previous.__file__), latest_sha256=sha(folder/"latest.pkl"))
    cfg = json.loads((folder/"configuration.json").read_text())
    assert cfg["source_sha256"] == study.old.source_hash() and cfg["samples"] == 7473
    index = cfg["cases"].index(control)
    records = [r for r in evidence["checkpoints"] if r["run_id"] == control["run_id"]]
    endpoint = next(r for r in evidence["endpoints"] if r["run_id"] == control["run_id"])
    with np.load(path.with_suffix(".npz")) as archive:
        arrays = {key: archive[key] for key in archive.files if key.startswith(control["run_id"]+"_")}
    # Verify the neuron arrays underpinning cached diagnostics against all raw
    # checkpoints, as well as the source and terminal-state hashes above.
    for record in records:
        if record["failed_at"]:
            continue
        state = study.base.selected(study.read_pickle(folder/f"step_{record['step']:06d}.pkl"), index)
        for field, value in state["params"].items():
            np.testing.assert_array_equal(value, arrays[f"{control['run_id']}_t{record['step']}_{field}"])
    return control, folder, index, records, endpoint, arrays


def checkpoint_evidence(case, state, age, trace, g, grids, targets, modes, target_modes):
    """The same fixed-metric SVD and evaluation arithmetic as the controls."""
    x, xe, xf = grids
    y, ye, yf = targets
    row = {k: case[k] for k in IDENTITY}
    row.update(step=age, failed_at=0, evidence_origin="new_refit")
    stem = f"{case['run_id']}_t{age}"
    c, gamma, centers = [np.asarray(state["params"][k][0]) for k in ("c", "gamma", "centers")]
    phi, phie = [diagnostics.features(grid, centers, gamma) for grid in (x, xe)]
    train_residual, residual = phi@c-y, phie@c-ye
    train_mse = float(np.mean(train_residual**2))
    np.testing.assert_allclose(train_mse, state["mse"][0], rtol=1e-7, atol=1e-20)
    arrays = {stem+"_executed_residual": residual}
    phif = diagnostics.features(xf, centers, gamma) if age == study.STEPS else None
    decomposition = svd(phi*g.d/np.sqrt(len(x)), full_matrices=False, lapack_driver="gesdd")
    refits = []
    for cutoff in CUTOFFS:
        coefficients, rank = refit_coefficients(g, decomposition, y, cutoff)
        rt, re = block_prediction(phi, coefficients)-y, block_prediction(phie, coefficients)-ye
        fit = dict(cutoff=cutoff, rank=rank, coefficient_l2=float(np.linalg.norm(coefficients)),
                   train_mse=float(np.mean(rt**2)), midpoint_mse=float(np.mean(re**2)))
        if cutoff == 1e-12:
            arrays[stem+"_refit_residual"], arrays[stem+"_refit_c"] = re, coefficients
        if phif is not None:
            fit["fine_midpoint_mse"] = float(np.mean((block_prediction(phif, coefficients)-yf)**2))
            fit["fine_over_coarse"] = fit["fine_midpoint_mse"]/fit["midpoint_mse"]
        if modes is not None:
            fit["frequency_error"] = previous.frequency_error(re, modes, target_modes)
        refits.append(fit)
    lam, activity = abs(g.h*gamma), abs(c[1:])*phie[:, 1:].std(axis=0)
    row.update(executed_train_mse=train_mse, executed_midpoint_mse=float(np.mean(residual**2)),
        refits=refits, window_train_mse=float(trace[max(0, age-2000):age, 0].mean()) if age else None,
        lambda_quantiles=np.quantile(lam, [0, .1, .5, .9, 1]).tolist(),
        activity_weighted_lambda_quantiles=weighted_quantiles(lam, activity),
        lambda_path=float(state["lambda_path"][0]), center_path_over_h=float(state["center_path_over_h"][0]),
        **center_diagnostics(g, centers))
    if phif is not None:
        row["executed_fine_midpoint_mse"] = float(np.mean((phif@c-yf)**2))
        row["executed_fine_over_coarse"] = row["executed_fine_midpoint_mse"]/row["executed_midpoint_mse"]
    for field, values in dict(c=c, gamma=gamma, centers=centers, activity=activity).items():
        arrays[stem+"_"+field] = values
    if modes is not None:
        projection = modes@phie/len(xe)
        contributions = projection[:, 1:]*c[1:]
        np.testing.assert_allclose(contributions.sum(axis=1)+projection[:, 0]*c[0], modes@(phie@c)/len(xe), atol=1e-12)
        row.update(frequencies=list(study.controls.FREQUENCIES[case["target"]]), target_modes=target_modes.tolist(),
                   executed_modes=(projection@c).tolist(), frequency_error=previous.frequency_error(residual, modes, target_modes))
        arrays[stem+"_mode_contributions"] = contributions
    return row, arrays


def net_motion(g, first, last):
    ga, gb, xa, xb = first["gamma"], last["gamma"], first["centers"], last["centers"]
    return dict(slope_net_rms=float(np.sqrt(np.mean((g.h*(gb-ga))**2))),
        slope_magnitude_net_rms=float(np.sqrt(np.mean((g.h*(abs(gb)-abs(ga)))**2))),
        center_net_over_h_rms=float(np.sqrt(np.mean(((xb-xa)/g.h)**2))),
        fraction_slope_magnitude_changed_over_10pct=float(np.mean(abs(abs(gb)-abs(ga))>.1*np.maximum(abs(ga), 1e-12))))


def analyze_group(root, group):
    root = Path(root)
    folder, output = root/study.RUN/group, root/"analysis"/group
    output.parent.mkdir(parents=True, exist_ok=True)
    case = next(r for r in study.manifest() if r["new_training"] and r["group"] == group)
    cfg = json.loads((folder/"configuration.json").read_text())
    assert cfg["cases"] == [case] and cfg["samples"] == 7473
    assert cfg["source_sha256"] == study.old.source_hash() and cfg["runner_sha256"] == sha(study.__file__)
    assert cfg["target_source_sha256"] == sha(study.controls.__file__)
    provenance = dict(analysis_sha256=sha(__file__), latest_sha256=sha(folder/"latest.pkl"),
                      rates_sha256=sha(folder/"readout_rates.npz"))
    old_data = control_evidence(root, case) if case["setting"] == "late" else None
    if old_data:
        provenance["control_latest_sha256"] = sha(old_data[1]/"latest.pkl")
        provenance["control_analysis_sha256"] = sha(previous.__file__)
    if output.with_suffix(".json").exists() and output.with_suffix(".npz").exists():
        if json.loads(output.with_suffix(".json").read_text())["provenance"] == provenance:
            return group
    final = study.read_pickle(folder/"latest.pkl")
    with np.load(folder/"trace.npz") as saved:
        trace = saved["values"]
        assert tuple(saved["columns"]) == study.sweep.TRACE+study.sweep.CENTER_TRACE
    np.testing.assert_array_equal(trace, np.concatenate(final["histories"]))
    assert trace.shape[1:] == (1, 15) and int(final["state"]["step"][0]) == len(trace)
    g, initial, _, _ = study.controls.setup(case["target"], case["seed"])
    with np.load(folder/"initial.npz") as saved:
        for field, value in initial.items():
            np.testing.assert_array_equal(saved[field], np.asarray(value))
        np.testing.assert_array_equal(saved["alpha"], g.alpha)
    with np.load(folder/"readout_rates.npz") as saved:
        applied = saved["values"]
    assert applied.shape == (len(trace), 1)
    expected = study.cosine_rate(np.arange(1, len(trace)+1), *study.BOUNDS[case["setting"]],
                               study.BASE_LR*np.sqrt(g.h), study.BASE_LR*g.h, np)
    np.testing.assert_allclose(applied[:, 0], expected, rtol=2e-15, atol=0)
    records, arrays = [], {}
    if old_data:
        control, source, index, cached, _, saved_arrays = old_data
        lineage = json.loads((folder/"lineage.json").read_text())
        assert lineage["source_checkpoint_sha256"] == sha(source/"step_050000.pkl")
        assert lineage["source_configuration_sha256"] == sha(source/"configuration.json")
        assert lineage["source_index"] == index and lineage["imported_step"] == 50000
        with np.load(source/"trace.npz") as saved:
            np.testing.assert_array_equal(trace[:50000, 0], saved["values"][:50000, index])
        for age in (t for t in study.REFIT_STEPS if t <= 50000):
            a = study.base.selected(study.read_pickle(folder/f"step_{age:06d}.pkl"), 0)
            b = study.base.selected(study.read_pickle(source/f"step_{age:06d}.pkl"), index)
            for left, right in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                np.testing.assert_array_equal(left, right)
            record = next(r for r in cached if r["step"] == age)
            records.append({**record, **{k: case[k] for k in IDENTITY}, "evidence_origin": "shared_C_prefix"})
            prefix = f"{control['run_id']}_t{age}_"
            arrays.update({key.replace(control["run_id"], case["run_id"], 1): value
                           for key, value in saved_arrays.items() if key.startswith(prefix)})
    failure = int(final["state"]["failed_at"][0])
    endpoint, curve = scores(case, trace[:, 0], failure)
    arrays[case["run_id"]+"_window"] = curve
    grids = (np.linspace(-1, 1, 7473), diagnostics.midpoint_grid(32768), diagnostics.midpoint_grid(65536))
    targets = tuple(study.controls.target(grid, case["target"], np) for grid in grids)
    frequencies = study.controls.FREQUENCIES.get(case["target"])
    modes = mode_basis(grids[1], frequencies) if frequencies else None
    target_modes = modes@targets[1]/len(grids[1]) if modes is not None else None
    for age in study.REFIT_STEPS:
        if old_data and age <= 50000:
            continue
        if failure and age >= failure:
            records.append({**{k: case[k] for k in IDENTITY}, "step": age, "failed_at": failure, "evidence_origin": "failed"})
            continue
        state = study.read_pickle(folder/f"step_{age:06d}.pkl")
        assert int(state["step"][0]) == age
        record, values = checkpoint_evidence(case, state, age, trace[:, 0], g, grids, targets, modes, target_modes)
        records.append(record)
        arrays.update(values)
    endpoint["net_motion_intervals"] = []
    for begin, end in ((0, 100), (100, 1000), (0, 1000), (1000, 20000), (20000, 50000),
                       (50000, 100000), (95000, 100000), (20000, 100000)):
        paths = [folder/f"step_{age:06d}.pkl" for age in (begin, end)]
        if all(path.exists() for path in paths) and (not failure or end < failure):
            a, b = [study.base.selected(study.read_pickle(path), 0)["params"] for path in paths]
            endpoint["net_motion_intervals"].append(dict(start=begin, end=end, **net_motion(g, a, b)))
    for before, after in zip(records, records[1:]):
        if before["failed_at"] or after["failed_at"]:
            continue
        a, b = [{key: arrays[f"{case['run_id']}_t{r['step']}_{key}"] for key in ("gamma", "centers")}
                for r in (before, after)]
        after["motion_since_previous"] = dict(start=before["step"], **net_motion(g, a, b))
    write_json(output.with_suffix(".json"), dict(provenance=provenance, checkpoints=records, endpoints=[endpoint]))
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    print(group, "verified", flush=True)
    return group


def paired_scores(endpoints):
    results = []
    for name, age, (arm, reference) in itertools.product(study.TARGETS, (20, 50, 100), COMPARISONS):
        cases = {(r["setting"], r["seed"]): r for r in endpoints if r["target"] == name}
        assert set(cases) == set(itertools.product(ARMS, (0, 1)))
        result = dict(target=name, step=age*1000, arm=arm, reference=reference)
        for label in ("arm", "reference"):
            values = [cases[result[label], seed][f"window_{age}k"] for seed in (0, 1)]
            result.update({f"{label}_seed0": values[0], f"{label}_seed1": values[1],
                           f"{label}_mean": float(np.mean(values)) if all(v is not None for v in values) else None})
        for suffix in ("seed0", "seed1", "mean"):
            a, b = result[f"arm_{suffix}"], result[f"reference_{suffix}"]
            result[f"reference_over_arm_{suffix}"] = b/a if a is not None and b is not None else None
        results.append(result)
    return results


def error_band_matches(records):
    """Earliest common-grid checkpoint in each fixed band; no interpolation."""
    results = []
    for name, seed, q, (arm, reference) in itertools.product(study.TARGETS, (0, 1), (1e-2, 1e-4, 1e-6, 1e-8), COMPARISONS):
        result = dict(target=name, seed=seed, upper=q, lower=q/2, arm=arm, reference=reference)
        for label in ("arm", "reference"):
            eligible = [r for r in records if (r["target"], r["seed"], r["setting"]) == (name, seed, result[label])
                        and not r["failed_at"] and r["step"] >= 2000
                        and q/2 <= r["window_train_mse"] <= q]
            chosen = min(eligible, key=lambda r: r["step"]) if eligible else None
            result[label+"_step"] = chosen["step"] if chosen else None
            result[label+"_window"] = chosen["window_train_mse"] if chosen else None
            result[label+"_refit"] = chosen["refits"][1]["midpoint_mse"] if chosen else None
            result[label+"_coefficient_l2"] = chosen["refits"][1]["coefficient_l2"] if chosen else None
            result[label+"_activity_median_lambda"] = chosen["activity_weighted_lambda_quantiles"][1] if chosen else None
        result["matched"] = result["arm_step"] is not None and result["reference_step"] is not None
        results.append(result)
    return results


def collect(root, workers=2):
    root = Path(root)
    rows = study.manifest()
    groups = [r["group"] for r in rows if r["new_training"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(analyze_group, itertools.repeat(root), groups))
    records, endpoints = [], []
    for row in rows:
        if row["new_training"]:
            saved = json.loads((root/"analysis"/f"{row['group']}.json").read_text())
            records.extend(saved["checkpoints"])
            endpoints.extend(saved["endpoints"])
        else:
            _, _, _, cached, endpoint, _ = control_evidence(root, row)
            records.extend({**r, "evidence_origin": "control"} for r in cached)
            endpoints.append(endpoint)
    assert len(endpoints) == len({r["run_id"] for r in endpoints}) == 128
    assert len(records) == 2688
    out = root/"analysis"
    paired, matched = paired_scores(endpoints), error_band_matches(records)
    for filename, values in (("checkpoints", records), ("endpoints", endpoints), ("paired_scores", paired), ("error_band_matches", matched)):
        write_json(out/f"{filename}.json", values)
    write_csv(out/"paired_scores.csv", paired)
    write_csv(out/"error_band_matches.csv", matched)
    sampling = [{**{k: r[k] for k in IDENTITY}, "executed_fine_over_coarse": r["executed_fine_over_coarse"],
                 **{f"refit_{f['cutoff']:.0e}_fine_over_coarse": f["fine_over_coarse"] for f in r["refits"]}}
                for r in records if r["step"] == study.STEPS and not r["failed_at"]]
    write_csv(out/"sampling.csv", sampling)
    verification = dict(trajectories=len(endpoints), completed=sum(not r["failed_at"] for r in endpoints),
        checkpoints=len(records), new_dictionaries=sum(r["evidence_origin"] == "new_refit" for r in records),
        shared_prefix_dictionaries=sum(r["evidence_origin"] == "shared_C_prefix" for r in records),
        control_dictionaries=sum(r["evidence_origin"] == "control" for r in records),
        refits=sum(len(r.get("refits", [])) for r in records), training_points=7473, midpoint_points=32768,
        terminal_fine_points=65536, cutoffs=CUTOFFS, primary_cutoff=1e-12,
        numerical_source_sha256=study.old.source_hash(), analysis_sha256=sha(__file__),
        checks=["Exact matrix and scale-aware initial arrays", "Applied per-update FP64 schedules",
                "All late-prefix state leaves and traces", "Cached-control provenance and neuron arrays",
                "Checkpoint loss reconstruction", "Frequency energy closure and contribution sums",
                "Terminal midpoint refinement", "Paired seeds and fixed error bands"])
    write_json(out/"verification.json", verification)
    print(json.dumps(verification), flush=True)
    return records, endpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--group")
    args = parser.parse_args()
    if args.group:
        analyze_group(args.root, args.group)
    else:
        collect(args.root, args.workers)


if __name__ == "__main__":
    main()
