"""Staged FP64 study with at most two independent single-GPU jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


CONTROL = dict(line_search="legacy", objective="mse", recovery="identity", coordinates="physical")
FAMILIES = dict(objective=("normalized", "sqrt", "log"),
                recovery=("gradient-scaled", "diagonal", "eigen"),
                coordinates=("neighbor", "neighbor-normalized"))


def recipe_name(recipe):
    return "-".join(recipe[k] for k in CONTROL)


def unique(recipes):
    return list({recipe_name(r):r for r in recipes}.values())


def single_additions(base):
    return [dict(base, **{key:value}) for key, values in FAMILIES.items() for value in values]


def combinations(selected):
    return unique([selected]+[dict(selected, **{key:CONTROL[key]}) for key in CONTROL])


def select(recipes, anchors, results):
    def score(recipe):
        rows = [results[(case["name"], recipe_name(recipe))] for case in anchors]
        errors = [r["best_validation_l2re"]/case["reference_l2re"] for r,case in zip(rows, anchors)]
        value = sum(math.log(e) if e > 0 else -math.inf for e in errors)/len(errors)
        return value, sum(r["objective_evaluations"] for r in rows), recipe_name(recipe)
    return min(unique(recipes), key=score)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def batch_command(commands, log, minutes=360):
    body = "set -eu\n"+"\n".join(shlex.join(command) for command in commands)
    return ["sbatch", "--wait", "--parsable", "--partition=priority", "--qos=normal",
            "--nodes=1", "--ntasks=1", "--cpus-per-task=2", "--gres=gpu:1", "--mem=16G",
            "--time="+str(minutes), "--open-mode=append", "--output="+str(log), "--wrap", body]


def cases(baseline):
    guards = baseline/"runs/capped-guards/guards"
    original = guards/"sine-w512-s1-n4096/custom-curv1e-32"
    late = baseline/"runs/recovery-probes/sine-w512-s1/repeated-identity/reset-05"
    anchors = []
    for label, parent, offset in (("original", original, 6867), ("late", late, 11979)):
        reference = json.loads((parent/"summary.json").read_text())["best_validation_l2re"]
        anchors.append(dict(name=f"sine-w512-s1-{label}", target="sine", width=512, seed=1,
                            parent=str(parent), offset=offset, origin="reset", reference_l2re=reference))
    confirmation = [dict(name=f"{target}-w{width}-s{seed}-adam", target=target, width=width,
        seed=seed, parent=str(guards/f"{target}-w{width}-s{seed}-n4096/custom-curv1e-32"),
        offset=0, origin="adam") for target,width,seed in product(
            ("sine", "sine_mixture", "runge"), (128, 512), (0, 1))]
    for case in anchors+confirmation:
        if not (Path(case["parent"])/"handoff.npz").exists():
            raise FileNotFoundError(case["parent"])
    return anchors, confirmation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    if "SLURM_JOB_ID" not in os.environ:
        parser.error("Run this controller inside a Slurm allocation")
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    (root/"logs").mkdir(exist_ok=True)
    source = args.baseline_root/"dependencies/ssbroyden"
    anchors, confirmation = cases(args.baseline_root)
    results = {}
    started = time.monotonic()
    # A small CPU controller avoids requiring two GPUs to become free together.
    # Submitting at most two blocking jobs also bounds running and queued work.
    launch = ["srun", "--ntasks=1", "--cpus-per-task=2", "--gres=gpu:1", sys.executable]
    gate = launch+["-m", "pytest", "-q", "tests/test_baseline_ssbroyden.py",
            "tests/test_baseline_runner.py", "tests/test_baseline_addons.py",
            "tests/test_baseline_addon_study.py", "-k", "not 80_digit"]
    subprocess.run(batch_command([gate], root/"logs/gpu-tests.log", 20), check=True)

    def execute(case, recipe):
        label = recipe_name(recipe)
        output = root/"runs"/case["name"]/label
        output.mkdir(parents=True, exist_ok=True)
        command = launch+["-m", "experiments.adam_ssbroyden_baselines.run",
            "--output", str(output), "--source", str(source), "--target", case["target"],
            "--width", str(case["width"]), "--seed", str(case["seed"]),
            "--samples", "4096", "--validation-samples", "8192", "--adam-updates", "2000",
            "--update-cap", "20000", "--require-gpu", "--wandb-mode", "online"]
        for k,v in recipe.items():
            command += ["--"+k.replace("_", "-"), v]
        if case["origin"] == "reset":
            command += ["--reset-from", case["parent"], "--checkpoint-choice", "best-validation",
                        "--update-offset", str(case["offset"])]
        else:
            command += ["--handoff-from", case["parent"]]
        env = dict(os.environ, WANDB_RUN_GROUP="fp64-addons-"+(
            "screen" if case["origin"] == "reset" else "confirmation"))
        summary = output/"summary.json"
        verified = output/"verification.json"
        elapsed = time.monotonic()
        log = root/"logs"/f"{case['name']}-{label}.log"
        terminal = summary.exists() and json.loads(summary.read_text())["status"] not in (
            "active", "resource_interrupted")
        commands = [] if terminal else [command]
        if not verified.exists():
            commands.append(launch+["-m", "experiments.adam_ssbroyden_baselines.verify_artifact",
                                   str(output), "--source", str(source)])
        if commands:
            submission = batch_command(commands, log)
            write_json(output/"campaign-entry.json", dict(case=case, recipe=recipe, command=submission))
            check = subprocess.run(submission, env=env, capture_output=True, text=True)
            write_json(output/"job.json", dict(submission=check.stdout.strip(), exit_code=check.returncode))
            if check.returncode:
                raise RuntimeError(f"Job failed; inspect {log}: {check.stderr[-1000:]}")
        row = json.loads(summary.read_text())
        if row["status"] in ("active", "resource_interrupted"):
            raise RuntimeError(f"Incomplete trajectory needs resume: {output}")
        if row["accepted_updates"] > 20000:
            raise RuntimeError(f"Cumulative cap exceeded: {output}")
        if not verified.exists():
            records = [json.loads(s) for s in log.read_text().splitlines() if s.startswith('{"verified":')]
            if not records or not records[-1]["verified"]:
                raise RuntimeError(f"Artifact verification missing: {output}")
            write_json(verified, records[-1])
        return dict(row, case=case["name"], recipe=recipe, path=str(output),
                    run_id=(output/"wandb-id.txt").read_text().strip(),
                    verified=True, wall_seconds=time.monotonic()-elapsed)

    def batch(stage, requested_cases, recipes):
        pending = [(case, recipe) for case in requested_cases for recipe in unique(recipes)
                   if (case["name"], recipe_name(recipe)) not in results]
        print(json.dumps(dict(stage=stage, launching=len(pending))), flush=True)
        write_json(root/"status.json", dict(stage=stage, completed=len(results), pending=len(pending)))
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(execute, case, recipe):(case,recipe) for case,recipe in pending}
            for future in as_completed(futures):
                case, recipe = futures[future]
                row = future.result()
                results[(case["name"], recipe_name(recipe))] = row
                write_json(root/"results.json", list(results.values()))
                write_json(root/"status.json", dict(stage=stage, completed=len(results),
                    elapsed_seconds=time.monotonic()-started))
                print(json.dumps(dict(stage=stage, case=case["name"], recipe=recipe_name(recipe),
                    status=row["status"], best_validation_l2re=row["best_validation_l2re"],
                    accepted_updates=row["accepted_updates"], wall_seconds=row["wall_seconds"],
                    run_id=row["run_id"])), flush=True)

    searches = [dict(CONTROL, line_search=s) for s in ("legacy", "zoom", "approx-wolfe")]
    batch("search", anchors, searches)
    search = select(searches, anchors, results)
    singles = single_additions(search)
    batch("individual", anchors, singles)
    combined = dict(search)
    for key in FAMILIES:
        candidates = [search]+[dict(search, **{key:v}) for v in FAMILIES[key]]
        combined[key] = select(candidates, anchors, results)[key]
    combined_recipes = combinations(combined)
    batch("combinations", anchors, combined_recipes)
    best_combined = select(combined_recipes+[search], anchors, results)
    best_single = select([search]+singles, anchors, results)
    chosen = dict(control=CONTROL, search=search, individual=best_single, combined=best_combined)
    write_json(root/"selection.json", chosen)
    print(json.dumps(dict(selection=chosen)), flush=True)
    if not args.screen_only:
        batch("confirmation", confirmation, list(chosen.values()))
        case = next(c for c in confirmation if c["name"] == "sine-w512-s1-adam")
        rows = [results[(case["name"], recipe_name(r))] for r in unique(chosen.values())]
        winner = min(rows, key=lambda r:(r["best_validation_l2re"], r["objective_evaluations"]))
        control = results[(case["name"], recipe_name(CONTROL))]
        for label, row in (("control", control), ("selected", winner)):
            command = launch+["-m", "experiments.adam_ssbroyden_baselines.geometry_diagnostic",
                "--run", row["path"], "--output", str(root/"geometry-diagnostics"/label)]
            subprocess.run(batch_command([command], root/"logs"/f"geometry-{label}.log", 20), check=True)
    write_json(root/"status.json", dict(stage="complete", completed=len(results),
        elapsed_seconds=time.monotonic()-started, selected=chosen))


if __name__ == "__main__":
    main()
