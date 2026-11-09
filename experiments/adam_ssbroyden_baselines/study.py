"""Sequential recipe/sampling matrix with a per-trajectory reevaluation cap."""
import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time


def recipes(stage):
    if stage == "guards":
        for impl, guard in product(("custom", "library"), ("2.220446049250313e-16", "1e-32", "1e-50")):
            yield f"{impl}-curv{guard}", ["--implementation", impl, "--curvature", guard]
    elif stage == "scaling":
        yield "identity", []
        yield "scaled", ["--init-scale"]
    elif stage == "search":
        yield "control", []
        yield "wolfe-tight", ["--c1", "1e-3", "--c2", ".3"]
        yield "step-half", ["--initial-step", ".5"]
        yield "search40", ["--max-search", "40"]
        yield "search160", ["--max-search", "160"]
        yield "maxstep1", ["--max-step", "1"]
        yield "minstep15", ["--min-step", "1e-15"]
        yield "scalar32", ["--scalar-guard", "1e-32"]
    else:
        yield "selected", []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--stage", choices=["guards", "scaling", "search", "sampling", "confirmation"], default="guards")
    p.add_argument("--only-recipe", help="Run this recipe independently so another trajectory cannot block it")
    p.add_argument("--handoff-from", type=Path, help="Use this archived handoff across independent jobs")
    p.add_argument("--recipe", type=Path, help="JSON list of locked runner flags from the preceding study")
    p.add_argument("--targets", nargs="+", default=["sine", "sine_mixture", "runge"])
    p.add_argument("--widths", nargs="+", type=int, default=[32, 128, 512])
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--seconds", type=float, default=21600)
    p.add_argument("--update-cap", type=int, default=20000)
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.stage != "guards" and args.recipe is None:
        p.error("Later stages require an explicitly selected --recipe; no automatic promotion of provisional runs")
    selected = list(recipes(args.stage))
    if args.only_recipe:
        selected = [(label, flags) for label, flags in selected if label == args.only_recipe]
        if not selected:
            p.error("Unknown recipe for this stage: "+args.only_recipe)
    flags = json.loads(args.recipe.read_text()) if args.recipe else []
    seeds = args.seeds if args.seeds is not None else (list(range(2, 7)) if args.stage == "confirmation" else [0, 1])
    samples = [2048, 4096, 8192] if args.stage == "sampling" else [4096]
    start = time.monotonic()
    for name, width, seed, count in product(args.targets, args.widths, seeds, samples):
        shared = args.handoff_from
        for label, extra in selected:
            output = args.root/args.stage/f"{name}-w{width}-s{seed}-n{count}"/label
            command = [sys.executable, "-m", "experiments.adam_ssbroyden_baselines.run",
                "--output", str(output), "--source", str(args.source), "--target", name,
                "--width", str(width), "--seed", str(seed), "--samples", str(count),
                "--wandb-mode", args.wandb_mode, *flags, *extra,
                "--update-cap", str(args.update_cap)]
            if shared:
                command += ["--handoff-from", str(shared)]
            else:
                shared = output
            if args.require_gpu:
                command += ["--require-gpu"]
            if args.dry_run:
                print(json.dumps(command)); continue
            summary = output/"summary.json"
            terminal = summary.exists() and json.loads(summary.read_text())["status"] not in ("active", "resource_interrupted")
            if terminal and args.wandb_mode != "online":
                continue
            if terminal and (output/"artifacts.json").exists():
                subprocess.run([sys.executable, "-m", "experiments.adam_ssbroyden_baselines.verify_artifact",
                                str(output), "--source", str(args.source)], check=True)
                continue
            remaining = args.seconds-(time.monotonic()-start)
            if remaining <= 120:
                return
            subprocess.run(command+["--seconds", str(remaining-60)], check=True)
            if args.wandb_mode == "online":
                subprocess.run([sys.executable, "-m", "experiments.adam_ssbroyden_baselines.verify_artifact",
                                str(output), "--source", str(args.source)], check=True)
            if json.loads(summary.read_text())["status"] == "resource_interrupted":
                return


if __name__ == "__main__":
    main()
