"""The fixed 48-screen, 12-transfer, 24-control full-BFGS pilot."""
import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

from .campaign_rank import rank
from .campaign_study import TARGETS, manifest
from .run import write_json

CAMPAIGN = "fp64-bfgs-pilot-20261110"
WIDTHS = (128, 512)


def recipes():
    base = dict(method="bfgs", label="bfgs-log", stage="development", campaign=CAMPAIGN,
        pilot_phase="screen", evaluation="stable", objective="log", coordinates="physical",
        recovery="gradient-scaled", warmup_updates=10000,
        search=dict(line_search="legacy", curvature=1e-32, scalar_guard=1e-50, min_step=1e-50))
    variants = [dict(), dict(objective="mse"), dict(recovery="identity"),
        dict(search=dict(line_search="approx-wolfe")), dict(search=dict(curvature=1e-50)),
        dict(warmup_updates=2000), dict(warmup_updates=0), dict(evaluation="standard")]
    labels = ("log", "mse", "identity", "approx-wolfe", "curv1e-50", "a2000", "a0", "standard")
    result = []
    for label, changes in zip(labels, variants):
        cfg = deepcopy(base)
        cfg.update({key:value for key,value in changes.items() if key != "search"})
        cfg["search"].update(changes.get("search", {}))
        cfg["label"] = "bfgs-"+label
        result.append(cfg)
    return result


def screen_specs():
    return [dict(recipe, target=target, width=width, seed=0)
            for target,width in product(TARGETS,WIDTHS) for recipe in recipes()]


def config(root, task):
    path = root/Path(task["config"]).parent.name/Path(task["config"]).name
    return json.loads(path.read_text())


def select(root, name, count):
    result = rank(root, root/(name+".json"))
    if result["waiting"]:
        raise ValueError("Selection requires all matched runs and artifact verification")
    candidates = result["rankings"]["bfgs"]["candidates"]
    selected = [candidate["label"] for candidate in candidates[:count]]
    if len(selected) != count:
        raise ValueError("Missing candidate recipes")
    record = dict(ranking=result, selected=selected,
        rule="Geometric mean validation L2RE on matched anchors; ties by fewer failures, then runtime.")
    path = root/("selection-"+name+".json")
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Refusing to change an existing selection")
    write_json(path, record)
    return selected


def transfer_specs(root, selected):
    tasks = json.loads((root/"screen.json").read_text())["tasks"]
    return [dict(cfg, seed=1, pilot_phase="transfer") for task in tasks
            if (cfg:=config(root,task))["label"] in selected]


def control_specs(root, selected):
    tasks = json.loads((root/"finalists.json").read_text())["tasks"]
    result = []
    for task in tasks:
        cfg = config(root,task)
        if cfg["label"] != selected:continue
        for method in ("ssbroyden", "lbfgs"):
            other = deepcopy(cfg)
            other.update(method=method, label="control-"+method+"-"+selected, pilot_phase="controls")
            other["search"]["update_rule"] = "ssbroyden"
            other["lbfgs"] = dict(history_size=300, initial_metric=cfg["recovery"], reset_on_failure=True)
            result.append(other)
    return result


def prepare(root, phase):
    if phase == "screen":
        return manifest(screen_specs(), root, "screen", rung=30000)
    if phase == "transfer":
        selected = select(root, "screen", 2)
        path = manifest(transfer_specs(root,selected), root, "transfer", rung=30000)
        screen = json.loads((root/"screen.json").read_text())["tasks"]
        transfer = json.loads(path.read_text())["tasks"]
        finalists = [task for task in screen if config(root,task)["label"] in selected]+transfer
        write_json(root/"finalists.json", dict(name="bfgs-finalists",tasks=finalists))
        return path
    selected = select(root, "finalists", 1)[0]
    return manifest(control_specs(root,selected), root, "controls", rung=30000)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--prepare",choices=("screen","transfer","controls"),required=True)
    args=parser.parse_args()
    print(prepare(args.root,args.prepare))
