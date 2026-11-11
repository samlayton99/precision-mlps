"""Finite three-seed recipe, LR, and confirmation matrices for the paper figure."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np

from .bfgs_pilot import recipes as bfgs_recipes
from .campaign_followups import completed_case
from .campaign_study import TARGETS, manifest
from .run import write_json

CAMPAIGN = "paper-width-fp64-20261111"
FINAL_CAMPAIGN = "paper-width-fp64-final-20261111"
METHODS = ("ssbroyden", "bfgs", "lbfgs", "adam", "muon", "soap")
ADAPTIVE = ("adam", "muon", "soap")
WIDTHS = (8,12,16,24,32,48,64,128,256,512,1024)
ANCHORS = (16,128,512)
SEEDS = dict(development=[10,11,12], confirmation=[20,21,22])
COUNTS = dict(ssbroyden=6,bfgs=8,lbfgs=7,adam=5,muon=6,soap=7)
FAILURES = {"nonfinite", "search_failed", "non_descent", "no_representable_step"}
FINAL_LABELS = dict(ssbroyden="ssb-stable-a10000-log-approx-wolfe", bfgs="bfgs-approx-wolfe",
    lbfgs="lbfgs-m300-log-gradient-a10000", adam="adam-lr0.01-eps1e-32",
    muon="muon-lr0.1-cosine", soap="soap-lr0.01-eps1e-16")


def changed(base, suffix, **changes):
    result = deepcopy(base)
    result["label"] += "-"+suffix
    for key,value in changes.items():
        if isinstance(value,dict):result.setdefault(key,{}).update(value)
        else:result[key]=value
    return result


def recipes():
    # These are the original frozen/post-freeze candidates, excluding LR-only
    # duplicates, plus the two matched BFGS-pilot controls and its eight recipes.
    ssb = dict(method="ssbroyden",label="ssb-stable-a10000",evaluation="stable",warmup_updates=10000)
    lb = dict(method="lbfgs",label="lbfgs-m300",lbfgs=dict(history_size=300))
    result = [ssb, changed(ssb,"curv1e-50",search=dict(curvature=1e-50)),
              changed(ssb,"log",objective="log"), changed(ssb,"sqrt",objective="sqrt"),
              changed(ssb,"approx-wolfe",search=dict(line_search="approx-wolfe")),
              changed(ssb,"log-approx-wolfe",objective="log",search=dict(line_search="approx-wolfe")),
              lb, changed(lb,"curv1e-50",search=dict(curvature=1e-50)),
              changed(lb,"log",objective="log"),
              changed(lb,"gradient-metric",lbfgs=dict(initial_metric="gradient-scaled")),
              changed(lb,"a0",warmup_updates=0), changed(lb,"a10000",warmup_updates=10000),
              changed(lb,"log-gradient-a10000",objective="log",evaluation="stable",warmup_updates=10000,
                      lbfgs=dict(initial_metric="gradient-scaled"))]
    for method in ADAPTIVE:
        rate = .1 if method == "muon" else .01
        base = dict(method=method,label=f"{method}-lr{rate:g}",adaptive=dict(learning_rate=rate))
        result += [base, changed(base,"eps1e-16",adaptive=dict(eps=1e-16)),
                   changed(base,"eps1e-32",adaptive=dict(eps=1e-32)),
                   changed(base,"cosine",adaptive=dict(schedule="cosine",end_factor=1e-6))]
        if method == "adam":result.append(changed(base,"ema999",ema_decay=.999))
        elif method == "muon":
            result += [changed(base,"aux03",adaptive=dict(muon_adam_ratio=.3)),
                       changed(base,"polar3",adaptive=dict(polar_refinements=3))]
        else:
            result += [changed(base,"moments95",adaptive=dict(b1=.95,b2=.95)),
                       changed(base,"refresh1",adaptive=dict(precondition_frequency=1)),
                       changed(base,"refresh50",adaptive=dict(precondition_frequency=50))]
    for cfg in bfgs_recipes():
        result.append({k:v for k,v in cfg.items() if k not in ("stage","campaign","pilot_phase")})
    assert Counter(r["method"] for r in result) == COUNTS
    return sorted(result,key=lambda r:(METHODS.index(r["method"]),r["label"]))


def spec(recipe,target,width,seed,phase,initialization="lecun_normal"):
    return dict(deepcopy(recipe),target=target,width=width,seed=seed,samples=4096,
        validation_samples=8192,report_samples=8192,seed_sets=deepcopy(SEEDS),
        initialization=initialization,campaign=CAMPAIGN,pilot_phase=phase,
        stage="confirmation" if phase == "confirmation" else "development")


def recipe_specs():
    result = [spec(r,t,w,s,"recipes") for s,t,w in product(SEEDS["development"],TARGETS,ANCHORS)
              for r in recipes()]
    control = next(r for r in recipes() if r["label"] == "ssb-stable-a10000-log-approx-wolfe")
    result += [dict(spec(changed(control,"glorot"),t,w,s,"recipes","glorot"),initialization_audit=True)
               for s,t,w in product(SEEDS["development"],TARGETS,ANCHORS)]
    assert len(result) == 1080
    return result


def read_task(root,task):
    cfg = json.loads((root/"configs"/Path(task["config"]).name).read_text())
    row = completed_case(root,dict(task,purpose=task.get("purpose",cfg["pilot_phase"])))
    path = root/cfg["stage"]/Path(task["output"]).name
    if row["complete"]:
        if json.loads((path/"config.json").read_text()) != cfg:
            raise ValueError("Stored case differs from the planned configuration")
        summary = json.loads((path/"summary.json").read_text())
        row["seconds"] = summary["warmup_seconds"]+summary["optimizer_seconds"]
    return cfg,row


def score(rows):
    return (float(np.exp(np.mean(np.log([max(r["validation_l2re"],1e-300) for r in rows])))),
            sum(r["status"] in FAILURES for r in rows),sum(r["seconds"] for r in rows))


def select_recipes(root):
    groups = defaultdict(list)
    tasks = json.loads((root/"recipes.json").read_text())["tasks"]
    for task in tasks:
        cfg,row = read_task(root,task)
        if not row["complete"]:raise ValueError("Recipe selection requires all cases to be verified")
        if not cfg.get("initialization_audit",False):groups[cfg["method"],cfg["label"]].append(row)
    expected = set(product(TARGETS,ANCHORS,SEEDS["development"]))
    rankings = defaultdict(list)
    for (method,label),rows in groups.items():
        if len(rows) != 27 or {(r["target"],r["width"],r["seed"]) for r in rows} != expected:
            raise ValueError("Unmatched recipe anchors")
        error,failures,seconds = score(rows)
        rankings[method].append(dict(label=label,validation_l2re=error,failures=failures,seconds=seconds))
    selected = {}
    for method in METHODS:
        assert len(rankings[method]) == COUNTS[method]
        rankings[method].sort(key=lambda r:(r["validation_l2re"],r["failures"],r["seconds"]))
        selected[method] = next(r for r in recipes() if r["label"] == rankings[method][0]["label"])
    result = dict(status="frozen",recipes=selected,rankings=dict(rankings),
        rule="Geometric mean validation L2RE on 27 matched anchors; ties by failures then runtime.")
    write_json(root/"frozen-recipes.json",result)
    return selected


def rate_spec(recipe,target,width,seed,exponent,phase):
    base = recipe["adaptive"]["learning_rate"]
    cfg = spec(changed(recipe,f"lrpow{exponent:+d}",adaptive=dict(learning_rate=base*3.**exponent)),
               target,width,seed,phase)
    cfg["lr_exponent"] = exponent
    return cfg


def rate_groups(root,phases):
    groups = defaultdict(lambda:defaultdict(list))
    for phase in phases:
        for task in json.loads((root/(phase+".json")).read_text())["tasks"]:
            cfg,row = read_task(root,task)
            if not row["complete"]:raise ValueError("LR selection requires verified full-budget trajectories")
            exponent = task["lr_exponent"]
            groups[cfg["method"],cfg["target"],cfg["width"]][exponent].append(row)
    assert set(groups) == set(product(ADAPTIVE,TARGETS,WIDTHS))
    for candidates in groups.values():
        for rows in candidates.values():
            if len(rows) != 3 or {r["seed"] for r in rows} != set(SEEDS["development"]):
                raise ValueError("An LR candidate is missing or duplicates a seed")
    return groups


def extension_exponent(candidates):
    winner = min(candidates,key=lambda exponent:score(candidates[exponent]))
    if winner == min(candidates):return winner-1
    if winner == max(candidates):return winner+1
    return None


def final_specs(frozen,rates,campaign=CAMPAIGN):
    result = []
    for seed,target,width,method in product(SEEDS["confirmation"],TARGETS,WIDTHS,METHODS):
        recipe = deepcopy(frozen[method])
        if method in ADAPTIVE:
            recipe["adaptive"]["learning_rate"] = rates[method,target,width]
        cfg = spec(recipe,target,width,seed,"confirmation")
        cfg.update(recipe_label=recipe["label"],label=method+"-final",campaign=campaign)
        result.append(cfg)
    assert len(result) == 594
    return result


def prepare_final(root):
    """Freeze the six agreed historical recipes; preflight reuses 18 final cases."""
    root.mkdir(parents=True,exist_ok=True)
    protocol = root/"protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text()).get("mode") != "final-only":
            raise ValueError("Use a new output directory for the final-only sweep")
        if (root/"confirmation.json").exists() and (root/"preflight.json").exists():
            return root/"confirmation.json"
    frozen = {r["method"]:r for r in recipes() if r["label"]==FINAL_LABELS[r["method"]]}
    assert set(frozen) == set(METHODS)
    rates = {(m,t,w):frozen[m]["adaptive"]["learning_rate"] for m,t,w in product(ADAPTIVE,TARGETS,WIDTHS)}
    write_json(protocol,dict(campaign=FINAL_CAMPAIGN,mode="final-only",methods=METHODS,
        targets=TARGETS,widths=WIDTHS,seed_sets=SEEDS,initialization="lecun_normal",
        training_samples=4096,validation_samples=8192,report_samples=8192,
        confirmation_cases=594,preflight_cases=18,preflight_is_confirmation_subset=True,
        tuning_enabled=False,max_concurrent_gpus=3,global_deadline=None,
        update_caps=dict(adam=200000,muon=200000,soap=30000,lbfgs=30000,bfgs=30000,ssbroyden=30000)))
    write_json(root/"frozen-recipes.json",dict(status="frozen",recipes=frozen,
        basis="Transferred from completed historical development experiments; no new recipe selection",
        limitation="Fixed for this comparison; not retuned for LeCun initialization"))
    write_json(root/"frozen-rates.json",dict(status="frozen",basis="Fixed historical rates, no per-cell tuning",
        selections=[dict(method=m,target=t,width=w,learning_rate=rate) for (m,t,w),rate in rates.items()]))
    path = root/"confirmation.json"
    if not path.exists():manifest(final_specs(frozen,rates,FINAL_CAMPAIGN),root,"confirmation",rung=200000)
    data = json.loads(path.read_text())
    preflight = []
    anchors = {("sine",8),("sine_mixture",128),("runge",1024)}
    for task in data["tasks"]:
        task["purpose"] = "confirmation"
        cfg = json.loads(Path(task["config"]).read_text())
        if cfg["seed"] == 20 and (cfg["target"],cfg["width"]) in anchors:
            preflight.append(dict(task,purpose="preflight"))
    assert len(preflight)==18
    write_json(path,data)
    write_json(root/"preflight.json",dict(name="preflight",subset_of="confirmation",tasks=preflight))
    return path


def prepare(root,phase):
    root.mkdir(parents=True,exist_ok=True)
    protocol=root/"protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()).get("mode")=="final-only":
        raise ValueError("Final-only campaigns cannot prepare tuning phases")
    path = root/(phase+".json")
    if path.exists():return path
    if phase == "recipes":
        specs = recipe_specs()
        write_json(root/"protocol.json",dict(campaign=CAMPAIGN,methods=METHODS,targets=TARGETS,widths=WIDTHS,
            anchors=ANCHORS,seed_sets=SEEDS,initialization="lecun_normal",recipe_counts=COUNTS,
            training_samples=4096,validation_samples=8192,report_samples=8192,confirmation_cases=594,
            global_deadline=None,max_concurrent_gpus=3,max_lr_expansion_rounds=2,
            update_caps=dict(adam=200000,muon=200000,soap=30000,lbfgs=30000,bfgs=30000,ssbroyden=30000)))
    elif phase.startswith("lr"):
        round_number = int(phase[2:])
        if round_number not in (0,1,2):raise ValueError("At most two LR expansions")
        frozen = select_recipes(root) if round_number == 0 else json.loads((root/"frozen-recipes.json").read_text())["recipes"]
        if round_number == 0:
            specs = [rate_spec(frozen[m],t,w,s,e,phase)
                     for m,t,w,e,s in product(ADAPTIVE,TARGETS,WIDTHS,(-1,0,1),SEEDS["development"])]
        else:
            groups = rate_groups(root,[f"lr{i}" for i in range(round_number)])
            specs = [rate_spec(frozen[m],t,w,s,e,phase) for (m,t,w),candidates in groups.items()
                     if (e:=extension_exponent(candidates)) is not None for s in SEEDS["development"]]
    elif phase == "confirmation":
        frozen = json.loads((root/"frozen-recipes.json").read_text())["recipes"]
        groups = rate_groups(root,["lr0","lr1","lr2"])
        rates = {}; selections = []
        for (method,target,width),candidates in groups.items():
            winner = min(candidates,key=lambda exponent:score(candidates[exponent]))
            rate = frozen[method]["adaptive"]["learning_rate"]*3.**winner
            rates[method,target,width] = rate
            selections.append(dict(method=method,target=target,width=width,exponent=winner,learning_rate=rate,
                candidates=[dict(exponent=e,validation_l2re=score(rows)[0],cases=[r["case"] for r in rows])
                            for e,rows in sorted(candidates.items())]))
        write_json(root/"frozen-rates.json",dict(status="frozen",selections=selections))
        specs = final_specs(frozen,rates)
    else:raise ValueError(phase)
    path = manifest(specs,root,phase,rung=200000)
    data = json.loads(path.read_text())
    if phase.startswith("lr"):
        anchors = {}
        if phase == "lr0":
            for task in json.loads((root/"recipes.json").read_text())["tasks"]:
                cfg,_ = read_task(root,task)
                anchors[cfg["label"],cfg["target"],cfg["width"],cfg["seed"]] = task
        for task,cfg in zip(data["tasks"],specs):
            if phase == "lr0" and cfg["lr_exponent"] == 0 and cfg["width"] in ANCHORS:
                # Reuse the byte-identical completed anchor trajectory at its base LR.
                task.update(anchors[frozen[cfg["method"]]["label"],cfg["target"],cfg["width"],cfg["seed"]])
                task["reused_recipe_anchor"] = True
            task["lr_exponent"] = cfg["lr_exponent"]
    for task in data["tasks"]:task["purpose"] = phase
    write_json(path,data)
    return path


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--prepare",choices=("recipes","lr0","lr1","lr2","confirmation"),required=True)
    args=parser.parse_args();print(prepare(args.root,args.prepare))
