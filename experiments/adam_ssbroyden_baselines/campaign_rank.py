"""Rank complete matched development cases and retain distinct late improvers."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from .run import write_json


def verified_artifacts(path,verification,artifacts):
    if not (verification.get("verified") and all(verification.get(key)==artifacts.get(key)
            and artifacts.get(key) for key in ("model","state"))):return False
    # A resumed run keeps its old artifact IDs until its next upload finishes.
    # Evidence mirrors preserve source mtimes with rsync -a. Require verification
    # after the last checkpoint/history write, including when the IDs still match.
    verified_at=(path/"verification.json").stat().st_mtime_ns
    return all((not (path/name).exists()) or (path/name).stat().st_mtime_ns <= verified_at
               for name in ("summary.json","state.npz","best-validation.npz","history.jsonl.gz"))


def late_improvement(path,updates):
    earlier=last=None
    if not (path/"history.jsonl.gz").exists():return 0.
    with gzip.open(path/"history.jsonl.gz","rt") as stream:
        for line in stream:
            row=json.loads(line)
            if row.get("phase") != "optimizer":continue
            if row["optimizer_updates"] <= .8*updates:earlier=row["best_validation_l2re"]
            last=row["best_validation_l2re"]
    return max(0.,1-last/earlier) if earlier and last is not None else 0.


def rank(root,manifest):
    groups=defaultdict(list);waiting=[]
    for task in json.loads(manifest.read_text())["tasks"]:
        config=root/Path(task["config"]).parent.name/Path(task["config"]).name
        cfg=json.loads(config.read_text())
        path=root/cfg["stage"]/Path(task["output"]).name
        key=(cfg["method"],cfg["label"])
        entry=dict(cfg=cfg,path=path,task=task)
        if not all((path/name).exists() for name in ("summary.json","verification.json","artifacts.json")):
            entry["pending"]=True
        else:
            summary=json.loads((path/"summary.json").read_text())
            verified=json.loads((path/"verification.json").read_text())
            artifact=json.loads((path/"artifacts.json").read_text())
            terminal=summary["status"] not in ("active","resource_interrupted")
            budget_met=summary["optimizer_updates"] >= min(task["rung"],cfg["cap"])
            stopped=summary["status"] in ("plateau","zero_train_loss","nonfinite","search_failed","non_descent","no_representable_step")
            entry["pending"]=not(terminal and (budget_met or stopped) and verified_artifacts(path,verified,artifact))
            if not entry["pending"]:
                entry.update(error=summary["best_validation_l2re"],status=summary["status"],
                    seconds=summary["optimizer_seconds"]+summary["warmup_seconds"],
                    late_improvement=late_improvement(path,summary["optimizer_updates"]))
        groups[key].append(entry)
    complete=defaultdict(list)
    for (method,label),entries in groups.items():
        if any(e["pending"] for e in entries):
            waiting.append(dict(method=method,label=label,complete=sum(not e["pending"] for e in entries),expected=len(entries)))
        else:complete[method].append((label,entries))
    rankings={}
    for method,candidates in complete.items():
        # Do not compare aggregates assembled from different anchor sets.
        keys=lambda entries:{(e["cfg"]["target"],e["cfg"]["width"],e["cfg"]["seed"]) for e in entries}
        anchors=keys(candidates[0][1])
        if any(keys(entries) != anchors for _,entries in candidates):raise ValueError("Unmatched candidate anchors")
        anchor=lambda e:(e["cfg"]["target"],e["cfg"]["width"],e["cfg"]["seed"])
        best={a:min(e["error"] for _,entries in candidates for e in entries if anchor(e)==a) for a in anchors}
        scored=[]
        for label,entries in candidates:
            score=float(np.exp(np.mean([np.log(max(e["error"],1e-300)/max(best[anchor(e)],1e-300)) for e in entries])))
            failures=sum(e["status"] in ("nonfinite","search_failed","non_descent","no_representable_step") for e in entries)
            scored.append(dict(label=label,geometric_mean_error_ratio=score,failures=failures,
                seconds=sum(e["seconds"] for e in entries),late_improvement=float(np.median([e["late_improvement"] for e in entries])),
                errors=[dict(target=e["cfg"]["target"],width=e["cfg"]["width"],seed=e["cfg"]["seed"],error=e["error"]) for e in entries]))
        scored.sort(key=lambda r:(r["geometric_mean_error_ratio"],r["failures"],r["seconds"]))
        selected=[r["label"] for r in scored[:2]]
        late=sorted((r for r in scored[2:] if r["late_improvement"] > .01),key=lambda r:-r["late_improvement"])
        if late:selected.append(late[0]["label"])
        rankings[method]=dict(candidates=scored,promote=selected,all_candidates_complete=not any(w["method"] == method for w in waiting))
    return dict(rankings=rankings,waiting=waiting)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();result=rank(args.root,args.manifest);write_json(args.output,result);print(json.dumps(result,indent=2))
