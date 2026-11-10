"""Audit complete raw update histories of verified confirmation artifacts."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from .campaign_plots import collect
from .run import write_json


def audit_history(path,cfg,summary):
    warm=summary["warmup_updates"]
    total=summary["total_updates"]
    count=0;previous=None;phase=None;best=None;transition_count=0
    with gzip.open(path,"rt") as stream:
        for line in stream:
            row=json.loads(line);count+=1
            update=row["total_updates"]
            if update != row["accepted_updates"]:raise ValueError("Different update axes")
            if previous is None:
                if update != (1 if warm else 0):raise ValueError("Missing initial history")
            elif update == previous:
                if not (phase == "adam-warmup" and row["phase"] == "optimizer" and update == warm):
                    raise ValueError("Duplicate update outside handoff")
                transition_count+=1
            elif update != previous+1:
                raise ValueError("Gap or reversed update in history")
            if row["phase"] == "optimizer":
                if row["optimizer_updates"] != update-warm:raise ValueError("Incorrect finisher offset")
            elif row["phase"] != "adam-warmup" or row["optimizer_updates"] != 0:
                raise ValueError("Invalid warmup phase")
            for key in ("train_mse","validation_mse","best_validation_mse","train_l2re","validation_l2re","best_validation_l2re"):
                if not math.isfinite(row[key]) or row[key] < 0:raise ValueError("Invalid finite-error history")
            if phase == row["phase"] and best is not None and row["best_validation_mse"] > best:
                raise ValueError("Best validation error increased inside a phase")
            phase=row["phase"];best=row["best_validation_mse"];previous=update
    if previous != total or count != total+1:raise ValueError("History and checkpoint update counts differ")
    if transition_count != bool(warm):raise ValueError("Missing or duplicated warmup handoff")
    if total-warm != summary["optimizer_updates"]:raise ValueError("Budget counters differ")
    if summary["optimizer_updates"] > cfg["cap"] or warm > cfg["warmup_updates"]:
        raise ValueError("Cumulative budget exceeded")
    return dict(verified=True,raw_rows=count,total_updates=total,warmup_updates=warm,
                optimizer_updates=summary["optimizer_updates"],history_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def audit(root,output):
    rows,_=collect(root);results=[]
    for row in rows:
        path=Path(row["run_directory"])
        summary=json.loads((path/"summary.json").read_text())
        if summary["status"] == "active":continue
        cfg=json.loads((path/"config.json").read_text())
        if cfg["stage"] != "confirmation" or cfg["seed"] not in (2,3,4):raise ValueError("Invalid confirmation split")
        if cfg["samples"] != 4096 or cfg["validation_samples"] != 8192 or cfg["report_samples"] != 8192:
            raise ValueError("Grid differs from the provisional frozen contract")
        result=audit_history(path/"history.jsonl.gz",cfg,summary)
        results.append(dict(result,case=path.name,model_artifact=row["model_artifact"]))
    record=dict(verified=len(results),expected=225,cases=results)
    write_json(output,record);return record


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True);args=parser.parse_args()
    result=audit(args.root,args.output);print(json.dumps(dict(verified=result["verified"],expected=result["expected"])))
