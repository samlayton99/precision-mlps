"""Compare the bounded post-freeze development trials without changing recipes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .campaign_rank import rank
from .run import write_json


def completed_case(root,task):
    config=root/Path(task["config"]).parent.name/Path(task["config"]).name
    cfg=json.loads(config.read_text())
    path=root/cfg["stage"]/Path(task["output"]).name
    result=dict(method=cfg["method"],target=cfg["target"],width=cfg["width"],seed=cfg["seed"],
                samples=cfg["samples"],label=cfg["label"],purpose=task["purpose"],case=path.name)
    required=("summary.json","verification.json","artifacts.json")
    if not all((path/name).exists() for name in required):return dict(result,status="pending",complete=False)
    summary,verified,artifact=(json.loads((path/name).read_text()) for name in required)
    budget_met=summary["optimizer_updates"] >= min(task["rung"],cfg["cap"])
    stopped=summary["status"] in ("plateau","zero_train_loss","nonfinite","search_failed","non_descent","no_representable_step")
    complete=(summary["status"] not in ("active","resource_interrupted") and (budget_met or stopped)
              and verified.get("verified") and all(verified.get(key)==artifact.get(key) and artifact.get(key)
                  for key in ("model","state")))
    result.update(status=summary["status"],complete=bool(complete),optimizer_updates=summary["optimizer_updates"])
    if complete:
        evaluation=cfg["evaluation"]
        error=verified["selected"][evaluation+"/validation_l2re"]
        result.update(validation_l2re=error,model_artifact=artifact["model"],state_artifact=artifact["state"],
                      replay_discrepancy=abs(error-summary["best_validation_l2re"]))
    return result


def matched_ratio(baseline,candidate):
    result=dict(complete=bool(baseline and candidate and baseline["complete"] and candidate["complete"]))
    if not result["complete"]:return result
    a,b=baseline["validation_l2re"],candidate["validation_l2re"]
    return dict(result,baseline_l2re=a,candidate_l2re=b,ratio=b/a if a else None,
                absolute_improvement=a-b,
                recorded_replay_discrepancy=baseline["replay_discrepancy"]+candidate["replay_discrepancy"],
                baseline_model=baseline["model_artifact"],candidate_model=candidate["model_artifact"])


def analyze(root,output):
    manifest=json.loads((root/"postfreeze.json").read_text())
    tasks=manifest["tasks"]
    rows=[completed_case(root,task) for task in tasks]
    output.mkdir(parents=True,exist_ok=True)
    # Numerical candidates and their controls all use the same three seed-0 anchors.
    purposes=("matched-full-budget-control","previously-unstarted-numerical-candidate")
    ranking_tasks=[task for task in tasks if task["purpose"] in purposes]
    for row in rows:
        if row["purpose"] in purposes:
            assert row["width"]==512 and row["seed"]==0 and row["samples"]==4096
    ranking_manifest=output/"postfreeze-ranking-inputs.json"
    write_json(ranking_manifest,dict(tasks=ranking_tasks))
    ranking=rank(root,ranking_manifest)
    controls={(r["method"],r["target"]):r for r in rows if r["purpose"]=="matched-full-budget-control"}
    transfers={(r["method"],r["target"]):r for r in rows if r["purpose"]=="development-seed-transfer"}
    seed_checks=[dict(method=method,target=target,**matched_ratio(base,transfers.get((method,target))))
                 for (method,target),base in controls.items()]
    samples=[]
    for candidate in rows:
        if candidate["purpose"] != "ssb-training-sample-check":continue
        group=controls if candidate["seed"]==0 else transfers
        samples.append(dict(target=candidate["target"],seed=candidate["seed"],
            **matched_ratio(group.get(("ssbroyden",candidate["target"])),candidate)))
    result=dict(phase="post-freeze development",recipes_changed=False,
        interpretation="These results were collected after the core recipes were frozen; incomplete candidates are not ranked.",
        expected=len(rows),complete=sum(r["complete"] for r in rows),
        status_counts=dict(Counter(r["status"] for r in rows)),cases=rows,
        numerical_ranking=ranking,seed_transfer=seed_checks,ssb_sample_count=samples)
    write_json(output/"postfreeze-results.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();result=analyze(args.root,args.output)
    print(json.dumps(dict(complete=result["complete"],expected=result["expected"],status_counts=result["status_counts"])))
