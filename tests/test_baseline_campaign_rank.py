import gzip
import json

from experiments.adam_ssbroyden_baselines.campaign_rank import late_improvement,rank
from experiments.adam_ssbroyden_baselines.campaign_study import manifest
from experiments.adam_ssbroyden_baselines.run import write_json


def test_rank_requires_verified_matched_cases_and_preserves_late_improver(tmp_path):
    specs=[dict(method="adam",label=label,target=target,width=128) for label in ("a","b","c") for target in ("sine","runge")]
    path=manifest(specs,tmp_path,"test",rung=10)
    tasks=json.loads(path.read_text())["tasks"]
    for i,task in enumerate(tasks):
        from pathlib import Path
        output=Path(task["output"]);output.mkdir(parents=True)
        write_json(output/"summary.json",dict(status="rung_complete",best_validation_l2re=1+i//2,
            optimizer_seconds=1.,warmup_seconds=0.,optimizer_updates=10))
        write_json(output/"artifacts.json",dict(model=str(i),state="state-"+str(i)))
        write_json(output/"verification.json",dict(verified=True,model=str(i),state="state-"+str(i)))
        with gzip.open(output/"history.jsonl.gz","wt") as stream:
            for step,error in ((8,4.),(10,3. if i >=4 else 4.)):
                stream.write(json.dumps(dict(phase="optimizer",optimizer_updates=step,best_validation_l2re=error))+"\n")
    result=rank(tmp_path,path)["rankings"]["adam"]
    assert result["all_candidates_complete"] and result["promote"] == ["a","b","c"]
    assert result["candidates"][-1]["late_improvement"] == .25
    tasks[0]["rung"]=20;write_json(path,dict(tasks=tasks))
    result=rank(tmp_path,path)
    assert not result["rankings"]["adam"]["all_candidates_complete"]
    assert result["waiting"][0]["label"] == "a"
    tasks[0]["rung"]=10;write_json(path,dict(tasks=tasks))
    write_json(output/"artifacts.json",dict(model="new-version"))
    result=rank(tmp_path,path)
    assert not result["rankings"]["adam"]["all_candidates_complete"]
    assert result["waiting"][0]["label"] == "c"
