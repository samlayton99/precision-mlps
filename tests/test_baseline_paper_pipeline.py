import json
from pathlib import Path

import pytest

from experiments.adam_ssbroyden_baselines import paper_pipeline as pipeline
from experiments.adam_ssbroyden_baselines.run import write_json


def test_packed_array_respects_three_gpu_cap_and_has_checked_retry_controller(tmp_path,monkeypatch):
    commands=[]
    def sbatch(command,text):
        commands.append(command)
        return str(8000+len(commands))
    monkeypatch.setattr(pipeline.subprocess,"check_output",sbatch)
    monkeypatch.setattr(pipeline,"pending",lambda *_:[dict(output=str(i)) for i in range(1080)])
    jobs=dict(submitted={})
    assert pipeline.submit(tmp_path,jobs,"recipes")
    assert "--array=0-269%3" in commands[0] and "--gres=gpu:1" in commands[0]
    assert "--dependency=afterany:8001" in commands[1]
    assert not any(c.startswith("--gres") for c in commands[1])
    assert jobs["submitted"]["recipes:0"]["cases"]==1080


def test_failed_gate_retries_without_starting_training(tmp_path,monkeypatch):
    from experiments.adam_ssbroyden_baselines import paper_results
    write_json(tmp_path/"jobs.json",dict(source="test",submitted={"gate:0":dict(array=8001)},status="running"))
    write_json(tmp_path/"gate.json",dict(verified=False))
    submitted=[]
    def submit(root,jobs,phase,attempt):
        submitted.append((phase,attempt));write_json(root/"jobs.json",jobs)
    monkeypatch.setattr(pipeline,"submit",submit)
    monkeypatch.setattr(paper_results,"publish",lambda *a,**k:None)
    pipeline.advance(tmp_path,"gate",0)
    assert submitted==[("gate",1)]
    assert json.loads((tmp_path/"jobs.json").read_text())["submitted"]["gate:0"]["handled"]


def test_successful_handoff_skips_empty_lr_expansions(tmp_path,monkeypatch):
    from experiments.adam_ssbroyden_baselines import paper_results
    write_json(tmp_path/"jobs.json",dict(source="test",submitted={"lr0:0":dict(array=8001)},status="running"))
    prepared=[];submitted=[]
    monkeypatch.setattr(pipeline,"pending",lambda *_:[])
    monkeypatch.setattr(pipeline,"status",lambda *_:{})
    monkeypatch.setattr(paper_results,"publish",lambda *a,**k:None)
    monkeypatch.setattr(pipeline,"prepare",lambda root,phase:prepared.append(phase))
    def submit(root,jobs,phase):
        submitted.append(phase)
        return phase=="confirmation"
    monkeypatch.setattr(pipeline,"submit",submit)
    pipeline.advance(tmp_path,"lr0",0)
    assert prepared==submitted==["lr1","lr2","confirmation"]


def test_final_only_launch_and_handoff_reuse_preflight_without_tuning(tmp_path,monkeypatch):
    from experiments.adam_ssbroyden_baselines import paper_results
    from experiments.adam_ssbroyden_baselines.paper_study import prepare
    code=tmp_path/"code";code.mkdir();(code/"SOURCE_REVISION").write_text("frozen")
    root=tmp_path/"runs"/"final"
    commands=[]
    def sbatch(command,text):
        commands.append(command);return str(9000+len(commands))
    monkeypatch.setattr(pipeline,"CODE",code)
    monkeypatch.setattr(pipeline,"source_record",lambda:dict(commit="frozen"))
    monkeypatch.setattr(pipeline.subprocess,"check_output",sbatch)
    monkeypatch.setattr(paper_results,"publish",lambda *a,**k:None)
    pipeline.advance(root,final_only=True)
    assert pipeline.phases(root)==("preflight","confirmation")
    jobs=json.loads((root/"jobs.json").read_text())
    assert jobs["submitted"]["preflight:0"]["cases"]==18
    assert "--array=0-4%3" in commands[0]
    with pytest.raises(ValueError,match="verified final-sweep"):pipeline.verify_preflight(root)
    with pytest.raises(ValueError,match="cannot submit"):pipeline.submit(root,jobs,"recipes")
    with pytest.raises(ValueError,match="cannot prepare"):prepare(root,"lr0")
    # Completed preflight cases include a legitimate numerical stop. Accuracy or
    # reaching the cap is not required once a finite checkpoint is verified.
    completed={}
    for task in pipeline.tasks(root,"preflight"):
        cfg=json.loads(Path(task["config"]).read_text());out=Path(task["output"]);out.mkdir(parents=True)
        write_json(out/"source.json",dict(commit="frozen"))
        write_json(out/"hashes.json",dict(initialization=str(cfg["width"]),training_grid="train",validation_grid="val"))
        write_json(out/"execution.json",[dict(total_seconds=120.)])
        completed[task["output"]]=(cfg,dict(complete=True,case=out.name,status="search_failed",model_artifact="test/model:v0"))
    original=pipeline.read_task
    monkeypatch.setattr(pipeline,"read_task",lambda r,t:completed.get(t["output"]) or original(r,t))
    pipeline.advance(root,"preflight",0)
    jobs=json.loads((root/"jobs.json").read_text())
    assert jobs["submitted"]["confirmation:0"]["cases"]==576
    assert "--array=0-143%3" in commands[2]
    assert json.loads((root/"gate.json").read_text())["verified"]
    assert pipeline.status(root)["confirmation"]["verified"]==18
    assert not any((root/(p+".json")).exists() for p in ("recipes","lr0","lr1","lr2"))


def test_final_mode_persists_across_a_restart_without_cli_flag(tmp_path,monkeypatch):
    from experiments.adam_ssbroyden_baselines import paper_results
    from experiments.adam_ssbroyden_baselines.paper_study import prepare_final
    code=tmp_path/"code";code.mkdir();(code/"SOURCE_REVISION").write_text("frozen")
    root=tmp_path/"campaign";prepare_final(root)
    monkeypatch.setattr(pipeline,"CODE",code)
    monkeypatch.setattr(paper_results,"publish",lambda *a,**k:None)
    submitted=[]
    monkeypatch.setattr(pipeline,"submit",lambda r,j,p:submitted.append(p))
    pipeline.advance(root)
    assert submitted==["preflight"] and not (root/"recipes.json").exists()
