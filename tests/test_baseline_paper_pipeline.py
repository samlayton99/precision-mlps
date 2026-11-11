import json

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
