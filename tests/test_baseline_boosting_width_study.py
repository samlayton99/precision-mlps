import json
from itertools import product
from pathlib import Path

import pytest

from experiments.adam_ssbroyden_baselines import boosting_study as study
from experiments.adam_ssbroyden_baselines.boosting_width_study import WIDTHS, PREFLIGHT, manifest
from experiments.adam_ssbroyden_baselines.boosting_width_results import collect,draw,statistics,thresholds
from experiments.adam_ssbroyden_baselines.run import write_json


def test_shared_matrix_covers_every_width_and_three_seeds_without_duplicate_training(tmp_path):
    tasks=manifest(tmp_path,tmp_path/"parents",tmp_path/"pilot")
    assert len(tasks)==len({t["name"] for t in tasks})==117
    endpoints=[(count,t["spec"]["target"],count*t["spec"]["width"],t["spec"]["seed"])
               for t in tasks for count in t["spec"]["endpoint_stages"]]
    assert len(endpoints)==len(set(endpoints))==198
    assert set(endpoints)==set(product((2,4),study.TARGETS,WIDTHS,study.SEEDS))
    assert sum(t["new_parent"] for t in tasks)==36
    assert sum(t["spec"]["stages"]-t["imported_corrections"] for t in tasks)==279
    assert sum(t["spec"]["stages"]>t["imported_corrections"] for t in tasks)==108
    assert sum(count-1<=t["imported_corrections"] for t in tasks for count in t["spec"]["endpoint_stages"])==27
    assert {(t["spec"]["target"],t["spec"]["width"],t["spec"]["seed"]) for t in tasks[:6]}==set(PREFLIGHT)
    assert all(t["preflight"] for t in tasks[:6]) and not any(t["preflight"] for t in tasks[6:])
    for t in tasks:
        cfg=t["spec"]
        assert cfg["warmup_updates"]==10000 and cfg["cap"]==30000
        assert cfg["samples"]==4096 and cfg["validation_samples"]==cfg["report_samples"]==8192
        assert cfg["width"]==cfg["parent_width"]==cfg["component_width"]
        assert cfg["search"]["curvature"]==1e-32 and cfg["objective"]=="log_mse"


def test_width_launch_is_six_preflight_cases_at_most_three_gpus(tmp_path,monkeypatch):
    write_json(tmp_path/"protocol.json",dict(tasks=manifest(tmp_path,tmp_path/"parents",tmp_path/"pilot")))
    calls=[]
    def submit(command,**kwargs):
        calls.append(command);return str(100+len(calls))
    monkeypatch.setattr(study.subprocess,"check_output",submit)
    study.submit(tmp_path,dict(submitted={}),"preflight")
    assert "--array=0-5%3" in calls[0] and "--dependency=afterany:101" in calls[1]


def test_new_parent_is_verified_before_corrections_and_failure_is_accounted(tmp_path,monkeypatch):
    task=manifest(tmp_path,tmp_path/"parents",tmp_path/"pilot")[0]
    write_json(tmp_path/"preflight-attempt0.json",dict(tasks=[task]))
    parent=Path(task["spec"]["parent"]);parent.mkdir(parents=True)
    calls=[]
    class Child:
        def __init__(self,command):
            calls.append(command)
            if "--verify" in command and str(parent) in command:write_json(parent/"verification.json",dict(verified=True))
        def wait(self):return 0
        def send_signal(self,sig):pass
    monkeypatch.setattr(study.subprocess,"Popen",Child)
    monkeypatch.setattr(study,"complete",lambda task:len(calls)>=4)
    study.worker(tmp_path,"preflight",0,0)
    assert len(calls)==4
    assert "--deadline" in calls[0] and "inf" in calls[0] and "--require-gpu" in calls[0]
    assert calls[1][-2:]==["--verify",str(parent)]
    assert calls[2][2].endswith("boosting_run") and calls[3][-2:]==["--verify",task["output"]]
    assert study.read(Path(task["output"])/"execution.json")[0]["total_seconds"]>=0
    # A technical parent failure still records consumed worker time.
    (parent/"verification.json").unlink();calls.clear()
    monkeypatch.setattr(Child,"wait",lambda self:1)
    with pytest.raises(SystemExit):study.worker(tmp_path,"preflight",0,0)
    assert len(study.read(Path(task["output"])/"execution.json"))==2


def populate(tmp_path):
    tasks=manifest(tmp_path,tmp_path/"parents",tmp_path/"pilot");source=dict(commit="frozen")
    write_json(tmp_path/"protocol.json",dict(tasks=tasks,source=source))
    for task in tasks:
        cfg=task["spec"];folder=Path(task["output"]);folder.mkdir(parents=True)
        ids=dict(model="hazy-research/project/model:v0",state="state",endpoints={})
        verified=dict(verified=True,model=ids["model"],state=ids["state"],endpoint_verification={})
        for count in cfg["endpoint_stages"]:
            width=count*cfg["width"];p=3*width+1;actual=p if count==2 else 3*(width-cfg["width"])+1
            metrics={"primary/"+grid+"_l2re":(cfg["seed"]-19)*1e-4/width**4 for grid in ("train","validation","report")}
            summary=dict(target=cfg["target"],seed=cfg["seed"],width=width,total_stages=count,component_width=cfg["width"],
                nominal_parameters=p,deployed_width=(actual-1)//3,deployed_parameters=actual,trained_parameters=p+count-1,
                completed_corrections=count-1,retained_corrections=count-1 if count==2 else count-2,
                cumulative_updates=count*40000,correction_updates=(count-1)*40000,cumulative_training_seconds=count*60.,
                imported_correction_updates=min(task["imported_corrections"],count-1)*40000,
                fresh_correction_updates=max(count-1-task["imported_corrections"],0)*40000,termination="stage_schedule_complete")
            endpoint=folder/"endpoints"/f"stages-{count}";endpoint.mkdir(parents=True)
            write_json(endpoint/"summary.json",summary);(endpoint/"best-validation.npz").write_bytes(b"verified-model")
            ids["endpoints"][str(count)]=f"hazy-research/project/{task['name']}-stage{count}:v0"
            verified["endpoint_verification"][str(count)]=dict(verified=True,model=ids["endpoints"][str(count)],
                parameters_sha256="verified",selected=metrics)
        for name,value in (("config",cfg),("source",source),("artifacts",ids),("verification",verified),
                ("summary",dict(status="complete")),("execution",[dict(total_seconds=50.)])):
            write_json(folder/(name+".json"),value)
    metrics={"standard/"+grid+"_l2re":1e-8 for grid in ("train","validation","report")}
    controls=[dict(target=t,width=w,seed=s,summary=dict(total_updates=40000,warmup_seconds=1.,optimizer_seconds=2.),
        verification=dict(selected=metrics),artifacts=dict(model="model"),path="parent",checkpoint_sha256="hash")
        for t,w,s in product(study.TARGETS,WIDTHS,study.SEEDS)]
    construction=[dict(target=t,width=w,status="complete" if w>=24 else "invalid_envelope_pole_distance",
        selected={k:1e-14 for k in metrics} if w>=24 else None,path="construction",checkpoint_sha256="hash")
        for t,w in product(study.TARGETS,WIDTHS)]
    write_json(tmp_path/"references.json",dict(construction=construction,monolithic=controls))
    return tasks


def test_final_coverage_thresholds_and_parameter_plots(tmp_path):
    tasks=populate(tmp_path)
    rows,sequences=collect(tmp_path,True)
    assert len(rows)==330 and len(sequences)==117
    stats=statistics(rows)
    assert all(r["seeds"]==3 for r in stats if r["method"]!="construction")
    limits=thresholds(stats,True)
    reference=next(r for r in limits if (r["method"],r["target"],r["threshold"])==("construction","sine",1e-12))
    assert reference["smallest_tested_width"]==24 and reference["nominal_parameters"]==73
    assert all(r["status"]=="unreached" for r in limits if r["method"]=="construction" and r["threshold"]==1e-15)
    draw(rows,stats,tmp_path/"figures",True)
    assert len(list((tmp_path/"figures").glob("*.pdf")))==3
    assert len(list((tmp_path/"figures").glob("*.svg")))==3
    # A stale endpoint artifact cannot masquerade as a complete run.
    path=Path(tasks[0]["output"])/"artifacts.json";ids=study.read(path)
    ids["endpoints"]["4"]="wrong";write_json(path,ids)
    assert not study.complete(tasks[0])
    with pytest.raises(ValueError,match="198 verified"):collect(tmp_path,True)
    partial,_=collect(tmp_path,False)
    assert not any(r["method"]=="boost-4" and r["target"]=="sine" and r["width"]==8 for r in statistics(partial))
