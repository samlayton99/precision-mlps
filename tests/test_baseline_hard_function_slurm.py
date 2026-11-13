import pytest
from types import SimpleNamespace

from experiments.adam_ssbroyden_baselines import hard_function_slurm as slurm
from experiments.adam_ssbroyden_baselines.run import write_json


def options(root):
    return dict(options=dict(partition="verified-partition",account="verified-account",qos="normal",base=str(root)),allocations={})


def test_preflight_then_three_bounded_allocations_and_dependent_report(tmp_path,monkeypatch):
    calls=[]
    def sbatch(command,**kwargs):
        calls.append(command);return str(100+len(calls))
    monkeypatch.setattr(slurm.subprocess,"check_output",sbatch)
    jobs=options(tmp_path)
    slurm.submit(tmp_path,jobs,"worker",20)
    assert len(calls)==1 and "--time=465" in calls[0] and "--gres=gpu:1" in calls[0]
    write_json(tmp_path/"preflight.json",dict(verified=False))
    with pytest.raises(ValueError,match="not verified"):slurm.after_preflight(tmp_path)
    assert len(calls)==1
    write_json(tmp_path/"preflight.json",dict(verified=True,accuracy_gate=None))
    slurm.after_preflight(tmp_path)
    assert len(calls)==4 and "--time=45" in calls[3]
    assert "--dependency=afterany:101:102:103" in calls[3]
    recorded=slurm.read(tmp_path/"jobs.json")
    assert sum(a["limit_seconds"] for a in recorded["allocations"].values())==86400
    slurm.after_preflight(tmp_path)
    assert len(calls)==4  # Repeated handoff cannot duplicate spending.
    with pytest.raises(ValueError,match="already submitted"):slurm.submit(tmp_path,recorded,"worker",20)
    with pytest.raises(ValueError,match="Unexpected worker"):slurm.submit(tmp_path,recorded,"worker",23)


def test_excess_reservation_is_rejected_before_sbatch(tmp_path,monkeypatch):
    jobs=options(tmp_path);jobs["allocations"]["previous-attempt"]=dict(limit_seconds=80000)
    def forbidden(*args,**kwargs):raise AssertionError("Budget violation reached scheduler")
    monkeypatch.setattr(slurm.subprocess,"check_output",forbidden)
    with pytest.raises(ValueError,match="24 GPU-hour cap"):slurm.submit(tmp_path,jobs,"worker",20)


def test_report_cannot_run_early_outside_its_dependent_job(tmp_path,monkeypatch):
    write_json(tmp_path/"jobs.json",dict(allocations=dict(report=dict(job_id=105))))
    monkeypatch.delenv("SLURM_JOB_ID",raising=False)
    with pytest.raises(ValueError,match="dependency-controlled"):slurm.finish(tmp_path)
    assert not (tmp_path/"training-closed.json").exists()


def test_launch_rejects_uncommitted_source_and_repeated_campaign(tmp_path,monkeypatch):
    monkeypatch.setattr(slurm,"prepare",lambda root:dict(source=dict(diff="uncommitted",commit="test")))
    with pytest.raises(ValueError,match="Commit the numerical source"):
        slurm.launch(tmp_path,"partition",None,None,tmp_path)
    write_json(tmp_path/"jobs.json",{})
    with pytest.raises(ValueError,match="already submitted"):
        slurm.launch(tmp_path,"partition",None,None,tmp_path)


def test_completed_upload_is_replayed_without_retraining(tmp_path):
    task=dict(output=str(tmp_path),spec=dict(seed=20));source=dict(commit="frozen")
    assert not slurm.trained(task,source)
    for name,value in (("config.json",task["spec"]),("source.json",source),
            ("artifacts.json",dict(model="saved")),("summary.json",dict(status="complete"))):
        write_json(tmp_path/name,value)
    (tmp_path/"best-validation.npz").touch()
    assert slurm.trained(task,source)
    assert not (tmp_path/"verification.json").exists()
    write_json(tmp_path/"summary.json",dict(status="resource_interrupted"))
    assert not slurm.trained(task,source)
    with pytest.raises(ValueError,match="frozen protocol"):slurm.trained(task,dict(commit="changed"))


def test_recovery_requires_charged_prior_attempt_and_archives_state(tmp_path,monkeypatch):
    previous=dict(job_id="47",status="failed",elapsed_seconds=5330)
    write_json(tmp_path/"worker-20.json",previous)
    jobs=dict(allocations={"20":dict(job_id=60,limit_seconds=22560),
        "21":dict(job_id=56,limit_seconds=27900),"22":dict(job_id=57,limit_seconds=27900),
        "report":dict(job_id=58,limit_seconds=2700)})
    monkeypatch.setenv("SLURM_JOB_ID","60")
    write_json(tmp_path/"jobs.json",jobs)
    with pytest.raises(ValueError,match="Charge previous"):slurm.resume_state(tmp_path,20,22560)
    jobs["allocations"]["previous-20-47"]=dict(job_id=47,limit_seconds=5336,actual_elapsed_seconds=5336)
    write_json(tmp_path/"jobs.json",jobs)
    with pytest.raises(ValueError,match="recorded allocation"):slurm.resume_state(tmp_path,20,27900)
    jobs["allocations"]["previous-20-47"]["limit_seconds"]=6000
    write_json(tmp_path/"jobs.json",jobs)
    with pytest.raises(ValueError,match="Charge previous"):slurm.resume_state(tmp_path,20,22560)
    jobs["allocations"]["previous-20-47"]["limit_seconds"]=5336
    write_json(tmp_path/"jobs.json",jobs)
    archive=slurm.resume_state(tmp_path,20,22560)
    assert slurm.read(archive)==previous
    with pytest.raises(ValueError,match="already been archived"):slurm.resume_state(tmp_path,20,22560)


def test_worker_routes_completed_sequence_to_external_replay(tmp_path,monkeypatch):
    source=dict(commit="frozen");folder=tmp_path/"case";folder.mkdir()
    spec=dict(target="chirp4",width=16,seed=21)
    task=dict(name="chirp4-cw16-s21",output=str(folder),config="unused.json",spec=spec)
    write_json(tmp_path/"protocol.json",dict(source=source,parents=[],sequences=[task]))
    for name,value in (("source.json",source),("config.json",spec),("artifacts.json",{}),
            ("summary.json",dict(status="complete"))):write_json(folder/name,value)
    (folder/"best-validation.npz").touch()
    verifier=tmp_path/"verifier.py";verifier.write_text("# independent audit\n")
    calls=[]
    def child(command,**kwargs):
        calls.append(command);write_json(folder/"verification.json",dict(verified=True))
        return SimpleNamespace(poll=lambda:0,returncode=0)
    monkeypatch.setattr(slurm,"require_gpu",lambda:None)
    monkeypatch.setattr(slurm.jax,"devices",lambda:[SimpleNamespace(device_kind="test")])
    monkeypatch.setattr(slurm,"source_record",lambda:source)
    monkeypatch.setattr(slurm,"product_order",lambda:[(16,"chirp4")])
    monkeypatch.setattr(slurm,"complete",lambda task,source:(folder/"verification.json").exists())
    monkeypatch.setattr(slurm.subprocess,"Popen",child)
    state=slurm.worker(tmp_path,21,seconds=600,boosting_verifier=verifier)
    assert state["status"]=="complete" and state["verified_sequences"]==[task["name"]]
    assert calls==[[slurm.sys.executable,str(verifier),"--root",str(folder)]]
    assert not (folder/"train.log").exists()
