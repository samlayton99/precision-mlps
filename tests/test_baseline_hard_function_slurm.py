import pytest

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
