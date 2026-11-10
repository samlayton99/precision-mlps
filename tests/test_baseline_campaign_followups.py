import os

from experiments.adam_ssbroyden_baselines.campaign_followups import completed_case,matched_ratio
from experiments.adam_ssbroyden_baselines.run import write_json


def test_followup_requires_requested_budget_and_both_downloaded_artifacts(tmp_path):
    (tmp_path/"postfreeze-configs").mkdir()
    write_json(tmp_path/"postfreeze-configs/case.json",dict(method="adam",target="sine",width=512,seed=1,
        samples=4096,label="adam",stage="postfreeze-development",cap=200000,evaluation="standard"))
    task=dict(config="/remote/postfreeze-configs/case.json",output="/remote/postfreeze-development/case",
              rung=200000,purpose="development-seed-transfer")
    path=tmp_path/"postfreeze-development/case";path.mkdir(parents=True)
    summary=dict(status="rung_complete",optimizer_updates=10000,best_validation_l2re=.2)
    write_json(path/"summary.json",summary)
    write_json(path/"artifacts.json",dict(model="m:v1",state="s:v1"))
    verification=dict(verified=True,model="m:v1",state="s:v1",selected={"standard/validation_l2re":.2})
    write_json(path/"verification.json",verification)
    assert not completed_case(tmp_path,task)["complete"]
    write_json(path/"summary.json",dict(summary,status="plateau",optimizer_updates=50000))
    write_json(path/"verification.json",verification)
    assert completed_case(tmp_path,task)["complete"]
    write_json(path/"verification.json",dict(verification,state="s:v0"))
    assert not completed_case(tmp_path,task)["complete"]


def test_resumed_followup_waits_for_verification_of_new_checkpoint(tmp_path):
    config=tmp_path/"postfreeze-configs/case.json"
    config.parent.mkdir()
    write_json(config,dict(method="adam",target="sine",width=512,seed=0,samples=4096,
        label="adam",stage="development",cap=200000,evaluation="standard"))
    task=dict(config=str(config),output="/remote/development/case",rung=200000,
              purpose="matched-full-budget-control")
    path=tmp_path/"development/case";path.mkdir(parents=True)
    write_json(path/"summary.json",dict(status="update_cap_reached",optimizer_updates=200000,
        best_validation_l2re=.1))
    write_json(path/"artifacts.json",dict(model="old-model",state="old-state"))
    write_json(path/"verification.json",dict(verified=True,model="old-model",state="old-state",
        selected={"standard/validation_l2re":.2}))
    os.utime(path/"verification.json",(100,100))
    os.utime(path/"summary.json",(200,200))
    assert not completed_case(tmp_path,task)["complete"]
    write_json(path/"artifacts.json",dict(model="new-model",state="new-state"))
    write_json(path/"verification.json",dict(verified=True,model="new-model",state="new-state",
        selected={"standard/validation_l2re":.1}))
    assert completed_case(tmp_path,task)["complete"]


def test_ratio_does_not_treat_missing_transfer_as_a_result():
    baseline=dict(complete=True,validation_l2re=1e-8,replay_discrepancy=1e-16,model_artifact="base")
    candidate=dict(complete=True,validation_l2re=2e-9,replay_discrepancy=2e-16,model_artifact="new")
    assert not matched_ratio(baseline,None)["complete"]
    result=matched_ratio(baseline,candidate)
    assert result["complete"] and result["ratio"]==.2
    assert result["recorded_replay_discrepancy"]==3e-16
