from pathlib import Path

import jax
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines import hard_function_results as results
from experiments.adam_ssbroyden_baselines.hard_function_study import manifest
from experiments.adam_ssbroyden_baselines.run import digest_arrays, write_json

jax.config.update("jax_enable_x64",True)


def test_budget_selection_uses_validation_and_actual_size():
    common=dict(method="boost-4",target="chirp4",seed=20,available=True)
    rows=[dict(common,id="small",deployed_parameters=25,validation_l2re=1e-4,report_l2re=1e-9),
          dict(common,id="large",deployed_parameters=49,validation_l2re=1e-5,report_l2re=1e-2),
          dict(common,id="discarded-stage",deployed_parameters=25,validation_l2re=1e-6,report_l2re=1e-1)]
    selected=results.select_budgets(rows)
    assert selected and all(s["id"]=="discarded-stage" for s in selected)
    rows[-1]["available"]=False
    selected=results.select_budgets(rows)
    assert selected[0]["id"]=="small" and selected[1]["id"]=="large"
    # Report error is deliberately worse for the validation winner.
    assert selected[1]["validation_l2re"]==1e-5


def populate(root):
    matrix=manifest(root)
    parents=[t for t in matrix["parents"] if t["spec"]["target"]=="chirp4" and t["spec"]["width"]==8]
    sequences=[t for t in matrix["sequences"] if t["spec"]["target"]=="chirp4" and t["spec"]["width"]==4]
    write_json(root/"protocol.json",dict(source={},parents=parents,sequences=sequences))
    for task in parents+sequences:
        folder=Path(task["output"]);folder.mkdir(parents=True)
        cfg=task["spec"];ids=dict(model=task["name"]+"-model",state=task["name"]+"-state")
        verified=dict(verified=True,**ids)
        if task in parents:
            p=np.zeros(25);np.savez(folder/"best-validation.npz",parameters=p)
            verified.update(parameters_sha256=digest_arrays(p),selected={
                "standard/train_l2re":.1,"standard/validation_l2re":.2})
            summary=dict(status="search_failed",total_updates=123,warmup_seconds=1.,optimizer_seconds=2.)
        else:
            ids["endpoints"]={};verified["endpoint_verification"]={};summary=dict(status="complete")
            for count in cfg["endpoint_stages"]:
                endpoint=folder/"endpoints"/f"stages-{count}";endpoint.mkdir(parents=True)
                p=np.zeros(3*count*4+1);np.savez(endpoint/"best-validation.npz",merged_parameters=p)
                identifier=f"{task['name']}-{count}"
                ids["endpoints"][str(count)]=identifier
                verified["endpoint_verification"][str(count)]=dict(verified=True,model=identifier,
                    parameters_sha256=digest_arrays(p),selected={"primary/train_l2re":.05,"primary/validation_l2re":.1})
                write_json(endpoint/"summary.json",dict(width=count*4,deployed_parameters=len(p),
                    cumulative_updates=123*count,cumulative_training_seconds=3.*count,
                    termination="stage_schedule_complete",retained_corrections=count-1,
                    stages=[dict(ssbroyden=dict(status="update_cap_reached")) for _ in range(count-1)]))
        for name,data in (("config",cfg),("source",{}),("summary",summary),("verification",verified),("artifacts",ids)):
            write_json(folder/(name+".json"),data)
    return parents,sequences


def test_final_selection_is_frozen_and_partial_results_are_explicit(tmp_path,monkeypatch):
    parents,sequences=populate(tmp_path)
    monkeypatch.setattr(results,"require_gpu",lambda:None)
    monkeypatch.setattr(results,"source_record",lambda:{"commit":"test"})
    # Keep fixture source provenance consistent with the evaluator.
    protocol=results.read(tmp_path/"protocol.json");protocol["source"]={"commit":"test"}
    write_json(tmp_path/"protocol.json",protocol)
    for t in parents+sequences:write_json(Path(t["output"])/"source.json",protocol["source"])
    with pytest.raises(ValueError,match="Close training"):
        results.finish(tmp_path,online=False)
    write_json(tmp_path/"training-closed.json",dict(reason="test completed fixtures"))
    status=results.finish(tmp_path,online=False)
    assert not status["complete"] and status["verified"]==9
    assert len(status["missing_endpoints"])==495
    frozen=results.read(tmp_path/"analysis/frozen-selection.json")
    assert all("report_l2re" not in r for r in frozen["models"])
    assert len(list((tmp_path/"analysis").glob("*.pdf")))==6
    stats=results.read(tmp_path/"analysis/seed-statistics.json")
    assert stats and all(s["seeds"]==3 for s in stats)
    assert all(r["status"]=="incomplete" for r in results.read(tmp_path/"analysis/thresholds.json"))
    # Neither an edited local model nor a replaced artifact can be treated as verified.
    model=Path(parents[0]["output"])/"best-validation.npz"
    np.savez(model,parameters=np.ones(25))
    with pytest.raises(ValueError,match="verified parameters"):
        results.collect(tmp_path)
