import json
from pathlib import Path

import pytest

from experiments.adam_ssbroyden_baselines.boosting import VARIANTS
from experiments.adam_ssbroyden_baselines.boosting_results import collect,draw,statistics
from experiments.adam_ssbroyden_baselines.boosting_study import manifest,submit


def test_fixed_matrix_preflight_subset_and_budgets(tmp_path):
    tasks=manifest(tmp_path,tmp_path/"parents")
    assert len(tasks)==45 and len({t["name"] for t in tasks})==45
    assert all(t["preflight"] for t in tasks[:5]) and not any(t["preflight"] for t in tasks[5:])
    assert {t["spec"]["variant"] for t in tasks[:5]}==set(VARIANTS)
    assert sum(t["spec"]["stages"] for t in tasks)==117
    for t in tasks:
        cfg=t["spec"]
        assert cfg["warmup_updates"]==10000 and cfg["cap"]==30000
        assert cfg["samples"]==4096 and cfg["validation_samples"]==cfg["report_samples"]==8192
        assert cfg["seed"] in (20,21,22)


def test_slurm_caps_concurrency_and_uses_afterany_for_technical_retries(tmp_path,monkeypatch):
    tasks=manifest(tmp_path,tmp_path/"parents")
    (tmp_path/"protocol.json").write_text(json.dumps(dict(tasks=tasks)))
    calls=[]
    def checked(command,**kwargs):
        calls.append(command)
        return str(100+len(calls))
    monkeypatch.setattr("experiments.adam_ssbroyden_baselines.boosting_study.subprocess.check_output",checked)
    jobs=dict(submitted={})
    submit(tmp_path,jobs,"preflight")
    assert "--array=0-4%3" in calls[0] and "--gres=gpu:1" in calls[0]
    assert "--dependency=afterany:101" in calls[1]
    assert not any("gres" in arg for arg in calls[1])
    with pytest.raises(ValueError,match="Already submitted"):submit(tmp_path,jobs,"preflight")


def test_summary_requires_three_seeds_and_plots_separate_tracks(tmp_path):
    tasks=manifest(tmp_path,tmp_path/"parents")
    source=dict(commit="frozen-test-source")
    (tmp_path/"protocol.json").write_text(json.dumps(dict(tasks=tasks,source=source)))
    references=dict(construction=[dict(target=t,selected={"standard/report_l2re":1e-14})
                                 for t in ("sine","sine_mixture","runge")],
        monolithic=[dict(target=t,summary=dict(selected={"standard/report_l2re":1e-8}))
                    for t in ("sine","sine_mixture","runge") for _ in range(3)])
    for i,task in enumerate(tasks):
        path=Path(task["output"]);path.mkdir(parents=True)
        cfg=task["spec"];value=(cfg["seed"]-19)*1e-11
        summary=dict(status="complete",variant=cfg["variant"],target=cfg["target"],seed=cfg["seed"],
            new_updates=40000,cumulative_updates=80000,trained_parameters=1538,deployed_parameters=1537,
            fixed_amplitudes=0,fixed_residual_scales=1,new_training_seconds=10.,cumulative_training_seconds=20.,
            completed_stages=1,retained_stages=1,selected={"primary/report_l2re":value},
            trained_hidden_units=512,deployed_hidden_units=512,termination="stage_schedule_complete",
            baseline={"primary/report_l2re":1e-7},stages=[dict(stage=1,updates=40000,kept=True,
                selected={"primary/report_l2re":value},adam=dict(status="update_cap_reached"),ssbroyden=dict(status="search_failed"))])
        files={"summary.json":summary,"config.json":cfg,"source.json":source,
               "verification.json":dict(verified=True,model="model",state="state"),
               "artifacts.json":dict(model="model",state="state"),"execution.json":[dict(total_seconds=30.)],
               "parent-provenance.json":dict(total_updates=40000)}
        for name,data in files.items():(path/name).write_text(json.dumps(data))
        if i==3:
            with pytest.raises(ValueError,match="45 verified"):collect(tmp_path,True)
    rows,stages=collect(tmp_path,True)
    stats=statistics(rows,references)
    assert len(stats)==15 and all(r["seeds"]==3 for r in stats)
    assert all(r["median_l2re"]==2e-11 for r in stats)
    output=tmp_path/"figures";draw(stages,references,output,True)
    assert len(list(output.glob("*.pdf")))==4 and len(list(output.glob("*.png")))==4
