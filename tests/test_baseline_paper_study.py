from collections import Counter

import pytest

from experiments.adam_ssbroyden_baselines.campaign_run import configuration
from experiments.adam_ssbroyden_baselines.paper_study import (
    ADAPTIVE, ANCHORS, COUNTS, METHODS, SEEDS, TARGETS, WIDTHS, extension_exponent,
    final_specs, rate_spec, recipe_specs, recipes)


def test_paper_recipes_and_initialization_audit_have_three_matched_seeds():
    candidates=recipes()
    assert len(candidates)==39 and Counter(r["method"] for r in candidates)==COUNTS
    specs=recipe_specs()
    assert len(specs)==1080
    assert len({(r["target"],r["width"],r["seed"],r["label"]) for r in specs})==1080
    assert sum(r.get("initialization_audit",False) for r in specs)==27
    for recipe in candidates:
        rows=[r for r in specs if r["label"]==recipe["label"]]
        assert len(rows)==27 and {r["seed"] for r in rows}==set(SEEDS["development"])
        assert {r["width"] for r in rows}==set(ANCHORS)
    for s in specs:
        c=configuration(s)
        assert c["cap"]==(200000 if c["method"] in ("adam","muon") else 30000)
        assert c["samples"]==4096 and c["validation_samples"]==8192


def test_confirmation_is_complete_fresh_and_uses_frozen_cell_rates():
    frozen={m:next(r for r in recipes() if r["method"]==m) for m in METHODS}
    rates={(m,t,w):.002+w*1e-8 for m in ADAPTIVE for t in TARGETS for w in WIDTHS}
    rows=final_specs(frozen,rates)
    assert len(rows)==len({(r["method"],r["target"],r["width"],r["seed"]) for r in rows})==594
    assert Counter(r["method"] for r in rows)==dict.fromkeys(METHODS,99)
    for r in rows:
        c=configuration(r)
        assert c["seed"] in SEEDS["confirmation"] and c["initialization"]=="lecun_normal"
        if c["method"] in ADAPTIVE:
            assert c["adaptive"]["learning_rate"]==rates[c["method"],c["target"],c["width"]]
    assert set(SEEDS["development"]).isdisjoint(SEEDS["confirmation"])


def test_lr_expands_only_a_winning_boundary_and_keeps_numerics():
    def rows(error):return [dict(validation_l2re=error,status="update_cap_reached",seconds=1.)]*3
    assert extension_exponent({-1:rows(3),0:rows(1),1:rows(2)}) is None
    assert extension_exponent({-1:rows(1),0:rows(2),1:rows(3)}) == -2
    assert extension_exponent({-1:rows(3),0:rows(2),1:rows(1),2:rows(.5)}) == 3
    recipe=next(r for r in recipes() if r["label"]=="adam-lr0.01-eps1e-32")
    c=configuration(rate_spec(recipe,"runge",8,10,-2,"lr1"))
    assert c["adaptive"]["eps"]==1e-32
    assert c["adaptive"]["learning_rate"]==pytest.approx(.01/9)


def test_phase_handoffs_reuse_exact_anchors_and_finish_with_fresh_seeds(tmp_path,monkeypatch):
    import json
    from pathlib import Path
    from experiments.adam_ssbroyden_baselines import paper_study as study
    def read_task(root,task):
        cfg=json.loads((root/"configs"/Path(task["config"]).name).read_text())
        exponent=task.get("lr_exponent",0)
        # Only Adam/sine/8 improves to the upper boundary, through both expansions.
        error=3.**-exponent if (cfg["method"],cfg["target"],cfg["width"])==("adam","sine",8) else 1+abs(exponent)
        row={k:cfg[k] for k in ("method","target","width","seed")}
        return cfg,dict(row,case=Path(task["output"]).name,complete=True,validation_l2re=error,
                        status="update_cap_reached",seconds=1.)
    monkeypatch.setattr(study,"read_task",read_task)
    def tasks(phase):return json.loads(study.prepare(tmp_path,phase).read_text())["tasks"]
    assert len(tasks("recipes"))==1080
    initial=tasks("lr0")
    assert len(initial)==891 and sum(t.get("reused_recipe_anchor",False) for t in initial)==81
    for task in initial:
        if task.get("reused_recipe_anchor"):
            cfg,_=read_task(tmp_path,task)
            assert cfg["pilot_phase"]=="recipes" and task["lr_exponent"]==0
    assert len(tasks("lr1"))==3 and len(tasks("lr2"))==3
    final=tasks("confirmation")
    assert len(final)==594
    for task in final:
        cfg,_=read_task(tmp_path,task)
        assert cfg["seed"] in (20,21,22)
        if (cfg["method"],cfg["target"],cfg["width"])==("adam","sine",8):
            assert cfg["adaptive"]["learning_rate"]==pytest.approx(.01*27)
    assert study.prepare(tmp_path,"confirmation")==tmp_path/"confirmation.json"


def test_final_only_has_594_cases_and_preflight_is_not_extra_training(tmp_path):
    import json
    from pathlib import Path
    from experiments.adam_ssbroyden_baselines.paper_study import prepare_final, FINAL_LABELS, FINAL_CAMPAIGN
    path=prepare_final(tmp_path)
    tasks=json.loads(path.read_text())["tasks"]
    configs=[json.loads(Path(t["config"]).read_text()) for t in tasks]
    preflight=json.loads((tmp_path/"preflight.json").read_text())["tasks"]
    assert len(tasks)==len({t["output"] for t in tasks})==594
    assert len(preflight)==18 and {t["output"] for t in preflight}<={t["output"] for t in tasks}
    assert len(set(t["output"] for t in tasks)-set(t["output"] for t in preflight))==576
    assert Counter(c["method"] for c in configs)==dict.fromkeys(METHODS,99)
    for c in configs:
        assert c["recipe_label"]==FINAL_LABELS[c["method"]]
        assert c["campaign"]==FINAL_CAMPAIGN and c["seed"] in (20,21,22)
        assert c["initialization"]=="lecun_normal" and c["stage"]=="confirmation"
        assert c["cap"]==(200000 if c["method"] in ("adam","muon") else 30000)
        assert c["warmup_updates"]==(10000 if c["method"] in ("bfgs","ssbroyden","lbfgs") else 0)
        if c["method"] in ADAPTIVE:
            assert c["adaptive"]["learning_rate"]==(.1 if c["method"]=="muon" else .01)
    initial=[json.loads(Path(t["config"]).read_text()) for t in preflight]
    assert {c["seed"] for c in initial}=={20}
    assert {(c["target"],c["width"]) for c in initial}=={("sine",8),("sine_mixture",128),("runge",1024)}
    assert Counter(c["method"] for c in initial)==dict.fromkeys(METHODS,3)
    assert not any((tmp_path/(p+".json")).exists() for p in ("recipes","lr0","lr1","lr2"))
    assert prepare_final(tmp_path)==path


def test_final_only_refuses_to_repurpose_a_tuning_campaign(tmp_path):
    from experiments.adam_ssbroyden_baselines.paper_study import prepare_final
    from experiments.adam_ssbroyden_baselines.run import write_json
    write_json(tmp_path/"protocol.json",dict(campaign="existing-tuning"))
    with pytest.raises(ValueError,match="new output directory"):prepare_final(tmp_path)
