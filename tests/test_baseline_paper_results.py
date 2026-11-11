from copy import deepcopy
from itertools import product

import pytest

from experiments.adam_ssbroyden_baselines.paper_results import collect, coverage, draw
from experiments.adam_ssbroyden_baselines.paper_study import METHODS, TARGETS, WIDTHS, SEEDS
from experiments.adam_ssbroyden_baselines.run import write_json


def synthetic_rows():
    # Rendering/coverage fixture only; never published as experimental evidence.
    return [dict(method=m,target=t,width=w,seed=s,**{
        evaluation+"/report_l2re":(METHODS.index(m)+1)*.1/w**2*(1+.1*(s-21))
        for evaluation in ("standard","stable")})
        for m,t,w,s in product(METHODS,TARGETS,WIDTHS,SEEDS["confirmation"])]


def test_paper_plot_rejects_missing_duplicate_or_old_seeds():
    rows=synthetic_rows();coverage(rows)
    for invalid in (rows[:-1],rows+rows[:1],[dict(r,seed=0) if i==0 else r for i,r in enumerate(rows)]):
        with pytest.raises(ValueError,match="594"):coverage(invalid)


def test_provisional_recipe_cannot_produce_paper_figure(tmp_path):
    write_json(tmp_path/"frozen-recipes.json",dict(status="provisional"))
    write_json(tmp_path/"frozen-rates.json",dict(status="frozen"))
    with pytest.raises(ValueError,match="provisional"):collect(tmp_path)


def test_incompatible_initialization_and_unverified_models_are_rejected(tmp_path,monkeypatch):
    from experiments.adam_ssbroyden_baselines import paper_results as results
    from experiments.adam_ssbroyden_baselines.paper_study import ADAPTIVE, final_specs, recipes
    from experiments.adam_ssbroyden_baselines.campaign_run import configuration
    frozen={m:next(r for r in recipes() if r["method"]==m) for m in METHODS}
    rates={(m,t,w):.01 for m,t,w in product(ADAPTIVE,TARGETS,WIDTHS)}
    write_json(tmp_path/"frozen-recipes.json",dict(status="frozen",recipes=frozen))
    write_json(tmp_path/"frozen-rates.json",dict(status="frozen",selections=[
        dict(method=m,target=t,width=w,learning_rate=rate) for (m,t,w),rate in rates.items()]))
    write_json(tmp_path/"gate.json",dict(source={}))
    write_json(tmp_path/"confirmation.json",dict(tasks=[dict(output="unused")]))
    cfg=configuration(final_specs(frozen,rates)[0])
    monkeypatch.setattr(results,"read_task",lambda *a:(dict(cfg,initialization="glorot"),dict(complete=True)))
    with pytest.raises(ValueError,match="frozen protocol"):collect(tmp_path)
    monkeypatch.setattr(results,"read_task",lambda *a:(cfg,dict(complete=False)))
    with pytest.raises(ValueError,match="verified terminal"):collect(tmp_path)


def test_one_row_figure_exports_both_evaluations_and_preserves_missing_construction(tmp_path):
    rows=synthetic_rows()
    refs=[dict(target=t,width=w,status="complete" if w>=32 else "invalid_envelope_pole_distance",
        selected={e+"/report_l2re":1e-13 for e in ("standard","stable")} if w>=32 else None)
        for t,w in product(TARGETS,WIDTHS)]
    draw(rows,refs,tmp_path)
    assert all((tmp_path/f"accuracy-vs-width-{e}.{ext}").stat().st_size>1000
               for e,ext in product(("standard","stable"),("png","pdf","svg")))
    import json
    stats=json.loads((tmp_path/"seed-statistics.json").read_text())
    assert len(stats)==396 and all(r["seeds"]==3 for r in stats)
    assert all(r["construction_l2re"] is None for r in stats if r["width"]<32)
    invalid=deepcopy(refs);invalid[-1]=invalid[0]
    with pytest.raises(ValueError,match="construction coverage"):draw(rows,invalid,tmp_path)


def test_final_only_collection_uses_its_frozen_campaign_id(tmp_path,monkeypatch):
    import json
    from pathlib import Path
    from experiments.adam_ssbroyden_baselines import paper_results as results
    from experiments.adam_ssbroyden_baselines.paper_study import prepare_final
    path=prepare_final(tmp_path)
    first=json.loads(path.read_text())["tasks"][0]
    cfg=json.loads(Path(first["config"]).read_text())
    write_json(tmp_path/"gate.json",dict(source={}))
    monkeypatch.setattr(results,"read_task",lambda *a:(cfg,dict(complete=False)))
    with pytest.raises(ValueError,match="verified terminal"):results.collect(tmp_path)


def test_final_only_analysis_does_not_require_tuning_or_initialization_audit(tmp_path,monkeypatch):
    import json
    from experiments.adam_ssbroyden_baselines import paper_results as results
    from experiments.adam_ssbroyden_baselines.paper_study import prepare_final
    prepare_final(tmp_path)
    write_json(tmp_path/"gate.json",dict(source={}))
    (tmp_path/"construction").mkdir()
    write_json(tmp_path/"construction/verification.json",dict(verified=True))
    write_json(tmp_path/"construction/selected.json",[])
    rows=[dict(r,status="update_cap_reached",capped_and_improving=False) for r in synthetic_rows()]
    monkeypatch.setattr(results,"collect",lambda _:rows)
    monkeypatch.setattr(results,"draw",lambda rows,refs,out:out.mkdir())
    results.analyze(tmp_path)
    assert (tmp_path/"figures/per-seed-results.csv").exists()
    assert not (tmp_path/"figures/initialization-audit.json").exists()
    assert json.loads((tmp_path/"figures/verification.json").read_text())["cases"]==594
