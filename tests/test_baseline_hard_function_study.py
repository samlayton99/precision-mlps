from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from experiments.adam_ssbroyden_baselines import hard_function_study as study
from experiments.adam_ssbroyden_baselines import campaign_run
from experiments.adam_ssbroyden_baselines.run import problem, predict, source_record, write_json
from experiments.adam_ssbroyden_baselines.stable_pairs import make_pairing

jax.config.update("jax_enable_x64",True)


def test_matrix_has_all_three_seed_endpoints_and_shared_parents(tmp_path):
    matrix=study.manifest(tmp_path)
    parents=matrix["parents"];sequences=matrix["sequences"]
    assert len(parents)==210 and len(sequences)==189
    assert len({t["output"] for t in parents+sequences})==399
    parent_paths={t["output"] for t in parents}
    keys=[("joint",t["spec"]["target"],t["spec"]["width"],t["spec"]["seed"])
          for t in parents if t["spec"]["width"] in study.WIDTHS]
    for task in sequences:
        cfg=task["spec"]
        assert cfg["parent"] in parent_paths
        assert cfg["save_training_residual"] and cfg["loss_power"]==2
        keys.extend((f"boost-{n}",cfg["target"],n*cfg["width"],cfg["seed"]) for n in cfg["endpoint_stages"])
    assert len(keys)==len(set(keys))==504
    assert set(keys)==set(product(("joint","boost-2","boost-4"),study.TARGETS,study.WIDTHS,study.SEEDS))
    assert sum(t["spec"]["stages"] for t in sequences)==525
    for task in parents+sequences:
        cfg=task["spec"]
        assert cfg["samples"]==4096 and cfg["validation_samples"]==8192
        assert cfg["warmup_updates"]==10000 and cfg["cap"]==30000
        assert cfg["search"]["curvature"]==1e-32 and cfg["search"]["line_search"]=="approx-wolfe"
    for task in parents:
        assert task["spec"]["evaluation"]=="stable"
        assert task["spec"]["validation_evaluation"]=="standard"


def test_prepare_does_not_evaluate_report_grid_and_protocol_is_frozen(tmp_path,monkeypatch):
    def forbidden():raise AssertionError("Reporting grid accessed during preparation")
    monkeypatch.setattr(study,"report_grid",forbidden)
    protocol=study.prepare(tmp_path)
    assert study.prepare(tmp_path)==protocol
    assert len(list((tmp_path/"configs").glob("*.json")))==399
    assert 3*protocol["worker_seconds"]+protocol["final_evaluation_seconds"]==protocol["maximum_gpu_seconds"]


def test_stratified_report_grid_is_reproducible_and_distinct():
    x=study.report_grid()
    np.testing.assert_array_equal(x,study.report_grid())
    assert x.dtype==np.float64 and len(x)==8192
    np.testing.assert_array_equal(np.floor((x+1)*8192/2),np.arange(8192))
    assert not np.intersect1d(x,np.linspace(-1,1,4096)).size
    assert not np.intersect1d(x,-1+(np.arange(8192)+.5)*2/8192).size


def test_parent_selection_uses_deployed_evaluation_while_training_is_stable(tmp_path,monkeypatch):
    cfg=study.manifest(tmp_path)["parents"][0]["spec"]
    cfg=dict(cfg,samples=33,validation_samples=35)
    p,_,x,y=problem(cfg["target"],cfg["width"],cfg["seed"],33,"lecun_normal")
    monkeypatch.setattr(campaign_run,"paired_predict",lambda p,x,pairing:predict(p,x)+1.)
    bundle,*_=campaign_run.components(p,cfg,make_pairing(p,x))
    vx=-1+(jnp.arange(35)+.5)*2/35
    expected=jnp.mean((predict(p,vx)-campaign_run.target(cfg["target"],vx))**2)
    np.testing.assert_allclose(bundle[2]["best_f"],expected,rtol=1e-14)


def test_construction_selects_and_replays_valid_and_unavailable_cells(tmp_path,monkeypatch):
    monkeypatch.setattr(study,"TARGETS",("chirp4","ripple20"))
    monkeypatch.setattr(study,"WIDTHS",(8,32))
    monkeypatch.setattr(study,"BANDWIDTHS",(.5,1.))
    monkeypatch.setattr(study,"require_gpu",lambda:None)
    write_json(tmp_path/"protocol.json",dict(source=source_record()))
    rows=study.reference(tmp_path,online=False)
    assert len(rows)==4 and sum(r["status"]=="complete" for r in rows)==2
    result=study.verify_reference(tmp_path,download=False)
    assert result["verified"] and result["valid"]==result["unavailable"]==2
    # Corruption of the deployed weights is caught, rather than hidden near roundoff.
    path=tmp_path/"construction"/next(r["model"] for r in rows if r["status"]=="complete")
    with np.load(path) as saved:arrays=dict(saved)
    arrays["parameters"]=arrays["parameters"].copy()
    arrays["parameters"][-1]=np.nextafter(arrays["parameters"][-1],np.inf)
    np.savez(path,**arrays)
    import pytest
    with pytest.raises(ValueError,match="Invalid construction parameters"):
        study.verify_reference(tmp_path,download=False)
