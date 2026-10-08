import json
import numpy as np
import pytest

jax=pytest.importorskip("jax")
from experiments.expD06_fixed_center_scales import readout_gradient_300k as study


def test_declared_continuation_matrix():
    rows=study.manifest()
    assert len(rows)==len({r["run_id"] for r in rows})==16
    assert {r["target"] for r in rows}==set(study.TARGETS)
    assert {r["rule"] for r in rows}==set(study.RULES)
    assert {r["seed"] for r in rows}=={0,1}
    assert {(r["steps"],r["resume_from"],r["rate_cell"]) for r in rows}=={(300000,100000,"R0")}
    assert sum(r["steps"]-r["resume_from"] for r in rows)==3200000
    assert study.REFIT_STEPS[0]==100000 and study.REFIT_STEPS[-1]==300000


@pytest.mark.parametrize("rule",study.RULES)
def test_disk_continuation_preserves_moments_history_and_origin(tmp_path,monkeypatch,rule):
    # Shorten only the boundary for this software check; the production manifest stays 100k->300k.
    monkeypatch.setattr(study,"START",200)
    row=next(r for r in study.manifest() if (r["target"],r["seed"],r["rule"])==("five_sine",0,rule))
    rows=[r for r in study.prior.manifest() if r["group"]==row["group"]]
    source=tmp_path/"source"
    study.prior.run_group(rows,source,stop=200,samples_per_cell=1)
    folder=source/row["group"]
    hashes={p.name:study.prior.sha(p) for p in folder.iterdir() if p.is_file()}
    start,histories,_,_=study.origin_state(row,source,1)
    assert any(np.count_nonzero(a) for a in jax.tree.leaves(start["m"]))
    study.run_case(row,tmp_path/"split",source,stop=400,samples_per_cell=1)
    study.run_case(row,tmp_path/"split",source,stop=600,samples_per_cell=1)
    study.run_case(row,tmp_path/"whole",source,stop=600,samples_per_cell=1)
    a,b=[study.prior.read_pickle(tmp_path/p/row["group"]/"latest.pkl") for p in ("split","whole")]
    study.same_tree(a["state"],b["state"])
    np.testing.assert_array_equal(np.concatenate(a["histories"]),np.concatenate(b["histories"]))
    np.testing.assert_array_equal(np.concatenate(a["histories"])[:200],np.concatenate(histories))
    np.testing.assert_array_equal(a["state"]["initial_gain"],start["initial_gain"])
    assert hashes=={p.name:study.prior.sha(p) for p in folder.iterdir() if p.is_file()}
    cfg=tmp_path/"split"/row["group"]/"configuration.json"
    changed=json.loads(cfg.read_text());changed["epsilon"]=1e-9
    cfg.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="different source"):
        study.run_case(row,tmp_path/"split",source,stop=800,samples_per_cell=1)


def test_continuation_scores_use_absolute_ages_and_preserve_threshold_history():
    from experiments.expD06_fixed_center_scales.readout_gradient_300k_analysis import scores
    trace=np.zeros((300000,len(study.prior.kernel.TRACE)))
    trace[:100000,0]=2e-6
    trace[100000:,0]=.5e-6
    result,curve=scores(study.manifest()[0],trace,0)
    np.testing.assert_allclose(result["window_100k"],2e-6,rtol=1e-8)
    np.testing.assert_allclose(result["window_300k"],.5e-6,rtol=1e-8)
    assert result["first_2k_window_below"]["0.0001"]==2000
    assert result["first_2k_window_below"]["1e-06"]==101334
    assert result["first_2k_window_below"]["1e-08"] is None
    assert len(curve)==298001
    trace[200200:]=np.nan
    result,_=scores(study.manifest()[0],trace,200201)
    assert result["window_200k"] is not None and result["window_250k"] is None
    assert result["first_2k_window_below"]["1e-06"]==101334
