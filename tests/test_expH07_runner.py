"""Matrix, selection, failure and resumable-run evidence checks."""
import json

import jax
import numpy as np
import pytest

from experiments.expH07_scale_acquisition import data, kernel, run, study

jax.config.update("jax_enable_x64", True)


def fake_endpoints():
    return [{**r, "recorded_updates":data.STEPS, "failed_at":0,
             "validation_late_count":10, "validation_late_mean":1.}
            for r in study.manifest()]


def test_matrix_selection_and_duplicate_transfer():
    rows = study.manifest()
    assert len(rows) == len({r["run_id"] for r in rows}) == 60
    assert len(study.groups(rows)) == 12 and all(len(g) == 5 for g in study.groups(rows))
    endpoints = fake_endpoints()
    chosen = study.select(endpoints)
    assert chosen["selected"] == dict(rate_c=.0001, rate_gamma=.0001)
    assert len(study.manifest("transfer", chosen)) == 64
    for r in endpoints:
        if r["rate_c"] == .001 and r["rate_gamma"] == .01 and r["direction"] == "learned":
            r["validation_late_mean"] = .1
    chosen = study.select(endpoints)
    assert chosen["selected"] == dict(rate_c=.001, rate_gamma=.01)
    transfer = study.manifest("transfer", chosen)
    assert len(transfer) == len({r["run_id"] for r in transfer}) == 96
    assert all((r["r"], r["kappa"]) != (2, 1.) for r in transfer)
    for r in endpoints:
        r["failed_at"] = 1
    assert study.select(endpoints)["selected"] is None
    with pytest.raises(ValueError):
        study.select(endpoints[:-1])


def test_runner_resume_and_source_guard(tmp_path):
    rows = [{**r, "width":8} for r in study.manifest()[:2]]
    counts = {"train":32, "validation":16}
    run.run_group(rows, tmp_path/"resumed", stop=10, counts=counts)
    run.run_group(rows, tmp_path/"resumed", stop=400, counts=counts)
    run.run_group(rows, tmp_path/"direct", stop=400, counts=counts)
    a, b = [run.read(tmp_path/name/rows[0]["group"]/"latest.pkl") for name in ("resumed","direct")]
    for left,right in zip(jax.tree.leaves(a["state"]), jax.tree.leaves(b["state"])):
        np.testing.assert_array_equal(left,right)
    np.testing.assert_array_equal(np.concatenate(a["histories"]), np.concatenate(b["histories"]))
    assert (tmp_path/"resumed"/rows[0]["group"]/"step_000001.pkl").exists()
    cfg = tmp_path/"resumed"/rows[0]["group"]/"configuration.json"
    value = json.loads(cfg.read_text());value["epsilon"] = .1
    cfg.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="configuration changed"):
        run.run_group(rows, tmp_path/"resumed", stop=600, counts=counts)


def test_failed_case_is_masked_without_stopping_neighbor():
    p,x,y,_,_ = data.setup(0,2,1.,"learned",8,{"train":16,"validation":8})
    initial = kernel.initial_state(p,x,y,True)
    state = jax.tree.map(lambda a:np.stack([a,a]), initial)
    updated,trace = kernel.make_chunk(x,y,True,3)(state,np.array([np.nan,.001]),np.array([.01,.01]))
    np.testing.assert_array_equal(updated["failed_at"],[1,0])
    assert np.isnan(trace[:,0]).all() and np.isfinite(trace[:,1]).all()
    np.testing.assert_array_equal(updated["params"]["gamma"][0],p["gamma"])
