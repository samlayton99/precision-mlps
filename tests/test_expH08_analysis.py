"""Detached fits, saved target frames, and the final-evaluation gate."""
import copy

import numpy as np
import pytest

from experiments.expH08_construction_scale_acquisition import analysis, data, run, study


def test_refit_metrics_and_checkpoint_immutability():
    row = next(r for r in study.manifest("main") if r["setting"] == "sqrt_h_inv_h")
    p,geo,x,y,xe,ye = data.setup(row,dict(train=64,validation=48))
    initial = copy.deepcopy(p)
    frame = data.teacher(row["seed"])
    reconstructed,basis = analysis.target_and_basis(xe,row,frame)
    np.testing.assert_allclose(reconstructed,ye,atol=1e-13)
    record,arrays = analysis.checkpoint_evidence(p,x,y,xe,ye,row,geo,frame,np.cov(x,rowvar=False,bias=True),
        np.linalg.qr(basis,mode="reduced"),100000)
    phi,phie = analysis.features(x,p),analysis.features(xe,p)
    expected = np.linalg.lstsq(phi,y,rcond=1e-12)[0]
    np.testing.assert_allclose(record["refits"][1]["train_mse"],np.mean((phi@expected-y)**2),rtol=1e-4,atol=1e-9)
    for key in p:
        np.testing.assert_array_equal(initial[key],p[key])
    np.testing.assert_allclose(np.mean((phie@arrays["refit_c"]-ye)**2),record["refits"][1]["test_mse"])
    assert len(record["reference_refits"]) == 3
    assert record["primary_metric"] == "unscaled"
    assert len(record["relative_mode_error"]) == 3
    assert 0 <= record["activity_subspace_mass"] <= 1


def test_reference_diagonal_and_evaluation_gate(tmp_path):
    row = study.manifest("reproduction")[0]
    _,geo = data.initial(row)
    np.testing.assert_array_equal(analysis.reference_diagonal(geo),data.core.geometry(467).d)
    run.io.write_json(tmp_path/"manifest.json",study.manifest())
    with pytest.raises(ValueError,match="All 200"):
        analysis.ready_manifest(tmp_path)
    for cases in study.groups(study.manifest()):
        folder = tmp_path/study.RUN/cases[0]["group"]
        folder.mkdir(parents=True)
        run.io.write_json(folder/"endpoints.json",[dict(**r,recorded_updates=100000,failed_at=0) for r in cases])
    assert analysis.ready_manifest(tmp_path) == study.manifest()


def test_saved_group_analysis(tmp_path,monkeypatch):
    rows = study.groups(study.manifest("main"))[0]
    monkeypatch.setattr(data,"STEPS",20)
    monkeypatch.setattr(data,"LATE_AGES",(10,20))
    monkeypatch.setattr(data,"REFIT_AGES",(0,10,20))
    monkeypatch.setattr(data,"SNAPSHOT_AGES",(0,1,2,5,10,20))
    monkeypatch.setattr(analysis,"INTERVALS",((0,10),(10,20)))
    monkeypatch.setattr(data,"SIZES",dict(train=32,validation=24,test=48))
    # Exercise final-evaluation plumbing on a validation fixture, without
    # drawing samples from the production campaign's reserved test stream.
    original_samples = data.samples
    monkeypatch.setattr(data,"samples",lambda row,split,count=None: original_samples(
        row,"validation" if split=="test" else split,48 if split=="test" else count))
    monkeypatch.setattr(analysis,"ready_manifest",lambda root:rows)
    run.run_group(rows,tmp_path/study.RUN,stop=20)
    assert analysis.analyze_group(tmp_path,rows[0]["group"]) == rows[0]["group"]
    import json
    saved = json.loads((tmp_path/"analysis"/(rows[0]["group"]+".json")).read_text())
    assert saved["provenance"]["step_000010.pkl"] == run.sha(
        tmp_path/study.RUN/rows[0]["group"]/"step_000010.pkl")
    assert len(saved["checkpoints"]) == 12
    assert all(np.isfinite(r["test_late_mean"]) for r in saved["endpoints"])
    for endpoint in saved["endpoints"]:
        assert len(endpoint["motion"]) == 2
        for motion in endpoint["motion"]:
            value = motion["fixed_activity_abs_slope_net_rms"]
            assert np.isfinite(value) and value>=0
            assert (value==0) == (endpoint["setting"]=="frozen")
