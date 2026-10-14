"""Independent checks of detached solves, component evidence and test-data gates."""
import json

import numpy as np
import pytest
from scipy.linalg import svd

from experiments.expH07_scale_acquisition import analysis, data, study


def test_refit_matches_lstsq_and_truncation():
    rng = np.random.default_rng(8)
    phi = rng.normal(size=(80,7));y = rng.normal(size=80)
    decomposition = svd(phi/np.sqrt(len(phi)),full_matrices=False)
    actual,rank = analysis.refit(decomposition,y,1e-12)
    np.testing.assert_allclose(actual,np.linalg.lstsq(phi,y,rcond=1e-12)[0],rtol=1e-12,atol=1e-14)
    assert rank == 7
    phi[:,-1] = phi[:,0]
    decomposition = svd(phi/np.sqrt(len(phi)),full_matrices=False)
    actual,rank = analysis.refit(decomposition,y,1e-12)
    assert rank == 6
    np.testing.assert_allclose(phi@actual,phi@np.linalg.lstsq(phi,y,rcond=1e-12)[0],atol=1e-13)


def test_checkpoint_evidence_is_detached_and_components_close():
    p,x,y,xe,ye = data.setup(0,2,1.,"learned",8,{"train":80,"validation":96})
    before = {k:v.copy() for k,v in p.items()}
    v = data.teacher(0)[:,:2]
    qr = np.linalg.qr(analysis.target_basis(xe,v,1.),mode="reduced")
    record,arrays = analysis.checkpoint_evidence(p,x,y,xe,ye,v,np.cov(x,rowvar=False,bias=True),qr)
    for key in p:
        np.testing.assert_array_equal(p[key],before[key])
    np.testing.assert_allclose(record["executed_test_mse"],record["basis_projected_error_mse"]+record["basis_remainder_mse"],rtol=1e-13)
    assert 0 <= record["activity_subspace_mass"] <= 1
    np.testing.assert_allclose(sum(record["per_direction_activity_mass"]),record["activity_subspace_mass"])
    assert arrays["refit_c"].shape == (9,)


def test_test_gate_rejects_unfinished_campaign(tmp_path):
    endpoints = [{**r,"recorded_updates":data.STEPS,"failed_at":0,"validation_late_count":10,"validation_late_mean":1.}
                 for r in study.manifest()]
    selection = study.select(endpoints)
    (tmp_path/"selection.json").write_text(json.dumps(selection))
    (tmp_path/"discovery.json").write_text(json.dumps([dict(endpoints=endpoints)]))
    (tmp_path/"transfer.json").write_text("[]")
    with pytest.raises(ValueError,match="All declared"):
        analysis.ready_manifest(tmp_path)
    transfer = [{**r,"recorded_updates":data.STEPS,"failed_at":0} for r in study.manifest("transfer",selection)]
    (tmp_path/"transfer.json").write_text(json.dumps([dict(endpoints=transfer)]))
    assert len(analysis.ready_manifest(tmp_path)) == 124
