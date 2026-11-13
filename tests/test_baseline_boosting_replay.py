import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines import boosting_run as runner
from experiments.adam_ssbroyden_baselines.boosting_replay import check_metrics,verify

jax.config.update("jax_enable_x64",True)


def test_primary_metric_checks_remain_relative_at_the_fp64_floor():
    actual={"primary/report_l2re":1e-15,"stable/report_l2re":1e-4}
    recorded=dict(actual,**{"stable/report_l2re":2e-4})
    assert "stable/report_l2re" in check_metrics(actual,recorded)
    with pytest.raises(AssertionError,match="primary/report_l2re"):
        check_metrics(actual,dict(recorded,**{"primary/report_l2re":2e-15}))


@pytest.mark.parametrize("save_residual",[False,True])
def test_replay_uses_saved_scales_and_rejects_changed_metadata(tmp_path,monkeypatch,save_residual):
    cfg=dict(variant="repeated-tanh",component_width=3,endpoint_stages=[2,4],target="sine",seed=20,
        samples=33,validation_samples=35,report_samples=37,warmup_updates=2,cap=3,parent=str(tmp_path/"parent"),
        save_training_residual=save_residual)
    from experiments.adam_ssbroyden_baselines.run import problem,predict
    p=problem("sine",3,20,33)[0];x,y=runner.grids(cfg)["train"]
    parent=tmp_path/"parent";parent.mkdir()
    np.savez(parent/"best-validation.npz",parameters=np.asarray(p));np.savez(parent/"pairing.npz",placeholder=np.zeros(1))
    files={"config.json":dict(target="sine",seed=20,width=3,samples=33,validation_samples=35),
        "summary.json":dict(total_updates=17,optimizer_seconds=1.,warmup_seconds=2.,
            selected={"standard/train_mse":float(jnp.mean((predict(p,x)-y)**2))}),
        "verification.json":dict(verified=True),"source.json":{},"hashes.json":{},"artifacts.json":{}}
    for name,value in files.items():(parent/name).write_text(json.dumps(value))
    config=tmp_path/"config.json";config.write_text(json.dumps(cfg));root=tmp_path/"run"
    runner.run(SimpleNamespace(config=config,output=root,wandb_mode="disabled",require_gpu=False,chunk=2))
    original=runner.normalize_residual
    def drift(residual):
        scale,normalized=original(residual)
        return scale*(1+1e-10),normalized/(1+1e-10)
    monkeypatch.setattr(runner,"normalize_residual",drift)
    result=verify(root,download=False)
    assert result["verified"] and len(result["endpoint_verification"])==2
    assert any(r["saved_scale"]!=r["recomputed_scale"] for r in result["residual_replay"])
    assert all(r["used_saved_residual"]==save_residual for r in result["residual_replay"])
    if save_residual:
        assert all(r["original_residual_hash_matches"] for r in result["residual_replay"])
        residual=root/"stage-1/training-residual.npz"
        original_bytes=residual.read_bytes()
        with np.load(residual) as saved:arrays={k:saved[k] for k in saved.files}
        arrays["normalized"]=arrays["normalized"]+1e-3
        np.savez(residual,**arrays)
        with pytest.raises(ValueError,match="Saved training residual"):verify(root,download=False)
        residual.write_bytes(original_bytes)
    path=root/"stage-1/initialization.json";metadata=json.loads(path.read_text());metadata["scale"]*=2
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match="Saved residual scale"):verify(root,download=False)
