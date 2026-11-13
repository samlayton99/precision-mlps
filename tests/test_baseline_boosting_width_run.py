import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.boosting_run import (
    configuration,grids,load_model,run,verify)
from experiments.adam_ssbroyden_baselines.run import predict,problem

jax.config.update("jax_enable_x64",True)


def fixture(tmp_path,width,constant=False):
    cfg=dict(variant="michaud-tanh",component_width=width,target="sine",seed=20,
             samples=33,validation_samples=35,report_samples=37,warmup_updates=2,cap=3,
             parent=str(tmp_path/"parent"))
    p=problem("sine",width,20,33)[0]
    if constant:p=jnp.zeros_like(p).at[-1].set(1.)
    x,y=grids(cfg)["train"]
    folder=tmp_path/"parent";folder.mkdir()
    np.savez(folder/"best-validation.npz",parameters=np.asarray(p))
    np.savez(folder/"pairing.npz",placeholder=np.zeros(1))
    values={"config.json":dict(target="sine",seed=20,width=width,samples=33,validation_samples=35),
        "summary.json":dict(total_updates=17,optimizer_seconds=1.,warmup_seconds=2.,
                            selected={"standard/train_mse":float(jnp.mean((predict(p,x)-y)**2))}),
        "verification.json":dict(verified=True),"source.json":{},"hashes.json":{},"artifacts.json":{}}
    for name,value in values.items():(folder/name).write_text(json.dumps(value))
    return cfg


def execute(tmp_path,cfg,name):
    config=tmp_path/(name+".json");config.write_text(json.dumps(cfg))
    args=SimpleNamespace(config=config,output=tmp_path/name,wandb_mode="disabled",require_gpu=False,chunk=2)
    return args,run(args)


@pytest.mark.parametrize("width",[2,3])
def test_shared_prefix_and_imported_continuation_match_uninterrupted(tmp_path,width):
    cfg=fixture(tmp_path,width)
    two,two_result=execute(tmp_path,cfg,"two")
    assert verify(two.output,download=False)["verified"]
    source_bytes={str(p.relative_to(two.output)):p.read_bytes() for p in two.output.glob("stage-1/**/*") if p.is_file()}
    four_cfg=dict(cfg,variant="repeated-tanh",endpoint_stages=[2,4])
    direct,direct_result=execute(tmp_path,four_cfg,"direct")
    imported,imported_result=execute(tmp_path,dict(four_cfg,import_from=str(two.output)),"imported")
    assert imported_result["imported_corrections"]==1
    assert imported_result["new_updates"]==direct_result["new_updates"]
    assert verify(imported.output,download=False)["verified"]
    for count in (2,4):
        folder=imported.output/"endpoints"/f"stages-{count}"
        with np.load(folder/"best-validation.npz") as actual,np.load(direct.output/"endpoints"/f"stages-{count}"/"best-validation.npz") as expected:
            for key in actual.files:np.testing.assert_array_equal(actual[key],expected[key])
        s=json.loads((folder/"summary.json").read_text())
        assert s["width"]==count*width and s["nominal_parameters"]==3*count*width+1
        assert s["deployed_parameters"]<=s["nominal_parameters"]
        assert s["cumulative_updates"]==17+s["correction_updates"]
        assert s["imported_correction_updates"]==two_result["new_updates"]
    with np.load(two.output/"best-validation.npz") as actual,np.load(direct.output/"endpoints/stages-2/best-validation.npz") as expected:
        for key in actual.files:np.testing.assert_array_equal(actual[key],expected[key])
    for name,content in source_bytes.items():
        assert (two.output/name).read_bytes()==content
        assert (imported.output/name).read_bytes()==content
    before=json.loads((imported.output/"summary.json").read_text())["new_updates"]
    assert run(imported)["new_updates"]==before
    # Recipe changes cannot silently reuse previous corrections.
    bad=dict(four_cfg,import_from=str(two.output),cap=4)
    with pytest.raises(ValueError,match="recipe differs"):execute(tmp_path,bad,"bad")


def test_exact_zero_exports_both_endpoints_without_fictitious_updates(tmp_path,monkeypatch):
    monkeypatch.setattr("experiments.adam_ssbroyden_baselines.boosting_run.target",lambda name,x:jnp.ones_like(x))
    cfg=fixture(tmp_path,2,constant=True)
    args,result=execute(tmp_path,dict(cfg,variant="repeated-tanh",endpoint_stages=[2,4]),"zero")
    assert result["new_updates"]==0 and result["completed_stages"]==0
    assert verify(args.output,download=False)["verified"]
    for count in (2,4):
        s=json.loads((args.output/"endpoints"/f"stages-{count}"/"summary.json").read_text())
        assert s["termination"]=="zero_train_residual" and s["deployed_width"]==2
        assert s["cumulative_updates"]==17 and s["selected"]["primary/report_l2re"]==0


def test_legacy_configuration_and_non_tanh_width_guard():
    old=configuration(dict(variant="michaud-tanh",target="sine",seed=20))
    assert old["width"]==old["parent_width"]==256 and old["stages"]==1
    assert "endpoint_stages" not in old and "component_width" not in old
    with pytest.raises(ValueError,match="positive-width tanh"):
        configuration(dict(variant="wang-lai-sine",component_width=3))
