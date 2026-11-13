import gzip
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.boosting import VARIANTS, correction, initialize, normalize_residual, squared_norm
from experiments.adam_ssbroyden_baselines.boosting_run import (
    configuration, grids, load_model, phase_components, run, run_phase, verify)
from experiments.adam_ssbroyden_baselines.run import load_tree, predict, problem, save_tree

jax.config.update("jax_enable_x64",True)


def small_config(monkeypatch,kind="tanh"):
    monkeypatch.setitem(VARIANTS,"test",dict(parent_width=4,stages=2,kind=kind,width=4 if kind=="tanh" else 16))
    return configuration(dict(variant="test",target="sine",seed=20,samples=65,validation_samples=71,
                              report_samples=73,warmup_updates=3,cap=5,parent_updates=17))


@pytest.mark.parametrize("kind",["tanh","spectral"])
def test_resume_preserves_full_state_and_metrics_are_complete_model_mse(tmp_path,monkeypatch,kind):
    cfg=small_config(monkeypatch,kind)
    parent,_,_,_=problem("sine",4,20,65)
    x,y=grids(cfg)["train"]
    scale,normalized=normalize_residual(y-predict(parent,x))
    p,fixed,_=initialize(kind,cfg["width"],normalized,x,20,1)
    initial,advance=phase_components(parent,[],cfg,p,fixed,scale,jnp.asarray(normalized),"adam")
    first,trace=advance(initial,2)
    save_tree(tmp_path/"state.npz",first)
    restored=load_tree(tmp_path/"state.npz",initial)
    expected=advance(first,1);actual=advance(restored,1)
    for a,b in zip(jax.tree.leaves(expected),jax.tree.leaves(actual)):np.testing.assert_array_equal(a,b)
    # Selected validation can be the unchanged parent, even if all corrections are worse.
    assert float(first[2]["best_f"]) <= float(initial[2]["best_f"])
    if kind=="spectral":
        assert not np.allclose(trace["train_mse"],trace["normalized_squared_norm"])
    ssb,advance=phase_components(parent,[],cfg,first[0]["best_x"],fixed,scale,jnp.asarray(normalized),"ssbroyden",first[2])
    result,meta=run_phase(tmp_path/"ssb",ssb,advance,2,cfg,1,"ssbroyden",2,[False],None,1)
    continued,meta=run_phase(tmp_path/"ssb",ssb,advance,5,cfg,1,"ssbroyden",2,[False],None,1)
    assert int(continued[0]["steps"]) <= 5 and int(continued[0]["steps"]) >= int(result[0]["steps"])
    with gzip.open(tmp_path/"ssb/history.jsonl.gz","rt") as stream:rows=[json.loads(line) for line in stream]
    assert len({r["phase_updates"] for r in rows})==len(rows)
    assert all(r["cumulative_updates"]==r["new_updates"]+17 for r in rows)


def test_prior_model_is_fallback_when_initial_correction_is_worse(monkeypatch):
    cfg=small_config(monkeypatch)
    parent,_,x,_=problem("sine",4,20,65)
    p,fixed,_=initialize("tanh",4,np.sin(x),x,20,1)
    p=p.at[-1].set(1e4)
    initial,_=phase_components(parent,[],cfg,p,fixed,1.,jnp.zeros_like(x),"adam")
    assert int(initial[2]["best_kind"]) == -1
    vx,vy=grids(cfg)["validation"]
    np.testing.assert_allclose(initial[2]["best_f"],jnp.mean((predict(parent,vx)-vy)**2),rtol=1e-14)


@pytest.mark.parametrize("kind",["tanh","spectral"])
def test_two_stage_runner_artifact_replay_and_completed_resume(tmp_path,monkeypatch,kind):
    cfg=small_config(monkeypatch,kind)
    cfg.update(save_training_residual=True,spectral_diagnostics=True)
    if kind=="spectral":cfg=configuration(dict(cfg,feature_width=32,hidden_width=4,loss_power=2))
    source=tmp_path/"parent";source.mkdir()
    p,_,x,y=problem("sine",4,20,65)
    np.savez(source/"best-validation.npz",parameters=np.asarray(p))
    np.savez(source/"pairing.npz",placeholder=np.zeros(1))
    values={"config.json":dict(target="sine",seed=20,width=4,samples=65,validation_samples=71),
            "summary.json":dict(total_updates=17,optimizer_seconds=1.,warmup_seconds=2.,
                                selected={"standard/train_mse":float(jnp.mean((predict(p,x)-y)**2))}),
            "verification.json":dict(verified=True),"source.json":{},"hashes.json":{},"artifacts.json":{}}
    for name,value in values.items():(source/name).write_text(json.dumps(value))
    cfg["parent"]=str(source);config=tmp_path/"config.json";config.write_text(json.dumps(cfg))
    args=SimpleNamespace(config=config,output=tmp_path/"run",wandb_mode="disabled",require_gpu=False,chunk=2)
    result=run(args)
    assert result["completed_stages"] == 2 and result["new_updates"] <= 16
    units=4 if kind=="tanh" else 36
    assert result["trained_hidden_units"] == 4+2*units
    assert result["deployed_hidden_units"] == 4+units*result["retained_stages"]
    assert verify(args.output,download=False)["verified"]
    parent,stages=load_model(args.output)
    np.testing.assert_array_equal(parent,p)
    selected=result["selected"]["primary/validation_l2re"]
    assert selected <= result["baseline"]["primary/validation_l2re"]*(1+1e-13)
    again=run(args)
    assert again["new_updates"] == result["new_updates"]
    np.testing.assert_array_equal(load_model(args.output)[0],parent)
    assert len(load_model(args.output)[1])==len(stages)
    # Replay uses the exact saved training target, and detects corruption.
    path=args.output/"stage-1/training-residual.npz"
    with np.load(path) as saved:scale,normalized=saved["scale"],saved["normalized"]
    np.savez(path,scale=scale,normalized=normalized+1e-3)
    with pytest.raises(ValueError,match="Saved training residual"):
        verify(args.output,download=False)


@pytest.mark.parametrize("kind",["sine","spectral"])
@pytest.mark.parametrize("power",[2,10])
def test_loss_override_changes_both_optimizer_phases(monkeypatch,kind,power):
    cfg=configuration(dict(small_config(monkeypatch,kind),loss_power=power))
    assert cfg["objective"]==("log_mse" if power==2 else "log_squared_l10")
    parent,_,_,_=problem("sine",4,20,65)
    x,y=grids(cfg)["train"]
    scale,r=normalize_residual(y-predict(parent,x))
    p,fixed,_=initialize(kind,16,r,x,20,1)
    raw=lambda q:squared_norm(correction(kind,q,x,fixed)-r,power)
    adam,_=phase_components(parent,[],cfg,p,fixed,scale,r,"adam")
    ssb,_=phase_components(parent,[],cfg,p,fixed,scale,r,"ssbroyden",adam[2],0)
    np.testing.assert_allclose(adam[0]["g"],jax.grad(raw)(p),rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(ssb[0]["g"],jax.grad(lambda q:jnp.log(raw(q)))(p),rtol=1e-12,atol=1e-14)
    assert cfg["parent_width"]==4


def test_correction_dimensions_do_not_change_frozen_parent_width():
    cfg=configuration(dict(variant="repeated-tanh",correction_width=113))
    assert cfg["width"]==113 and cfg["parent_width"]==128
