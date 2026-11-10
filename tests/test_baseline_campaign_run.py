import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.campaign_run import (
    configuration,components,make_advance,reduce_rate,run,verify)
from experiments.adam_ssbroyden_baselines.run import problem,load_tree,save_tree
from experiments.adam_ssbroyden_baselines.stable_pairs import make_pairing

jax.config.update("jax_enable_x64",True)


@pytest.mark.parametrize("method",["adam","muon","soap","lbfgs","ssbroyden","bfgs"])
def test_campaign_rung_resume_is_full_trajectory(tmp_path,method):
    spec=dict(method=method,width=4,samples=16,validation_samples=19,warmup_updates=0,
        evaluation="stable",adaptive=dict(eps=1e-32),lbfgs=dict(history_size=3),ema_decay=.9)
    cfg=configuration(spec)
    p,_,grid,_=problem("sine",4,0,16)
    pairing=make_pairing(p,grid)
    initial,advance,evaluate,decode,*_=components(p,cfg,pairing)
    first,_=advance(initial,3)
    save_tree(tmp_path/"state.npz",first)
    resumed=load_tree(tmp_path/"state.npz",initial)
    actual,_=advance(resumed,4)
    continued,_=advance(first,4)
    for a,b in zip(jax.tree.leaves(actual),jax.tree.leaves(continued)):
        np.testing.assert_array_equal(a,b)
    expected,_=advance(initial,7)
    for a,b in zip(jax.tree.leaves(actual),jax.tree.leaves(expected)):
        np.testing.assert_allclose(a,b,rtol=3e-13,atol=3e-15)
    selected=evaluate(decode(actual[2]["best_x"]))
    np.testing.assert_allclose(selected["stable/validation_mse"],actual[2]["best_f"],rtol=2e-14)
    assert "stable/report_mse" not in selected


def test_runner_shared_handoff_raw_history_and_download_verifier(tmp_path):
    config=tmp_path/"config.json"
    spec=dict(method="lbfgs",width=4,samples=16,validation_samples=19,warmup_updates=3,
              lbfgs=dict(history_size=3))
    config.write_text(json.dumps(spec))
    args=SimpleNamespace(config=config,output=tmp_path/"first",warmup_cache=tmp_path/"warmups",
        require_gpu=False,rung=3,chunk=2,deadline=float("inf"),wandb_mode="disabled")
    first=run(args)
    args.rung=7
    resumed=run(args)
    assert resumed["optimizer_updates"] >= first["optimizer_updates"]
    assert resumed["warmup_updates"] == 3
    assert verify(args.output,download=False)["verified"]
    with gzip.open(args.output/"history.jsonl.gz","rt") as stream:rows=[json.loads(line) for line in stream]
    accepted=[r["total_updates"] for r in rows]
    assert sorted(set(accepted)) == list(range(1,resumed["total_updates"]+1))
    assert len(accepted) == len(set(accepted))+1  # Explicit phase transition at update 3.
    old=args.output
    args.output=tmp_path/"second";run(args)
    for name in ("handoff.npz","warmup-best-validation.npz","warmup-state.npz"):
        with np.load(old/name) as a,np.load(args.output/name) as b:
            for key in a.files:np.testing.assert_array_equal(a[key],b[key])
    assert len(list((tmp_path/"warmups").glob("*/complete.json"))) == 1


def test_plateau_decay_preserves_budget_and_best_model():
    cfg=configuration(dict(method="adam",width=4,adaptive=dict(schedule="plateau")))
    p,_,grid,_=problem("sine",4,0,16)
    bundle,*_=components(p,cfg,make_pairing(p,grid))
    bundle=(dict(bundle[0],status=jnp.array(5),steps=jnp.array(12000)),*bundle[1:])
    out,reduced=reduce_rate(bundle,cfg)
    assert reduced and out[0]["steps"] == 12000 and out[0]["rate_multiplier"] == .1
    np.testing.assert_array_equal(out[2]["best_x"],bundle[2]["best_x"])
    out=(dict(out[0],status=jnp.array(5),lr_reductions=jnp.array(3)),*out[1:])
    assert not reduce_rate(out,cfg)[1]


def test_confirmation_report_grid_and_fixed_budget():
    cfg=configuration(dict(method="adam",stage="confirmation",seed=2,width=4,samples=16,validation_samples=19,report_samples=23))
    p,_,grid,_=problem("sine",4,2,16)
    _,_,evaluate,*_=components(p,cfg,make_pairing(p,grid))
    assert "standard/report_mse" in evaluate(p)
    with pytest.raises(ValueError,match="fresh seeds"):
        configuration(dict(method="adam",stage="confirmation",seed=0))
    with pytest.raises(ValueError,match="budgets"):
        configuration(dict(method="soap",cap=200000))


def test_moment_reset_restarts_bias_correction_without_replenishing_budget():
    cfg=configuration(dict(method="adam",width=4,samples=16,validation_samples=19,
        adaptive=dict(schedule="plateau"),reset_moments_at_decay=True))
    p,_,grid,_=problem("sine",4,0,16)
    bundle,advance,*_=components(p,cfg,make_pairing(p,grid))
    bundle,_=advance(bundle,3)
    bundle=(dict(bundle[0],status=jnp.array(5)),*bundle[1:])
    reset,reduced=reduce_rate(bundle,cfg)
    assert reduced and reset[0]["steps"] == 3 and reset[0]["moment_steps"] == 0
    out,_=advance(reset,1)
    assert out[0]["steps"] == 4 and out[0]["moment_steps"] == 1
    st=reset[0]
    expected=st["x"]-cfg["adaptive"]["learning_rate"]*.1*st["g"]/(jnp.abs(st["g"])+cfg["adaptive"]["eps"])
    np.testing.assert_allclose(out[0]["x"],expected,rtol=1e-14,atol=1e-16)


def test_lbfgs_curvature_guard_is_invariant_to_reference_normalization():
    cfg=configuration(dict(method="lbfgs",width=4,samples=16,validation_samples=19,
        warmup_updates=0,search=dict(line_search="legacy",curvature=0.)))
    p,loss,grid,_=problem("sine",4,0,16)
    pairing=make_pairing(p,grid)
    initial,advance,*_=components(p,cfg,pairing)
    probe,_=advance(initial,1)
    assert int(probe[0]["steps"])==1
    scale=1/float(loss(p))
    threshold=float(probe[0]["curvature"])*(1+scale)/2
    results=[]
    for objective in ("mse","normalized"):
        other=configuration(dict(cfg,objective=objective,search=dict(cfg["search"],curvature=threshold)))
        start,step,*_=components(p,other,pairing)
        out,_=step(start,1)
        results.append(out[0])
    assert int(results[0]["steps"])==int(results[1]["steps"])==1
    assert int(results[0]["guards"])==int(results[1]["guards"])
    assert int(results[0]["opt"]["filled"])==int(results[1]["opt"]["filled"])
