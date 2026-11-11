import json

import jax
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.campaign_run import configuration, warmup_cache
from experiments.adam_ssbroyden_baselines.run import problem, source_record

jax.config.update("jax_enable_x64", True)
SEEDS = dict(development=[10,11,12], confirmation=[20,21,22])


def test_lecun_matches_continuous_mlps_flax_reference_parameters():
    # Independently exported from continuous-mlps's installed Flax 0.12.2/JAX
    # 0.8.2: two FP64 nnx.Linear layers, shared nnx.Rngs(10), widths [1,8,1].
    reference = np.array([
        .6733822155003468, .75178448665644, 1.2404765000326834, -1.1949280829662805,
        .6240435517582853, -.9732872297344689, -.966758365275463, -1.9428414025231335,
        -.6684726788996949, -.49908154521096676, .014864508651801138, -.009622439733543054,
        -.49136837780633197, -.40169208788522504, -.33219313775759457, -.07906822099551068])
    p = np.asarray(problem("sine",8,10,16,"lecun_normal")[0])
    np.testing.assert_allclose(np.r_[p[:8],p[16:-1]],reference,rtol=3e-15,atol=2e-16)


def test_lecun_has_width_independent_hidden_scale_and_fan_in_readout():
    for width in (1024,4096):
        p,_,_,_=problem("sine",width,10,16,"lecun_normal")
        p=np.asarray(p)
        assert p.dtype == np.float64 and p.shape == (3*width+1,)
        np.testing.assert_array_equal(p[width:2*width],np.zeros(width))
        assert p[-1] == 0 and abs(np.std(p[:width])-1) < .08
        assert abs(np.std(p[2*width:-1])*np.sqrt(width)-1) < .08
    # Default calls still reproduce the previous campaign's NumPy draws.
    rng=np.random.default_rng(10);bound=np.sqrt(6/9)
    expected=np.r_[rng.uniform(-bound,bound,8),np.zeros(8),rng.uniform(-bound,bound,8),0.]
    np.testing.assert_array_equal(problem("sine",8,10,16)[0],expected)


def test_seed_roles_are_disjoint_without_changing_legacy_defaults():
    legacy=configuration(dict(method="adam"))
    assert "initialization" not in legacy and "seed_sets" not in legacy
    assert configuration(dict(method="adam",stage="postfreeze-development",seed=1))["seed"] == 1
    for phase in SEEDS:
        for seed in SEEDS[phase]:
            cfg=configuration(dict(method="bfgs",stage=phase,seed=seed,seed_sets=SEEDS,
                                   initialization="lecun_normal"))
            assert cfg["cap"] == 30000
    with pytest.raises(ValueError,match="fresh seeds"):
        configuration(dict(method="adam",stage="confirmation",seed=10,seed_sets=SEEDS))
    with pytest.raises(ValueError,match="disjoint"):
        configuration(dict(method="adam",seed_sets=dict(development=[0,1,2],confirmation=[2,3,4])))


def test_warmups_share_only_within_the_same_initialization(tmp_path):
    cfg=configuration(dict(method="bfgs",width=8,seed=10,seed_sets=SEEDS,
        samples=16,validation_samples=19,warmup_updates=2,initialization="lecun_normal"))
    provenance=source_record()
    first=warmup_cache(cfg,tmp_path,provenance,[False],float("inf"))
    shared=warmup_cache(dict(cfg,method="ssbroyden"),tmp_path,provenance,[False],float("inf"))
    other=warmup_cache(dict(cfg,initialization="glorot"),tmp_path,provenance,[False],float("inf"))
    assert first == shared and other != first
    assert json.loads((first/"complete.json").read_text())["initialization"] == "lecun_normal"
    with np.load(first/"handoff.npz") as a,np.load(other/"handoff.npz") as b:
        assert not np.array_equal(a["parameters"],b["parameters"])
