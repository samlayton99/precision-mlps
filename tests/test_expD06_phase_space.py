import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp

from experiments.expD06_fixed_center_scales import phase_space_100k as study
from experiments.expD06_fixed_center_scales import lr_sweep as sweep


def test_targets_matrix_pairing_and_nyquist():
    rows = study.manifest()
    assert len(rows) == len({r["run_id"] for r in rows}) == 16
    x = -1+2*(np.arange(32768)+.5)/32768
    for name in ("three_sine", "five_sine"):
        y = study.target(x, name, np)
        np.testing.assert_allclose(np.mean(y*y), 1., atol=2e-15)
        np.testing.assert_allclose(study.target(jnp.asarray(x), name), y, atol=5e-15)
        for k in study.FREQUENCIES[name]:
            np.testing.assert_allclose(np.mean(y*np.sqrt(2)*np.sin(2*np.pi*k*x)),
                                       1/np.sqrt(len(study.FREQUENCIES[name])), atol=2e-15)
    for seed in (0,1):
        starts = [study.setup(name, seed, 1)[1] for name in study.TARGETS]
        for other in starts[1:]:
            for k in starts[0]:
                np.testing.assert_array_equal(starts[0][k], other[k])
    g, _, grid, _ = study.setup("five_sine", 0)
    assert len(grid) == 7473 and 1/(2*float(grid[1]-grid[0])) > 1800
    for row in rows:
        assert row["rate_c_ordinary"] == .001*g.h
        assert row["rate_center"] == .001*np.sqrt(g.h)
        assert row["rate_gamma"] == .001*g.h**(-row["slope_power"])
        assert row["placement"] == "post_optimizer" and row["schedule"] == "constant"


def test_every_state_leaf_selected_and_continuation_across_20k(tmp_path):
    g, p, x, y = study.setup("three_sine", 0, 1)
    initial = sweep.initial_state(p, x, y, g.centers)
    batch = jax.tree.map(lambda a: jnp.stack([a]*9), initial)
    rc, rg = map(jnp.asarray, zip(*(sweep.rates(g,"adam",a[0]) for a in sweep.PRESCRIPTIONS)))
    rt = jnp.full(9, sweep.center_rate(g,"adam","sqrt_h"))
    aged, _ = sweep.make_chunk("adam",g,x,y,4)(batch,rc,rg,rt)
    aged["step"] = jnp.full(9, 19998, dtype=jnp.int32)
    selected = jax.tree.map(jnp.asarray, study.select_state(aged))
    assert any(np.any(a) for a in jax.tree.leaves(selected["m"]))
    one, _ = sweep.make_chunk("adam",g,x,y,1)(aged,rc,rg,rt)
    reduced, _ = sweep.make_chunk("adam",g,x,y,1)(selected,rc[study.INDICES],rg[study.INDICES],rt[study.INDICES])
    for a,b in zip(jax.tree.leaves(study.select_state(one)),jax.tree.leaves(reduced)):
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-12)
    two, first = sweep.make_chunk("adam",g,x,y,2)(selected,rc[study.INDICES],rg[study.INDICES],rt[study.INDICES])
    study.old.snapshot(tmp_path/"state.pkl",two)
    restored = jax.tree.map(jnp.asarray,study.read_pickle(tmp_path/"state.pkl"))
    resumed, last = sweep.make_chunk("adam",g,x,y,2)(restored,rc[study.INDICES],rg[study.INDICES],rt[study.INDICES])
    whole, trace = sweep.make_chunk("adam",g,x,y,4)(selected,rc[study.INDICES],rg[study.INDICES],rt[study.INDICES])
    for a,b in zip(jax.tree.leaves(resumed),jax.tree.leaves(whole)):
        np.testing.assert_allclose(a,b,rtol=2e-12,atol=2e-13)
    np.testing.assert_allclose(np.concatenate([first,last]),trace,rtol=2e-12,atol=2e-13)
    assert np.all(resumed["step"] == 20002)


def test_runner_persisted_resume(tmp_path):
    study.run_group("five_sine", 1, tmp_path/"split", None, 200, samples_per_cell=1)
    study.run_group("five_sine", 1, tmp_path/"split", None, 400, samples_per_cell=1)
    study.run_group("five_sine", 1, tmp_path/"whole", None, 400, samples_per_cell=1)
    folder = study.group_name("five_sine",1)
    a,b = [study.read_pickle(tmp_path/root/folder/"latest.pkl") for root in ("split","whole")]
    for left,right in zip(jax.tree.leaves(a["state"]),jax.tree.leaves(b["state"])):
        np.testing.assert_array_equal(left,right)
    np.testing.assert_array_equal(np.concatenate(a["histories"]),np.concatenate(b["histories"]))
    with np.load(tmp_path/"split"/folder/"trace.npz") as trace:
        assert trace["values"].shape == (400,2,15)
    cfg = json.loads((tmp_path/"split"/folder/"configuration.json").read_text())
    assert cfg["cases"][0]["prescription"] == "h_inv_h"


def test_frequency_error_includes_phase_and_outside_energy():
    from experiments.expD06_fixed_center_scales.phase_space_100k_analysis import mode_basis, frequency_error
    x = -1+2*(np.arange(4096)+.5)/4096
    modes = mode_basis(x,(1,4,16))
    coefficients = np.array([.1,0.,-.2,0.,.3,0.])
    residual = coefficients@modes+.4+.5*np.sqrt(2)*np.sin(2*np.pi*7*x)
    result = frequency_error(residual,modes,np.r_[np.full(3,1/np.sqrt(3)),np.zeros(3)])
    np.testing.assert_allclose(result["residual_coefficients"],coefficients,atol=1e-15)
    np.testing.assert_allclose(result["outside_target_modes_mse"],.4**2+.5**2,atol=1e-15)
    np.testing.assert_allclose(result["relative_amplitude_phase_error"],np.array([.1,.3,.2])*np.sqrt(3),atol=1e-15)


def test_trailing_window_retains_small_late_errors():
    from experiments.expD06_fixed_center_scales.phase_space_100k_analysis import window_curve
    values = np.r_[np.full(2000,1e8),np.full(4000,1e-20)]
    curve = window_curve(values)
    assert len(curve) == 4001
    np.testing.assert_allclose(curve[3999:],1e-20,rtol=1e-14,atol=0.)


def test_detached_refit_matches_historical_reference_metric():
    from scipy.linalg import svd
    from experiments.expD06_fixed_center_scales import core,diagnostics
    from experiments.expD06_fixed_center_scales.lr_sweep_analysis import reference_refit
    from experiments.expD06_fixed_center_scales.phase_space_100k_analysis import refit_coefficients
    g = core.geometry(64)
    x = np.linspace(-1,1,257)
    xe = diagnostics.midpoint_grid(512)
    gamma = np.linspace(.1,20,g.width)
    centers = g.centers+.01*np.sin(np.arange(g.width))
    y,ye = study.target(x,"three_sine",np),study.target(xe,"three_sine",np)
    phi = diagnostics.features(x,centers,gamma)
    decomposition = svd(phi*g.d/np.sqrt(len(x)),full_matrices=False)
    for cutoff in (1e-10,1e-12,1e-14):
        coefficients,rank = refit_coefficients(g,decomposition,y,cutoff)
        expected = reference_refit(g,gamma,x,y,xe,ye,cutoff,decomposition,centers)
        residual = diagnostics.prediction(xe,centers,coefficients,gamma)-ye
        assert rank == expected["rank"]
        np.testing.assert_allclose(np.mean(residual**2),expected["midpoint_mse"],rtol=1e-13)
        np.testing.assert_allclose(np.linalg.norm(coefficients),expected["coefficient_l2"],rtol=1e-13)
