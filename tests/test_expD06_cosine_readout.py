import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
import jax.numpy as jnp

from experiments.expD06_fixed_center_scales import cosine_readout_100k as study


def same_tree(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for left, right in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(left, right)


def test_matrix_and_schedule_endpoints():
    rows = study.manifest()
    assert len(rows) == len({r["run_id"] for r in rows}) == 128
    assert sum(r["new_training"] for r in rows) == 64
    assert sum(study.STEPS-r["resume_from"] for r in rows if r["new_training"]) == 4800000
    h = 2/467
    high, low = .001*np.sqrt(h), .001*h
    for arm, (first, last) in study.BOUNDS.items():
        values = study.cosine_rate(np.arange(1, 100001), first, last, high, low, np)
        assert np.all(np.diff(values) <= 0)
        assert np.all(values[:first] == high) and np.all(values[last-1:] == low)
        for seed in (0, 1):
            for name in study.TARGETS:
                row = next(r for r in rows if (r["target"], r["seed"], r["setting"]) == (name, seed, arm))
                np.testing.assert_allclose([row["rate_gamma"], row["rate_center"]], [.001/h, high], rtol=3e-16)
                assert row["placement"] == "post_optimizer" and row["epsilon"] == 1e-8
                assert (row["taper_first"], row["taper_last"]) == (first, last)


def test_constant_schedule_reproduces_original_kernel():
    g, p, x, y = study.controls.setup("chirp", 0, 1)
    state = jax.tree.map(lambda a: a[None], study.sweep.initial_state(p, x, y, g.centers))
    for prescription in ("h_inv_h", "sqrt_h_inv_h"):
        rc, rg, rt = study.base.physical_rates(g, .001, prescription, "sqrt_h")
        old, trace = study.sweep.make_chunk("adam", g, x, y, 6)(state, rc[None], jnp.array([rg]), jnp.array([rt]))
        new, (actual, rates) = study.make_chunk(g, x, y, 1, 6, 6, rc[0], rc[0])(state)
        same_tree(old, new)
        np.testing.assert_array_equal(trace, actual)
        np.testing.assert_array_equal(rates, np.full((6, 1), rc[0]))


def test_post_adam_rate_preserves_current_moments_and_other_updates():
    g, p, x, y = study.controls.setup("mixed", 1, 1)
    state = study.sweep.initial_state(p, x, y, g.centers)
    step = jax.jit(study.sweep.make_step("adam", g, x, y))
    state, _ = step(state, .001*np.sqrt(g.h), .001/g.h, .001*np.sqrt(g.h))
    fast, _ = step(state, .001*np.sqrt(g.h), .001/g.h, .001*np.sqrt(g.h))
    slow, _ = step(state, .001*g.h, .001/g.h, .001*np.sqrt(g.h))
    same_tree(fast["m"], slow["m"])
    same_tree(fast["v"], slow["v"])
    for key in ("gamma", "centers"):
        np.testing.assert_array_equal(fast["params"][key], slow["params"][key])
    np.testing.assert_allclose(slow["params"]["c"]-state["params"]["c"],
        np.sqrt(g.h)*(fast["params"]["c"]-state["params"]["c"]), rtol=1e-11, atol=1e-18)
    assert not np.array_equal(fast["gradient"]["c"], slow["gradient"]["c"])


@pytest.mark.parametrize("arm", ["early", "late"])
def test_split_scan_preserves_global_age_across_50k(arm):
    g, p, x, y = study.controls.setup("chirp", 1, 1)
    state = jax.tree.map(lambda a: a[None], study.sweep.initial_state(p, x, y, g.centers))
    # A synthetic old state isolates schedule and Adam age semantics cheaply.
    state["step"] = jnp.array([49998], dtype=jnp.int32)
    first, last = study.BOUNDS[arm]
    chunk = study.make_chunk(g, x, y, first, last, 3)
    middle, (trace1, rates1) = chunk(state)
    split, (trace2, rates2) = chunk(middle)
    whole, (trace, rates) = study.make_chunk(g, x, y, first, last, 6)(state)
    same_tree(split, whole)
    np.testing.assert_array_equal(np.concatenate([trace1, trace2]), trace)
    np.testing.assert_array_equal(np.concatenate([rates1, rates2]), rates)
    expected = study.cosine_rate(np.arange(49999, 50005), first, last, .001*np.sqrt(g.h), .001*g.h, np)
    np.testing.assert_allclose(rates[:, 0], expected, rtol=2e-16)


def test_disk_resume_and_paired_initialization(tmp_path):
    args = dict(name="chirp", seed=0, arm="early", samples_per_cell=1)
    study.run_group(output=tmp_path/"split", stop=200, **args)
    study.run_group(output=tmp_path/"split", stop=400, **args)
    study.run_group(output=tmp_path/"whole", stop=400, **args)
    group = study.group_name("chirp", 0, "early")
    a, b = [study.read_pickle(tmp_path/root/group/"latest.pkl") for root in ("split", "whole")]
    same_tree(a["state"], b["state"])
    np.testing.assert_array_equal(np.concatenate(a["histories"]), np.concatenate(b["histories"]))
    with np.load(tmp_path/"split"/group/"readout_rates.npz") as rates:
        assert rates["values"].shape == (400, 1)
        assert rates["values"][0, 0] > rates["values"][1, 0] > rates["values"][-1, 0]
    with np.load(tmp_path/"split"/group/"initial.npz") as saved:
        for key, value in study.controls.setup("chirp", 0, 1)[1].items():
            np.testing.assert_array_equal(saved[key], value)
    cfg_path = tmp_path/"split"/group/"configuration.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["schedule"]["first"] = 2
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="different configuration"):
        study.run_group(output=tmp_path/"split", stop=600, **args)


def test_import_selects_c_50k_and_preserves_every_leaf(tmp_path):
    row = next(r for r in study.manifest() if (r["target"], r["seed"], r["setting"]) == ("chirp", 0, "late"))
    cases = [r for r in study.controls.manifest() if r["group"] == row["origin_group"]][::-1]
    g, p, x, y = study.controls.setup("chirp", 0, 1)
    initial = study.sweep.initial_state(p, x, y, g.centers)
    batch = jax.tree.map(lambda a: jnp.stack([a, a]), initial)
    rates = map(jnp.asarray, zip(*(study.base.physical_rates(g, .001, r["prescription"], "sqrt_h") for r in cases)))
    state, trace = study.sweep.make_chunk("adam", g, x, y, 2)(batch, *rates)
    state["step"] = jnp.array([50000, 50000], dtype=jnp.int32)
    source = tmp_path/"source"/row["origin_group"]
    source.mkdir(parents=True)
    study.old.write_json(source/"configuration.json", dict(cases=cases,
        source_sha256=study.old.source_hash(), samples_per_cell=1))
    np.savez(source/"initial.npz", **{k: np.asarray(v) for k, v in p.items()})
    study.old.snapshot(source/"step_050000.pkl", state)
    history = np.repeat(np.asarray(trace[-1:]), 50000, axis=0)
    np.savez(source/"trace.npz", values=history, columns=study.sweep.TRACE+study.sweep.CENTER_TRACE)
    study.old.write_json(source/"monitors.json", study.base.monitors(g, state, cases))
    # latest is intentionally unusable: branching must read step_050000.pkl.
    study.old.snapshot(source/"latest.pkl", {"wrong_age": 100000})
    destination = tmp_path/"destination"
    destination.mkdir()
    imported, histories, monitors = study.import_late(row, destination, tmp_path/"source", p, 1)
    same_tree(study.base.selected(imported, 0), study.base.selected(state, 0))
    np.testing.assert_array_equal(histories[0], history[:, :1])
    assert len(monitors) == 1 and monitors[0]["run_id"] == row["run_id"]
    lineage = json.loads((destination/"lineage.json").read_text())
    assert lineage["source_index"] == 0 and lineage["imported_step"] == 50000


def test_error_matching_uses_first_complete_window_in_fixed_band():
    from experiments.expD06_fixed_center_scales import cosine_readout_100k_analysis as analysis
    rows = []
    for arm, ages in (("early", (1000, 5000, 10000)), ("C", (20000, 25000))):
        for age in ages:
            rows.append(dict(target="chirp", seed=0, setting=arm, step=age, failed_at=0,
                window_train_mse=.007, refits=[{}, {"midpoint_mse": 1e-7, "coefficient_l2": 3.}],
                activity_weighted_lambda_quantiles=[.1, .2, .3]))
    matched = analysis.error_band_matches(rows)
    row = next(r for r in matched if (r["target"], r["seed"], r["upper"], r["arm"], r["reference"])
               == ("chirp", 0, .01, "early", "C"))
    assert row["matched"] and (row["arm_step"], row["reference_step"]) == (5000, 20000)
    missing = next(r for r in matched if (r["target"], r["seed"], r["upper"], r["arm"], r["reference"])
                   == ("chirp", 0, 1e-4, "early", "C"))
    assert not missing["matched"] and missing["arm_step"] is None


def test_schedule_comparisons_keep_paired_seeds_and_ratio_of_means():
    from experiments.expD06_fixed_center_scales import cosine_readout_100k_analysis as analysis
    endpoints = [dict(target=name, setting=arm, seed=seed,
                     **{f"window_{age}k": value for age in (20, 50, 100)})
        for name in study.TARGETS for arm, values in (("A", (1., 9.)), ("C", (1., 3.)),
                                                     ("early", (2., 2.)), ("late", (3., 1.)))
        for seed, value in enumerate(values)]
    rows = analysis.paired_scores(endpoints)
    assert len(rows) == 16*3*5
    row = rows[0]
    assert (row["arm"], row["reference"]) == ("early", "A")
    assert row["reference_over_arm_mean"] == 2.5
    assert (row["reference_over_arm_seed0"], row["reference_over_arm_seed1"]) == (.5, 4.5)
    with pytest.raises(AssertionError):
        analysis.paired_scores(endpoints[:-1])
