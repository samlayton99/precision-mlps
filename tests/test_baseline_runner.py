import os
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.optimizers import Recipe, make_solver
from experiments.adam_ssbroyden_baselines.run import (load_tree, save_tree, plateau_initial,
    plateau_step, make_chunk, problem, warmup, predict, parser, run,
    validation_initial, validation_problem)

jax.config.update("jax_enable_x64", True)


def test_plateau_requires_all_windows_and_reopens_on_improvement():
    p = plateau_initial(jnp.array(1e-40))
    for _ in range(13):
        p, done = plateau_step(p, jnp.array(1e-40), 1, (2, 4, 8))
        assert not done
    p, done = plateau_step(p, jnp.array(1e-40), 1, (2, 4, 8))
    assert done
    p, done = plateau_step(p, jnp.array(1e-41), 1, (2, 4, 8))
    assert not done and p["stage"] == 0 and p["age"] == 0


@pytest.mark.parametrize("implementation", ["custom", "library"])
def test_exact_resume_including_plateau_and_best(tmp_path, implementation):
    source = os.environ.get("SSBROYDEN_SOURCE")
    if implementation == "library" and not source:
        pytest.skip("SSBROYDEN_SOURCE unavailable")
    p, loss, _, _ = problem("sine", 4, 0, 32)
    adam = warmup(loss, p, 20)
    st, step = make_solver(loss, adam["best_x"], Recipe(implementation=implementation), source)
    validation_loss, _, _ = validation_problem("sine", 64)
    bundle = st, plateau_initial(st["best_f"]), validation_initial(st["x"], validation_loss)
    traced_advance = make_chunk(step, (10, 20, 40), 1e-6, validation_loss, record_history=True)
    advance = lambda b, n: traced_advance(b, n)[0]
    first = advance(bundle, 3)
    save_tree(tmp_path/"state.npz", first)
    restored = load_tree(tmp_path/"state.npz", bundle)
    a, b = advance(first, 5), advance(restored, 5)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(loss(a[0]["best_x"]), a[0]["best_f"], rtol=1e-12)
    np.testing.assert_allclose(validation_loss(a[2]["best_x"]), a[2]["best_f"], rtol=1e-12)


def test_validation_selects_an_intermediate_iterate_independently_of_training():
    p = jnp.zeros(1, dtype=jnp.float64)
    val_loss = lambda x: jnp.sum((x-2)**2)
    st = dict(x=p, best_x=p, best_f=jnp.array(16.), steps=jnp.array(0), status=jnp.array(0))
    def step(st):
        x = st["x"]+1
        return dict(st, x=x, best_x=x, best_f=jnp.sum((x-4)**2), steps=st["steps"]+1)
    bundle = st, plateau_initial(st["best_f"]), validation_initial(p, val_loss)
    out = make_chunk(step, (10, 20, 40), 1e-6, val_loss)(bundle, 4)
    np.testing.assert_array_equal(out[0]["best_x"], [4.])
    np.testing.assert_array_equal(out[2]["best_x"], [2.])
    assert out[2]["best_f"] == 0 and out[2]["best_step"] == 2


def test_trace_contains_current_errors_at_each_accepted_update_without_padding():
    x = jnp.zeros(1, dtype=jnp.float64)
    val_loss = lambda x: jnp.sum((x-2)**2)
    st = dict(x=x, f=jnp.array(16.), best_x=x, best_f=jnp.array(16.),
              steps=jnp.array(0), status=jnp.array(0))
    def step(st):
        x = st["x"]+1
        f = jnp.sum((x-4)**2)
        return dict(st, x=x, f=f, best_x=x, best_f=f, steps=st["steps"]+1,
                    status=jnp.where(st["steps"] == 2, 4, 0))
    bundle = st, plateau_initial(st["best_f"]), validation_initial(x, val_loss)
    out, trace = make_chunk(step, (10, 20, 40), 1e-6, val_loss, record_history=True)(bundle, 5)
    np.testing.assert_array_equal(trace["accepted"], [True, True, True, False, False])
    np.testing.assert_array_equal(trace["accepted_updates"][:3], [1, 2, 3])
    np.testing.assert_array_equal(trace["train_mse"][:3], [9., 4., 1.])
    np.testing.assert_array_equal(trace["validation_mse"][:3], [1., 0., 1.])
    np.testing.assert_array_equal(trace["best_validation_mse"][:3], [1., 0., 0.])
    assert out[2]["current_f"] == 1 and out[2]["best_f"] == 0


def test_validation_grid_is_uniform_and_disjoint_from_default_training():
    _, grid, _ = validation_problem("sine")
    _, _, train_grid, _ = problem("sine", 4, 0, 4096)
    assert grid.size == 8192
    np.testing.assert_allclose(np.diff(grid), 2/8192, rtol=0, atol=0)
    assert np.intersect1d(grid, train_grid).size == 0


def test_grid_and_full_affine_parameter_map():
    p, loss, grid, labels = problem("runge", 8, 3, 4096)
    assert p.size == 25 and grid.size == 4096
    assert float(grid[0]) == -1 and float(grid[-1]) == 1
    expected = np.tanh(np.asarray(grid)[:, None]*p[:8]+p[8:16]) @ p[16:24]+p[-1]
    np.testing.assert_allclose(predict(p, grid), expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(loss(p), np.mean((expected-labels)**2), rtol=1e-14)


def test_runner_interrupt_resume_and_portable_model(tmp_path):
    args = parser().parse_args(["--output", str(tmp_path), "--width", "4", "--samples", "32",
                               "--adam-updates", "20", "--max-updates", "3", "--wandb-mode", "disabled"])
    first = run(args)
    assert first["status"] == "resource_interrupted" and first["accepted_updates"] == 3
    second = run(args)
    assert second["accepted_updates"] == 6
    assert not (tmp_path/"best-train.npz").exists()
    with np.load(tmp_path/"best-validation.npz") as saved:
        _, loss, _, _ = problem("sine", 4, 0, 32)
        np.testing.assert_allclose(loss(jnp.asarray(saved["parameters"])), saved["train_mse"], rtol=1e-12)
        val_loss, _, _ = validation_problem("sine")
        np.testing.assert_allclose(val_loss(jnp.asarray(saved["parameters"])), saved["validation_mse"], rtol=1e-12)
        assert float(saved["validation_mse"]) <= first["best_validation_mse"]
    rows = [json.loads(line) for line in (tmp_path/"history.jsonl").read_text().splitlines()]
    assert [r["accepted_updates"] for r in rows] == list(range(7))
    for r in rows:
        assert {"train_l2re", "validation_l2re", "train_mse", "validation_mse"} <= r.keys()
        assert "eval_l2re" not in r
    assert rows[0]["validation_mse"] > rows[-1]["validation_mse"]
    args.samples = 64
    with pytest.raises(ValueError, match="Configuration changed"):
        run(args)


def test_update_cap_is_exact_cumulative_and_requires_explicit_extension(tmp_path):
    args = parser().parse_args(["--output", str(tmp_path), "--width", "4", "--samples", "32",
                               "--validation-samples", "64", "--adam-updates", "20",
                               "--max-updates", "3", "--wandb-mode", "disabled"])
    assert args.update_cap == 20000
    args.update_cap = 5
    first = run(args)
    assert first["accepted_updates"] == 3 and first["status"] == "resource_interrupted"
    second = run(args)
    assert second["accepted_updates"] == 5 and second["status"] == "update_cap_reached"
    assert second["reevaluation_required"] and second["update_cap"] == 5
    before = (tmp_path/"history.jsonl").read_text()
    third = run(args)
    assert third["accepted_updates"] == 5 and third["reevaluation_required"]
    assert (tmp_path/"history.jsonl").read_text() == before
    assert third["best_validation_mse"] == second["best_validation_mse"]
    args.update_cap = 7  # Explicit extension after reevaluating the capped trajectory.
    fourth = run(args)
    assert fourth["accepted_updates"] == 7 and fourth["status"] == "update_cap_reached"
    rows = [json.loads(line) for line in (tmp_path/"history.jsonl").read_text().splitlines()]
    assert [r["accepted_updates"] for r in rows] == list(range(8))
