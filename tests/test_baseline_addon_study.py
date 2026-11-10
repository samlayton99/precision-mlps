import numpy as np
import shlex

from experiments.adam_ssbroyden_baselines.addon_study import (
    CONTROL, batch_command, combinations, recipe_name, select, single_additions, unique)
from experiments.adam_ssbroyden_baselines.geometry_diagnostic import fit_readout


def test_screen_matrix_is_bounded_and_deduplicates_controls():
    singles = single_additions(CONTROL)
    assert len(singles) == 8
    combined = dict(line_search="zoom", objective="log", recovery="eigen", coordinates="neighbor")
    assert len(combinations(combined)) == 5
    assert len(combinations(CONTROL)) == 1
    assert len(unique([CONTROL, dict(CONTROL)])) == 1
    assert 2*(3+len(singles)+len(combinations(combined)))+3*2*2*4 == 80


def test_independent_gpu_submission_preserves_arguments_and_command_order():
    commands = [["python", "-m", "runner", "--output", "/tmp/a path/$literal"],
                ["python", "-m", "verify", "/tmp/a path/$literal"]]
    submitted = batch_command(commands, "/tmp/test log")
    assert "--gres=gpu:1" in submitted and "--wait" in submitted
    assert [shlex.split(line) for line in submitted[-1].splitlines()[1:]] == commands


def test_selection_uses_both_anchors_and_breaks_ties_with_evaluations():
    a, b = CONTROL, dict(CONTROL, line_search="zoom")
    anchors = [dict(name="early", reference_l2re=1e-9), dict(name="late", reference_l2re=1e-10)]
    rows = {}
    for case, error_a, error_b in (("early", 1e-11, 1e-10), ("late", 1e-10, 1e-12)):
        rows[(case, recipe_name(a))] = dict(best_validation_l2re=error_a, objective_evaluations=20)
        rows[(case, recipe_name(b))] = dict(best_validation_l2re=error_b, objective_evaluations=30)
    assert select([a,b], anchors, rows) == b
    for case in anchors:
        rows[(case["name"], recipe_name(b))]["best_validation_l2re"] = rows[(case["name"], recipe_name(a))]["best_validation_l2re"]
    assert select([a,b], anchors, rows) == a


def test_geometry_diagnostic_fits_only_the_linear_readout_in_fp64():
    parameters = np.array([.7, 1.2, -.3, .4, 0., 0., 0.], dtype=np.float64)
    x = np.linspace(-1., 1., 32)
    features = np.column_stack((np.tanh(x[:, None]*parameters[:2]+parameters[2:4]), np.ones(x.size)))
    wanted = np.array([.5, -.4, .2], dtype=np.float64)
    fitted, rank, _ = fit_readout(parameters, features, features @ wanted, 1e-14)
    np.testing.assert_array_equal(fitted[:4], parameters[:4])
    np.testing.assert_allclose(fitted[4:], wanted, rtol=1e-12, atol=1e-14)
    assert fitted.dtype == np.float64 and rank == 3
