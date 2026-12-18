"""End-to-end claims on raw inputs and saved weights, without v0 dependencies."""

from copy import deepcopy

import pytest
import torch

from experiments.quill_layer.audit import all_columns
from experiments.quill_layer.cases import DT, SEED, TOL, check, inputs, keys, truth
from experiments.quill_layer.verify import (
    ablations,
    export_check,
    extension,
    invalid,
    noisy,
    reload_model,
    same_operands,
    save_model,
    schedules,
)
from src.quill_layer import build_layer


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    layer = build_layer()
    path = tmp_path_factory.mktemp("saved") / "state.pt"
    save_model(layer, path)
    loaded = reload_model(path)
    assert layer.names == loaded.names
    for key, t in layer.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], t)
    return loaded


@pytest.mark.parametrize("n", [1, 3, 8])
def test_mixed_noisy_control_and_fixed_all_column_equivalence(model, n):
    data = inputs(model.names, n, SEED + 97 * n)
    expected = truth(model.names, data)
    cue = noisy(model.keys, 0.5999)
    a, b, p, q = data
    args = cue, a, b, p - 0.25, q + 0.25
    explicit = all_columns(model)(*args)
    result = model(*args)
    check(result, expected)
    check(explicit, expected)
    torch.testing.assert_close(result[0], explicit[0], atol=1e-11, rtol=0)
    assert not any(item.any() for item in model(noisy(model.keys, 0.6001), *data))


def test_fixed_operands_change_only_cue_and_isolated_rejections(model):
    assert same_operands(model)["silent_replacements"] == 10
    assert invalid(model) == 16


def test_fresh_data_on_export_and_product_provenance(model, tmp_path):
    report = export_check(model, tmp_path / "mixed.pt2")
    assert report["fresh_cases"] == 5 * len(model.names)
    assert report["sigmoid_depth"] == 4 * report["n"] + 1
    assert report["products"]["bmm(data, cue)"] == 3 * report["n"] + 1


def test_new_law_and_new_compositions_preserve_installed_programs(model):
    report = extension(model)
    assert report["names"] == (*model.names, "survival", "minimax", "periodic")
    assert max(report["max_errors"].values()) < TOL


def test_ablations_show_shared_laws_across_algorithm_families(model):
    failed = ablations(model)
    assert {"solve", "reliable", "matmul", "two_hop"} <= set(failed["square"])
    assert set(failed["pair_nonproduct"]) == {
        "two_hop",
        "product_cauchy",
        "gaussian",
        "js",
    }
    assert {"terminal_kernel", "gaussian", "two_hop"} <= set(failed["final_exp"])
    assert {"lu", "solve", "absorption", "logdet"} <= set(failed["reciprocal"])
    assert failed["log_pivot"] == ["logdet"]
    # Which outputs survive *simultaneously* disabling every numerical row?
    disabled = deepcopy(model)
    disabled.pair.square.zero_()
    for bank in (disabled.pair, disabled.scalar):
        bank.readout.zero_()
        bank.bias.zero_()
    data = inputs(model.names, 6, SEED + 45, sparse=False)
    y, support = truth(model.names, data)
    actual, mask, ok = disabled(model.keys, *data)
    right = ok & (support == mask).all((1, 2)) & ((actual - y).abs().amax((1, 2)) < TOL)
    assert {name for name, match in zip(model.names, right, strict=True) if match} == {
        "min_plus",
        "max_plus",
        "max_min",
        "boolean",
        "row_max",
        "apsp",
        "widest",
        "reachability",
    }


def test_unsupported_schedules_reject_and_preserve_weights(model):
    original = deepcopy(model.state_dict())
    report = schedules(model)
    assert set(report["products"]["names"]).isdisjoint(report["pivots"]["names"])
    for method in report.values():
        assert method["worst_vs_mixed"] < 1e-11
    for name, value in model.state_dict().items():
        assert torch.equal(original[name], value)


@pytest.mark.parametrize(
    "method,names",
    [
        ("products", ("gaussian", "matmul", "ordered_difference")),
        ("pivots", ("solve", "inverse", "absorption")),
    ],
)
def test_modified_square_coefficients_affect_both_schedules(model, method, names):
    data = inputs(names, 5, SEED, sparse=False)
    args = keys(model, names), *data
    changed = deepcopy(model)
    changed.pair.square.mul_(0.95)
    primary = changed(*args)
    secondary = getattr(changed, method)(*args)
    assert primary[2].all() and secondary[2].all()
    assert (primary[0] - model(*args)[0]).abs().max() > 1e-3
    torch.testing.assert_close(primary[0], secondary[0], atol=TOL, rtol=0)


def test_conditioning_is_independent_of_tiny_rhs_scaling(model):
    # Compare two separate moderate-pivot solves. Exact last value follows
    # from x1=2^(2−n), x_i=sum of previous entries for all i>1.
    n = 40
    a = 0.75 * (torch.eye(n, dtype=DT) - torch.ones(n, n, dtype=DT).tril(-1))
    b = torch.zeros(n, 1, dtype=DT)
    b[0, 0] = 0.75 * 2 ** (2 - n)
    for path in (model, model.pivots):
        result, _, ok = path(keys(model, ["solve"]), a[None], b[None])
        assert ok.item() and abs(result[0, -1, 0] - 1.0) < TOL


def test_sparse_reference_distinguishes_absence_zero_and_reflexivity(model):
    names = ("js", "reliable", "widest", "min_plus")
    n = 3
    a = torch.ones(4, n, n, dtype=DT)
    b = torch.full_like(a, 0.5)
    p = torch.eye(n, dtype=DT).repeat(4, 1, 1)
    q = torch.ones_like(b)
    p[1:3] = 0
    p[1:3, 0, 1] = p[1:3, 1, 2] = 1
    a[1:3, 0, 1] = 0.25
    a[1:3, 1, 2] = 0
    data = a, b, p, q
    y, support = truth(names, data)
    # Only one contribution in each JS entry even though B is dense.
    x, z = torch.tensor([1.5, 1.25], dtype=DT)
    expected = (x * (2 * x / (x + z)).log() + z * (2 * z / (x + z)).log()) / 2
    torch.testing.assert_close(y[0], expected.expand(n, n))
    for i in (1, 2):
        assert support[i, 0, 2] and y[i, 0, 2] == 0
        assert not support[i, 2, 0]
        assert (y[i].diag() == 1).all()
    check(model(keys(model, names), *data), (y, support))


def test_symbolic_inverse_and_lu_support_without_pivoting(model):
    # An ordinary pivoted factorization swaps rows here. The path through
    # row 0 creates fill at (1,2) even though the direct edge is absent.
    names = ("inverse", "lu", "solve")
    a = torch.tensor([[0.75, 0, 0.25], [0.82, 0.75, 0], [0, 0, 0.9]], dtype=DT).repeat(
        3, 1, 1
    )
    b = torch.eye(3, dtype=DT).repeat(3, 1, 1)
    p, q = (a != 0).double(), (b != 0).double()
    data = a, b, p, q
    y, support = truth(names, data)
    expected = torch.tensor([[1, 0, 1], [1, 1, 1], [0, 0, 1]], dtype=torch.bool)
    assert torch.equal(support, expected.expand_as(support))
    assert y[1, 1, 0] > 1
    torch.testing.assert_close(y[0], torch.linalg.inv(a[0]))
    lower = torch.eye(3, dtype=DT) + y[1].tril(-1)
    torch.testing.assert_close(lower @ y[1].triu(), a[1])
    check(model(keys(model, names), *data), (y, support))
