import json
import jax
import numpy as np
import pytest

from experiments.adam_ssbroyden_baselines.rescue_run import cases, case_name, components, parser, run, verify
from experiments.adam_ssbroyden_baselines.run import load_tree, problem, digest_arrays

jax.config.update("jax_enable_x64", True)


def test_rescue_matrix_covers_evaluation_search_and_projection_controls():
    matrix = cases()
    assert len(matrix) == len(set(map(case_name, matrix))) == 12
    assert sum(c["method"] == "low-curvature" for c in matrix) == 8
    assert sum(not c["relative"] for c in matrix) == 2


@pytest.mark.parametrize("index", [0, 1, 2, 6, 8])
def test_rescue_runner_preserves_parent_budget_resume_and_both_evaluations(tmp_path, index):
    parent = tmp_path/"parent"
    parent.mkdir()
    p, _, grid, labels = problem("sine", 3, 0, 16)
    config = dict(target="sine", width=3, seed=0, samples=16, validation_samples=32,
                  grid_hash=digest_arrays(grid, labels))
    (parent/"config.json").write_text(json.dumps(config))
    np.savez(parent/"best-validation.npz", parameters=np.asarray(p), origin_step=17)
    args = parser().parse_args(["--root", str(tmp_path/"resumed"), "--parent-path", str(parent),
        "--index", str(index), "--updates", "4", "--max-updates", "2", "--wandb-mode", "disabled"])
    first = run(args)
    assert first["accepted_updates"] <= 19
    args.max_updates = None
    result = run(args)
    root = args.root/case_name(cases()[index])
    assert result["accepted_updates"] <= 21 and result["update_cap"] == 21
    assert set(result["selected"]) == {mode+"/"+metric for mode in ("standard", "stable")
        for metric in ("train_mse", "validation_mse", "train_l2re", "validation_l2re")}
    assert verify(root, download=False)["verified"]
    args.root = tmp_path/"direct"
    run(args)
    direct = args.root/case_name(cases()[index])
    with np.load(root/"handoff.npz") as saved:
        p = saved["parameters"]
    with np.load(root/"pairing.npz") as saved:
        pairing = dict(saved)
    template, *_ = components(p, json.loads((root/"config.json").read_text()), pairing)
    for a,b in zip(jax.tree.leaves(load_tree(root/"state.npz", template)),
                   jax.tree.leaves(load_tree(direct/"state.npz", template))):
        np.testing.assert_array_equal(a,b)
    history = [json.loads(s) for s in (root/"history.jsonl").read_text().splitlines()]
    assert [r["accepted_updates"] for r in history] == list(range(17, result["accepted_updates"]+1))
    args.root = tmp_path/"child"
    args.resume_from = root
    args.updates = 6
    child_result = run(args)
    child = args.root/case_name(cases()[index])
    child_history = [json.loads(s) for s in (child/"history.jsonl").read_text().splitlines()]
    assert child_history[0]["accepted_updates"] == result["accepted_updates"]
    assert child_result["update_cap"] == 23
    args.root = tmp_path/"long-direct"
    args.resume_from = None
    run(args)
    long_direct = args.root/case_name(cases()[index])
    for a,b in zip(jax.tree.leaves(load_tree(child/"state.npz", template)),
                   jax.tree.leaves(load_tree(long_direct/"state.npz", template))):
        np.testing.assert_array_equal(a,b)
