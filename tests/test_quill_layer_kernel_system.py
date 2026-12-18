"""A nonlinear Gram matrix, solve, and out-of-sample prediction on the same layer."""

import torch

from experiments.quill_layer.cases import keys
from experiments.quill_layer.kernel_system import reference
from src.quill_layer import build_layer
from src.quill_layer.kernel_system import KernelSystem


def test_mixed_kernels_raw_inputs_and_shared_checkpoint():
    layer = build_layer()
    model = KernelSystem(layer)
    assert model.layer is layer
    assert len(model.state_dict()) == len(layer.state_dict())
    cue = keys(layer, ("gaussian", "product_cauchy"))
    rng = torch.Generator().manual_seed(456)
    x, y, q = (
        torch.rand(shape, generator=rng, dtype=torch.double) - 0.5
        for shape in ((2, 5, 3), (2, 5, 2), (2, 4, 3))
    )
    x[:, 0] = x[:, 1]  # Rank-deficient Gram matrices are regularized.
    actual, ok = model(cue, x, y, q)
    assert ok.all()
    torch.testing.assert_close(actual, reference(x, y, q), rtol=0, atol=1e-9)


def test_invalid_kernel_requests_cannot_leak_through_later_stages():
    model = KernelSystem(build_layer())
    cue = keys(
        model.layer, ("matmul", "solve", "gaussian", "gaussian", "product_cauchy")
    )
    x = torch.ones(5, 2, 2, dtype=torch.double)
    y = torch.ones(5, 2, 1, dtype=torch.double)
    q = x[:, :1].clone()
    q[2] = -1.0  # log K = -1.6, outside the finishing profile.
    y[3, 1] = float("nan")
    value, ok = model(cue, x, y, q)
    assert ok.tolist() == [False, False, False, False, True]
    assert not value[:-1].any()
    torch.testing.assert_close(
        value[-1], torch.full_like(value[-1], 2 / 3), rtol=0, atol=1e-9
    )


def test_export_has_no_payload_products_or_solver_shortcut():
    model = KernelSystem(build_layer())
    cue = keys(model.layer, ("gaussian", "product_cauchy"))
    x, y, q = (
        torch.zeros(2, a, b, dtype=torch.double) for a, b in ((3, 2), (3, 1), (1, 2))
    )
    program = torch.export.export(model, (cue, x, y, q))
    assert set(program.graph_signature.inputs_to_buffers.values()) == set(
        model.state_dict()
    )
    payload = set()
    for node in program.graph.nodes:
        if node.name in ("x", "y", "query") or payload.intersection(
            node.all_input_nodes
        ):
            payload.add(node)
            op = str(node.target).split(".")
            if op[0] == "aten":
                assert op[1] not in {"div", "reciprocal", "exp", "log", "pow", "square"}
                assert not op[1].startswith("linalg")
                if op[1] in {"mul", "matmul", "bmm", "linear"}:
                    assert sum(arg in payload for arg in node.args[:2]) <= 1
