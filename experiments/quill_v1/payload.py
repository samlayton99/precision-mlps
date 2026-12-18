"""CPU operand stress test. Run with python -m experiments.quill_v1.payload."""

import json

import numpy as np
import torch

from src.quill_ops.examples import laws
from src.quill_v1.compiler import Compiler
from src.quill_v1.contraction import compress, factor
from src.quill_v1.symmetry import OddFirst

from . import LABELS, OUT
from .programs import independent, targets

SEED = 20261218


def compile_model(fn, names):
    teacher = Compiler(31, 32).compile(fn, names)
    return compress(factor(teacher, width=24, slope=2.8, cutoff=1e-13), rank=8)


def errors(delta):
    """One worst absolute error per pair, across the eight outputs."""
    absolute = np.abs(delta)
    peak = absolute.max(axis=1)
    return {
        "max_abs": float(peak.max()),
        "p95": float(np.percentile(peak, 95)),
        "per_program_max": absolute.max(axis=0).tolist(),
    }


def operands():
    rng = np.random.default_rng(SEED)
    # Include each corner once.
    edge = np.linspace(-1.0, 1.0, 129)
    side = np.column_stack((edge, np.ones_like(edge)))
    ends = side[1:-1, ::-1]
    boundary = np.vstack((side, -side, ends, -ends))
    clean = np.vstack((rng.uniform(-1.0, 1.0, (2048, 2)), boundary))
    truth = independent(clean)
    model = compile_model(targets, LABELS)

    def measure(raw, dtype=torch.float64):
        # Clipping defines the test inputs only. The bank expects in-domain pairs.
        xy = raw.clip(-1.0, 1.0)
        received = torch.from_numpy(xy).to(dtype)
        assert np.array_equal(received.double().numpy(), xy)
        ref = truth if np.array_equal(xy, clean) else independent(xy)
        out = model(received).double().numpy()
        return {
            "clipped_pairs": int((xy != raw).any(axis=1).sum()),
            "input_max_abs": float(np.abs(xy - clean).max()),
            "operand": errors(ref - truth),
            "evaluation": errors(out - ref),
            "total": errors(out - truth),
        }

    rows = {"clean": measure(clean)}
    noise = rng.standard_normal(clean.shape)
    for sigma in (1e-6, 1e-3):
        rows[f"gaussian_sd_{sigma}"] = measure(clean + sigma * noise)
    # At x=-1, positive-label loss is sensitive to increasing x. Simultaneously
    # decrease the logit spread to move loss in the same direction.
    corner = np.array([[-1.0, 1.0], [-1.0 + 1e-6, 1.0 - 1e-6]])
    loss = LABELS.index("expected_loss")
    ref = independent(corner)[:, loss]
    observed = model(torch.from_numpy(corner)).numpy()[:, loss]
    probe = {
        "pairs": corner.tolist(),
        "program": LABELS[loss],
        "oracle_gain_linf": float(
            abs(ref[1] - ref[0]) / np.abs(corner[1] - corner[0]).max()
        ),
        "oracle": ref.tolist(),
        "model": observed.tolist(),
    }
    x = torch.from_numpy(clean)
    rows["bf16_input"] = measure(x.bfloat16().double().numpy())
    rounded = x.float().double().numpy()
    rows["fp32_input"] = measure(rounded)
    model.float()
    rows["fp32_input_and_model"] = measure(rounded, torch.float32)
    return {
        "interior": len(clean) - len(boundary),
        "boundary": len(boundary),
        "programs": LABELS,
        "corner": probe,
        "domain": "Gaussian inputs clipped to [-1,1] before evaluation",
        "reference": "160-node quadrature and six successive half-step integrations",
        "operand": "oracle(received) - oracle(clean)",
        "evaluation": "bank(received) - oracle(received)",
        "total": "bank(received) - oracle(clean)",
        "p95": "95th percentile of per-pair maximum absolute error",
        "rows": rows,
    }


def flux_rollout():
    """Repeat v0's depth probe. Here y=1, so f'(0)=1.4 and f is odd."""
    flux = laws()["flux"]
    model = compile_model(lambda xy: flux(xy)[:, None], ("flux",))
    initial = torch.tensor([0.0, 1e-10, 0.2, -0.35], dtype=torch.double)
    projected = OddFirst(model)
    plain = odd = ref = folded = initial
    rows = []
    for step in range(1, 129):
        # The odd projection costs two evaluations and requires known symmetry.
        x = torch.cat((plain, odd, -odd))
        pairs = torch.stack((x, torch.ones_like(x)), dim=1)
        plain, plus, minus = model(pairs)[:, 0].chunk(3)
        odd = (plus - minus) / 2
        folded = projected(torch.stack((folded, torch.ones_like(folded)), dim=1))[:, 0]
        ref = torch.sin(1.4 * ref)
        if step in (1, 12, 48, 64, 96, 128):
            rows.append(
                {
                    "step": step,
                    "reference": ref.tolist(),
                    "plain": plain.tolist(),
                    "odd_projection": odd.tolist(),
                    "folded": folded.tolist(),
                }
            )
    assert folded[0] == 0.0 and (folded - ref).abs().max() < 1e-7
    return {"initial": initial.tolist(), "law": "sin(1.4 x)", "rows": rows}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    data = {
        "seed": SEED,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "operands": operands(),
        "flux": flux_rollout(),
    }
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "payload.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    for name, row in data["operands"]["rows"].items():
        print(
            name,
            *(
                f"{k}={row[k]['max_abs']:.3g}"
                for k in ("operand", "evaluation", "total")
            ),
        )
    print("flux", data["flux"]["rows"][-1])


if __name__ == "__main__":
    main()
