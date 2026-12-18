"""Check end-to-end kernel ridge predictions against explicit dense formulas."""

import json
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from src.quill_layer.kernel_system import KernelSystem

from .cases import SEED, keys
from .verify import OUT, noisy, reload_model

AIRFOIL = Path(__file__).resolve().parents[2] / "data/airfoil/airfoil_self_noise.dat"


def reference(x, y, query):
    """Independent dense baseline. Even rows Gaussian, odd product-Cauchy."""
    n = x.size(1)
    sq = (x[:, :, None] - torch.cat((x, query), 1)[:, None]).square()
    gauss = (-0.2 * sq[::2].sum(-1)).exp()
    cauchy = (1 + 0.16 * sq[1::2]).prod(-1).reciprocal()
    blocks = torch.stack((gauss, cauchy), 1).flatten(0, 1)
    alpha = torch.linalg.solve(blocks[:, :, :n] + torch.eye(n, dtype=x.dtype), y)
    return blocks[:, :, n:].mT @ alpha


def airfoil(path):
    """Four disjoint splits. Only training rows determine preprocessing."""
    rows = torch.from_numpy(np.loadtxt(path))
    idx = torch.randperm(len(rows), generator=torch.Generator().manual_seed(SEED))
    data = rows[idx[:96]].reshape(4, 24, 6)
    train = data[:, :16]
    lo, hi = (
        reduce(train[:, :, :5], 1, keepdim=True) for reduce in (torch.amin, torch.amax)
    )
    # Five differences <= .8 keep the Gaussian log kernel >= -.64.
    v = (data[:, :, :5] - lo) / (hi - lo).clamp_min(1e-12)
    x = 0.8 * (v.clamp(0, 1) - 0.5)
    y = train[:, :, 5:]
    y = y - y.mean(1, keepdim=True)
    y = y / y.abs().amax(1, keepdim=True).clamp_min(1e-12)
    return x[:, :16], y, x[:, 16:]


def latency(fn, args):
    for _ in range(2):
        fn(*args)
    times = []
    for _ in range(9):
        start = perf_counter()
        fn(*args)
        times.append(1000 * (perf_counter() - start))
    return median(times)


def run(model, data, export=False):
    x, y, query = (a.repeat_interleave(2, dim=0) for a in data)
    cue = keys(model.layer, ("gaussian", "product_cauchy")).repeat(len(x) // 2, 1)
    args = cue, x, y, query
    exact = reference(x, y, query)
    predicted, ok = model(*args)
    assert ok.all()
    torch.testing.assert_close(predicted, exact, atol=1e-9, rtol=0)
    altered, valid = model(noisy(cue, 0.5999), x, y, query)
    assert valid.all() and torch.equal(predicted, altered)
    ablated = deepcopy(model)
    row = ablated.layer.pair.names.index("log_cauchy")
    ablated.layer.pair.readout[row].zero_()
    ablated.layer.pair.bias[row].zero_()
    blank, valid = ablated(*args)
    assert valid.all() and torch.equal(blank[::2], predicted[::2])
    error = (predicted - exact).abs()
    report = {
        "input_shapes": [list(t.shape) for t in args],
        "gaussian_max_abs": error[::2].max().item(),
        "cauchy_max_abs": error[1::2].max().item(),
        "cauchy_without_log_profile_max_abs": (blank[1::2] - exact[1::2])
        .abs()
        .max()
        .item(),
        "tangent_noise_radius_exact_recovery": 0.5999,
        "median_ms": {
            "layer": latency(model, args),
            "dense_formulas": latency(reference, (x, y, query)),
        },
    }
    if export:
        saved = BytesIO()
        torch.export.save(torch.export.export(model, args), saved)
        saved.seek(0)
        recovered, status = torch.export.load(saved).module()(*args)
        assert status.all()
        torch.testing.assert_close(recovered, exact, atol=1e-9, rtol=0)
        report["reloaded_max_abs"] = (recovered - exact).abs().max().item()
    return report


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    checkpoint = OUT / "layer.pt"
    model = KernelSystem(reload_model(checkpoint)).eval()
    rng = torch.Generator().manual_seed(SEED)
    x, y, q = (
        torch.rand(shape, dtype=torch.double, generator=rng) - 0.5
        for shape in ((2, 6, 4), (2, 6, 2), (2, 3, 4))
    )
    report = {
        "torch": torch.__version__,
        "threads": 1,
        "seed": SEED,
        "layer_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "extra_tensor_count": len(model.state_dict()) - len(model.layer.state_dict()),
        "synthetic": run(model, (x, y, q), export=True),
    }
    if AIRFOIL.is_file():
        report["airfoil"] = run(model, airfoil(AIRFOIL))
        report["airfoil"]["data_sha256"] = sha256(AIRFOIL.read_bytes()).hexdigest()
    result = json.dumps(report, allow_nan=False, indent=2)
    (OUT / "kernel_system.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
