"""Compare associative reads under matched random and directed perturbations."""

import json
import math

import torch
from torch.nn.functional import normalize

from src.quill_v1.layers import CapReader
from src.quill_v1.memory import BilinearMemory, directions

from . import OUT


def score(mask, ids):
    active = mask.sum(1)
    assert (active <= 1).all()
    correct = int((mask.argmax(1).eq(ids) & active.eq(1)).sum())
    accepted = int(active.sum())
    return {
        "n": len(ids),
        "correct": correct,
        "wrong": accepted - correct,
        "abstain": len(ids) - accepted,
    }


def compare(keys, threshold, seed):
    gen = torch.Generator().manual_seed(seed)
    p, _d = keys.shape
    gram = keys @ keys.T
    gram.fill_diagonal_(-1)
    other = gram.argmax(1)
    ids = torch.arange(4096) % p
    clean = keys[ids]
    target = keys[other[ids]]
    direction = normalize(torch.randn(clean.shape, generator=gen, dtype=keys.dtype))
    null = normalize(torch.randn(clean.shape, generator=gen, dtype=keys.dtype))
    # Rotating toward the closest other key and going in an isotropic
    # direction are different experiments. At halfway the intent is ambiguous.
    cases = {
        "clean": (clean, ids),
        "null": (null, ids * 0 - 1),
        "opposite": (-clean, ids * 0 - 1),
        "blank": (torch.zeros_like(clean), ids * 0 - 1),
    }
    for r in (0.25, 0.5, 0.75, 1.0, 1.5):
        cases[f"random_{r}"] = (clean + r * direction, ids)
    for r in (0.25, 0.4, 0.5, 0.6, 0.75):
        cases[f"blend_{r}"] = (
            (1 - r) * clean + r * target,
            ids if r != 0.5 else ids * 0 - 1,
        )
    models = {
        "linear": lambda q: normalize(q) @ keys.T,
        "hebbian": BilinearMemory(keys, 512, seed=seed + 1),
        "ridge": BilinearMemory(keys, 512, ridge=1e-4, seed=seed + 1),
        "ridge_signed": BilinearMemory(
            keys, 512, ridge=1e-4, seed=seed + 1, linear_skip=True
        ),
    }
    report = {}
    for name, net in models.items():
        rows = {}
        for case, (q, y) in cases.items():
            s = net(q)
            pred = s.argmax(1)
            vals = s.topk(2, dim=1).values
            rows[case] = {
                "top1": int(pred.eq(y).sum()),
                "n": len(y),
                "median_gap": float((vals[:, 0] - vals[:, 1]).median()),
            }
        rows["sign_collision"] = bool(torch.equal(net(keys), net(-keys)))
        report[name] = rows
    if threshold is not None:
        decoder = CapReader(keys, threshold)
        report["cap"] = {k: score(decoder(q), y) for k, (q, y) in cases.items()}
        radius = min(0.75, math.sqrt(1 - threshold**2))
        # Tangency direction achieves minimal cosine over this Euclidean ball.
        ortho = normalize(target - (clean * target).sum(1, keepdim=True) * clean)
        for delta in (-0.0001, 0.0001):
            r = radius + delta
            noisy = (1 - r * r) * clean + r * math.sqrt(1 - r * r) * ortho
            assert torch.allclose(
                (noisy - clean).norm(dim=1), keys.new_full((len(ids),), r), atol=1e-6
            )
            report["cap"]["inside" if delta < 0 else "outside"] = score(
                decoder(noisy), ids
            )
        report.update(threshold=threshold, radius=radius)
    report["max_cos"] = float(gram.max())
    return report


def compare_catalog():
    """Hold P=41 fixed and separate decoder changes from extra key dimensions."""
    original = torch.jit.load(str(OUT.parent / "quill_machine/stress/workloads.pt"))
    keys = original.signs / 4
    rho = float((keys @ keys.T).fill_diagonal_(-1).max())
    threshold = math.sqrt((1 + rho) / 2) + 0.005
    new = directions(len(keys), 64)
    gen = torch.Generator().manual_seed(8531)
    ids = torch.arange(4096) % len(keys)
    outputs = {}
    for pair, variants in (
        (keys, (("v0", original.match), ("same_keys", CapReader(keys, threshold)))),
        (new, (("new_keys", CapReader(new)),)),
    ):
        query = pair[ids]
        noise = normalize(torch.randn(query.shape, dtype=pair.dtype, generator=gen))
        for label, model in variants:
            results = {
                str(r): score(model(query + noise * r), ids)
                for r in (0.1, 0.25, 0.5, 0.59, 0.75)
            }
            results["null"] = score(model(noise), ids * 0 - 1)
            results["dim"] = pair.size(1)
            outputs[label] = results
    return {"same_key_threshold": threshold, "rows": outputs}


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"controlled_catalog": compare_catalog()}
    for label, count, dim, t in (
        ("orthogonal", 64, 64, 0.8),
        ("overcomplete", 256, 128, 0.9),
        ("correlated", 256, 64, None),
    ):
        if label == "correlated":
            gen = torch.Generator().manual_seed(346)
            # 16 families of nearby keys, not an engineered codebook.
            base = normalize(torch.randn(16, dim, generator=gen)).repeat_interleave(
                16, dim=0
            )
            keys = normalize(
                base + 0.5 * normalize(torch.randn(count, dim, generator=gen))
            ).float()
        else:
            keys = directions(count, dim).float()
        stats[label] = compare(keys, t, 321)
        for m in ("linear", "hebbian", "ridge", "ridge_signed"):
            row = stats[label][m]
            print(
                label,
                m,
                [
                    row[k]["top1"]
                    for k in ("clean", "random_0.5", "random_1.0", "blend_0.4")
                ],
            )
        if t:
            print(label, stats[label]["cap"])
    (OUT / "noise.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
