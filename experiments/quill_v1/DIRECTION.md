# QUILL CPU research direction

December 18, 2026 · Sam's clarification and a bounded diagnostic

## The invariant

The thing to manufacture is a **programmable family of neural circuits**. Small QUILL or QI–Radon modules supply local numerical laws. Shared graph and matrix wiring composes those laws into algorithms. Program choices and numerical coefficients should live in weights wherever possible. A cue selects a program and data supplies operands. The execution should resemble repeated use of the same neural layer across positions. Keep a path for adding programs. Defer integration into language models.

Make the design more like a neural network, make the primitive library more useful, improve noise robustness and make inference efficient **subject to preserving capabilities**. A faster implementation of a narrower function family is a specialized option. It does not replace the programmable baseline.

The reference is [QUILL CPU v0](../../docs/quill_cpu_v0/README.md) at `e93f9abc`. Require the v0 program classes, direct composition, masks, support and ordered reductions in any claimed replacement. Compare like-for-like program behavior, including rejections, before speed. Expose needed scheduling, hard gates, data-dependent indexing, changing state and error amplification. Measure sequential nonlinear depth separately from total parallel work. Keep deterministic control separate from the errors of the numerical function being computed.

## Parked work

The [uncertainty transform](../../src/quill_v1/average.py), [independent quadrature check](average.py) and [measurements](../../results/quill_v1/status.md) are already preserved at `b740b8e4`. The transform changes the target to an expectation for a given bounded noise law. Revisit separately. The low-rank implementation in that commit is an optional optimization for compatible pair functions and additive contractions. It should never be a prerequisite for using QUILL gates.

## Paper check

- *QUILL: In-Weight Computation with MLPs*, §3.1, Eq. 4 gives a sample-based readout solve. Section 4.1, Eq. 10 and Theorem 4.1 treat compiling a supplied bounded circuit. Independent gates can run in parallel. Nonlinear depth follows the dependencies of the circuit, and local accuracy needs to account for error amplification. Sections 4.2–4.3 extend the examples beyond multiplication.
- *QI–Radon construction*, §4.1 and §4.8, Corollary 4.1, describe an explicit complex-shift tanh readout with halo corrections. No least-squares readout is required there. Its rates depend on regularity, dimension, bounded domains and numerical accuracy. The repository's finite-ball polynomial projection plus scalar QI path is a particular implementation. The separate v0 compact profile refit is optional.
- The v1 direct-fit comparison tested a restricted final approximation family. It cannot decide the value of reusable QUILL circuit primitives. Useful comparisons must keep the global circuit, supported domain, numerical tolerance and programming interface fixed while varying the local implementation.

## Shared elimination diagnostic

A single fixed computation computes a solve and determinant from a matrix A with two right-hand sides B. The lower-right block after eliminating A from the block matrix [[A, B], [−I, 0]] is A⁻¹B. For an absorbing Markov chain let Q be transient transitions and B the probabilities of going directly to the two exits. Supplying A = I − Q yields eventual absorption probabilities by the same computation. Forming I − Q is affine input preparation.

The uncompressed two-variable QI network approximates S(t,u) = t²/(1 + 0.2u). Use u = (p − 0.85)/0.17 for pivot p. The difference between S((a+b)/2,u) and S((a−b)/2,u), divided by 0.85, approximates ab/p. The remaining update is an affine subtraction. For products of pivots, the same gate with p = 1 acts as a multiplier. The initial normalization (p−1)/0.2 let a test coordinate reach 1.1167, so I rejected that trial. The revised normalization kept the same 32 cases inside the input box, with observed peak absolute coordinates 0.994741 and 0.882353.

For a fixed eight-pivot schedule, the exported graph contains 11 tanh calls, 22 linear calls, fixed slices, stacking, broadcasting, affine arithmetic and constants. The 15,301 scalar parameters of the local network are shared across all invocations. The eight sequential pivots update every remaining entry in parallel. Three balanced product stages form the determinant. Reference solves and determinant calls are outside the graph.

| Seeded FP64 sample | Cases | Max absolute solve error | Max absolute determinant error |
|---|---:|---:|---:|
| 8 × 8 near-diagonal systems | 16 | 8.55e−15 | 5.94e−15 |
| Eight transient vertices and two exits | 16 | 1.94e−14 | 7.33e−15 |

The graph outputs also agreed to within 1e−12 with a separate 40-update path sum. There is no pivoting, general range guarantee, performance claim or new program selector in this probe. It is a shared fixed circuit. It does not implement general GraphBLAS or replace v0. It does not show that QUILL is the only way to implement the gate.

### Reproducible probe

Run from the repository root in the QUILL environment. This is diagnostic code only.

```python
"""One fixed eight-pivot circuit, using a single uncompressed QUILL gate."""

from collections import Counter
import torch
from torch import nn
from src.quill_ops.compiler import build
from src.quill_ops.examples import laws

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


class Eliminate(nn.Module):
    def __init__(self, n=8):
        super().__init__()
        if n < 1 or n & (n - 1):
            raise ValueError("Use a power of two in this diagnostic")
        self.n = n
        self.register_buffer("eye", torch.eye(n))
        bank, info = build({"schur": laws()["schur"]}, tolerance=1e-10)
        # Materialize the ordinary two-input MLP once, with no fit/compression.
        first = bank.directions.repeat_interleave(len(bank.shifts), dim=0)
        offsets = bank.shifts.repeat(len(bank.directions))
        self.gate = nn.Sequential(
            nn.Linear(2, len(first)), nn.Tanh(), nn.Linear(len(first), 1)
        )
        with torch.no_grad():
            self.gate[0].weight.copy_(first)
            self.gate[0].bias.copy_(offsets)
            self.gate[2].weight.copy_(bank.readout.T)
            self.gate[2].bias.copy_(bank.bias)
        self.requires_grad_(False)

    def quotient(self, a, b, p):
        u = torch.stack((a + b, a - b), -1) * 0.5
        v = ((p - 0.85) * (1 / 0.17)).unsqueeze(-1).expand_as(u)
        values = self.gate(torch.stack([u, v], -1)).squeeze(-1)
        return (values[..., 0] - values[..., 1]) * (1 / 0.85)

    def forward(self, A, B):
        # The Schur complement of A in [[A,B],[-I,0]] equals inv(A) B.
        bottom = torch.cat((-self.eye.expand_as(A), torch.zeros_like(B)), -1)
        z = torch.cat((torch.cat((A, B), -1), bottom), 1)
        pivots = []
        for _ in range(self.n):
            p = z[:, :1, :1]
            pivots.append(p.flatten(1))
            update = self.quotient(z[:, 1:, :1], z[:, :1, 1:], p)
            z = z[:, 1:, 1:] - update
        x = torch.cat(pivots, 1)
        for _ in range(self.n.bit_length() - 1):
            left, right = x[:, ::2], x[:, 1::2]
            x = self.quotient(left, right, torch.ones_like(left))
        return z, x[:, 0]


def main():
    n = 8
    gen = torch.Generator().manual_seed(20261218)

    def rand(*dims):
        return torch.rand(*dims, generator=gen)

    net = Eliminate(n).eval()
    exported = torch.export.export(net, (torch.eye(n)[None], torch.zeros(1, n, 2)))
    ops = [x for x in exported.graph.nodes if x.op == "call_function"]
    print("ops", Counter(str(x.target) for x in ops))
    assert not any(
        any(
            b in str(x.target)
            for b in (
                "linalg",
                "div.",
                "reciprocal",
                "cond",
                "while_loop",
                "gather",
                "nonzero",
            )
        )
        for x in ops
    )
    assert all(
        type(x.args[1]) in (float, int) for x in ops if "aten.mul." in str(x.target)
    )
    print("parameters", sum(p.numel() for p in net.parameters()))
    maxima = []
    x_max, p_max = [], []

    def log_input(module, args):
        maxima.append(float(args[0].abs().max()))
        x_max.append(float(args[0][..., 0].abs().max()))
        p_max.append(float(args[0][..., 1].abs().max()))

    net.gate.register_forward_pre_hook(log_input)
    run = exported.module()
    for name in ("matrix", "graph"):
        worst = [0.0, 0.0, 0.0, 0.0]
        for j in range(16):
            if name == "matrix":
                A = 0.91 * torch.eye(n) + (0.1 * rand(n, n) - 0.05) / n
                B = 0.6 * rand(n, 2) - 0.3
            else:
                # Two absorbing states. The transient submatrix has row mass .3.
                Q = rand(n, n) * (rand(n, n) > 0.55) + 0.05 * torch.eye(n)
                Q = 0.3 * Q / Q.sum(1, keepdim=True)
                B = rand(n, 2)
                B = 0.7 * B / B.sum(1, keepdim=True)
                A = torch.eye(n) - Q
            x, det = run(A[None], B[None])
            y, det_check = net(A[None], B[None])
            assert torch.equal(x, y) and torch.equal(det, det_check)
            sol = torch.linalg.solve(A, B)
            if name == "graph":
                paths = B
                for _ in range(40):
                    paths = B + Q @ paths
                assert (x - paths).abs().max() < 1e-12
            exact = torch.linalg.det(A)
            errs = [
                (x - sol).abs().max(),
                (det - exact).abs().max(),
                (A @ x[0] - B).abs().max(),
                (x.sum(-1) - 1).abs().max() if name == "graph" else 0.0,
            ]
            worst = [max(a, float(b)) for a, b in zip(worst, errs)]
        print(name, "max solve,det,residual,graph row-sum", worst)
        assert max(worst) < 1e-9
    print("peak coordinates", max(x_max), max(p_max))
    assert max(maxima) <= 1.0


if __name__ == "__main__":
    main()
```
