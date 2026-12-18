# Earlier QUILL CPU v1 experiments

The current [QUILL CPU implementation](../quill_cpu/README.md) extends the frozen v0 catalog and compiles its graph and matrix programs. This directory keeps the earlier experiments for comparison.

**Start with the [research direction and shared elimination probe](DIRECTION.md).** The experiments below describe a restricted optimization. The goal remains a capability-preserving programmable graph and matrix processor built from shared QUILL primitives. Uncertainty averaging is parked for later.

This branch targets four things. Compile useful low-dimensional programs into weights, use a fixed gated MLP for inference, recover a discrete program under control noise, and reduce both storage and latency. The [results](../../results/quill_v1/status.md) distinguish the numerical tests from what remains open.

## 1. What the programs do

The [example library](programs.py) has eight scalar outputs. Indices 0–5 use a logit distributed as Z = 2x + (0.625 + 0.375y) ε for standard normal ε, with x and y in [−1,1]. Let p = sigmoid(Z) and H be binary entropy in nats. The six outputs are E[p], Var[p], H(E[p]), E[H(p)], H(E[p]) − E[H(p)] and E[−log p]. The fifth is the expected information a binary outcome conveys about Z. Numerical integration runs at construction and validation time only.

Outputs 6–7 give the angle and angular velocity of an undamped pendulum starting at (0.45x, 0.45y) after three time units. The complete evolution replaces six consecutive v0 half-time updates. The input is normalized before the call.

The [compiler](../../src/quill_v1/compiler.py) uses the v0 QUILL/QI–Radon construction to produce an ordinary two-linear-layer tanh network. A target must also be defined on the enclosing disk of radius √2. The compiler checks sampled error before and after compression. Each check can reject unsupported programs.

**A distinct use of the QUILL geometry.** [Disk averaging](../../src/quill_v1/average.py) changes a compiled bank to compute E[f(x+U)] when U is uniform on a disk of radius r. The center must lie in the box [−1+r,1−r]². Every direction has equal norm and uses the same shifts. The scalar projection of U along any unit vector has the distribution of r times a variable with density 2√(1−z²)/π on [−1,1]. One quadrature and least-squares fit on the shared one-dimensional basis therefore updates every direction and output. The first layer stays fixed. This uses no new oracle calls. It changes the target to an expectation. It does not recover unobserved clean data.

## 2. Where the program lives

The [gated layer](../../src/quill_v1/contraction.py) uses a common feature vector φ(t) containing a constant and 23 shifted tanh values in the accurate configuration. Each program p stores two 8 × 24 matrices L and R. Its value is the dot product of Lφ(x) and Rφ(y). Addition of a program stores new coefficients and a key. No instruction decoder, stack of register updates or program counter runs at inference time.

Offline we sample a frozen QUILL bank on a Chebyshev grid, solve for its coefficient tables using a joint singular-value cutoff, then factor each table to low rank in the sampled function space. Rank and width govern the supported accuracy. These are approximate transformations. The exact same architecture can be fitted directly from grid samples, which is an important control.

Two static evaluation orders are available. SelectedPrograms evaluates the whole bank and then gates its outputs. AddressedBank first projects the gate into the coefficient matrices, then reuses those matrices across items. Every code row participates in dense arithmetic, even though only one has a nonzero gate. The selection cost scales with program count.

For C[i,j] = sum over k of f(A[i,k],B[k,j]), flatten k and the feature index together. With A of shape M × K, B of shape K × N and rank r, the final multiplication is (M × Kr) by (Kr × N). There are two batched projections followed by one batched matrix multiplication. The number of nonlinear feature evaluations scales as MK + KN instead of MKN. Dense arithmetic still includes an O(MKNr) term. This works because the reduction is addition. A nonlinear ordered fold, graph traversal to convergence or arbitrary register program still needs other machinery.

## 3. Robust controls

[CapReader](../../src/quill_v1/layers.py) normalizes the cue, multiplies it by a fixed matrix of unit key directions and thresholds the scores. Cues shorter than 0.25 are rejected. The result is exactly one active program or an explicit abstention. A hard threshold is discrete. The remaining pair computation is differentiable. Numeric operands are independent of the cue. A nonfinite or out-of-range operand vetoes its entire request, with zero payload and false status.

For maximum pairwise key inner product ρ, choose τ with 2τ² > 1+ρ. Two different keys cannot both score at least τ, since their sum has norm at most √(2+2ρ). A query within distance e < 1 of its unit key has cosine at least √(1−e²) with that key by tangency. Thus recovery is guaranteed in real arithmetic for e < min(0.75, √(1−τ²)). Use slack near the boundary in finite precision. With 64 orthogonal keys and τ = 0.8 the radius is 0.6. For the 256-key experiment with τ = 0.9 it is about 0.436. Larger errors can cross into another valid region. These guarantees require engineered addresses and say nothing about recognizing intent in text.

[Garcia et al., MLPs are Hebbians](https://arxiv.org/pdf/2607.10034), Appendix B.2, motivates the [comparison](../../src/quill_v1/memory.py). For feature matrix Φ with one row per key and code matrix Y, the basic readout is proportional to YᵀΦ. Full ridge whitening gives Yᵀ(ΦΦᵀ + λI)⁻¹Φ using the dual convention. Tests use one-hot outputs, normalized cues, a Gaussian bilinear sketch of width 512 and dual λ = 10⁻⁴. The bilinear map is even under sign reversal. We test adding a linear feature path separately. QUILL's directional ridge functions are functions of a scalar projection. Ridge regression refers to regularizing a solve. Both constructions use a feature map and a linear readout, but their features and objectives differ.

## 4. Install and run

From the repository root, the following example adds a ninth program and uses it with a noisy cue. Inputs have shape [batch, items, 2] and the cue has shape [batch, key dimension]. Program names are caller metadata. Preserve their order when storing the checkpoint.

```python
import torch
from experiments.quill_v1 import LABELS
from experiments.quill_v1.programs import targets, flow
from src.quill_v1.library import Library

compiler = Library()
model = compiler.build(targets, LABELS)
model = compiler.append(model, lambda p: flow(p, drag=.3)[:, 0], "damped_angle")
cue = model.reader.weights[-1:] + .01
points = torch.tensor([[[.2, -.3], [.1, .7]]], dtype=torch.float64)
value, accepted = model(cue, points)
assert accepted.all()
matrix, accepted = model.contract(cue, points, points.transpose(1, 2))
assert accepted.all()
```

Use FP32 cues with the default library. Raw factor methods are internal and assume one-hot gates. The public model enforces that precondition. Incompatible geometries, overlapping code regions and failed accuracy checks require another compilation configuration.

## Reproduction

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_quill_v1.py
for module in noise payload average bench gated scale ablate
do
    python -m experiments.quill_v1."$module" || exit 1
done
```

The scripts write local files in `results/quill_v1/`. Run bench, gated and scale in that order. These three support `--device cuda` for a future GPU run. CPU observations are the only measurements reported here. The v0 files are read-only inputs.
