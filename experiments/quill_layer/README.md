# Reproduce the programmable layer experiments

[Architecture and program definitions](../../src/quill_layer/README.md) · [Results and limitations](../../results/quill_layer/status.md)

The default checkpoint contains all 28 program keys and coefficients. It has one interface for mixed batches. To load it without fitting any numerical laws, use the following example from the repository root.

```python
from pathlib import Path
import torch
from experiments.quill_layer.verify import reload_model

model = reload_model(Path("results/quill_layer/layer.pt"))
names = ["matmul", "solve", "two_hop", "min_plus"]
cue = model.keys[[model.names.index(name) for name in names]]
a = torch.tensor([[0.8, 0.1], [0.2, 0.9]], dtype=torch.float64).expand(4, -1, -1)
b = torch.tensor([[0.3, 0.2], [0.1, 0.4]], dtype=torch.float64).expand(4, -1, -1)
value, support, ok = model(cue, a, b)
assert ok.all() and support.all()
torch.testing.assert_close(value[0], a[0] @ b[0])
torch.testing.assert_close(value[1], torch.linalg.solve(a[1], b[1]))
```

The four examples have identical data. The model sees only batch tensors. The mapping from names to keys happens when the caller encodes the request. Optional additional tensors represent A support, B support and a final output mask in that order. The fixed export loads with `torch.export.load("results/quill_layer/layer4.pt2").module()`. Its interface requires all six FP64 inputs, with 28 cues of length 64 and five batches of 4 × 4 matrices.

## Run

Use the repository's QUILL environment. Each command writes only under `results/quill_layer/` or a temporary test directory. The timing comparison uses the existing [v0](../../docs/quill_cpu_v0/README.md), [v1](../quill_cpu/README.md) and optional local GELU LU assets. A C++17 compiler builds the older fused baseline in a temporary directory. The new layer runs with PyTorch alone after export.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
~/venv/quill-radon/bin/python -m experiments.quill_layer.verify
~/venv/quill-radon/bin/python -m experiments.quill_layer.benchmark
~/venv/quill-radon/bin/python -m experiments.quill_layer.primitives
~/venv/quill-radon/bin/python -m experiments.quill_layer.temporal
~/venv/quill-radon/bin/python -m experiments.quill_layer.kernel_system
~/venv/quill-radon/bin/python -m pytest -q tests/test_quill_layer*.py
```

- [Cases](cases.py) builds fresh matrices. The answer uses direct formulas, dense linear algebra, Dijkstra, or threshold reachability. A sparse zero-cost edge stays present in the SciPy graph. The Boolean product cases use binary data. Graph inputs carry explicit reflexive seeds for v0 compatibility. Pair arguments scale with 1/√n to keep finite exponential domains usable. The Jensen–Shannon examples use centered rows and columns and compare the unnormalized output to n times the divergence.
- [Verification](verify.py) writes the size-independent state and a fixed capture. It tests fresh numerical inputs, noisy cues, support and masks, offline extension, ablations and counterexamples. The square and reciprocal tests alter copies. All-column equivalence evaluates every installed output and then masks channels using the exact selection bits.
- [Audit](audit.py) follows the input dependencies of the captured graph. It permits cue normalization, constant-weight projections, explicit cue-conditioned coefficients, affine wiring, thresholding and pointwise gates. It rejects an unknown operation, a product of two operand-dependent activations, or division involving operands. The operator counts describe this concrete shape. Eager counts use dispatcher instrumentation on separate calls outside timing. Projection multiply-accumulates count matrix and matrix-vector products, excluding scalar multiplications, nonlinearities and comparisons.
- [Benchmark](benchmark.py) verifies the v0 artifact checksum, builds matched inputs once and tests each implementation against a common independent answer. The stored and traced baselines receive packed frames. Prior tracing warnings concern fixed batch and size specialization. A fresh circuit is traced for each such shape. No result from a baseline serves as a model input.
- The older GELU LU checkpoints `results/quill_lu/affine_8.pt` and `results/quill_lu/affine_64.pt` are optional local assets. With either file missing, the corresponding benchmark row marks `affine_lu` as skipped and continues with the other comparisons.
- [Primitive study](primitives.py) compares raw QI, compact QI and direct-fit controls, and installs a genuinely two-dimensional correlated path probability. Its separate export includes the expanded law bank. The default 28-program timings exclude that extra law.
- [Temporal composition](temporal.py) uses the checkpoint from verification. It checks five recurrent laws together under noisy cues, then compares four original v0 stress fixtures and a dense distance sweep with the frozen routed implementation. The new layer returns one state column per input column. V0 broadcasts that state over n identical columns and the check covers all copies. The timing includes this layout difference. The report is `temporal.json`.
- [Kernel system](kernel_system.py) reuses the checkpoint for kernel construction, regularized solves and prediction. It checks synthetic examples and includes Airfoil examples when `data/airfoil/airfoil_self_noise.dat` is present locally. The report is `kernel_system.json`.
