# Shared QUILL operators

One frozen tanh layer evaluates a family of nonlinear maps. A cue selects a readout using ReLUs. The same layer operates on a single vector, every graph edge, every term in a generalized matrix product, or every trailing entry of a matrix factorization. A separate four-input export demonstrates an unrestricted local pivot signature.

[Implementation](../../src/quill_ops/) · [Isolated PyTorch demo](demo.py) · [Measurements](../../results/quill_ops/report.md) · [Tests](../../tests/test_quill_ops.py)

## What lives in the network

The [offline compiler](../../src/quill_ops/compiler.py) calls the repository's [finite-ball QI–Radon compiler](../expJ12_adaptive_polynomial_qi/compiler.py). In the two-input example it takes 651 source locations on a disk of radius √2 enclosing the input square. It projects all outputs into degree bands through degree 24. Boundary coefficients and Gegenbauer polynomials define one scalar profile per direction and output. The endpoint-corrected tanh encoder turns these profiles into ordinary weights. The orientation grid, slopes and centers are independent of the target laws.

The [bank](../../src/quill_ops/bank.py) computes

    y_r(z) = b_r + sum_{d,j} W[d,j,r] tanh(v_d · z + s_j).

There are 25 directions, 153 shifts and 16 output columns. This is one 3,825-unit hidden layer with 61,200 readout coefficients. Every column shares the same hidden features. A dense implementation could repeat each v_d along the shift axis. The saved implementation projects once per direction and broadcasts. Small fixed blocks cap hidden workspace. The full bank evaluates every column even when the caller only uses one.

Each key is an orthogonal signed direction. The selector scores the query, sharpens the winning score and reads the chosen bounded scalar with two ReLUs. No packed command integers or instruction interpreter are needed. For a matched scalar slot, the active gate passes the signed field and all other contributions are zero. A small perturbation of a key is allowed, but this selector is not a general detector for unfamiliar hidden states. An empty choice gives a zero field. Only the residual wrapper promises an unchanged residual on a silent query.

## Entry points

The [PyTorch snapshot](../../results/quill_ops/engine.pt) takes FP64 tensors. The separate [pivot snapshot](../../results/quill_ops/pivot4.pt) has its own geometry. Both run with just PyTorch. The larger file stores a single pair bank, including the weights for all time maps.

```python
import torch
net = torch.jit.load("results/quill_ops/engine.pt")
keys = net.pair.bank.keys
x = torch.tensor([[.7, -.1]], dtype=torch.double)
h = x @ net.reader + keys[[8, 10, 12, 14]] @ net.query
print((net(h) - h) @ net.writer.T)
```

- `net(h)` selects a two-output time map from a synthetic 32-coordinate residual. Use keys 8, 10, 12 or 14. The other keys leave the residual unchanged on valid inputs.
- `net.flow(x, queries)` accepts an N×2 tensor and one shared query or one per row. `net.evolve(x, program)` consumes successive cue rows. `net.ring(x, program)` adds an affine neighbor update before and after each time map. The installed spring kick is 0.0125, designed for a forward step of 0.5 with spring coefficient 0.05.
- `net.pair(z, queries)` returns one scalar per input pair. `net.pair.bank.all_values(z)` returns all 16 readouts together.
- `net.pair.contract(A, B, cue, reduction)` combines A[i,k] and B[k,j] with the selected nonlinear law and reduces over k by sum, min or max. `net.pair.chain(A, X, cues)` repeats mean contractions with different functions on each pass. Its work is proportional to the number of local evaluations, including for zero entries.
- `net.pair.messages(edge, present, source, cue)` sums signed messages with explicit binary edge support. The separate [GraphFlow wrapper](../../src/quill_ops/layers.py) represents fixed sparse incidence by gather and sum, operating on node differences and edge attributes. Its graph is fixed at construction. Its edge data, node states and sequence of functions vary at runtime.
- `net.pair.lu(A, keys[1:2])` uses fixed-order LU on suitably scaled inputs. `net.pair.pivot(X, a, b, p, keys[1:2])` performs one Schur update. The law z²/(1+0.2t) at t=5(p−1) is evaluated on (a+b)/2 and (a−b)/2. Subtracting the two results gives ab/p. The extra constant column b=1 produces the multipliers. Other keys generally do not implement LU.
- `four.sweep(X, cues)` on the other export applies the selected F(x,a,b,p) simultaneously to each cell, its pivot column and row entries and the pivot. It consumes one cue per pivot. That export contains two bounded polynomial examples. The underresolved rational four-input approximation is excluded.

The caller selects the structural method. Inside it, data and query directions are activations. Loop lengths depend on tensor shapes. Graph index movement, broadcasts, tiling and reduction are explicit framework operations. The nonlinear functions are stored in the network. No sine, nonlinear solver, tensor-by-tensor product of operands or task callback is needed in the local MLP. The residual bindings are constructed, with no pretrained host.

### Installed pair functions

| Key | Function |
|---|---|
| 0 | Product |
| 1 | Square over an affine pivot |
| 2, 3 | Nonlinear diffusion and phase messages |
| 4, 5 | Anisotropic Gaussian and oscillatory kernel |
| 6 | Log survival contribution |
| 7 | Nonlinear flux |
| 8–9 | Pendulum at t=0.5 |
| 10–11 | Damped pendulum at t=0.5 |
| 12–13 | Pendulum at t=−0.5 |
| 14–15 | Pendulum at t=1 |

Exact definitions are in [examples.py](../../src/quill_ops/examples.py) and [dynamics.py](../../src/quill_ops/dynamics.py). Each pendulum pair stores angle and velocity. Its first key selects both columns in the flow interface. The scalar interface addresses columns individually.

### Install a different law

```python
import numpy as np
from src.quill_ops import build, install, Geometry
g = Geometry(dimension=2, degree=24)
bank, audit = build({"energy": lambda z: (z*z).sum(1)}, g, slots=4, tolerance=1e-10)
install(bank, 1, lambda z: np.sin(z[:, 0] + .3*z[:, 1]**2), g, tolerance=1e-10)
```

Installation changes a readout column, bias and occupancy before export. It uses the same directions, centers and keys. Re-export and rebuild any fused snapshot after installing. To request a harder function, increase polynomial degree and validate on independent points. Increase scalar grid resolution separately if the encoding dominates. The compiler rejects a failed requested tolerance on its diagnostic points. Those points cannot certify a uniform error. Inputs and intermediate coordinates must stay within [−1,1] per dimension, with scalar outputs below the selector bound. Callables must be defined on the entire enclosing ball. LU additionally requires pivots in [0.8,1.2] and normalized operands in range. No automatic pivoting, rescaling or numerical validity flag is implemented.

## Kernel and reproduction

The [C++ kernel](../../src/quill_ops/fused.cpp) evaluates the same weights in tiles of 16 points. It reuses exp(2u) across all centers using tanh(u+v) = (exp(2u)−exp(−2v))/(exp(2u)+exp(−2v)). It accumulates the readout inside the kernel without allocating the full hidden tensor. The [Python binding](../../src/quill_ops/fused.py) compiles it in a temporary directory and can stream sums over a matrix contraction. It takes a snapshot of the bank. It does not fuse the whole residual wrapper. The optional [Triton version](../../src/quill_ops/triton_pairs.py) implements the 16-channel bank on CUDA. It includes an agreement check before its benchmark. GPU execution was unavailable here.

Run in the repository root using the existing quill-radon environment. The first command regenerates both exports and the main JSON log. The final CUDA command requires a compatible Triton installation and NVIDIA GPU.

```sh
py=~/venv/quill-radon/bin/python
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m experiments.quill_ops.run
"$py" -I experiments/quill_ops/independent.py
"$py" -I experiments/quill_ops/demo.py
"$py" -m pytest -q tests/test_quill_ops.py
"$py" -m src.quill_ops.triton_pairs
```
