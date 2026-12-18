# QUILL pivot layer

One checkpoint maps a batch of noisy cues and two matrices per example to values, structural support and a status bit. The default call accepts a mixture of all installed programs. The computation is a fixed number of applications of one row–column update, with weights shared across positions and steps.

```python
import torch
from src.quill_layer import build_layer

layer = build_layer()
names = ["matmul", "solve", "apsp", "two_hop"]
cue = layer.keys[[layer.names.index(name) for name in names]]
a = torch.tensor([[0.8, 0.1], [0.2, 0.9]], dtype=torch.float64).repeat(4, 1, 1)
b = torch.tensor([[0.1, 0.2], [0.3, 0.1]], dtype=torch.float64).repeat(4, 1, 1)
value, support, ok = layer(cue, a, b)
assert ok.all()
```

## Input contract

- `layer(cue, a, b, a_support=None, b_support=None, mask=None)` accepts FP64 tensors of shapes `[batch,64]`, `[batch,n,n]` and `[batch,n,r]`. All three dimensions must be positive. Each present operand must be finite in [−1,1], including unused entries of B. Provide dummy zeros for an unused operand.
- Omit support for a dense operand. Otherwise supply a matching Boolean tensor or numbers within 0.25 of zero or one. Absent entries are ignored. A stored zero is present. The optional output mask matches B and uses the same bit convention. It restricts the final write, leaving all intermediate dependencies intact.
- Outputs have shape `[batch,n,r]` with Boolean support and `ok[batch]`. Rejection clears every value and support bit of that example. Input shape and dtype errors raise. Intermediate coordinates have a 1e−10 allowance at the QUILL box boundary before clipping.
- Program names are construction metadata. Key generation and installation use signed Walsh vectors and check separation. At inference a cue needs norm at least 0.25 and cosine at least 0.8 with one key. The default orthogonal keys have disjoint caps, and any Euclidean perturbation of length strictly below 0.6 around a unit key preserves selection in exact arithmetic. A large perturbation can select a different valid key. The caller supplies the address. No text encoder or input denoiser is included.

## One update

[Program installation](programs.py) sets the boundary matrices, pair law, ordered reduction and final readout. A linear map from the hard one-hot cue sets these gates once. The [forward pass](layer.py) holds a shrinking matrix Z = [M, C] with its support. At step k, remove the first column x. Let U be everything to its right. For a selected row y, update each entry in parallel by

\[
Z'_{ij} = U_{ij} \mathbin{\oplus} f(x_i,y_j).
\]

A term contributes only where both inputs are present. The first present term initializes an empty accumulator. The n steps discard all columns of M, leaving an n by r result. All boundary transforms, including transposition, identity insertion and forming a transition system, happen inside the network.

| Geometry | Initial state and row | Result |
| --- | --- | --- |
| Product | M = A, C empty. Use row k of B, padded on the left with absent entries. | The left block never changes. C folds pair terms in increasing k. |
| Closure | M = A, C = identity or terminal costs. Use row k of U. | Both blocks evolve. Installed idempotent laws propagate paths through the first k vertices. |
| Solve | M = system matrix, C = RHS/4. Use row k of U. | For pivot p, replace x at k by −1 and clear accumulator row k. The common update adds −xy/p, simultaneously normalizing row k and eliminating its column elsewhere. Multiply the resulting RHS by four. |

The [numerical bank](primitives.py) uses QUILL scalar profiles. The square profile applied at (x+y)/2 and (x−y)/2 gives a product by subtraction. This product is shared by ordinary contraction, the survival law, max-times closure and elimination. A reciprocal profile at 2(p−1) supplies 1/p. Feeding x/(2p) to the product and applying an affine −2 gives the Schur update. Summing a second pivot readout gives log determinant. Packed LU uses the unnormalized upper rows and the strict lower multipliers already encountered.

For numerical elimination only, five hard gates protect tiny row entries from cancellation in x ± y. For e in 64, 32, 16, 8, 4, if the current absolute entry is at most 2⁻ᵉ, scale it by 2ᵉ. Undo the selected powers after the pair law. Every threshold and affine map executes for all examples. The total gain is bounded by 2¹²⁴. Very small values can still round to zero inside a product, even for the one-dimensional system A = 0.75, B = 10⁻⁵⁶. Native sum, min, max, positivity and support gates are explicit tensor operations. Operand products and pivot reciprocals use neural profiles. Dense matrix multiplications in the readouts use fixed or cue-selected weights.

## Installed tasks and extension

- `matmul`, `transpose_matmul`, `gram`, `min_plus`, `max_plus`, `max_min`, `max_times`, `boolean`, `ordered_difference` and `row_max` use ordinary, generalized or ordered contractions. Boolean truth is positive value. Subtraction starts at the first present product. Row maxima repeat across output columns.
- `two_hop` applies 1−exp to a sum of log(1−0.2xy) for nonnegative factors. `product_cauchy`, `gaussian` and `exponential_dot` exponentiate sums of −log(1+0.16(x−y)²), −0.2(x−y)² and xy. `js` sums Jensen gaps of h(t) = (1+0.5t) log(1+0.5t), without division by n. Exponential inputs must lie in [−1,1].
- `apsp`, `widest`, `reachability` and `reliable` give reflexive shortest, bottleneck, structural and max-product path closures. Except for structural reachability they require nonnegative A. `terminal_kernel` computes exp(−minₖ(Dᵢₖ+Bₖⱼ)) for reflexive shortest distances D and nonnegative terminal costs. Unreachable entries stay absent. Any present final distance above one rejects the request.
- `solve`, `transpose_solve`, `inverse`, `lu` and `logdet` use the same elimination trace. `logdet` returns only entry [0,0]. The LU lower diagonal is implicitly one. LU and Gram require r = n. Identity RHS programs return the first r columns, with excess columns absent.
- `absorption` and `expected_time` use I−A with B or ones as RHS. Nonnegative A and B must jointly have unit row mass. `discounted` uses I−0.4A and B, requiring nonnegative stochastic A. Mass tolerance is 1e−12.

Add a program offline by supplying one coefficient row. A new numerical law can reuse existing scalar directions or install additional QI–Radon projections.

```python
from src.quill_layer import Program, build_layer
from src.quill_layer.primitives import build_banks, periodic_law

scalar, pair = build_banks()
extended = build_layer(
    extra=[Program("periodic_kernel", pair="periodic", finish="exp")],
    banks=(scalar, pair.append(periodic_law())),
)
```

Construction uses the repository's QI profiles with 153 shifts and, by default, a compact 32-shift refit. The sigmoid implementation absorbs the exact tanh-to-sigmoid change of variables into the affine weights. `build_banks(centers=None)` retains full profiles. `pair.append_radon(name, fn)` accepts a bounded smooth two-coordinate law defined on the enclosing radius-√2 disk. Its first use adds 25 directions for the entire bank. Validation is sampled. Callers must check the semantics and error accumulation of new compositions, especially closure laws.

## Execution choices and limits

The default graph executes n steps and visits n²r + n²(n−1)/2 candidate pairs per example, including inactive ones. With fixed profile width, inference retains quadratic state for r proportional to n. Support uses dense storage. Additional entry points take the same arguments and reuse the checkpoint. The caller chooses the schedule for the entire batch. An incompatible cue is rejected.

| Entry | Accepted rows and work saved |
| --- | --- |
| `layer.products` | External rows only. Tiled parallel evaluation removes the unused left block and sequential fold. Prefix counts preserve the first term's sign in subtraction. Floating-point reduction order can change. |
| `layer.pivots` | Internal rows using native pair operations or the neural product. Omits external padding and extra nonlinear pair profiles. |
| `layer.compact` | Mixed programs whose pair readout has zero weights on optional 2D directions. Skips those directions after a larger bank has been installed. |

There is no runtime instruction tape, arbitrary fold callback, dynamic routing or pivot search. Computed pivots must lie in [0.5,1.5]. An invertible system can fail these bounds or the intermediate domain checks. **Acceptance checks control and numerical domains only.** An ill-conditioned system can have a tiny residual and large solution error. Neither the input checks nor the dyadic scaling provide a conditioning certificate. See the [core tests](../../tests/test_quill_layer_core.py) and the [independent challenge cases](../../experiments/quill_layer/verify.py).

## Composing the same weights over a sequence

[Temporal](temporal.py) ties the contraction schedule across T observations. It adds no checkpoint tensors. A single noisy cue specifies every time step. Given the current state H, each step computes one message by `layer.products` and combines it with event E using gates and the checkpoint's square profile.

```python
from src.quill_layer.temporal import Temporal

sequence = Temporal(layer)
matrix = torch.eye(3, dtype=torch.float64).repeat(5, 1, 1)
initial = torch.full((5, 3, 1), 1 / 3, dtype=torch.float64)
events = torch.full((5, 4, 3, 1), 0.1, dtype=torch.float64)
final, support, ok = sequence(sequence.keys, matrix, initial, events)
assert ok.all()
```

Use **sequence.keys** for these requests. Each address is the negative of its parent contraction key. The existing reader receives the negated input. Ordinary layer keys and unsupported requests are rejected. All examples have the same T and dimensions. Supply A of shape [batch,n,n], initial H of shape [batch,n,r], dense events of shape [batch,T,n,r] and optional A and H support. Intermediate states consumed by another contraction must remain in [−1,1]. Rejection at any step clears the final result.

| Sequence address | Parent key | New state |
| --- | --- | --- |
| `forward` | `matmul` | HMM forward scores E ⊙ (AH) |
| `viterbi` | `max_times` | Eᵢⱼ maxₖ(Aᵢₖ Hₖⱼ), scores only |
| `affine` | `transpose_matmul` | AᵀH + E. For PageRank supply a row-stochastic transition scaled by the continuation probability, and teleportation mass as E. |
| `distances` | `min_plus` | min(Hᵢⱼ, minₖ(Aᵢₖ + Hₖⱼ)), merging support. E sets the number of steps and its values are ignored. |
| `exposure` | `two_hop` | 1 − (1−Eᵢⱼ) ∏ₖ (1−0.2 Aᵢₖ Hₖⱼ) under independent transmission and external events |

HMM and Viterbi require column-stochastic A and normalized initial columns, with tolerance 1e−12. These modes and exposure require nonnegative inputs and clamp propagated probabilities to [0,1]. Distances require nonnegative A and initial costs. All events must be finite in [−1,1]. The exposure model uses current scores as inputs to the next step. It does not track dependencies induced by common ancestors.

The [temporal comparison](../../experiments/quill_layer/temporal.py) uses the original four-observation HMM and Viterbi fixtures, six-step PageRank and fixed-point fixtures, plus dense n-step distance examples. In each case the reference and v0 output refer to the same finite horizon. Exposure implements a different recurrence from the old diffusing exposure program. The five modes require the sequence wrapper and do not expand the default 28-row catalog.
