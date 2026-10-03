# Constant-rate training from scale-aware Xavier initialization

**Completed October 3, 2026.** All 162 runs completed 20,000 FP64 updates with
frozen centers and no nonfinite failures. At the prescribed scalar anchors,
unequal readout and slope rates substantially improved executed accuracy:
the best tested prescription beat the unscaled anchor in every
target/width/optimizer group. Increasing the slope factor from $h^{-1}$ to
$h^{-2}$ usually helped. Decreasing the uniform readout factor from $\sqrt h$
to $h$ hurt every matched comparison.

Adam's best final-window MSEs range from $1.83\times10^{-7}$ to
$1.18\times10^{-6}$. GD remains less accurate, although some learned feature
dictionaries support extremely accurate detached readout fits. This supports
studying relative rates and separating feature acquisition from readout
fitting. It does not establish that slower readouts are inherently helpful.
The evidence uses one initialization seed, a fixed rate matrix, and a finite
horizon; it neither identifies optimal rates nor tests the evolving-rate
hypothesis.

**Table 1. Notation and reported quantities.**

| Symbol or term | Meaning |
|---|---|
| $W,N,h$ | Total neurons including halos, core intervals, and spacing $h=2/N$ |
| $c_j,b,\gamma_j,t_j$ | Physical readout, output bias, signed slope, and frozen center |
| $\alpha_j$ | QUILL reference readout allowance with the existing halo corrections |
| $A_j,B,\eta_c,\eta_\gamma$ | Constant factors and scalar coefficients; physical update prefactors are $\eta_cA_j$ and $\eta_\gamma B$ |
| $\lambda_j=h\gamma_j$ | Relative bandwidth, used only as a diagnostic |
| Final-window MSE | Arithmetic mean of post-update training MSEs at updates 18,001–20,000; the ranking criterion |
| Executed endpoint MSE | MSE of the actual trained parameters at update 20,000 |
| Reference refit | Detached least-squares readout solve at fixed learned slopes, using the same construction reference metric in every arm |

## Experiment and physical rates

The network is

$$
q(x)=b+\sum_{j=1}^{W}c_j\tanh\!\bigl(\gamma_j(x-t_j)\bigr).
$$

Only $c_j,b,\gamma_j$ are trained. The complete matrix is three widths
$W\in\{256,512,1024\}$, three targets, two optimizers, and nine prescriptions,
all with seed 0. The corresponding interval counts are $N=225,467,961$.
Every run uses simultaneous full-batch updates on half-MSE at $16N+1$
uniform samples on $[-1,1]$, including endpoints.

The targets have continuous unit RMS on this interval:

$$
f_{\rm sine}(x)=\sqrt2\sin(2\pi x),\qquad
f_{\rm mixed}(x)=\frac{\sin(2\pi x)+0.1\sin(20\pi x)}{\sqrt{0.505}},
$$

$$
f_{\rm Runge}(x)=
\frac{1}{(1+25x^2)\sqrt{1/52+\arctan(5)/10}}.
$$

Every prescription, target, and optimizer at a width shares exactly the same
initial physical arrays. With independent standard-normal draws $z_j,\xi_j$
from NumPy's `default_rng(0)` and $s_W=\sqrt{2/(W+1)}$,

$$
c_{j,0}=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j),\qquad
\gamma_{j,0}=\frac53s_W|z_j|,\qquad b_0=0.
$$

Thus the readouts are Gaussian Xavier draws in construction-scaled
coordinates, while slopes start at the small physical Xavier scale. No
target values enter initialization. All centers, including halos, stay fixed;
slopes may change sign.

**Table 2. The nine prescribed constant factors. Row numbers are used in
Table 4; names match the figures and stored artifacts.**

| Row | Artifact name | $A_j$ | $B$ |
|---|---|---|---|
| 1 | `raw` | $1$ | $1$ |
| 2 | `sqrt_h_inv_h` | $\sqrt h$ | $h^{-1}$ |
| 3 | `h_inv_h` | $h$ | $h^{-1}$ |
| 4 | `sqrt_h_inv_h2` | $\sqrt h$ | $h^{-2}$ |
| 5 | `h_inv_h2` | $h$ | $h^{-2}$ |
| 6 | `sqrt_alpha_inv_h` | $\sqrt{\alpha_j}$ | $h^{-1}$ |
| 7 | `alpha_inv_h` | $\alpha_j$ | $h^{-1}$ |
| 8 | `sqrt_alpha_inv_h2` | $\sqrt{\alpha_j}$ | $h^{-2}$ |
| 9 | `alpha_inv_h2` | $\alpha_j$ | $h^{-2}$ |

The scalar anchors are $\eta_0=0.01$ for GD and $0.001$ for Adam.
Uniform prescriptions use $\eta_c=\eta_\gamma=\eta_0$. For
$A_j=\alpha_j^p$, set
$\eta_c=\eta_0(h/\alpha_{\rm ordinary})^p$ and
$\eta_\gamma=\eta_0$. This matches ordinary-neuron rates to the corresponding
uniform prescription, leaving halo allocation as the difference. The bias
always uses the ordinary-neuron readout rate.

**Table 3. Actual GD prefactors for the uniform prescriptions. Adam uses
one tenth of every entry. The raw arm uses 0.01 for both groups under GD
and 0.001 under Adam. These are constant throughout training.**

| $W$ | Readout/bias with $A=\sqrt h$ | Readout/bias with $A=h$ | Slope with $B=h^{-1}$ | Slope with $B=h^{-2}$ |
|---|---:|---:|---:|---:|
| 256 | $9.42809\times10^{-4}$ | $8.88889\times10^{-5}$ | 1.125 | 126.5625 |
| 512 | $6.54420\times10^{-4}$ | $4.28266\times10^{-5}$ | 2.335 | 545.2225 |
| 1024 | $4.56198\times10^{-4}$ | $2.08117\times10^{-5}$ | 4.805 | 2308.8025 |

GD uses physical gradients without momentum. Adam accumulates moments of
ordinary physical gradients with $(\beta_1,\beta_2)=(0.9,0.999)$ and physical
$\epsilon=10^{-8}$. The factors in Table 2 act after moment normalization.
The scalar coefficients and supplied factors stay constant while Adam's
moments evolve normally. There is no clipping or readout refit during
training. For fixed positive gradient factors, the before-Adam
placement cancels except for its epsilon effect, as derived in the
[technical note](../../../../docs/fixed_center_physical_training.md).
The evolving-factor placement comparison remains a separate experiment.

The training grid defines both the objective and final-window ranking. A
separate 32,768-point midpoint grid evaluates endpoint accuracy and detached
refits. No midpoint result selects a checkpoint. Winners below are selected
from nine prescriptions on this same seed; they are descriptive comparisons,
with no independent seed used to estimate selection performance.

## Executed accuracy and controlled comparisons

**Table 4. Lowest final-window MSE among the nine prescriptions in each
group. All values are MSE, not half-MSE or RMS error.**

| Target | $W$ | GD row | GD final-window MSE | Adam row | Adam final-window MSE |
|---|---:|---:|---:|---:|---:|
| Sine | 256 | 9 | $1.69565\times10^{-1}$ | 4 | $1.83195\times10^{-7}$ |
| Sine | 512 | 4 | $1.30362\times10^{-3}$ | 4 | $3.78116\times10^{-7}$ |
| Sine | 1024 | 4 | $2.87157\times10^{-5}$ | 8 | $1.18098\times10^{-6}$ |
| Mixed | 256 | 9 | $1.26510\times10^{-1}$ | 8 | $8.79528\times10^{-7}$ |
| Mixed | 512 | 8 | $9.52258\times10^{-3}$ | 4 | $4.36576\times10^{-7}$ |
| Mixed | 1024 | 4 | $7.89247\times10^{-3}$ | 4 | $1.14316\times10^{-6}$ |
| Runge | 256 | 8 | $1.57168\times10^{-2}$ | 4 | $1.99158\times10^{-7}$ |
| Runge | 512 | 8 | $1.07258\times10^{-3}$ | 4 | $4.38567\times10^{-7}$ |
| Runge | 1024 | 8 | $3.60442\times10^{-3}$ | 2 | $7.78762\times10^{-7}$ |

Relative to each group's raw anchor, the selected GD prescriptions improve
final-window MSE by factors of 5.0–29,539, and Adam by 63.8–24,427. The raw
anchor has one common rate and is not an independently optimized two-rate
baseline. A uniform prescription at a fixed width is exactly a pair of
physical learning rates.

The comparisons that isolate one change are more informative than the
winner list:

- At fixed $A=\sqrt h$, replacing $B=h^{-1}$ by $h^{-2}$ improves GD in
  all nine target/width cases and Adam in eight of nine.
- At fixed $A=h$, the same slope acceleration improves GD in all nine
  cases and Adam in seven of nine.
- At either fixed slope factor, replacing $A=\sqrt h$ by $h$ worsens
  every case for both optimizers: all 36 paired comparisons.

The last result limits the proposed two-timescale interpretation. In this
rate range, simply slowing readout fitting further is counterproductive.
The rate separation supplied by stronger slope updates is more consistently
useful. Reference-weighted halos sometimes improve the result, especially for
GD, but there is no universally best halo allocation. Accuracy also does not
improve monotonically with width.

<figure>
  <img src="xavier-20k-v1/figures/gd_convergence.png" alt="GD executed MSE histories for all nine prescriptions at three widths and three targets">
  <figcaption><strong>Figure 1.</strong> GD executed training MSE, averaged in non-overlapping 1,000-update windows. Rows show targets and columns show widths. The full histories reveal slow progress and plateaus that a single endpoint would conceal. Curve names correspond to Table 2; vertical scales vary by panel.</figcaption>
</figure>

<figure>
  <img src="xavier-20k-v1/figures/adam_convergence.png" alt="Adam executed MSE histories for all nine prescriptions at three widths and three targets">
  <figcaption><strong>Figure 2.</strong> Adam under the same protocol and plotting convention. Several accelerated-slope prescriptions reach much smaller errors than the raw anchor. The final-window scores retain intermittent error excursions; they are not best-checkpoint errors.</figcaption>
</figure>

The distinction between window and endpoint matters. For Adam on sine at
$W=256$, row 4 has final-window MSE $1.83\times10^{-7}$ but endpoint midpoint
MSE $1.89\times10^{-6}$. For Adam on Runge at $W=1024$, row 2 has window MSE
$7.79\times10^{-7}$ and endpoint midpoint MSE $6.28\times10^{-9}$.
Neither endpoint changes the ranking rule. The best Adam window scores
correspond to RMS errors of approximately $4.3\times10^{-4}$ to
$1.1\times10^{-3}$, well above FP64 rounding accuracy.

## Acquired features and the remaining readout error

At fixed initial or final slopes, the analysis solves for readouts and bias
using an SVD of the training feature matrix weighted by the common
$D_{\rm ref}=\operatorname{diag}(\sqrt{\alpha_b},\sqrt{\alpha_1},\ldots,\sqrt{\alpha_W})$.
Singular values below a relative cutoff are discarded.
The primary cutoff is $10^{-12}$, with final fits repeated at $10^{-10}$ and
$10^{-14}$. These coefficients never enter training. They measure what the
current dictionary can represent under that numerical solve.

<figure>
  <img src="xavier-20k-v1/figures/executed_vs_refit.png" alt="Final executed midpoint MSE versus detached refit midpoint MSE for all 162 cases">
  <figcaption><strong>Figure 3.</strong> Actual endpoint errors compared with detached reference-refit errors at relative SVD cutoff 10<sup>−12</sup>. Each point is one completed run. Many dictionaries allow much better fits than their trained readouts achieve; individual small refit errors require the cutoff and coefficient-norm checks below.</figcaption>
</figure>

For **GD on sine at $W=1024$, row 4**, endpoint midpoint MSE is
$2.61\times10^{-5}$, whereas the reference refit gives
$7.78\times10^{-24}$ with physical coefficient norm 0.872 and retained
rank 165. The initial dictionary's refit error was
$2.49\times10^{-3}$. Across final cutoffs $10^{-10}$ to $10^{-14}$, refit
MSE ranges from $7.10\times10^{-20}$ to $7.82\times10^{-27}$, with coefficient
norms 0.751–0.997. The precise digits depend on truncation, but the large
gap is stable: GD has acquired useful features while its live readouts
remain far from the available fit.

For **Adam on Runge at $W=1024$, row 2**, the executed endpoint midpoint
MSE is $6.28\times10^{-9}$ and the primary refit MSE is
$3.96\times10^{-26}$ with coefficient norm 0.145. The cutoff sensitivity
range is $2.74\times10^{-21}$ to $9.40\times10^{-29}$, with norms
0.141–0.147. This demonstrates a similar fitting gap even in an accurate
Adam run; the best window score here uses $h^{-1}$ slope scaling.

Other cases are more sensitive. For **GD on mixed at $W=512$, row 8**,
the primary refit MSE is $1.07\times10^{-5}$, but its physical coefficient
norm is $3.68\times10^7$. Moving the cutoff from $10^{-10}$ to $10^{-14}$
changes MSE from $3.55\times10^{-5}$ to $4.92\times10^{-7}$ and coefficient
norm from $9.48\times10^5$ to $9.14\times10^8$. Such results are evidence of
conditioning sensitivity, not unconditional high-precision certificates.
The per-group `analysis.json` files retain all three cutoffs.

<figure>
  <img src="xavier-20k-v1/figures/gd_bandwidth.png" alt="Median absolute relative bandwidth during each GD run">
  <figcaption><strong>Figure 4.</strong> GD median absolute relative bandwidth, sampled every 200 updates. A small median does not preclude useful acquired features: the W=1024 sine example above ends at median |hγ| = 0.0166.</figcaption>
</figure>

<figure>
  <img src="xavier-20k-v1/figures/adam_bandwidth.png" alt="Median absolute relative bandwidth during each Adam run">
  <figcaption><strong>Figure 5.</strong> The same diagnostic for Adam. Larger bandwidth by itself does not establish a better approximation; it must be read together with executed and refitted errors.</figcaption>
</figure>

## Verification, provenance, and scope of the conclusion

The [execution audit](execution_audit.json) confirms 162 complete histories,
20,000 updates per case, identical initial arrays within each width, no
nonfinite failures, and exact agreement between exported traces and saved
checkpoint histories. Re-evaluating final training errors in NumPy agrees
with recorded JAX errors to a maximum absolute discrepancy of
$3.33\times10^{-16}$. Across all runs, endpoint midpoint MSE divided by
training MSE ranges from 0.9590 to 1.0003. This supports agreement on the
evaluation grid; it does not replace a study that retrains on finer grids.

Numerical and runner checks pass: **128 passed, 5 skipped** across
`tests/test_expD06*.py`. The new focused tests cover physical gradients,
independent Adam recurrence, exact rate matching, initialization, batched
updates, restart equivalence, failure accounting, scoring, and detached
refits. The test output is retained in [pytest.log](pytest.log).

The runs used NVIDIA H100 80GB HBM3 devices, Python 3.12.10, JAX/JAXlib
0.11.1, NumPy 2.5.1, SciPy 1.18.0, and Optax 0.2.8. The explicit Adam
recurrence is implemented in the sweep kernel. Eighteen groups batched nine
prescriptions each, with at most two Modal workers. Summed synchronized
training and compilation time was **395.44 seconds (6.59 GPU-minutes)**;
this excludes container startup, artifact I/O, and detached CPU analysis,
and is not total billed time.

The numerical source was launched from commit `92ce6a07`; subsequent changes
preserve timing metadata on reopening completed runs and make monitoring
artifact writes atomic. The combined SHA-256 of `core.py` and `lr_sweep.py`
is `3caea06f2ce36bbbe6744a5bb88033d0700af125048ff537f2ee12e69d1107e1`,
matching all downloaded configurations.

Evidence and reproduction entry points:

- [Protocol and commands](../../../../experiments/expD06_fixed_center_scales/LR_SWEEP.md),
  [manifest](manifest.csv), and [all 162 outcome rows](xavier-20k-v1/summary.csv).
- [Selected comparisons](selected_comparisons.json),
  [launch outcomes and timings](run.json), and per-group `analysis.json`
  under `xavier-20k-v1/`.
- [Modal application](https://modal.com/apps/kinematic-pretrain/main/ap-mDUJHJUa3bZFITcqdcBVfz)
  and volume `precision-mlps-lr-sweep-20k`, prefix `xavier-20k-v1`.
  Complete checkpoints, traces, configurations, rates, and environments
  remain in that volume and the local downloaded directory. Compact outcome
  tables, refit evidence, and figures accompany this report in Git.

This completed matrix addresses the fixed-rate hypothesis from the
[technical note](../../../../docs/fixed_center_physical_training.md).
Its strongest controlled finding is that slope acceleration usually helps,
while additional uniform readout slowing hurts at these anchors and this
horizon. The dictionary diagnostics show that executed accuracy can remain
limited by readout fitting after useful features emerge. They do not by
themselves identify residual depletion as the cause. Seed robustness,
independently tuned overall rates, anchored width transfer, longer-horizon
precision, and evolving pre-/post-Adam factors remain untested here.
