# Scale acquisition with unknown relevant directions

This experiment tests whether relative readout and slope learning rates make
useful scale acquisition accessible when a network must also learn relevant
input directions. Correct, frozen directions provide a diagnostic control.
The objective is continued useful approximation, rather than a large startup
displacement or a prescribed final slope. This extends the
[physical-training study](../../docs/fixed_center_physical_training.md).

**Protocol fixed before execution, October 14, 2026.** The maximum is 156
trajectories, two paired seeds, 100,000 updates each, and two concurrent Modal
H100 workers. No soft-sign intervention, schedule, width search or automatic
extension is included. A negative result is a valid outcome.

## Model, data and initialization

The scalar-output network has ambient dimension 16 and width 512:

$$
\widehat f(x)=b+\sum_{j=1}^{512}c_j\tanh[\gamma_j(u_j^\top x-t_j)],
\qquad \|u_j\|_2=1.
$$

Inputs are standard isotropic Gaussian. For $r\in\{1,2,4\}$ and
$\kappa\in\{0.5,1,2\}$, use

$$
f_{r,\kappa}(x)=r^{-1/2}\sum_{k=1}^r g_\kappa(v_k^\top x),\qquad
g_\kappa(z)=Z_\kappa^{-1}\sum_{\omega\in\{\kappa,2\kappa,4\kappa\}}\sin(\omega z).
$$

The target directions are the first $r$ columns of a random orthonormal
four-frame. With $\Omega=(\kappa,2\kappa,4\kappa)$, compute

$$
Z_\kappa^2=\frac12\sum_{a,b=1}^3
\left[e^{-(\Omega_a-\Omega_b)^2/2}-e^{-(\Omega_a+\Omega_b)^2/2}\right].
$$

Both profile and target have zero population mean and unit population RMS.
Target-relevant dimension varies separately from frequency demand. The input
distribution itself remains full-dimensional; this is not a data-manifold test.

Seeds 0 and 1 each define a paired problem and initialization. NumPy
`SeedSequence([seed, tag])` separates training inputs (10), validation inputs
(11), test inputs (12), target frame (20), readouts (30), slopes (31), centers
(32), and learned directions (33). Each stream is reused across targets and
rate choices within that seed. There are 16,384 training, 16,384 validation
and 65,536 test samples. No fitted whitening or target-dependent preprocessing
is used. Test data is not evaluated until selection and all training finish.

Initialize $c_j=\xi_j/\sqrt{512}$ and $\gamma_j=0.1z_j$, with independent
standard Gaussian draws; set $b=0$. Centers are a random permutation of
$\Phi^{-1}((j+1/2)/512)$, for $j=0,\ldots,511$. Learned directions are
independent normalized Gaussian vectors. Oracle directions assign neuron $j$
to $v_{1+(j\bmod r)}$ and remain frozen. Scalar initial arrays match exactly
across all targets and direction conditions within a seed. Oracle directions
intentionally change the initial function. Neither unknown $r$ nor target
directions enter the learned-direction update.

## Optimizer and rate matrix

Use full-batch FP64 Adam on half-MSE, reporting MSE, with $\beta_1=0.9$,
$\beta_2=0.999$ and $\epsilon=10^{-8}$. All learning rates multiply normalized
Adam updates. Physical signed slopes and projected centers are trained directly.
Centers use rate $10^{-3}$. Learned directions use rate $10^{-3}$: project
the ordinary gradient onto the tangent space, form coordinatewise Adam moments,
project the normalized update again, then normalize the updated direction.
Moments remain in ambient coordinates without transport or resets. Oracle
directions and their moments stay unchanged. A frozen slope has zero moment
input and unchanged parameter and moments.

**Table 1. The complete discovery grid, crossed with both direction conditions and both seeds.**

| Group | Constant physical rates |
|---|---|
| Readout and bias | $10^{-4},10^{-3},10^{-2}$ |
| Slope | $0,10^{-4},10^{-3},10^{-2},10^{-1}$ |
| Center | $10^{-3}$ |
| Direction | $10^{-3}$ learned; zero oracle |

Discovery uses $(r,\kappa)=(2,1)$: $3\times5\times2\times2=60$ trajectories.
The readout rates bracket $10^{-3}$ by a decade. The additional slope rate
$10^{-1}$ explicitly permits initial steps comparable to the initial slope
scale. These are rates in projected-input units, without a transplanted $h$.

Select one nonzero-slope cell using learned-direction runs only. For each seed,
average validation MSE at 98,200, 98,400, ..., 100,000, then minimize the mean
log of those two scores. Both trajectories must finish with finite states and
scores. Break exact ties by smaller readout rate, then smaller slope rate.
Readout refits and test data cannot affect selection. If no candidate is
eligible, report that outcome and omit transfer without expanding the grid.

Transfer uses the other eight target configurations. Freeze the selected
readout/bias rate and compare slopes frozen, slope rate equal to that readout
rate, and the selected slope rate, with both direction conditions and both
seeds. This is at most $8\times3\times2\times2=96$ new trajectories; identical
equal/selected cells are executed once. Center/direction rates are unchanged.
These are matched-treatment controls, not independently tuned competitors.

All runs start fresh with zero moments. A benchmark or interrupted run may
continue only its own unchanged full state. No trained-state method switching
or live readout solve is permitted.

## Measurements and verification

Record per-update training MSE and trailing-2,000-update mean, parameter-step
norms, angular movement, physical-weight movement, gradient norms and Adam
epsilon-dominated fractions. Save full state at 0, 1, 10, 100, every 1k and
the ten late scoring checkpoints; publish resumable state every 5k. Retain
parameters, moments, gradient cache, global update age, histories and failure
age. A nonfinite run is marked at its first failure and does not contaminate
other cases or later summaries.

After training and selection, evaluate test errors and detached refits at
0, 100, 1k, 5k and every 10k through 100k. Fit only on training samples using
direct SVD of the unscaled feature matrix including bias. Relative cutoffs are
$10^{-10},10^{-12},10^{-14}$, with $10^{-12}$ primary. Record retained rank,
coefficient norms, training error and test error. Test error may increase when
more singular directions are retained. Report terminal executed test MSE
averaged over the ten late checkpoints, individual seeds and eight disjoint
8,192-sample test-block errors.

Measure $s_j=|\gamma_j|\operatorname{std}_{\rm train}(u_j^\top x)$, both count
and activity-weighted distributions, directions' alignment to each target
direction, and activity-weighted mass in the relevant subspace. Activity is
$|c_j|\operatorname{std}(\tanh[\gamma_j(u_j^\top x-t_j)])$ on test samples.
Report signed slope histories, scale/alignment/activity jointly, and net versus
cumulative movement over 0–100, 100–1k, 1k–20k, 20k–50k and 50k–100k.
Project predictions onto the target sine/cosine basis by QR for component
diagnostics, and report the residual outside that basis. Target information
used here never enters learned-direction training.

Correctness checks cover analytic target normalization, gradients and tangent
finite differences, unit norms, frozen coordinates, paired starts, independent
splits, matrix counts, selection rules, batched/single agreement and exact disk
resume. Detached refits must leave training state unchanged. Run focused tests
and the repository's required fast suite, distinguishing pre-existing failures.

The benchmark retains the first 5k updates of the five slope cells at readout
rate $10^{-3}$, seed 0, in both direction conditions. Measure compilation,
steady training, checkpoint and representative refit cost. Production batches
contain at most five cases. No rate is discarded based on early fit alone.

The report will distinguish useful continued geometry adaptation from startup
displacement, direction-discovery difficulty and unexploited refit quality.
Slope growth alone is insufficient. Conclusions are conditional on this width,
initialization, fixed center/direction rates and two problem realizations.

## Execution commands

Run from the repository root. Each phase writes its manifest and returned
evidence beneath `results/checkpoint_H_highdim/expH07_scale_acquisition`.
Remote raw states use `scale-direction-100k-v1` on the existing
`precision-mlps-lr-sweep-20k` volume. Discovery continues the benchmark's own
states; do not rerun the shorter benchmark after discovery has advanced them.

```bash
.venv/bin/modal run --detach -m experiments.expH07_scale_acquisition.modal_run --phase benchmark
.venv/bin/modal run -m experiments.expH07_scale_acquisition.modal_run --phase audit
.venv/bin/modal run --detach -m experiments.expH07_scale_acquisition.modal_run --phase discovery
.venv/bin/modal run -m experiments.expH07_scale_acquisition.modal_run --phase select
.venv/bin/modal run --detach -m experiments.expH07_scale_acquisition.modal_run --phase transfer
```

Execute these phases sequentially. Selection refuses to replace a different
existing selection record. Training processes access only training and
validation samples. Copy the complete raw namespace locally after training
for analysis and verification; raw checkpoints and traces remain untracked.

The local analysis CLI enforces completion of the full declared campaign before
opening test samples. It uses actual saved oracle-frame coordinates to avoid
platform-dependent QR differences when reconstructing the target. Its separate
benchmark mode uses training and validation samples only.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -m experiments.expH07_scale_acquisition.analysis --benchmark
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -m experiments.expH07_scale_acquisition.analysis --workers 2
.venv/bin/python -m experiments.expH07_scale_acquisition.plots
```

The figure command writes only plots and numerical comparisons. It includes
the full validation rate grid, final test errors, cutoff sensitivity,
executed/refit trajectories, scale quantiles, direction allocation, scale versus
alignment, and sine/cosine component errors. Training curves use trailing-2k
means with separate test-checkpoint markers. Signed slope histories show all
neurons for both learned-slope settings and seeds on the discovery target.
Marker sizes in the alignment
plots encode activity relative to each run's mean, capped at five times that
mean. Scientific report prose and captions are authored directly after review.

## Post-hoc refit extrapolation check

Large oracle-refit test errors motivated an additional diagnostic after training
and selection. For the $r=1$, $\kappa=2$ oracle runs at 100k, it measures how
much refit error comes from test projections outside the observed training
projection range, verifies the stored refit MSE, and plots prediction error
along that projection. This is an interpretation of the final fits.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -m experiments.expH07_scale_acquisition.refit_tail_audit
```
