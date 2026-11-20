# Adam slope forces at matched saved states

This exploratory diagnostic asks whether the immediate incentive for RMS-slope
growth changes when the readout is fitted accurately at the same hidden
geometry. It also compares the current negative gradient with Adam's next
update, reconstructed from the saved optimizer state. All 256 selected states
completed on Modal; no trajectory was retrained.

The readout refit reduces the magnitude of the radial slope force by more than
100 times in 180/256 states at the primary SVD cutoff. This remains true in
161/256 states across all three cutoffs and all recorded residual-evaluation
variants. Adam's next update nevertheless increases RMS slope in 230/256
states. These are local diagnostics, not a test of what would happen after
continuing training with refitted readouts.

**Definitions used in this diagnostic.**

| Quantity | Meaning |
|---|---|
| $\gamma$, $b$, $a$ | Hidden slopes, hidden biases, and readout coefficients. |
| $s$ | Per-network RMS slope, $\|\gamma\|/\sqrt{196}$. |
| $r$ | Training prediction minus the saved normalized target. |
| $g_\gamma$ | Slope block of the gradient of half-MSE. |
| $P_g$ | Signed radial force $-\gamma^Tg_\gamma$; positive means outward negative-gradient motion. |
| $P_{\rm fit}$ | The same force after replacing the readout by a truncated-SVD fit. |
| $d$, $P_{\rm Adam}$ | Next native Adam direction and $-\gamma^Td_\gamma$. The displacement is $-\eta d$. |
| Cutoff $\tau$ | Retain singular values $\sigma_i>\tau\sigma_{\max}$ of the feature matrix, including the bias column. |

## Cohort and calculation

The cohort is the existing `gamma-20261113` campaign: all 32 targets, width 196,
1,024 saved training points, native default initialization, paired seed 0, and
learning rates $10^{-4}$ and $10^{-3}$. The 64 trajectories are sampled after
30,000, 50,000, 100,000, and 200,000 updates. The 256 states are repeated
observations of those trajectories, not 256 independent runs. This is the
earlier Adam campaign, not the 400k G.4 GD study.

We reuse the archived target arrays, parameters, full gradients, first and
second moments, and update counts. The original kernel's source hash matches
the manifest. With $q=\Phi a$, training loss is
$L=\|\Phi a-y\|^2/(2N)$. The slope derivative is

$$
g_{\gamma,j}=\frac{a_j}{N}\sum_i r_i x_i
\left[1-\tanh^2(\gamma_jx_i+b_j)\right].
$$

All slopes and hidden biases remain fixed during each readout refit. The main
summary uses $\tau=10^{-12}$; sensitivity checks use $10^{-10}$ and $10^{-14}$.
These are cutoff-dependent numerical fits, not certified unrestricted
least-squares minimizers. In particular, the resulting hidden gradient is the
joint-loss gradient at the returned coefficients; we do not identify it with
the exact derivative of the untruncated reduced objective.

Adam uses the archived recurrence $m^+=0.9m+0.1g$,
$v^+=0.999v+0.001g^2$, the global next-update bias corrections, and
$\varepsilon=10^{-8}$. No buffers are reset. All reported Adam directions are
the next directions reconstructed at the saved states. At 200k this is a
prospective update beyond the archived training horizon, not an observed
200,001st training step.

## Results

**Primary cutoff $10^{-12}$; each row contains 32 targets at four states.**

| Learning rate | States | Current negative gradient points outward | Next Adam step grows RMS | Median $\lvert P_{\rm fit}/P_g\rvert$ | Radial magnitude falls below 1% | Radial magnitude increases |
|---|---:|---:|---:|---:|---:|---:|
| $10^{-4}$ | 128 | 118 | 123 | $7.854\times10^{-7}$ | 91 | 9 |
| $10^{-3}$ | 128 | 99 | 107 | $4.615\times10^{-6}$ | 89 | 15 |

All 768 refits, counting the three cutoffs separately, reduce the evaluated
training error. At the primary cutoff, the median improvement in training
residual RMS is 1,144.99 times. This is an in-sample fitting result.

The radial force and full slope-gradient norm give different answers. At the
primary cutoff, the full slope-gradient norm increases in 112/256 states,
whereas its radial magnitude increases in only 24/256. Large opposing
neuron-wise forces can cancel in the aggregate scale direction. The scalar
$P_g$ is the relevant first-order quantity for RMS growth:

$$
\Delta\|\gamma\|^2
=2\eta P_g+\eta^2\|g_\gamma\|^2.
$$

The corresponding identity with $d_\gamma$ is checked for Adam. Its exact
reconstructed finite step grows RMS in the same 230 states in which its radial
component is positive. Adam and the current negative gradient disagree on
the radial sign in 35/256 states: 7 at $10^{-4}$ and 28 at $10^{-3}$.

<figure>
  <img src="slope_force_comparison.png" alt="Radial-force magnitude after versus before a readout refit, and outward alignment of the current negative gradient versus the next Adam displacement, for two learning rates" style="max-width:100%;">
  <figcaption>Each point represents one saved network state. Top: the primary-cutoff radial-magnitude ratio, with cross-target medians; the gray band spans the median results from all three cutoffs and is not a confidence interval. Dashed and dotted lines mark ratios 1 and 0.01. Saved updates are shown as equally spaced categories. Bottom: cosine with the outward radial direction, before and after Adam's moment/preconditioner transformation. Positive coordinates indicate outward motion. These are checkpoint diagnostics, not every-update histories.</figcaption>
</figure>

To identify the source of the current force, we project the current residual
onto the retained readout feature span. Both parts of this decomposition use
the original trained readout in the slope Jacobian. At the primary cutoff,
the perpendicular component's slope-gradient norm is less than 1% of the
total in 224/256 states; the median fraction is $1.713\times10^{-8}$. This
supports a substantial role for error that the retained dictionary can
already represent. It does not mean that those readout corrections are cheap
for Adam, or identify a decomposition of its accumulated momentum history.

## Numerical sensitivity and interpretation

The primary fits retain 20–76 of 197 feature directions. Their coefficient
$\ell_1$ norms range from about 631 to $1.343\times10^{11}$. The largest full
gradient increases include the difficult `sine32` and `sine64` targets, whose
refits use enormous coefficients while leaving substantial error. A larger
gradient after such a refit does not establish a useful or stable training
step.

We evaluate the fitted coefficients explicitly with extended-precision
accumulation, in addition to ordinary FP64 evaluation and the residual from
the retained SVD projection. Feature values and the SVD itself remain FP64;
this is not an arbitrary-precision solve or an error certificate. At the
primary cutoff, 63/256 radial signs differ between coefficient evaluation
and the SVD projection residual; FP64 versus extended accumulation changes
one sign. Across the three cutoffs, only 128/256 states retain the same
refitted radial sign. Tiny or cancellation-sensitive refitted signs should
therefore not be interpreted as a reliable inward preference. The
100-fold magnitude reduction survives all these recorded variants in the
161 states reported above.

The evidence supports a conditional explanation: readout misfit often supplies
much of the current incentive for aggregate scale motion, and fitting the
readout removes most of that radial force in many states. There are substantial
exceptions. This experiment does not show that Adam cannot acquire scale,
that exact least squares universally removes feature-learning incentives, or
that continued refitted training would plateau. It also does not compare
held-out prediction errors.

## Verification and reproduction

Analytic gradients were compared with independent PyTorch autodiff and the
archived gradients on three representative states. Adam's restored-buffer
update was independently checked with PyTorch. A well-conditioned example
checked the refitted gradient against finite differences of the minimized
readout loss. Every production state additionally passed the archived-gradient
and loss comparisons and the finite-step slope identity. Maximum observed
archived-gradient absolute disagreement was $1.758\times10^{-15}$; maximum
relative gradient-split closure error was $5.936\times10^{-13}$.

The cross-library gradient comparison uses `rtol=1e-7, atol=5e-12`, and the
independent Adam parameter comparison uses absolute tolerance `5e-14`.
The slope-identity tolerance is `128 * eps * (1 + ||gamma||^2)`, plus relative
tolerance `1e-10`. These checks never alter the recorded forces or signs.
The independent validation is in [validation.json](validation.json).

Modal completed four CPU workers, taking 6.38–8.64 seconds each, or 31.55
CPU-seconds in the probe routines, excluding image construction and startup.
The [Modal run](https://modal.com/apps/kinematic-pretrain/main/ap-XuGz5juymfOUbDvvQeZv0f)
is complete. No archived files were changed.

- [All 768 force records](forces.csv), [grouped numerical summaries](summary.csv), and [summary JSON](summary.json).
- [Source hashes and remote paths](provenance.json), [launch log](modal.log), and [PDF figure](slope_force_comparison.pdf).
- Source: [probe](../../../experiments/expD34_readout_race/adam_slope_force_probe.py), [Modal launcher](../../../experiments/expD34_readout_race/adam_slope_force_modal.py), and [analysis/plotting](../../../experiments/expD34_readout_race/analyze_adam_slope_forces.py).

The input volume is `gamma-loss-budget`; the source directory is
`gamma-20261113/adam/W196_s0`, with batches `0000`, `0016`, `0032`, and `0048`.
Each selected batch supplies `step_0030000.npz`, `step_0050000.npz`,
`step_0100000.npz`, and `step_0200000.npz`. The original kernel is preserved at
commit `c35ec6e44c5b1b39191dbdb4c8ed9c38bb4943a9` in
`experiments/expD34_readout_race/gamma_budget.py`; its SHA256 is
`81935d3b3aad9d6d2170aee6e414862b75438a25d32f2800cfaf397ef332958c`.

From the repository root:

```bash
.venv/bin/python experiments/expD34_readout_race/adam_slope_force_probe.py --validate output/diagnostics/adam_rms_curves --output output/diagnostics/adam_slope_force/validation.json
MODAL_PROFILE=kinematic-pretrain .venv/bin/python -m modal run experiments/expD34_readout_race/adam_slope_force_modal.py
MPLCONFIGDIR=/private/tmp/quill-adam-mpl .venv/bin/python experiments/expD34_readout_race/analyze_adam_slope_forces.py output/diagnostics/adam_slope_force
```
