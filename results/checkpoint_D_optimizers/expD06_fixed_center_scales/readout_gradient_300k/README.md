# Readout-dependent slope learning through 300k

This continuation asks whether the differences at 100k reflect useful ongoing
geometry adaptation, persistent advantages, or different acquisition times.
It follows sixteen existing trajectories: ordinary Adam, hard-sign pre-Adam,
soft-sign pre-Adam and fixed-initial-gain pre-Adam on five sines and
phase-shifted five sines, with seeds 0 and 1.

**The longer run clarifies the comparison, but does not uniformly widen the
gap.** At 300k, hard sign has lower training-window error than ordinary Adam
in all four target/seed pairs, by factors of 1.25–2.34. Its primary detached
refits are 2.95–8.93× better. Both seed-1 comparisons reverse unfavorable
100k rankings, while ordinary Adam substantially closes the seed-0 gaps.
There is useful adaptation after 100k without a large increase in typical
slope. The fixed-gain control remains competitive, and one hard-sign versus
ordinary refit ranking reverses at the smallest SVD cutoff. These results
support persistent fitting benefits in this setting, not a universal
geometry ordering or a uniquely identified adaptive-gain mechanism.

**Completed October 7, 2026:** all sixteen trajectories reached 300k with
finite states, adding 3.2 million retained case updates. No trajectory
reaches a complete 2k training window below $10^{-8}$ under these unchanged
constant rates.

## What is being compared

**Table 1. All reported errors are MSE. A lower error is better.**

| Quantity | Meaning |
|---|---|
| $W_t$ | Mean training MSE over the complete 2,000-update window ending at $t$; the primary executed-accuracy score |
| $E_t$ | Instantaneous checkpoint MSE on 32,768 midpoint samples |
| $R_t$ | MSE on that midpoint grid after a detached readout refit, using relative SVD cutoff $10^{-12}$ unless stated otherwise |
| $\lambda_j=\lvert h\gamma_j\rvert$ | Absolute relative slope; larger values mean narrower tanh transitions |
| Activity | $\lvert c_j\rvert\operatorname{std}[\tanh(\gamma_j(x-x_j))]$ on the midpoint grid |
| Initial gain | A slope-gradient multiplier fixed from initialization; both slopes and centers still learn |

The model is

$$
\widehat f(x)=c_0+\sum_{j=1}^{512}c_j\tanh\bigl(\gamma_j(x-x_j)\bigr).
$$

Writing the ordinary physical slope gradient as $c_jS_j$, the four rules feed
the following quantities into Adam's slope moments. The readout, bias and
center gradients remain ordinary in every rule.

**Table 2. No rule changes at 100k. All four use ordinary Adam normalization after the indicated moment input.**

| Report label | Stored rule | Slope moment input |
|---|---|---|
| Ordinary | `ordinary` | $c_jS_j$ |
| Hard sign, pre | `hard_pre` | $\operatorname{sign}(c_j)S_j$ |
| Soft sign, pre | `soft_pre` | $c_jS_j/\sqrt{c_j^2+(0.1\alpha_j)^2}$ |
| Initial gain, pre | `frozen_pre` | $P_{j,0}c_jS_j$, where $P_{j,0}=1/\sqrt{c_j(0)^2+(0.1\alpha_j)^2}$ |

Here $S_j$ is computed directly from the residual and tanh derivative;
the implementation does not divide by $c_j$. Hard sign uses
$\operatorname{sign}(0)=0$. “Sign” refers to the sign of the readout
coefficient, preserving the instantaneous slope-gradient direction while
removing its explicit readout magnitude. Adam also depends on its accumulated
moments, so this does not imply monotone loss descent. Neither rule removes
the residual's readout dependence or the derivative loss from saturation.

The [approved protocol](../../../../experiments/expD06_fixed_center_scales/READOUT_GRADIENT_CONTINUATION.md)
fixes R0 for all sixteen runs: base rate $10^{-3}$, readout/bias factor
$\sqrt h$, slope factor $1/h$ and center factor $\sqrt h$, with $h=2/467$.
The corresponding constant physical rates are $6.54420\times10^{-5}$,
$0.2335$ and $6.54420\times10^{-5}$. The total width includes construction
halos. Training uses full-batch FP64 Adam on half-MSE, with
$(\beta_1,\beta_2)=(0.9,0.999)$ and $\epsilon=10^{-8}$.

Each run continues its own 100k parameters, first and second moments, Adam
age, initial gain, gradient cache and history to 300k. The original
[100k study](../readout_gradient_100k/README.md) remains unchanged. Its paired,
scale-aware starts used construction centers, small Xavier slopes and
construction-scaled Gaussian Xavier readouts, with zero moments. These
continuations preserve the trajectories built from those starts; there is
no switching of methods on another method's trained state, optimizer reset,
rate retuning, schedule or live readout refit.

Both targets have frequencies 1, 2, 4, 8 and 16, with zero phases or phases
$j\pi/7$, as defined in the
[target protocol](../function_sweep_100k/PROTOCOL.md#target-definitions).
They have continuous unit RMS, without mean subtraction, and use 7,473
endpoint-inclusive training points on $[-1,1]$. The targets and two seeds
were already examined. This is a paired continuation at selected settings,
not a held-out generalization test or a new rate search.

## Five sines: the second seed catches up, while the first lead narrows

**Table 3. All eight unshifted five-sine outcomes. Refit values use the primary cutoff $10^{-12}$.**

| Rule | Seed | $W_{100k}$ | $W_{300k}$ | $R_{100k}$ | $R_{300k}$ |
|---|---:|---:|---:|---:|---:|
| Ordinary | 0 | 1.751e-6 | 6.308e-7 | 8.276e-7 | 1.076e-7 |
| Ordinary | 1 | 1.775e-6 | 6.667e-7 | 1.022e-6 | 1.077e-7 |
| Hard sign, pre | 0 | 5.506e-7 | 4.936e-7 | 3.410e-8 | 1.205e-8 |
| Hard sign, pre | 1 | 4.765e-6 | 5.319e-7 | 3.528e-6 | 3.657e-8 |
| Soft sign, pre | 0 | 1.040e-6 | 6.478e-7 | 3.356e-7 | 3.864e-8 |
| Soft sign, pre | 1 | 1.273e-6 | 5.561e-7 | 6.264e-7 | 9.214e-8 |
| Initial gain, pre | 0 | 9.082e-7 | 5.300e-7 | 3.353e-7 | 5.927e-8 |
| Initial gain, pre | 1 | 8.665e-7 | 5.466e-7 | 2.448e-7 | 6.349e-8 |

Hard sign has lower training-window and detached-refit error than ordinary
Adam in both seeds at 300k. Its refit advantage is 8.93× and 2.95× at the
primary cutoff and keeps the same direction at all three tested cutoffs.
The executed advantage is smaller: ordinary's window error is 1.28× and
1.25× hard sign's.

The path to that result differs between seeds. Seed 0 already led at 100k;
ordinary Adam then caught up substantially, shrinking hard sign's window
advantage from 3.18× to 1.28× and its primary-refit advantage from 24.3× to
8.93×. Seed 1 reverses its ranking: hard sign was 2.68× worse in window MSE
and 3.45× worse in refit MSE at 100k, but is better on both by 300k. Its own
refit error falls 96.5× over the continuation. The longer horizon resolves
some of the earlier disagreement between seeds; it does not produce a
uniformly widening gap.

Soft sign improves primary refits in both seeds, but its seed-0 window MSE
is 2.7% worse than ordinary Adam's at 300k. The initial-gain control remains
competitive. Hard sign beats that control at the primary refit cutoff,
but the seed-0 ranking reverses at $10^{-14}$: initial gain reaches
$5.04\times10^{-9}$ versus hard sign's $1.07\times10^{-8}$.

![Figure 1. Five-sine phase paths, complete histories and terminal slope distributions.](figures/trajectories_five_sine.png)

**Figure 1.** Each row is one seed. Left: instantaneous executed error $E$
versus detached-refit error $R$, from 100k to 300k; lower-left is better.
Markers identify the five declared comparison ages. Middle: solid curves
are the complete trailing-2k training scores $W$, and dotted curves are
detached refits; the vertical line marks the continuation boundary. Right:
300k slope-distribution CDFs, weighted by neuron count or activity. An
instantaneous phase-space point can sit on an error excursion; use the
window curves to compare sustained executed accuracy.

![Figure 2. Five-sine advantages relative to ordinary Adam and median slope histories.](figures/separation_five_sine.png)

**Figure 2.** Ratios above one favor the modified rule. The refit bands span
the three SVD cutoffs; they are numerical sensitivity envelopes, not
confidence intervals. The right column distinguishes count-weighted and
activity-weighted medians. Hard-sign seed 1 makes a large improvement in
refit quality while its activity-weighted median barely changes.

## Phase-shifted five sines: another ranking reversal, with cutoff sensitivity

**Table 4. All eight phase-shifted outcomes. Same definitions and primary cutoff as Table 3.**

| Rule | Seed | $W_{100k}$ | $W_{300k}$ | $R_{100k}$ | $R_{300k}$ |
|---|---:|---:|---:|---:|---:|
| Ordinary | 0 | 1.041e-4 | 2.076e-6 | 4.712e-5 | 1.033e-6 |
| Ordinary | 1 | 6.472e-6 | 1.523e-6 | 4.772e-6 | 4.734e-7 |
| Hard sign, pre | 0 | 2.567e-6 | 8.860e-7 | 1.258e-6 | 1.729e-7 |
| Hard sign, pre | 1 | 1.540e-5 | 7.284e-7 | 1.092e-5 | 8.365e-8 |
| Soft sign, pre | 0 | 1.388e-5 | 8.523e-7 | 9.929e-6 | 1.821e-7 |
| Soft sign, pre | 1 | 1.362e-5 | 1.066e-6 | 1.041e-5 | 2.896e-7 |
| Initial gain, pre | 0 | 5.463e-6 | 8.519e-7 | 3.777e-6 | 2.439e-7 |
| Initial gain, pre | 1 | 3.570e-6 | 7.363e-7 | 1.619e-6 | 1.057e-7 |

At 300k, hard sign also beats ordinary Adam in both phase-shifted seeds:
ordinary's training-window error is 2.34× and 2.09× larger, and its primary
refit error is 5.98× and 5.66× larger. Once again, the two seeds have different
histories. Seed 0's window advantage shrinks from 40.5× to 2.34× as ordinary
Adam catches up. Seed 1 reverses its 100k disadvantage: hard sign's window
error was 2.38× worse, but becomes 2.09× better. Its own primary refit falls
130.5× while its activity-weighted median $|h\gamma|$ falls from 0.701 to
0.644. A growing activity-weighted median is therefore not required for
useful adaptation. This median also changes when the readouts redistribute
activity, so it cannot by itself identify which individual slopes broaden.

Soft sign and initial gain also beat ordinary Adam's window score in both
phase-shifted seeds at 300k. Initial gain nearly matches hard sign: it has
3.8% lower window error in seed 0 and 1.1% higher error in seed 1. Hard
sign's primary refits are better than initial gain's by only 1.41× and
1.26× here. At cutoff $10^{-14}$, initial gain's seed-1 refit is better:
$8.46\times10^{-9}$ versus hard sign's $7.45\times10^{-8}$. The control
therefore makes a strong case against attributing all of the benefit to an
evolving gain.

The refit conclusion is conditional on the retained subspace. At 300k,
hard sign beats ordinary seed 0 at cutoffs $10^{-10}$ and $10^{-12}$, but
ordinary is better at $10^{-14}$: $6.74\times10^{-9}$ versus
$7.88\times10^{-8}$. Seed 1's hard-sign advantage keeps its direction at all
three cutoffs. The coefficient norms behind the reversal are discussed
below; it must not be omitted when calling one dictionary better.

![Figure 3. Phase-shifted five-sine trajectories and terminal distributions.](figures/trajectories_five_sine_phase.png)

**Figure 3.** Same conventions as Figure 1. Compare the complete window
histories as well as the phase path: occasional large instantaneous errors
can obscure continued improvement in the 2k training score and detached fit.

![Figure 4. Phase-shifted five-sine advantages and median slope histories.](figures/separation_five_sine_phase.png)

**Figure 4.** Same conventions as Figure 2. The broad seed-0 refit band
exposes the cutoff-dependent ranking. The seed-1 reversal shows that the
100k ordering was not a reliable indicator of the 300k ordering.

The available approximation can improve much faster than sustained executed
accuracy. Unshifted hard-sign seed 0 improves its refit another 2.83× from
100k to 300k, but its window error improves only 1.12×. Across all eight
unshifted runs, the terminal window scores occupy the narrow range
$4.94\times10^{-7}$–$6.67\times10^{-7}$ while primary refits span
$1.20\times10^{-8}$–$1.08\times10^{-7}$. The phase plots show large
instantaneous excursions as well. This is compatible with a constant-rate
optimization limit concealing some geometry gains, but this continuation
does not isolate a readout-only cause or measure what a lower-rate optimizer
would realize. Thirteen of sixteen runs reach a complete window below
$10^{-6}$; none reaches $10^{-8}$ or $10^{-10}$.

## Useful movement is visible without a large shift in median scale

For unshifted hard-sign seed 1, the activity-weighted median $|h\gamma|$
changes only from 0.533 to 0.550 while the primary refit improves 96.5×.
This is evidence of useful continued adaptation of the joint slope/center
dictionary after 100k, rather than just a large increase in typical slope.
The improvement is especially strong between 150k and 200k. It is not
uniform in time, and ordinary Adam also continues improving its geometry.

Over 250k–300k, hard sign's net RMS displacement in signed $h\gamma$ is
0.0212 and 0.0852 in seeds 0 and 1, versus 0.0103 and 0.0154 for ordinary
Adam. Ordinary's centers move farther in that interval: net RMS displacement
in units of $h$ is 0.662 and 0.467, versus hard sign's 0.0905 and 0.263.
These measurements show ongoing redistribution of the two geometry
variables, not frozen geometry in either method.

Net displacement is also much smaller than accumulated path. For example,
unshifted hard-sign seed 1 has late slope net displacement 0.0852 but
cumulative RMS path 0.665; its center net displacement is 0.263 spacings but
path length is 20.4 spacings. Cumulative motion therefore includes substantial
back-and-forth movement. More motion alone is not a quality criterion.

![Figure 5. Five-sine seed-1 slope and center evolution.](figures/geometry_five_sine_s1.png)

**Figure 5.** All 512 neurons are shown at 100k, 150k, 200k and 300k, with
shared axes. The horizontal coordinate is the learned physical center;
the vertical coordinate is $|h\gamma_j|$. Color encodes normalized activity,
so dark points contribute little by this measure. Broad slope bands persist
while centers and individual slopes continue to move. A nearly stationary
median can hide consequential local rearrangement. Signed displacements
are measured in the numerical evidence even though this figure displays
absolute slopes.

![Figure 6. Five-sine seed-1 frequency errors and slope contributions.](figures/frequency_five_sine_s1.png)

**Figure 6.** Left: error in each sine/cosine coefficient pair relative to
that target mode's amplitude; solid lines are executed and dotted lines are
detached refits. Right: at 300k, the fraction of each mode's summed neuronal
contribution magnitude below a given $|h\gamma|$. These magnitudes are
computed before cancellation. The substantially overlapping CDFs do not
show five clean frequency-specific layers. A tanh feature on a finite
interval contributes to several Fourier modes, including boundary effects;
these plots cannot assign one unique target frequency to each neuron.

## What detached refits and the initial-gain control establish

Every refit uses the original training grid and the same fixed metric
$D=\operatorname{diag}(\sqrt\alpha)$, including the bias allowance. The SVD
of $\Phi D/\sqrt M$ is truncated at relative cutoffs
$10^{-10},10^{-12},10^{-14}$. Readout coefficients are then evaluated on
the independent midpoint grid. Retained rank, physical coefficient norm,
frequency errors and terminal doubled-grid errors accompany each result.
The refit is a diagnostic of the retained approximation space, not an exact
global minimum or a guarantee that the live optimizer can reach it.

Coefficient size matters here. On phase-shifted seed 0, ordinary Adam's
300k refit changes from $1.03\times10^{-6}$ at cutoff $10^{-12}$ to
$6.74\times10^{-9}$ at $10^{-14}$. The retained rank increases from 369
to 388 and the physical coefficient norm from $4.15\times10^6$ to
$2.80\times10^8$; the live coefficient norm is 4.53. A more accurate
detached fit can therefore rely on extremely large cancelling readouts.
Its existence does not establish accessible geometry under the actual
readout dynamics. Conversely, reporting only the primary cutoff would hide
the reversal relative to hard sign in this case.

The initial-gain pre control has a second essential interpretation. A
positive coordinatewise multiplier fixed from initialization rescales Adam's
first and second moments so that its effect is equivalent to replacing the
physical slope epsilon by $\epsilon/P_{j,0}$. The original audit gives
median effective epsilons $3.91\times10^{-11}$ and
$4.80\times10^{-11}$, versus $10^{-8}$ for ordinary Adam. Since the complete
moment history is preserved, this interpretation remains valid after the
continuation boundary. Competitive results from this control limit any
claim that the benefit specifically requires an evolving readout-dependent
gain. The comparison demonstrates trajectory differences, not a uniquely
identified mechanism.

Only the slope update rule is directly altered, but subsequent readout and
center gradients change with the residual. Refit improvements therefore
measure the joint slope/center dictionary. The experiment does not separate
causal slope effects from causal center effects after trajectories diverge.

## Complete figure index

All rules and both seeds are retained. The geometry and frequency figures
use the same conventions as Figures 5 and 6.

| Target | Phase paths, histories, distributions | Relative advantages | Geometry | Frequency analysis |
|---|---|---|---|---|
| Five sines | [Summary](figures/trajectories_five_sine.png) | [Ratios](figures/separation_five_sine.png) | [Seed 0](figures/geometry_five_sine_s0.png), [seed 1](figures/geometry_five_sine_s1.png) | [Seed 0](figures/frequency_five_sine_s0.png), [seed 1](figures/frequency_five_sine_s1.png) |
| Phase-shifted five sines | [Summary](figures/trajectories_five_sine_phase.png) | [Ratios](figures/separation_five_sine_phase.png) | [Seed 0](figures/geometry_five_sine_phase_s0.png), [seed 1](figures/geometry_five_sine_phase_s1.png) | [Seed 0](figures/frequency_five_sine_phase_s0.png), [seed 1](figures/frequency_five_sine_phase_s1.png) |

## Verification, evidence and reproduction

All sixteen 100k joins match their own original parameters and full optimizer
state exactly. The original trace prefix is preserved, and recomputed 100k
executed errors, refit errors, ranks and coefficient norms agree with the
earlier analysis at relative tolerance $10^{-12}$. A separate H100 audit
checks one update for each of the four rules after extracting R0 from the
original six-rate batch: every resulting state is bitwise identical to the
corresponding batched state. Four 5k benchmarks are retained within the
3.2 million additional updates, with their 105k losses and windows verified
against the final traces. Original source-state and report hashes remain
unchanged.

States are saved every 1k, with per-update loss and motion traces and
200-update diagnostic summaries. The analysis keeps the original history
and refits every 10k from 100k to 300k. Its 656 dictionary-age records contain
1,968 cutoff evaluations. Of these, 336 dictionaries are computed during
this analysis: sixteen boundary rechecks and 320 new post-100k dictionaries.
At 300k, every executed model and all three refits are evaluated again on
65,536 midpoint points. The maximum relative MSE change is 0.0214% for
executed models and 0.0163% for refits. These sampling checks do not resolve
the separate cutoff and coefficient-norm qualifications.

All six new continuation tests pass, including disk resume with nonzero
moments, immutable source histories, configuration mismatch rejection and
absolute-age scoring. The full repository suite reports 768 passed,
17 failed and 9 skipped. The seventeen failure identifiers exactly match the
pre-existing baseline at `10719942`; there are six additional passing tests
and no new failure identifiers. This is not a claim that the whole repository
suite is green. All twelve figures were rendered and visually inspected.

The training applications used the existing pinned Python 3.12 / JAX 0.11.1
image and at most two H100 workers; analysis used at most two CPU workers.
Raw checkpoints and optimizer histories remain in Modal volume
`precision-mlps-lr-sweep-20k`, namespace `readout-gradient-300k-v1`, and in
the corresponding local subdirectory. The original namespace is
`readout-gradient-100k-v1`. Raw pickle and NPZ files are not added to Git.
The following compact records retain the report's numerical evidence and
provenance:

- [Exact sixteen-case manifest](run_manifest.csv), [training outcomes](run.json) and [execution audit](execution_audit.json).
- [All checkpoint diagnostics](analysis/checkpoints.json), [endpoint errors and movement intervals](analysis/endpoints.json), [endpoint CSV](analysis/endpoints.csv), and [paired comparisons at five ages](analysis/comparisons.json).
- [Analysis verification](analysis/verification.json), [H100 extraction audit](audit.json), [benchmark audit](benchmark_audit.json), and [benchmark continuity check](benchmark_continuation_audit.json). The benchmark audit's latest-state and trace hashes describe the historical 105k files, before their own continuation.
- [Test audit](test_audit.json), [complete test output](pytest_full.log), [figure audit](figure_audit.json), and [report table audit](report_table_audit.json).

With both raw namespaces and the original 100k analysis caches present,
reproduce the continuation analysis and figures from the repository root:

```bash
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.readout_gradient_300k_analysis --workers 2
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.expD06_fixed_center_scales.readout_gradient_300k_plots
```

The [continuation runner](../../../../experiments/expD06_fixed_center_scales/readout_gradient_300k.py)
and [Modal entrypoint](../../../../experiments/expD06_fixed_center_scales/readout_gradient_300k_modal.py)
implement the declared `audit`, `benchmark` and `run` phases. The
[analysis](../../../../experiments/expD06_fixed_center_scales/readout_gradient_300k_analysis.py)
checks source hashes before reusing evidence, and the
[plotting code](../../../../experiments/expD06_fixed_center_scales/readout_gradient_300k_plots.py)
produces figures without generating this report's prose or tables. The
comparison ends at 300k; its observed trends do not establish an asymptotic
winner.
