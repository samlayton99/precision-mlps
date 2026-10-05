# Adam after choosing the center rate

**The rate effects are reproducible here, but they do not yet demonstrate
responsive scale acquisition.** The objective is to make useful feature scales
accessible to learning, with their values and subsequent changes driven by the
target and evolving residual. Under the $h^{-2}$ slope factor, Adam's initial
momentum predicts much of the early steepness. This is a confound for that
objective: a favorable early scale can result from the initial dynamics
without showing that the model can acquire or revise scales when needed.

After selecting the best tested center rate, slower readouts help both seeds
in five of six sine and all six Runge comparisons, but hurt both seeds in all
six mixed-frequency comparisons. Crossed-dictionary refits also identify
center-coverage failures. Those findings concern the attained errors and
geometry; they do not resolve the acquisition question. Late trajectories
show that an early rate advantage can disappear by 20,000 updates. This
analysis uses the existing 648 Adam outcomes; no new training was run.

**Table 1. Notation and measurements.**

| Symbol or term | Meaning |
|---|---|
| $W,N,h$ | Total neurons, core intervals, and initial spacing $h=2/N$; $(W,N)=(256,225),(512,467),(1024,961)$ |
| $A_j,B,C$ | Constant factors for readout, slope, and center updates, applied after Adam normalization |
| $\eta_0$ | Adam base physical rate, $10^{-3}$; uniform-group rates are $\eta_0 A$, $\eta_0 B$, and $\eta_0 C$ |
| $\gamma_j,x_j$ | Signed physical slope and center in $\tanh(\gamma_j(u-x_j))$ |
| $\lambda_j=h\gamma_j$ | Relative steepness; larger $\lvert\lambda_j\rvert$ means a narrower transition, of scale $h/\lvert\lambda_j\rvert$ |
| Profiled score | Final-window MSE after selecting one common center rate for both seeds by their mean score |
| Final-window MSE | Mean post-update training MSE over updates 18,001–20,000 |
| Largest domain gap | Largest spacing between sorted centers inside $[-1,1]$, including gaps to the domain boundaries |
| Refit | Detached linear readout solve on a fixed final dictionary; it does not enter training |

## Selection and experimental controls

For every width, target, and readout/slope prescription, choose $C$ by the
arithmetic mean of the two final-window MSEs. Evaluate two candidate sets:
moving centers only, $C\in\{h,\sqrt h,1\}$, and including frozen centers,
$C\in\{0,h,\sqrt h,1\}$. Each prescription can select a different $C$;
each selected $C$ is shared by both seeds. These are post-hoc comparisons
within the tested rates, not independently validated optimal rates.

All original controls remain: scale-aware paired initialization, construction
center locations, FP64 full-batch training for 20,000 updates, constant rates,
and direct learning in $c,b,\gamma,x$. Adam uses physical gradients,
$(\beta_1,\beta_2)=(0.9,0.999)$ and $\epsilon=10^{-8}$. This campaign tests
factors after Adam normalization; it does not compare evolving preconditioners
before and after moment accumulation. The [parent report](../README.md)
specifies all nine prescriptions, initialization, targets, and execution audit.

The unit-RMS targets are a sine, a mixed sine containing a fine component
with period $0.1$, and the localized Runge function. Training samples select
the rates. A separate 32,768-point midpoint grid evaluates saved endpoints,
spectra, and refits; it does not select checkpoints. Refit results below use
the common construction reference metric and relative SVD cutoff $10^{-12}$,
with $10^{-10}$ and $10^{-14}$ retained as sensitivity checks.

## The preference persists after center-rate selection

The clean uniform readout comparisons are rows 2 to 3 at $B=h^{-1}$ and rows
4 to 5 at $B=h^{-2}$. Two comparisons at each of three widths give six
settings per target. A setting counts as improving only when both seed scores
improve under the selected configurations.

**Table 2. Effect of slowing the readout from $A=\sqrt h$ to $A=h$, after
selecting the best moving-center rate separately for each prescription.**

| Target | Improves both seeds | Worsens both seeds | Range of slower/faster mean MSE |
|---|---:|---:|---:|
| Sine | 5/6 | 1/6 | 0.0413–1.125 |
| Runge | 6/6 | 0/6 | 0.0306–0.517 |
| Mixed | 0/6 | 6/6 | 5.98–373.59 |

Including frozen centers leaves all paired directions unchanged. As a
selection check, choosing $C$ on one seed and evaluating on the other gives
readout-slowing improvements in 10/12 sine, 11/12 Runge, and 0/12 mixed
evaluations for moving centers. The one Runge reversal is under 1%; including
frozen centers makes its count 12/12. These folds reuse the two existing
seeds and do not supply independent confidence intervals.

<figure>
  <img src="figures/profiled_readout.png" alt="Adam error across widths after selecting a moving-center rate, comparing two readout factors and two slope factors for each target" style="max-width: 100%;">
  <figcaption><strong>Figure 1.</strong> Final-window MSE after moving-center rate selection. Lines show two-seed means; bands span the two seed values and are not confidence intervals. The mixed target consistently favors the faster readout. Each point can use a different selected center factor.</figcaption>
</figure>

Joint selection across all nine prescriptions is also structured. At widths
256 and 512, sine and Runge select the slower readout, stronger slope factor,
and middle center factor. At width 1024, all three targets select the weaker
slope factor and largest center factor, with the mixed target retaining the
faster readout.

**Table 3. Best tested configurations including frozen centers. Scores are
final-window MSE; the mean is the selection criterion.**

| Target | $W$ | $(A,B,C)$ | Mean MSE | Seed 0 | Seed 1 |
|---|---:|---|---:|---:|---:|
| Sine | 256 | $(h,h^{-2},\sqrt h)$ | $1.346\times10^{-8}$ | $1.605\times10^{-8}$ | $1.087\times10^{-8}$ |
| Sine | 512 | $(h,h^{-2},\sqrt h)$ | $1.486\times10^{-8}$ | $1.472\times10^{-8}$ | $1.499\times10^{-8}$ |
| Sine | 1024 | $(h,h^{-1},1)$ | $4.646\times10^{-8}$ | $4.777\times10^{-8}$ | $4.515\times10^{-8}$ |
| Runge | 256 | $(h,h^{-2},\sqrt h)$ | $5.879\times10^{-9}$ | $2.989\times10^{-9}$ | $8.770\times10^{-9}$ |
| Runge | 512 | $(h,h^{-2},\sqrt h)$ | $2.815\times10^{-8}$ | $2.423\times10^{-8}$ | $3.206\times10^{-8}$ |
| Runge | 1024 | $(h,h^{-1},1)$ | $5.229\times10^{-8}$ | $4.468\times10^{-8}$ | $5.990\times10^{-8}$ |
| Mixed | 256 | $(\sqrt\alpha,h^{-2},0)$ | $1.086\times10^{-6}$ | $8.795\times10^{-7}$ | $1.292\times10^{-6}$ |
| Mixed | 512 | $(\sqrt h,h^{-2},h)$ | $4.375\times10^{-7}$ | $4.070\times10^{-7}$ | $4.681\times10^{-7}$ |
| Mixed | 1024 | $(\sqrt h,h^{-1},1)$ | $9.475\times10^{-7}$ | $8.451\times10^{-7}$ | $1.050\times10^{-6}$ |

The $\sqrt\alpha$ arm matches ordinary-neuron readout rates to the uniform
$\sqrt h$ arm and changes halo allocation. Restricting selection to moving
centers changes only the mixed $W=256$ winner: the same prescription at
$C=h$, with mean $1.941\times10^{-6}$ and individual scores
$6.162\times10^{-7}$ and $3.266\times10^{-6}$.

## Readout slowing changes the acquired dictionary

For the mixed target, all six selected uniform readout-slowing comparisons
also worsen the detached refit error on both seeds. They increase median
relative steepness on both seeds. Thus the slower readout's disadvantage
includes a change in the acquired features, beyond an underfit final readout.

The $B=h^{-1}$ comparisons are especially clear: both readout choices select
$C=1$ at every width, so their center-rate factors are identical.

**Table 4. Mixed target, $B=h^{-1}$ and $C=1$. Bandwidth entries are means of
the two seed medians; refit entries are means of midpoint MSEs.**

| $W$ | Median $\lvert h\gamma\rvert$, $A=\sqrt h$ | Median $\lvert h\gamma\rvert$, $A=h$ | Refit MSE, $A=\sqrt h$ | Refit MSE, $A=h$ |
|---:|---:|---:|---:|---:|
| 256 | 0.0875 | 0.6881 | $4.728\times10^{-7}$ | $2.661\times10^{-5}$ |
| 512 | 0.0433 | 0.3854 | $4.343\times10^{-10}$ | $6.277\times10^{-5}$ |
| 1024 | 0.0290 | 0.2259 | $5.397\times10^{-14}$ | $9.130\times10^{-5}$ |

Slower readouts produce roughly eight times larger median relative steepness
in these comparisons. This links the readout timescale to feature learning,
but does not isolate whether slopes, centers, or their joint evolution cause
the degradation. Nor do tiny refit errors certify stable coefficients or
attainability by continued Adam training.

## Adam's initial momentum predicts the early steepness

Consider an initial slope gradient $g_1$, zero initial moments, and zero
gradients thereafter. With $\epsilon=0$, Adam continues moving because its
moments decay. The accumulated slope displacement is

$$
\Delta\gamma=-K\eta_0B\,\operatorname{sign}(g_1),\qquad
K=\sum_{n=1}^{\infty}
\frac{(1-\beta_1)\beta_1^{n-1}/(1-\beta_1^n)}
{\sqrt{(1-\beta_2)\beta_2^{n-1}/(1-\beta_2^n)}}
\simeq6.0055079.
$$

For $B=h^{-2}$ and small initial slopes, this predicts

$$
|h\gamma|\simeq K\eta_0/h.
$$

The coefficient comes from Adam's moment recurrence, not a fit to the
observed bandwidths. For row 4, it predicts the median at update 200 across
all three targets, four center factors, and both seeds:

**Table 5. Initial-gradient prediction and observed early relative steepness.
Each observed range covers 24 row-4 outcomes.**

| $W$ | Predicted $\lvert h\gamma\rvert$ | Observed median range at update 200 |
|---:|---:|---:|
| 256 | 0.675620 | 0.675004–0.681804 |
| 512 | 1.402286 | 1.402178–1.402313 |
| 1024 | 2.885647 | 2.885433–2.885473 |

The maximum relative discrepancy is below 1% at width 256 and below 0.008%
at the larger widths. Consistently, the slope-gradient RMS after the first
update falls to $0.00126$–$0.00806$ of its initial value at width 256 and
$3.06\times10^{-7}$–$7.91\times10^{-6}$ at width 1024. This rapid gradient
collapse supports the explanation that the initial moment history drives
much of the early slope growth after the first update.

This is an early-scale explanation, not a full prediction of the final slope
vector. For example, the mixed width-256 row-4 run at $C=h$, seed 0, moves
from median $|h\gamma|\simeq0.677$ at update 200 to $1.212$ at update 20,000.
The saved diagnostics also evaluate the impulse response with the actual
$\epsilon$ and initial gradients.

Under this transient, $B=h^{-2}$ makes features progressively narrower
relative to the grid as width grows. That is consistent with the width-1024
winners switching to $B=h^{-1}$, but does not prove the reason for the switch.
The close impulse-response match is evidence of a limitation of this
experiment, not evidence that the preconditioner has solved scale acquisition.
Selecting a rate because its initial displacement reaches a favorable
bandwidth would leave the scale-selection problem unresolved.

## Center coverage matters even at the same median bandwidth

Hold $A=\sqrt h$, $B=h^{-2}$, and $W=512$ fixed. For the mixed target, moving
center arms have nearly identical final median $|h\gamma|\simeq1.40$, while
their errors differ by orders of magnitude.

**Table 6. Mixed width-512 row-4 geometry. Each entry averages the two seed
measurements; the gap is the maximum for each seed before averaging.**

| $C$ | Final-window MSE | Median $\lvert h\gamma\rvert$ | Largest gap / $h$ | Largest physical gap |
|---|---:|---:|---:|---:|
| $h$ | $4.375\times10^{-7}$ | 1.40357 | 6.450 | 0.02762 |
| $\sqrt h$ | $7.050\times10^{-5}$ | 1.40623 | 13.727 | 0.05879 |
| $1$ | $9.860\times10^{-4}$ | 1.40359 | 29.633 | 0.12691 |

The fine target period is $0.1$. The largest gap therefore grows from about
one quarter of a fine period to more than a whole period. The median slope
alone misses this spatial loss of coverage. A gap remains a geometric proxy:
it does not weight neurons by their readouts or transition widths.

<figure>
  <img src="figures/bandwidth_and_gaps.png" alt="For row 4 at width 512, error, median slope, and largest center gap plotted against center factor for all three targets and both seeds" style="max-width: 100%;">
  <figcaption><strong>Figure 2.</strong> Matched row-4 comparisons at width 512. Vertical scales are shared within each row. The mixed target loses accuracy as centers move more aggressively despite nearly unchanged median steepness in the moving arms. Sine and Runge tolerate these settings more readily.</figcaption>
</figure>

The residual spectrum agrees with the coverage explanation. At $C=\sqrt h$,
97.8% of mixed-target endpoint residual energy lies above Fourier mode 9 on
both seeds. This includes both the band containing the fine target mode 20
and higher-frequency distortion. The target's mode-20 sine amplitude is
0.140720; learned amplitudes are 0.140711 and 0.140691 at $C=h$, but 0.118716
and 0.125920 at $C=1$. The failure is not solely a wrong amplitude of one mode.

<figure>
  <img src="figures/mixed_spatial.png" alt="Mixed-target absolute residual and learned center positions with relative steepness for width 512 seed 0 under three center factors" style="max-width: 100%;">
  <figcaption><strong>Figure 3.</strong> A spatial view of the width-512 mixed-target row-4 endpoint, seed 0. Top panels show absolute residual on the midpoint grid, with a display floor of 10⁻⁷; lower panels place each in-domain center at its learned relative steepness. The panels share vertical scales within each row. The residual and gap statistics also worsen on seed 1.</figcaption>
</figure>

To separate centers from slopes, cross the final $\gamma$ and $x$ vectors
between $C=h$ and $C=\sqrt h$, preserving neuron identity, and independently
refit each resulting dictionary. This creates 36 new crossed dictionaries
across widths, targets, and seeds; original diagonal dictionaries reuse their
saved refits. All three cutoffs give 216 records in total.

**Table 7. Mixed width-512 row-4 crossed dictionaries. Each entry is the
two-seed mean refit midpoint MSE at cutoff $10^{-12}$.**

| Center source | Slopes from $C=h$ | Slopes from $C=\sqrt h$ |
|---|---:|---:|
| $C=h$ | $5.726\times10^{-8}$ | $3.074\times10^{-7}$ |
| $C=\sqrt h$ | $6.752\times10^{-5}$ | $7.013\times10^{-5}$ |

Keeping the poorer run's slopes but restoring the better run's centers lowers
mean refit error by about **228 times**. Each seed improves, by about 349 and
157 times respectively. Keeping the better slopes with the poorer centers
leaves the error near $6.75\times10^{-5}$. Width 1024 shows the same direction
on both seeds, with a 69-fold mean improvement from restoring centers. These
large effects persist across all three SVD cutoffs. Width 256 is less uniform
across seeds and does not support the same clean separation.

<figure>
  <img src="figures/dictionary_swaps.png" alt="Two by two refit error matrices crossing slope and center sources for the mixed target at three widths" style="max-width: 100%;">
  <figcaption><strong>Figure 4.</strong> Row-4 mixed-target dictionary swaps. Entries show two-seed mean midpoint MSE after detached readout refitting at cutoff 10⁻¹². Rows identify the center source and columns the slope source. The center source strongly controls error at widths 512 and 1024.</figcaption>
</figure>

These are interventions on final dictionaries, not reruns of training.
They establish a center-placement contribution to the final refit error in
these cases. They do not show that constraining centers during training
would preserve the same slope trajectory, and finite-precision refits may
use large coefficients.

## Late progress can erase an early advantage

The mixed-target width-1024 comparison illustrates the distinction. Keep
$A=\sqrt h$ and use the previously selected moving-center factor for each
slope prescription. The $h^{-2}$ prescription has already established nearly
its final median relative steepness by update 200. Its later error improvement
slows, while the $h^{-1}$ prescription closes the error gap.

**Table 8. Post-hoc trajectory example at $W=1024$, mixed target, $A=\sqrt h$.
Error columns average 2,000 post-update training MSEs and then both seeds;
steepness columns average the two seed medians.**

| $B$ | Selected $C$ | MSE, updates 8,001–10,000 | MSE, updates 18,001–20,000 | Median $\lvert h\gamma\rvert$ at 200 | Median $\lvert h\gamma\rvert$ at 20,000 |
|---|---|---:|---:|---:|---:|
| $h^{-1}$ | $1$ | $1.273\times10^{-5}$ | $9.475\times10^{-7}$ | 0.001113 | 0.02905 |
| $h^{-2}$ | $h$ | $1.672\times10^{-6}$ | $9.951\times10^{-7}$ | 2.88544 | 2.76679 |

The weaker slope factor has 7.61 times larger mean error in the earlier
window, but 0.952 times the error in the final window. Its mean error improves
13.4-fold between windows, versus 1.68-fold for the stronger factor. The
selected center factors differ, so this comparison describes the selected
trajectories rather than isolating the slope-rate effect.

Neither the nearly fixed median scale of one prescription nor the continuing
error decrease of the other identifies the full learning mechanism. Individual
slopes can change while their median stays fixed, and readout or center
learning can reduce error without acquiring better slopes. The
[trajectory record](late_trajectory_check.json) retains both seeds, intermediate
medians, exact windows, and input hashes. It reproduces the previously reported
final-window scores directly from the saved traces.

## Interpretation and remaining uncertainty

Useful scale acquisition means that the model can change its geometry in
response to approximation needs after the initial transient. A large slope
displacement, a particular terminal bandwidth, or low error after a fortunate
initial displacement is insufficient evidence. In particular, a reference
bandwidth that works for this one-dimensional construction is not a target
scale that learning should be forced to reach in other problems.

The results establish that readout speed changes the acquired geometry,
initial moment history can dominate its early scale, and center motion can
damage spatial coverage. They leave open whether a method makes sustained,
residual-driven scale adaptation easier. The mixed target needs fine
oscillations throughout the domain, so poor overlap or large gaps can matter
even when a median-bandwidth statistic looks favorable.

The relevant coupling is visible directly in the neuron's argument:

$$
\Delta[\gamma_j(u-x_j)]
\simeq (u-x_j)\Delta\gamma_j-\gamma_j\Delta x_j.
$$

Center motion must therefore be interpreted relative to feature width:
$|\gamma_j\Delta x_j|$, alongside spacing and spatial error, is more informative
than the factor $C$ alone. Equal nominal center rates can act very differently
on broad and narrow features. Controlling this quantity could address center
motion; it would not by itself establish responsive slope learning.

A discriminating follow-up would compare continued slope learning with slopes
frozen at the same post-transient state, and test whether new residual demands
elicit useful scale changes across different starting scales. The frozen-slope
branch would retain readout and, where applicable, center learning. Resetting
slope moments at that state could diagnose subsequent history dependence, but
cannot remove the benefit or harm of the initial displacement already taken.
These controls have not been run. The desired evidence is useful adaptation,
including broadening when needed, rather than simply more motion or steeper
features. Once the geometry is adequate, continued slope motion is not a
requirement; the question is whether it can respond when the residual exposes
an unmet approximation need.

The evidence does not yet identify the complete temporal cause of the
target-dependent readout preference. In particular, the crossed dictionaries
isolate a center-rate failure within row 4, while Table 4 compares different
readout rates. Two seeds and a fixed 20,000-update horizon support the reported
patterns, not population-level robustness, global rate optimality, or an
inverse-Hessian interpretation of the construction factors.

## Evidence and reproducibility

The analysis implementation is
[adam_center_bandwidth_analysis.py](../../../../../experiments/expD06_fixed_center_scales/adam_center_bandwidth_analysis.py),
commit `0bd291a6`. Run it from the repository root with the downloaded original
and center-sweep checkpoints present:

```bash
OPENBLAS_NUM_THREADS=2 JAX_PLATFORMS=cpu .venv/bin/python -m experiments.expD06_fixed_center_scales.adam_center_bandwidth_analysis
```

The [provenance record](provenance.json) retains the source and input-summary
hashes and local package versions. The original
[execution audit](../execution_audit.json) covers the training inputs and states.
The additional late-trajectory check reads the `mse` trace column for rows 2
and 4 in the recorded groups and `abs_lambda_q50` from their monitors. Its
JSON record specifies the exact windows, selected factors, and input hashes;
it is a direct extraction added after the original analysis command above.

The [analysis status](analysis_status.json) and
[verification record](verification.json) document completion and checks.
All 648 Adam outcomes are complete. Reconstructed bandwidth medians agree
with saved summaries; all 72 row-4 endpoint MSEs agree with the saved midpoint
evaluations. Residual spectral energies satisfy Parseval's identity. An
independent two-frequency signal verifies spectral bands and amplitudes.
The RMS initial relative-slope increment $h\Delta\gamma$ matches saved traces
in all 288 inspected uniform-factor cases. The analytical finite-epsilon
impulse response matches an explicit Adam recurrence to maximum absolute difference
$1.78\times10^{-15}$. The code compiles, and the four figures were visually
inspected before this report was authored directly.

The numerical evidence is available in
[profiled scores](profiled_scores.csv),
[prescription effects](profiled_effects.csv),
[joint winners](winners.csv),
[cross-seed selections](cross_seed.csv),
[endpoint geometry](geometry.csv),
[residual spectra](spectra.csv),
[initial-moment diagnostics](initial_moment_diagnostic.csv), and
[dictionary swaps](dictionary_swaps.csv).
The [interpretation checks](interpretation_checks.json) retain the comparison
counts and selected readout/geometry statistics used above. JSON equivalents
retain full precision; [spatial arrays](mixed_spatial.npz) retain the data for
Figure 3.
