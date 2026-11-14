# Loss-budget bounds for the learned slope scale

This study asks whether a conditional upper bound on the learned RMS slope
remains well below the QUILL construction scale across initialization and
training choices. The complete 3,456-run GD sweep reached 200k updates.
Of its post-30k intervals, 3,386 passed the numerical premise audit and 70
were unresolved. The constant ceiling exceeds QUILL in three valid Xavier
runs. The tighter bound using the actual loss decrease is below 14.7% of
QUILL for every valid interval. At epoch 200k, the mean and median RMS-gamma
ratios across GD runs are 2.02% and 0.908% of QUILL. The matched Adam sweep also completed
all 3,456 runs, but every post-30k interval violates a loss-based theorem premise.
Adam's final RMS-gamma ratios have mean 7.15% and median 2.81% of QUILL.
The previously emphasized 60.3% is the maximum across Adam runs and time,
not a typical population statistic. The longer-horizon and grid
checks are in progress after resuming an interrupted extension phase.
A separate checkpoint screen of the proposed momentum-augmented Adam
energy initially found energy increases in 2,162 of 3,456 runs. The subsequent
block experiment finds a resolved single-update energy increase in every
run. Grouping 100 updates restores valid conditional bounds for 98 runs
(2.84%), all at learning rate $10^{-4}$. Across those 98 runs, the tightest
validated RMS ceilings have mean 61.10% and median 59.17% of QUILL. These
selected-subset bounds do not establish a population-growth bound for the
full Adam sweep.

**Table 1. Quantities used throughout this report.** Slopes use the physical
input coordinate $x\in[-1,1]$.

| Symbol or term | Meaning |
|---|---|
| $W$ | Number of hidden tanh units |
| $\gamma_{\mathrm{RMS}}$ | $\|\gamma\|_2/\sqrt W$, the population RMS slope bounded by the theorem |
| Population mean / median | Mean or median of $\lvert\gamma_j\rvert$ across the $W$ neurons of one network |
| Across-run mean / median | Equal-weight summary of one scalar per run, normalized by its matched $\gamma_Q$ |
| $L$ | Half mean squared training residual |
| $E$ | $\sqrt{2L}$, the training residual RMS |
| $K_T$ | Largest measured gradient-direction ratio over the audited interval |
| $U_T$ | Constant RMS-slope ceiling for that interval |
| $V_T$ | RMS-slope bound retaining the actual loss decrease over the interval |
| $H_n$ | Candidate loss plus stored-momentum energy for Adam |
| $c_n^H$, $k_n^H$ | Energy decrease and outward slope growth, normalized by the squared actual update direction |
| $B$ | Number of native Adam updates in an audited block |
| $s_j$ | Net parameter displacement across block $j$, divided by the learning rate |
| $R_B$ | Analytic RMS excursion allowance between block endpoints |
| $\gamma_Q$ | Explicit QUILL construction reference $N/8$ |
| Valid | Every required update or block passed the numerical premises, with no unresolved check |
| Unresolved | At least one premise could not be distinguished from FP64 rounding |

## What is being tested

The [supplied note](source_note.pdf) bounds outward slope motion using the
remaining loss decrease. For GD with constant learning rate $\eta$, its
conditions are checked on every update, including

$$
L_n-L_{n+1}\ge\frac\eta2\|g_n\|^2,\qquad
k_n=\frac{E_n[-\langle\gamma_n,g_{\gamma,n}\rangle]_+}{\|g_n\|^2}.
$$

For each trajectory and horizon, we take
$K_T=\max_{n_0\le n<T}k_n$ and compute

$$
U_T=\sqrt{\gamma_{\mathrm{RMS},n_0}^2+
\frac{4K_TE_{n_0}+\eta E_{n_0}^2}{W}}.
$$

The primary interval starts at $n_0=30{,}000$, matching the note's restart
convention. A separate audit starts at initialization. The experiment also
evaluates

$$
V_T=\sqrt{\gamma_{\mathrm{RMS},n_0}^2+
\frac{4K_T(E_{n_0}-E_T)+2\eta(L_{n_0}-L_T)}{W}}.
$$

Loss monotonicity means this final-time expression bounds every earlier
RMS slope in the same audited interval. Thus
$\max_{n_0\le t\le T}\gamma_{\mathrm{RMS},t}\le V_T\le U_T$ when the
premises hold. The distinction matters: $U_T$ allocates the entire remaining
loss, whereas $V_T$ uses only the loss actually spent during the interval.
Neither use of a measured $K_T$ extrapolates beyond the audited horizon.

There is no globally fitted $K$ and no tuning of this constant to secure a
desired outcome. The measured $K_T$ is the smallest admissible constant for
the recorded interval. The scientific questions are how large it is, how it
changes with the horizon, and whether the resulting ceiling is informative.
A [shared-$K$ sensitivity curve](gd_analysis/gd_K_coverage.png) is a
secondary descriptive analysis.

The [general-direction proof](../../../../experiments/expD34_readout_race/gamma_budget_theory.md)
also covers Adam conditionally. It uses the actual bias-corrected Adam
direction, checks its alignment with the gradient and sufficient decrease,
and includes a measured coefficient for the squared slope step. The proof
was completed and checked within the 30-minute limit. Those additional
conditions are audited in the Adam runs reported below.

## Training protocol

The model is $q(x)=b+\sum_j w_j\tanh(\gamma_jx+\beta_j)$. All parameters
are trained jointly in FP64, using full-batch updates on 1,024 midpoint
samples. Each target is normalized to unit RMS on that training grid.
There is no stochastic layer or separate inference intervention. This is
a study of training dynamics, with no held-out accuracy claim.

The launched primary matrix is 32 targets, three widths, six initializations,
three seeds, and two learning rates: 3,456 trajectories per optimizer. The
constant rates are $10^{-4}$ and $10^{-3}$, with 200k updates per trajectory.
Every update uses all 1,024 training samples, so 200k updates are 200k
epochs. The parallel batch of 16 in the implementation contains independent
trajectories, not 16-sample minibatches. The primary bound interval covers
epochs 30k–200k. A failed interval means at least one failed premise check
within that interval, not a failure at every update.
Adam uses $(\beta_1,\beta_2)=(0.9,0.999)$, $\epsilon=10^{-8}$, and no weight
decay. Bound restarts preserve all model and optimizer state.

The predeclared budget gate selects five, three, or one paired seeds from
pilot timings with an Adam allowance. It selected three before submission.

The initializations are genuine FP64 PyTorch Linear defaults; the same draw
with slopes and hidden biases scaled by two or four; the paper's Xavier
draw; and that Xavier draw with slopes, hidden biases, and readout weights
scaled by $5/3$ or four. Readouts are unchanged in the two first-layer-only
scalings. Initial arrays are paired across targets and optimizers.

**Table 2. Construction references at matched hidden-unit budgets.**
Here $h=2/N$, $\lambda=1/4$, and $W=N+2R+1$.

| $W$ | $N$ | Halo $R$ per side | $\gamma_Q$ |
|---:|---:|---:|---:|
| 196 | 147 | 24 | 18.375 |
| 705 | 512 | 96 | 64 |
| 1409 | 1024 | 192 | 128 |

The 23 existing D34 targets span polynomials and polynomial mixtures,
oscillations, localized oscillations, a chirp, Runge, exponentials,
Gaussians, compact bumps, smooth steps, and kinks. Nine additions are
$\sin(32\pi x)$, $\sin(64\pi x)$, $\tanh(40(x-.31))$,
$\tanh(80(x-.31))$, $1/(1+100x^2)$, $1/(1+400x^2)$,
$\exp(-((x-.42)/.03)^2)$, $\operatorname{Ai}(8x)$, and $J_0(30x)$.
The exact target definitions are in the
[experiment source](../../../../experiments/expD34_readout_race/gamma_budget.py).
The note's original 24 definitions were unavailable; this is a new suite.

The predetermined longer-horizon subset contains mixed sine, moment9,
Runge, gauss_right, bump_right, step_right, kink_abs, and Airy, with seeds
0–1 and the same width, initialization, and learning-rate combinations.
Those continuations retain the 30k restart and extend to 500k and 1M.
The grid check doubles the sample count for mixed sine, step_right, and
Airy at widths 196 and 1409, seed 0, all six initializations, and rate
$10^{-3}$. It retains the original target normalization.

## Complete GD evidence through 200k

Of the 3,456 trajectories, 3,386 have valid 30k–200k intervals and 70 are
unresolved because the predicted decrease is too small for the FP64
difference-of-losses check. There are no resolved premise failures or
nonfinite trajectories. Of the valid intervals, 3,383 have
$U_T<\gamma_Q$. The median $U_T/\gamma_Q$ across valid intervals is 0.01831.

**Table 3. Initialization coverage and maximum post-30k bounds.** Each
setting has all 576 planned trajectories. Bound columns use only valid
intervals; the observed-gamma column includes every trajectory.

| Initialization | Valid / completed | Maximum $U_T/\gamma_Q$ | Maximum $V_T/\gamma_Q$ | Maximum observed $\gamma_{\mathrm{RMS}}/\gamma_Q$ |
|---|---:|---:|---:|---:|
| PyTorch default | 576 / 576 | 0.2918 | 0.06793 | 0.04055 |
| Hidden $\times2$ | 576 / 576 | 0.2323 | 0.11536 | 0.07179 |
| Hidden $\times4$ | 576 / 576 | 0.2499 | 0.14647 | 0.12755 |
| Xavier | 523 / 576 | 1.6881 | 0.04404 | 0.01970 |
| Xavier $\times5/3$ | 559 / 576 | 0.4558 | 0.05501 | 0.02508 |
| Xavier $\times4$ | 576 / 576 | 0.3931 | 0.06471 | 0.03535 |

All three constant-ceiling exceptions use moment5, width 196, and Xavier
initialization: seed 1 at rate $10^{-3}$ and seed 2 at both rates.
The largest exception is seed 1 at
rate $10^{-3}$. Its $K_T=54{,}439.39$ gives $U_T=31.0188$, above the
reference $18.375$. Its residual RMS decreases only from 0.8660229471 to
0.8660229321. Retaining this small decrease gives $V_T=0.0970847$, while
the observed RMS slope reaches 0.0970416. This is an informative bound on
the recorded interval even though the full remaining-loss ceiling is loose.

The gap between the two squared GD bounds is exactly
$U_T^2-V_T^2=(4K_TE_T+\eta E_T^2)/W$. In this case, nearly all the residual
present at the restart remains at 200k. Discarding that terminal residual
accounts for the large ceiling. This improvement uses the stronger
inequality already present in the supplied note.

<figure>
  <img src="xavier_case.png" alt="The diagnosed Xavier ceiling and all five initialization controls for the same target, width, seed, and learning rate" style="max-width: 100%;">
  <figcaption>The moment5 counterexample and its initialization controls, chosen after inspecting the broad sweep. Left: the constant ceiling U. Right: observed RMS gamma and the stronger bound V from the same theorem. Both panels use the same scale and the dashed QUILL reference. All six post-30k intervals pass the numerical premises. Some bound and observed curves nearly coincide. The 1k plotting cadence summarizes an audit performed at every update.</figcaption>
</figure>

Across all 3,386 valid post-30k intervals, $V_T/\gamma_Q$ ranges from
0.000290 to 0.146470, with median 0.009188. The largest observed RMS slope
across all 3,456 trajectories is 0.127546 of its reference. No measured
interval maximum exceeds $V_T$; the closest margin is
$-2.96\times10^{-15}$ in RMS-slope units.

The separate audit from initialization has the same valid/unresolved
counts. Its largest loss-dependent bound is $V_T/\gamma_Q=0.51414$, and
its largest constant ceiling is $U_T/\gamma_Q=1.84087$. Thus the stronger
bound remains below QUILL for every valid full-training interval as well.
The [status figure](gd_analysis/gd_status.png) includes all 3,456 runs.

<figure>
  <img src="gd_analysis/gd_ceilings.png" alt="Complete GD slope ceilings relative to QUILL at three widths, with valid and total run counts" style="max-width: 100%;">
  <figcaption>All 3,456 completed 30k–200k intervals. Colored points show valid constant ceilings divided by the matched QUILL reference. Black marks show median observed maximum RMS slopes. The dashed line is the reference scale. Labels give valid intervals over the full counts.</figcaption>
</figure>

<figure>
  <img src="gd_analysis/gd_loss_budget.png" alt="GD bounds retaining the measured loss decrease, relative to QUILL at three widths" style="max-width: 100%;">
  <figcaption>The loss-dependent bound V remains below the reference in every valid interval in the complete GD sweep. It bounds the maximum RMS slope over the entire recorded interval. Its tighter value is especially consequential when the residual barely decreases after the restart. Unresolved intervals are excluded from bound dots and retained in the displayed denominators.</figcaption>
</figure>

<figure>
  <img src="gd_analysis/gd_K_horizons.png" alt="Measured K across three horizons for the same completed trajectories" style="max-width: 100%;">
  <figcaption>Running maxima K are summarized over the same finite-K trajectories at each horizon. Solid lines are medians and dotted lines maxima. These are summaries across targets and seeds, not confidence intervals. Larger K can coexist with a useful ceiling because the ceiling also depends on residual, width, and initial slopes.</figcaption>
</figure>

## Complete Adam evidence through 200k

All 3,456 [primary Adam trajectories](adam_intervals.csv) completed 200k
updates. Every trajectory has a detected loss-based premise failure in both the
initialization–200k and 30k–200k intervals. None receives a theorem bound.
There are no nonfinite trajectories. The
[status figure](adam_analysis/adam_status.png) retains all six initialization
families and all 576 runs per family.

The final RMS gamma at epoch 200k, divided by the matched QUILL reference,
has across-run mean 0.071463 and median 0.028149. These summaries use all
3,456 runs, irrespective of premise status, with equal weight per run.
Taking each run's maximum over epochs 30k–200k instead gives mean
0.071511 and median 0.028149; this time maximization has little effect on
the aggregate values here.

The previously emphasized 60.3% is the largest of those per-run RMS
ratios: 0.60298. It is neither a population mean/median nor a maximum
individual neuron slope. The per-network quantity is
$\sqrt{W^{-1}\sum_j\gamma_j^2}/\gamma_Q$, followed by a maximum over time
and runs. This extreme is retained as a diagnostic, while the distribution
summaries describe typical behavior. The largest value occurs
for the narrow Gaussian, width 196, Xavier initialization, seed 2, and
rate $10^{-4}$. Its RMS gamma grows from 0.10275 at initialization to
11.07972 at 200k, compared with $\gamma_Q=18.375$. Native Adam therefore
does exhibit substantial slope growth in this campaign, even though every
recorded maximum remains below the matched construction reference.

**Table 4. Complete Adam initialization coverage and typical final RMS
gamma.** Values are percentages of the matched QUILL reference at epoch
200k, with equal weight per run and no premise-status filtering.

| Initialization | Premise failures / completed | Across-run mean (%) | Across-run median (%) |
|---|---:|---:|---:|
| PyTorch default | 576 / 576 | 7.526 | 3.466 |
| Hidden $\times2$ | 576 / 576 | 8.393 | 3.929 |
| Hidden $\times4$ | 576 / 576 | 10.150 | 5.108 |
| Xavier | 576 / 576 | 5.371 | 1.556 |
| Xavier $\times5/3$ | 576 / 576 | 5.560 | 1.736 |
| Xavier $\times4$ | 576 / 576 | 5.878 | 1.873 |

The width dependence is substantial. For widths 196, 705, and 1409,
respectively, the final RMS ratios have across-run means 17.04%, 3.140%,
and 1.260%, and medians 15.56%, 2.951%, and 1.100%. Each width has 1,152
runs. Pooling the three widths therefore summarizes a heterogeneous
matrix rather than a single architecture.

The [final Adam population measurements](adam_population_200k.csv) also
record the mean and median of absolute neuron slopes within each network.
These answer a different aggregation question from the mean and median of
RMS values across runs. The corresponding
[GD populations](gd_population_200k.csv) use the identical definition.
Absolute values measure slope size; signed values would mix size with
orientation.

**Table 4a. Population statistics at epoch 200,000.** First compute the
named statistic across a network's $W$ neurons and divide by its matched
$\gamma_Q$. Then take the mean or median of those 3,456 per-network
ratios. Entries are percentages, and each run receives equal weight.

| Optimizer | Statistic within each network | Mean across runs (%) | Median across runs (%) |
|---|---|---:|---:|
| GD | RMS slope | 2.015 | 0.908 |
| GD | Mean absolute slope | 1.698 | 0.782 |
| GD | Median absolute slope | 1.640 | 0.766 |
| Adam | RMS slope | 7.146 | 2.815 |
| Adam | Mean absolute slope | 4.746 | 1.777 |
| Adam | Median absolute slope | 3.273 | 1.111 |

For Adam at widths 196, 705, and 1409, respectively, the across-run mean
of population mean absolute slopes is 11.50%, 1.960%, and 0.7780% of
QUILL. The across-run median of population median absolute slopes is
6.062%, 0.7656%, and 0.2352%. These width-specific summaries accompany
the pooled values in the [structured summary](population_summary_200k.json).

For completeness, the exceptional narrow-Gaussian run with RMS ratio
60.30% has population mean and median absolute slopes of 52.06% and
53.13% of QUILL. Its extreme across-run RMS is therefore not caused by
one large neuron alone. It remains an unusual run, not the typical
population behavior reported in Table 4a.

The CPU [population collection](https://modal.com/apps/kinematic-pretrain/main/ap-aPKtpyCfUsO3BEAMSLiPQb)
reads the saved 200k parameter arrays directly; it does not retrain.
All 6,912 recomputed RMS values agree with the original interval records
to the checked FP64 tolerance. The `population` phase of the Modal
entrypoint reproduces the per-network measurements. The theorem's
premise failures remain separate from these unfiltered empirical
population summaries.

In the [paired optimizer comparison](adam_analysis/optimizer_comparison.csv),
Adam's observed maximum gamma exceeds GD's in 3,346 of 3,456 runs. The
median paired Adam/GD ratio is 3.3267. This is a descriptive comparison
over the fixed target and initialization matrix, with no inference beyond
the recorded horizons. The conditional theorem is supported for the valid
GD intervals; those loss-based assumptions do not support a corresponding
Adam claim. This does not test the augmented energy considered below.

<figure>
  <img src="adam_analysis/optimizer_comparison.png" alt="Observed gamma for all 3456 matched Adam and GD runs, with no valid paired theorem ceilings" style="max-width: 100%;">
  <figcaption>Each left-panel point matches the target, width, seed, initialization, and learning rate between optimizers over 30k–200k. Adam generally reaches larger RMS slopes. The diagonal denotes equal observed maxima. The right panel contains no bound points because every Adam interval has a detected premise failure; evaluating a formula after such a failure does not establish a bound.</figcaption>
</figure>

The [short Adam pilot](pilot_adam.json) passed FP64 checkpoint-continuation
checks at all three widths. In the interval from initialization through
2,000 updates, 34 of its 48 trajectories violated the general-direction
theorem's premises. There were no unresolved checks in this pilot. This
shows that the extension's assumptions need explicit empirical testing for
native Adam.

| Width | Pilot runs | Runs with a detected premise failure |
|---:|---:|---:|
| 196 | 16 | 9 |
| 705 | 16 | 11 |
| 1409 | 16 | 14 |

## Separate Adam test using stored-momentum energy

The original every-update Adam audit used $H=L$ and required positive
gradient alignment and sufficient loss decrease. It did not test the
proposed energy

$$
H_n=L_n+\frac{\beta\eta}{2(1-\beta)}
m_{n-1}^{\mathsf T}D_{n-1}m_{n-1},\qquad d_n=D_nm_n.
$$

Here $m_n$ is the uncorrected first moment after incorporating $g_n$,
and $D_n$ includes both bias corrections and the adaptive denominator.
The [expanded proof](../../../../experiments/expD34_readout_race/gamma_budget_theory.md)
derives the general energy lemma, the normalized-momentum corollary,
the fixed-preconditioner case, and the exact native-Adam energy balance.
For a positive interval minimum $c_H$ and an interval maximum $K_H$,
the constant ceiling becomes

$$
U_T^H=\sqrt{\gamma_{\mathrm{RMS},n_0}^2+
\frac{(2K_H/c_H)\sqrt{2H_{n_0}}+(\eta/c_H)H_{n_0}}{W}}.
$$

The [checkpoint diagnostic](adam_energy_checkpoints.csv) evaluates one
Adam update at each of 30k, 50k, and 100k for all 3,456 primary trajectories:
10,368 saved states. It retains the recorded model, gradient, moment
buffers, and global bias-correction clock. Loss and the energy identity
are recomputed independently in NumPy. Each sampled state records

$$
c_n^H=\frac{H_n-H_{n+1}}{\eta\|d_n\|^2},\qquad
k_n^H=\frac{\sqrt{2H_n}[-\langle\gamma_n,d_{\gamma,n}\rangle]_+}{\|d_n\|^2},
$$

as well as the dissipation, momentum-change, loss-remainder, and
preconditioner-change terms in the identity. A decrease within the
documented FP64 rounding scale is unresolved. This is a sparse screen:
a resolved negative value rules out monotonicity at that sampled state,
while three positive values do not establish a whole-interval theorem.

Of 10,368 sampled steps, 7,094 have resolved positive energy decrease,
3,272 have resolved negative decrease, and two are numerically unresolved.
The energy increases at least once in 2,162 runs. The remaining 1,294 runs
have positive decrease at all three sampled states, which left them as
candidates for a fuller audit. The subsequent block experiment below
finds an intervening single-update energy increase in every one of them.
The two unresolved
states belong to runs that also have a resolved negative sampled step.

**Table 5. Augmented-energy screen by initialization.** Each row contains
576 trajectories, with one update inspected at 30k, 50k, and 100k. No
whole-interval energy bound is inferred from this table.

| Initialization | At least one sampled energy increase | Three sampled energy decreases |
|---|---:|---:|
| PyTorch default | 358 | 218 |
| Hidden $\times2$ | 350 | 226 |
| Hidden $\times4$ | 357 | 219 |
| Xavier | 352 | 224 |
| Xavier $\times5/3$ | 362 | 214 |
| Xavier $\times4$ | 383 | 193 |

The sampled energy-increase counts are 777 of 1,728 runs at rate $10^{-4}$
and 1,385 of 1,728 at rate $10^{-3}$.

The positive-energy-decrease criterion passes 3,128 of the 6,400 sampled
failures of the original loss-based premises. That comparison changes both
the energy and the sufficient-decrease condition, so it cannot attribute
all those improvements to the kinetic term. Comparing simple monotonicity
for both quantities, $H$ decreases at 145 steps where $L$ increases, but
$H$ increases at 343 steps where $L$ decreases. The proposed energy
therefore does not uniformly improve monotonicity in this screen.

It still fails the positive-$c_H$ premise in many trajectories. In 3,271
of the 3,272 sampled energy increases, the first-order loss remainder
alone exceeds the sum
of the positive dissipation and momentum-change terms. The preconditioner
change can contribute, but it is not the principal obstacle in these
sampled failures.

The maximum normalized energy-identity discrepancy is
$2.08\times10^{-16}$. Every resolved negative decrease exceeds the
diagnostic's rounding scale by at least a factor of 109. In
[72 extended-precision rechecks](adam_energy_extended.json), the 36 selected
negative and 36 selected positive decreases all retain their signs.
Selections use the most negative and smallest positive sampled $c_n^H$
in each width/initialization/learning-rate group. This strengthens the
local diagnosis without changing the sparse coverage.

The dependence on $K_H/c_H$ also matters for the sampled-positive runs.
For each of these 1,294 runs, an
[optimistic constant-ceiling value](adam_energy_optimistic_ceilings.csv)
uses the minimum $c_n^H$ and maximum $k_n^H$ over only the three samples,
together with the actual energy and RMS gamma at 30k. If the whole interval
were valid, its true minimum $c_H$ could only be smaller and its maximum
$K_H$ larger; hence this calculation is a lower estimate of the resulting
constant ceiling, not an upper bound on gamma.

Even these optimistic values exceed or equal QUILL in 39 runs. The largest
is 11.0645 times QUILL for sine32, width 196, Xavier $\times5/3$, seed 0,
and rate $10^{-4}$: the sampled $K_H=7.44654$ is paired with
$c_H=1.83502\times10^{-6}$, giving $K_H/c_H=4.05800\times10^6$.
The remaining 1,255 optimistic values below QUILL did not establish a
bound, because this screen did not test intervening updates. This conclusion concerns
the constant ceiling; a loss-dependent energy bound would additionally
need the terminal energy and valid premises throughout its interval.

The [numerical summary](adam_energy_summary.json) preserves the counts and
quantiles. This diagnostic is an additional test of a user-proposed
energy, not a replacement or relabeling of the completed loss-based audit.
The CPU [energy-check run](https://modal.com/apps/kinematic-pretrain/main/ap-9TYOUjeBNeR2ZSoxnBm8wj)
used diagnostic/proof revision `13af02d9` and the unchanged training
checkpoints. Reproduce its measurements with the `energy_check_adam` phase
of the existing Modal entrypoint.

## Block energy decrease on Adam continuations

The first alternative Adam argument tests whether grouping updates restores
an informative slope budget. Individual loss or augmented-energy increases
are allowed inside a block. The actual net direction is
$s_j=(\theta_{t_j}-\theta_{t_j+B})/\eta$, with all optimizer buffers and the
global bias-correction clock retained. The
[block derivation](../../../../experiments/expD34_readout_race/gamma_budget_theory.md#block-endpoints-and-excursions-between-them)
applies the general energy lemma to this direction, for both loss and the
previous-preconditioner momentum energy. It requires positive block energy
decrease relative to $\eta\|s_j\|^2$ and a bounded outward-growth coefficient.
The squared norm of the net direction retains cancellation between updates.

Endpoint bounds also cover intermediate epochs after adding

$$
R_B=\eta\lfloor B/2\rfloor
\frac{1-\beta_1}{\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}}.
$$

This is an analytic consequence of Adam's moment sums and zero native
initial buffers. It does not assume the observed gamma maximum. For
$B=100$ and $\eta=10^{-3}$, $R_B=0.363515$, or 1.98% of the smallest
QUILL reference. All reported block ceilings include this allowance.
An RMS ceiling also bounds the population mean absolute slope; multiplying
it by $\sqrt2$ bounds the population median absolute slope.

The initial screen replays 1,000 updates from each of epochs 30k, 50k, and
100k for all 3,456 primary Adam configurations. Blocks have lengths 10,
50, and 100, with length 1 as a control. Every block in each replayed
window is audited. This produces 82,944
[records for the tested windows, block lengths, and energies](adam_block_screen.csv.gz),
preserved as compressed CSV. A setting must pass all three windows to
proceed to continuous replay; success here
does not establish its premises over the intervening epochs. This is an
exploratory analysis of training trajectories, with no held-out evaluation.

**Table 6. Runs passing all three short windows, out of 3,456 per setting.**
The screen checks 3,000 native updates per run. These counts are candidates
for a full-interval theorem, not full-interval certificates.

| Block length | Loss energy | Momentum energy |
|---|---:|---:|
| 1 | 60 | 38 |
| 10 | 156 | 94 |
| 50 | 431 | 344 |
| 100 | 631 | 530 |

There are 631 distinct candidate runs and 2,284 candidate settings. Their
[continuous 30k--200k audit](adam_block_full.csv) is complete. Each selected
setting is checked at every aligned block endpoint. A batch stops early
when every selected setting has already failed or become numerically
unresolved; such a prefix cannot supply a full-interval bound. There are
no unresolved or nonfinite outcomes in this completed block experiment.
Combining failures found in the short windows with the continuous audit
classifies every run for every tested block/energy setting.

**Table 7. Runs with valid continuous 30k--200k bounds, out of 3,456 per
setting.** Each valid interval includes an analytic allowance for all
within-block iterates. All other runs have at least one resolved failed
premise; passing the short screen was insufficient.

| Block length | Loss energy | Momentum energy |
|---|---:|---:|
| 1 | 0 | 0 |
| 10 | 2 | 0 |
| 50 | 49 | 23 |
| 100 | 98 | 60 |

The union of successful settings contains 98 distinct runs (2.84% of
3,456). All use learning rate $10^{-4}$, and all pass the 100-step loss
test. Momentum energy adds no new covered trajectory in this experiment.
The 98 runs include all six initialization families: 15 default, 8
Hidden $\times2$, 4 Hidden $\times4$, 23 Xavier, 24 Xavier $\times5/3$,
and 24 Xavier $\times4$. There are 576 tested runs per initialization.

For each covered run, choose the smallest validated RMS ceiling among
its passing settings. This finite-interval choice preserves the conditional
bound; it does not establish constants for future training. The
[selected bounds](adam_block_best_valid.csv) have across-run mean 61.10%
and median 59.17% of QUILL. Their corresponding constant ceilings that
discard terminal energy have mean 67.66% and median 69.62%. These are
statistics of bounds on a selected subset, not population statistics of
all 3,456 learned networks.

**Table 8. Coverage and typical tightest validated RMS ceiling by width.**
Each width has 1,152 tested runs. Mean and median summarize only its valid
runs, and include the excursion allowance. Percentages are relative to
the width's matched QUILL reference.

| Width | Valid runs / tested | Mean ceiling (%) | Median ceiling (%) |
|---|---:|---:|---:|
| 196 | 57 / 1,152 | 90.77 | 80.74 |
| 705 | 28 / 1,152 | 25.69 | 15.89 |
| 1409 | 13 / 1,152 | 7.26 | 3.90 |

The RMS ceilings imply a population mean absolute slope below QUILL for
85 runs. The conservative inequality
$\operatorname{median}_j |\gamma_j|\le\sqrt2\,\gamma_{\mathrm{RMS}}$
gives a population median below QUILL for 59 runs. The remaining trajectories do not receive those
conclusions from this argument. The full-sweep observed population
statistics remain those in Table 4a; statistics of the selected 98 runs
are conditional on passing the premises.

The block argument therefore supplies a limited finite-horizon rescue,
with stronger relative separation at the larger widths. It does not
support the desired comprehensive Adam bound. For the valid 100-step
loss intervals at width 196, the median $K$ is 0.0271 and the median
$c_{\min}$ is $7.00\times10^{-7}$; the ceiling depends on $K/c_{\min}$.
The excursion allowance for these $10^{-4}$-rate runs is at most 0.198%
of QUILL, so it is not the dominant source of the loose ceilings.
This experiment examines fixed block lengths through 100; it does not
rule out longer or adaptive blocks, a controlled cumulative-deficit
argument, or a different energy.

The block implementation preserves the unchanged production update kernel.
Checks against independent NumPy updates, resumed execution, zero updates,
energy reversals, and packed checkpoint selection passed. Each GPU screen
bundle also compares a 100-update instrumented replay with the unchanged
production kernel at the same saved state. All 567 distinct continuous
replays that reach 200k exactly match the original checkpoint's RMS,
population mean absolute slope, and population median absolute slope.
The maximum normalized block-update identity discrepancy is
$4.33\times10^{-16}$. Every reported valid ceiling covers the recorded
within-block RMS maximum. Classification uses the same FP64 resolution
policy as the energy audit; it is not interval arithmetic. The
[numeric summary](adam_block_summary.json) and
[per-setting table](adam_block_summary.csv) preserve coverage and bounds.
All 232 valid setting/interval ceilings were also
[independently recomputed](adam_block_verification.json) from the scalar
evidence; their maximum discrepancy is $4.45\times10^{-16}$.

The [screen run](https://modal.com/apps/kinematic-pretrain/main/ap-DpAtvxbDvvicB65LIOCkIl)
and [continuous replay](https://modal.com/apps/kinematic-pretrain/main/ap-PyiiVJWhzU8clhqFCgEHxV)
use the `block_screen` and `block_full` phases of the existing Modal runner.
Their ledgers reserve $7.04 and $19.84, respectively, within the original
$300 campaign cap. These are conservative reservations, not invoices.

## Longer-horizon evidence collected before recovery

The [saved longer-run GD measurements](long_gd_intervals.csv) contain 480
trajectories through 500k updates and 432 through 1M, from the predetermined
576-run continuation cohort. At 1M, 422 post-30k intervals are valid and
10 are unresolved; there are no detected premise failures in this subset.
The maximum observed RMS gamma is 0.13831 of QUILL. The largest valid
loss-dependent bound is $V_T/\gamma_Q=0.21022$.

One valid 1M interval has $U_T/\gamma_Q=1.35756$: moment9, width 196,
Xavier $\times4$, seed 0, and rate $10^{-3}$. Its tighter bound is
$V_T/\gamma_Q=0.02847$, and the observed maximum is 0.02219. This is
additional evidence that the constant ceiling can lose usefulness as the
audited horizon grows while the loss-dependent bound remains informative.

<figure>
  <img src="long_gd_analysis/gd_loss_budget.png" alt="Loss-dependent GD bounds for the incomplete 432-run one-million-step snapshot" style="max-width: 100%;">
  <figcaption>The 30k–1M loss-dependent bounds remain below QUILL for all 422 valid intervals collected before recovery. The snapshot covers 432 of 576 planned continuations. Width 705 is especially incomplete; labels report valid over available runs, and zero available runs indicate missing evidence. The remaining runs are being resumed from saved checkpoints.</figcaption>
</figure>

The [checkpoint progress](long_gd_progress.json) records the exact partial
coverage. These results must not be read as a completed continuation or
grid study. No longer-run Adam or completed grid comparison has yet been
incorporated into this report.

## Verification and numerical interpretation

Eighteen local checks passed: native GD/Adam agreement with PyTorch, agreement
with an independent NumPy gradient and running-maximum calculation,
initializer pairing and target normalization, stationary states, deliberate
descent failures, unresolved tiny gradients, restart semantics, and on-disk
checkpoint continuation, independent saved-state diagnostics, and the
phase-order, worker-limit, and budget gates. Recovery checks also verify
that completed calls are skipped, live calls prevent a duplicate launch,
and all prior reservations remain charged. Additional checks verify the
augmented-energy identity against native Adam at optimizer ages 0, 17,
and 30k, zero-buffer initialization, stationary updates, and an explicit
large-step energy failure. The H100 pilot passed at all
three widths. Its
largest normalized slope-energy identity discrepancy was
$2.47\times10^{-16}$, and its interrupted continuations matched the
uninterrupted runs within the stated FP64 tolerances.

An [independent CPU recheck](gd_state_rechecks.json) examined 18 peak-$K$
states, selected by the largest valid constant ceiling in each available
width/initialization group, and the first flagged state of each of the 70
unresolved runs. NumPy long double on this worker has 63 fraction bits.
The recomputed peak ratios agree with the GPU audit to a maximum relative
difference of $8.92\times10^{-12}$. All 88 local extended-precision steps
have resolved positive sufficient-decrease slack. These are diagnostics at
selected saved states, using an extended-precision gradient and update;
they do not certify or relabel the production intervals.

The production kernel audits every update; 1k trace sampling and 10k
checkpoint storage do not subsample the premise checks. The code records
first failures, counts, extrema, and states surrounding detected failures.
Near-zero decrease slacks are separately marked unresolved using the
rounding scale documented in the proof. No diagnostic denominator is
replaced by a numerical regularizer.

This is a numerical audit, not an outward-rounded mathematical certificate.
The bounds apply to the checked intervals, and the observed $K_T$ may grow
on longer intervals. The reported comparison concerns the RMS slope scale.

## Reproducibility and execution

The [GD configuration](configuration_gd.json) and
[Adam configuration](configuration_adam.json) fix the paired run matrices
and source hashes. [Pilot evidence](pilot.json),
[per-interval measurements](gd_intervals.csv), and
[group summaries](gd_analysis/group_summary.csv) accompany the figures.
Full optimizer checkpoints and traces are stored in Modal Volume
`gamma-loss-budget`, under `gamma-20261113`.
Initial arrays were generated with PyTorch 2.4.1 and NumPy 2.5.1. The
numerical environment uses JAX 0.11.1 and SciPy 1.18.0; the launcher uses
Modal 1.5.5, and figures use Matplotlib 3.11.0.

The [completed GD Modal run](https://modal.com/apps/kinematic-pretrain/main/ap-gGMKZShHw71Q9EGCpzCt93)
used at most four H100 workers. Its [ledger](ledger_gd.json) records all nine
calls complete and $60.64 in reservations. Measured worker runtimes imply
$19.28 at the configured resource rate, before orchestration and startup
overhead; this estimate is not an invoice. The total authorized cap is $300, allocated
as $120 each for primary GD and Adam, $40 for continuations/grid checks,
and $20 for pilot and analysis overhead. Reservations are recorded before
submitting calls and are not refunded automatically. The pilot estimated
$40.50 for the three-seed GD computation before overhead; this is not an invoice.
Reservations use $0.00118492 per worker-second for an H100, four physical
CPU cores, and 16 GiB of RAM at the
[published Modal rates](https://modal.com/pricing), checked November 13, 2026.

The [completed Adam phase](https://modal.com/apps/kinematic-pretrain/main/ap-4VBfBJqp6twAk1a4Mjid0R)
started after every GD worker completed. Its [ledger](ledger_adam.json)
records $72.81 in reservations and all nine calls complete. Its measured
worker runtimes imply $20.42 before orchestration and startup overhead.

The [original continuation/grid app](https://modal.com/apps/kinematic-pretrain/main/ap-5O6pu6JniBGz93RTDM3vlY)
was interrupted. Logs record scheduling delays, two worker deadline
cancellations, and cancellation of the coordinator. The exact cause of
the coordinator cancellation is unresolved. The
[ledger before recovery](ledger_extensions_before_resume.json) retained
$20.09 in reservations, including its unfinished calls.

The [resumed continuation/grid phase](https://modal.com/apps/kinematic-pretrain/main/ap-UlLXTYDmDusCuMUCiPNEpI)
polls outstanding calls, skips the three completed bundles, and continues
unfinished trajectories from the saved full training and audit state.
The [first recovery ledger](ledger_extensions_recovery.json) preserves all
old charges and records the new reservations. Its extension cap is $146.55,
transferred from the primary phases' unreserved allocations; the total
campaign cap remains $300. Each remaining longer-run call reserves up to
7,100 seconds to allow for scheduling and checkpoint setup. At most four
GPU workers run concurrently. Recovery code is committed as `8fb15026`;
the numerical kernel hash is unchanged.

The [replacement final numerical collection](https://modal.com/apps/kinematic-pretrain/main/ap-VySAZUON6jPVNtu9i8CxiN)
is queued on CPU. Recovery and collection use detached app launches so
that a local client disconnection does not stop the active remote function.
Collection will preserve every recorded status, create the final
CSV summaries and figures in the Volume's `gamma-20261113/analysis`
directory, and download them to the local `completed` subdirectory.
This inspected report describes the complete primary GD and Adam sweeps
and the incomplete longer-run GD snapshot identified above. Later numerical
artifacts do not automatically rewrite its interpretation.

From an environment containing the pinned dependencies, use:

```bash
modal run --profile kinematic-pretrain -m experiments.expD34_readout_race.gamma_budget_modal --phase collect_gd
python -m experiments.expD34_readout_race.gamma_budget_analysis --input results/checkpoint_D_optimizers/expD34_readout_race/gamma_loss_budget/gd_intervals.csv --output results/checkpoint_D_optimizers/expD34_readout_race/gamma_loss_budget/gd_analysis
python -m pytest tests/test_gamma_budget.py -q
```

Collection reads existing evidence. Reissuing an already submitted training
phase is refused while its budget ledger exists. Reports are authored
directly in Markdown after inspecting numerical outputs and figures.
