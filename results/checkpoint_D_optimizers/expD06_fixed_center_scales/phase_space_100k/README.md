# Adam geometry and readout learning through 100k

The newer [base-learning-rate study](../base_lr_100k/README.md) holds slope
factor $1/h$ fixed and compares five base rates, two readout factors, and two
center factors on Runge, mixed, and five-sine, with two seeds through 100k.
It finds that the preferred readout factor depends on the target even after
base-rate tuning.

The [slope-movement and bandwidth follow-up](bandwidth_motion/README.md)
quantifies parameter motion, compares tanh transition bandwidths with the
target frequencies, and provides separate neuron trajectories for all four
targets. It finds substantial slope motion under both factors, much greater
center redistribution under $1/h$, and overlapping frequency contributions.

**A small executed/refit gap can accompany either useful learning or a persistent
plateau. Its evolution matters more than its size.** The stronger slope factor
$1/h^2$ continues improving the Runge dictionary and retains the better smoothed
Runge accuracy. On mixed, it instead settles almost exactly onto a stationary,
much poorer refit curve. The $1/h$ factor learns faster after 20k on both new
multisine targets and finishes better in both seeds, although their errors
remain far above high precision.

The most informative late event is five-sine seed 0 with $1/h$: from 75k to
100k, executed midpoint MSE falls **301-fold** and refit MSE falls **127-fold**.
The trajectory approaches the diagonal while the diagonal point itself moves
to much lower error. Seed 1 has almost the same median and RMS slope scale at
100k, but a dictionary error roughly **814 times larger**. This is a concrete
reason to retain center placement, distributions, and per-frequency errors
instead of treating a scalar bandwidth statistic as the state of learning.

All **16 trajectories completed 100,000 updates without nonfinite failure**.
This report extends the matched runs in
[Figure 10 of the 20k report](../center_wiggle_20k/README.md) and adds the
three- and five-sine targets. The analysis contains 336 saved dictionaries and
1,008 detached refits. Two seeds give descriptive paired comparisons, not a
population-level ranking of preconditioners.

## What was run and what the measurements mean

Every trajectory uses Adam with $W=512$, readout factor $h$, learnable-center
factor $\sqrt h$, and slope factor either $1/h$ (`h_inv_h`) or $1/h^2$
(`h_inv_h2`). “Weaker” and “stronger” below refer to these two slope factors.
Runge and mixed resume their original 20k parameters **and full
Adam state**. The new targets start from scratch with seeds 0 and 1:

$$
f_S(x)=\sqrt{\frac{2}{\lvert S\rvert}}\sum_{k\in S}\sin(2\pi kx),
\qquad S_3=\{1,4,16\},\quad S_5=\{1,2,4,8,16\}.
$$

Both have unit continuous RMS, equal energy per component, and zero phases on
$[-1,1]$. Shared frequencies have different amplitudes in the two targets
because of this normalization. The original mixed target has frequencies 1
and 10, with a much smaller high-frequency component; it is not an equal-energy
two-sine version of the new targets.

The construction has $N=467$ and $h=2/467$. Training uses 7,473 endpoint-inclusive
uniform samples. The highest new frequency, 16 cycles per unit length, has
233.5 training intervals and 14.59375 reference center spacings per cycle. It
is well below the training-grid Nyquist frequency of 1,868 cycles per unit
length. Learned centers can subsequently become nonuniform.

Initialization is the existing scale-aware `xavier_a_reference` initialization:
$s_W=\sqrt{2/(W+1)}$, $\gamma_j=(5/3)s_W\lvert z_j\rvert$,
$c_j=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j)$, zero bias, and
construction centers, with independent standard normal $z_j,\xi_j$. Initial
physical parameters are exactly paired across targets and prescriptions for
each seed. The fixed $\alpha_j$ are the construction reference allowances.

The constant base Adam rate is 0.001, with betas $(0.9,0.999)$ and epsilon
$10^{-8}$. Factors multiply the normalized Adam direction. Physical rates are
$4.2826552463\times10^{-6}$ for readout and bias,
$6.5441999100\times10^{-5}$ for centers, and either 0.2335 or 54.52225 for
slopes. All parameters update simultaneously in FP64. No schedules, moment
resets, or live readout solves were introduced. The
[protocol](../../../../experiments/expD06_fixed_center_scales/PHASE_SPACE_100K.md)
and [16-case manifest](manifest.csv) specify the comparison completely.

| Measurement | Meaning |
|---|---|
| Trailing-window MSE $\bar E_{2k}(t)$ | Mean training MSE over updates $t-1999$ through $t$; the main accuracy score |
| Executed error $E(t)$ | The trained network's MSE on 32,768 midpoint samples at exactly update $t$ |
| Refit error $R(t)$ | Midpoint MSE after an offline readout fit, holding that checkpoint's centers and slopes fixed |
| Gap $E/R$ | Available improvement from the numerical readout fit at the current geometry |
| Scale $\lambda_j$ | $\lvert h\gamma_j\rvert$, using the original construction spacing $h$ |
| Contribution weight | $\lvert c_j\rvert\operatorname{std}_x[\tanh(\gamma_j(x-x_j))]$, normalized within each run |

Both coordinates of a phase-space point use the **same learned centers and
slopes**. Only the readout is replaced for the detached diagnostic. Every
training trajectory in this report learns its centers. Refit solutions never
feed back into training.

## Accuracy and learning speed

**Table 1. Two-seed arithmetic means of trailing 2k-update training MSE.** Each
cell averages the two seeds at the stated training age. The last column is the
50k score divided by the 100k score, so values above one indicate improvement
in the second half of training.

| Target | Slope factor | 20k | 50k | 100k | Improvement, 50k–100k |
|---|---|---:|---:|---:|---:|
| Runge | $1/h$ | $1.651\times10^{-7}$ | $3.361\times10^{-8}$ | $1.233\times10^{-8}$ | $2.72\times$ |
| Runge | $1/h^2$ | $2.815\times10^{-8}$ | $3.191\times10^{-9}$ | $2.417\times10^{-9}$ | $1.32\times$ |
| Mixed | $1/h$ | $4.184\times10^{-4}$ | $9.457\times10^{-7}$ | $1.493\times10^{-7}$ | $6.33\times$ |
| Mixed | $1/h^2$ | $1.154\times10^{-3}$ | $1.047372\times10^{-3}$ | $1.047267\times10^{-3}$ | $1.00010\times$ |
| Three sines | $1/h$ | $2.106\times10^{-1}$ | $5.636\times10^{-2}$ | $2.037\times10^{-2}$ | $2.77\times$ |
| Three sines | $1/h^2$ | $1.504\times10^{-1}$ | $1.106\times10^{-1}$ | $1.008\times10^{-1}$ | $1.10\times$ |
| Five sines | $1/h$ | $1.705\times10^{-1}$ | $1.916\times10^{-2}$ | $4.759\times10^{-3}$ | $4.03\times$ |
| Five sines | $1/h^2$ | $1.295\times10^{-1}$ | $6.945\times10^{-2}$ | $4.984\times10^{-2}$ | $1.39\times$ |

The stronger slope factor wins the 20k comparison on both new targets, but the
weaker factor wins by 50k and remains better at 100k. That reversal occurs in
both seeds. On Runge, $1/h^2$ remains better in both seeds under the window
score, even though $1/h$ has the faster *relative* window-error reduction from
50k to 100k. On mixed, the stronger arm's late improvement is only about 0.01%.

![Training-window error histories for all four targets and both individual seeds](figures/window_errors.png)

**Figure 1. Accuracy through training.** Blue is slope factor $1/h$; orange is
$1/h^2$. Solid and dashed lines distinguish seeds 0 and 1. Each plotted value
averages the preceding 2,000 training updates; the plot displays this curve
every 100 updates. Vertical guides mark 20k and 50k. The substantial five-sine
seed difference is visible rather than absorbed into a mean.

First-passage times use every complete 2k window, with no plotting subsampling.
Both strong-slope Runge seeds first reach $10^{-8}$ at 23,630 and 24,944 updates.
The weak-slope Runge seeds reach it at “unreached” and 48,387. Five-sine weak
seed 0 first reaches $10^{-4}$ at 90,405; seed 1 does not reach it. **No
trajectory reaches a 2k-window MSE of $10^{-10}$ by 100k.** All four thresholds
($10^{-4},10^{-6},10^{-8},10^{-10}$), including every unreached case, are retained
in [the per-seed endpoint records](analysis/endpoints.json).

## What the executed/refit paths resolve

In Figures 2 and 3, moving left improves the numerical dictionary error;
moving down improves the executed function. Arrows follow time. A trajectory
can move down toward a fixed refit, move down and left with an improving refit,
or remain near a stationary diagonal point. Panel axis ranges differ, so
visual path length is not a learning-speed metric. The
[numeric summaries](analysis/summary.json) give changes in log-error per 1,000
updates over 20k–50k, 50k–100k, and 20k–100k.

![Individual-seed executed/refit paths for the resumed Runge and mixed trajectories](figures/phase_runge_mixed.png)

**Figure 2. The original Figure 10 runs continued to 100k.** Each panel is one
target and one seed. Color identifies the slope factor. Markers label 1k, 20k,
50k, and 100k; smaller points and arrows include the intervening saved
checkpoints. The square marks the 20k continuation boundary. The dotted line
is $E=R$. Readouts use the primary relative SVD cutoff $10^{-12}$.

For **Runge with $1/h^2$**, mean executed midpoint error falls from
$1.838\times10^{-8}$ at 20k to $6.152\times10^{-10}$ at 100k. Mean refit error
falls from $1.170\times10^{-8}$ to $4.721\times10^{-10}$, a 24.8-fold dictionary
improvement. Thus the high-scale regime supports useful continued geometry
learning. It slows substantially after 50k: the smoothed training score improves
only 1.32-fold during the remaining 50k updates.

For **Runge with $1/h$**, primary refits remain around $10^{-21}$ MSE, far below
executed errors. The window score improves, but instantaneous errors oscillate:
seed 0 ends at $4.273\times10^{-8}$ while seed 1 ends at
$6.759\times10^{-11}$. These endpoints are why the phase plots and Table 1 can
appear to rank the seeds differently. The large numerical readout opportunity
does not itself guarantee fast exploitation by joint Adam training.

For **mixed with $1/h^2$**, the two 100k executed/refit pairs are approximately
$(1.2441\times10^{-3},1.2441\times10^{-3})$ and
$(8.5070\times10^{-4},8.5070\times10^{-4})$. The refit barely changes after
50k. This is a persistent approximation plateau over the measured interval.
It is not complete parameter immobility: between 95k and 100k, RMS net changes
in $h\gamma$ are 0.0118 and 0.0120, and about 6.1% of neurons change slope by
more than 1%. That motion makes almost no improvement to the refit.

For **mixed with $1/h$**, both coordinates continue falling. From 20k to 100k,
the mean window error improves about 2,801-fold and the mean primary refit
about 9,471-fold. The two seeds still have different final readout gaps, and
the precise gap is sensitive to the refit cutoff.

![Individual-seed executed/refit paths for the fresh three-sine and five-sine trajectories](figures/phase_sines.png)

**Figure 3. New multisine trajectories from scratch.** Axes and markers have the
same meaning as Figure 2. The 20k square is an age marker for these runs; their
training began at zero. Three-sine $1/h^2$ approaches a refit near $10^{-1}$,
whereas $1/h$ continues improving both the function and dictionary. Five-sine
weak seed 0 eventually follows a rapidly improving refit toward the diagonal.

The early rightward motion is also informative. For three-sine strong seed 0,
executed error improves from 0.854 at 1k to 0.147 at 20k, while refit error
**worsens** from 0.0137 to 0.1058. Both new targets and both strong-arm seeds
show this early loss of refit quality, at every tested cutoff. Those fits have
large coefficient norms, but the direction of the change is stable across
cutoffs. Thus part of the early gap closure accompanies a worse numerical
dictionary, even as the current readout's function improves.

The five-sine seed-0 event distinguishes useful late adaptation from merely
closing a readout gap. From 75k to 100k, $E$ falls from
$2.396\times10^{-3}$ to $7.952\times10^{-6}$, and $R$ falls from
$9.375\times10^{-4}$ to $7.371\times10^{-6}$. The gap rises temporarily from
2.56 at 75k to 6.22 at 80k as the dictionary improves ahead of the readout, then
closes to 1.079 at 100k. Neither “stay near the diagonal” nor “maintain a large
gap” describes the entire useful trajectory.

**Table 2. Five-sine $1/h$ endpoints, one row per seed.** These are instantaneous
midpoint errors, not Table 1's smoothed training scores. The center-free interval
is the largest gap after sorting centers inside $[-1,1]$ and inserting both
domain boundaries; it measures spatial placement, not feature influence.

| Seed | Executed $E$ | Refit $R$ | $E/R$ | Median $\lambda$ | RMS $\lambda$ | Largest center-free interval / $h$ |
|---|---:|---:|---:|---:|---:|---:|
| 0 | $7.952\times10^{-6}$ | $7.371\times10^{-6}$ | 1.079 | 1.743 | 1.861 | 4.29 |
| 1 | $9.111\times10^{-3}$ | $5.997\times10^{-3}$ | 1.519 | 1.772 | 1.944 | 21.74 |

The scale summaries are close, while the dictionaries are very different.
Seed 0's largest center-free interval shrinks from $12.42h$ at 75k to $4.29h$
at 100k; seed 1 retains a boundary interval near $21.5h$–$21.7h$. Seed 0's median
scale changes only from 1.836 to 1.743 during its 127-fold refit improvement.
This associates improved spatial placement with the late improvement, but it
does not isolate the causal effects of centers, slopes, or their interaction.
The [geometry comparisons](analysis/geometry_comparisons.json) retain the
values and gap endpoints.

## Scale populations and frequency contributions

The full distributions show target-dependent scale acquisition. With $1/h$,
many neurons initially remain at very small scales, then join the larger-scale
population. Some keep nearly flat features with little contribution. With
$1/h^2$, the initial concentration near 1.4 remains prominent on Runge and
mixed, while the new targets drive a much wider spread above it and subsequent
broadening of many features. These are changes within the inherited trajectories;
they do not establish a target-independent ability to find optimal scales.

**Table 3. Contribution-weighted median $\lambda$ at 100k.** Each pair lists
seed 0 and seed 1 separately. The weights describe executed neuron output
magnitudes after centering; they ignore cancellation and are not unique
importance scores.

| Target | Slope factor $1/h$ | Slope factor $1/h^2$ |
|---|---|---|
| Runge | 0.099, 0.093 | 1.234, 1.202 |
| Mixed | 0.531, 0.540 | 1.454, 1.449 |
| Three sines | 2.140, 1.812 | 3.620, 3.559 |
| Five sines | 1.710, 1.769 | 3.444, 2.415 |

Here $h$ remains the original construction spacing. The actual learned neighbor
gaps change, so $\lambda$ alone does not describe local overlap between
features. These medians are descriptive, not estimates of an optimal scale.

![Five-sine center and scale distributions at 1k, 20k, 50k, and 100k](figures/geometry_five_sine.png)

**Figure 4. Five-sine geometry over time.** Horizontal position is the learned
center and vertical position is the magnitude of its relative slope. Circles
and triangles distinguish seeds. Color is the normalized centered-contribution
weight. Columns use different vertical ranges. All neurons, including nearly
flat and low-contribution halo neurons, are retained. Axes are linear below
0.001 and logarithmic above it.

![Five-sine count and contribution-weighted scale distributions shown separately for each seed](figures/cdf_five_sine.png)

**Figure 5. Counts versus contribution weights.** For each horizontal scale
threshold, solid curves count the fraction of neurons below it; dashed curves
sum their normalized contribution weights. Colors denote training ages. For
example, a substantial small-scale population at 20k can account for little of
the executed output. Separate seed panels prevent a pooled distribution from
concealing their different outcomes.

There is **no clean five-band or three-band frequency decomposition** in these
runs. Under $1/h$, the bulk of the target-sine amplitudes is supplied by a shared
larger-scale population, with sizeable positive and negative contributions to
the lower frequencies. Different target frequencies do not imply that each
tanh neuron belongs to a single frequency: its projection depends on its
slope, center, and signed readout together.

![Net sine amplitudes supplied by successively included scale populations for three sines](figures/contributions_three_sine.png)

**Figure 6. Three-sine contributions at 20k, 50k, and 100k.** Include all neurons
whose $\lambda_j$ is below the horizontal threshold, add their signed projection
onto the indicated target sine, and divide by that sine's target coefficient.
Thus 1 means those neurons supply the correct net sine amplitude, 0 means zero
net amplitude, and a downward segment means newly included neurons cancel
some earlier contribution. The horizontal axis is a scale threshold. Solid
and dashed lines distinguish seeds; each panel is a single training age.

![Net sine amplitudes supplied by successively included scale populations for five sines](figures/contributions_five_sine.png)

**Figure 7. The matching five-sine diagnostic.** The definition is identical to
Figure 6. Most amplitude is accumulated within overlapping scale ranges,
especially in the $1/h$ arm. Low-frequency overshoots and cancellations show
why these curves are not monotone allocations of error reduction. A curve
ending near 1 checks only one sine coefficient.

To check phase errors as well, the analysis projects the residual onto both
$\sqrt2\sin(2\pi kx)$ and $\sqrt2\cos(2\pi kx)$ for every target frequency.
The plotted relative error is the Euclidean norm of those two residual
coefficients divided by the magnitude of the target sine coefficient. The
remaining orthogonal residual energy is retained separately, including DC and
all frequencies outside the specified target set.

![Per-frequency executed and refitted relative errors for five sines](figures/frequency_errors_five_sine.png)

**Figure 8. Five-sine frequency errors include amplitude and phase.** Solid
curves use the executed readout; dashed curves use the primary detached refit.
Color identifies frequency, rows identify slope factor, and columns identify
seed. This figure checks the target modes; it must be read with the total
error in Figure 1 and the recorded outside-mode residual energy.

At 100k, the relative frequency-16 errors for five-sine $1/h$ are
$5.44\times10^{-4}$ and $6.15\times10^{-2}$ for seeds 0 and 1. For $1/h^2$,
they remain 0.331 and 0.240; refitting reduces these only to 0.262 and 0.200.
For three sines, the strong arm's frequency-16 errors remain about 0.407 in
both seeds, with refitted errors about 0.388 and 0.392.

Correct target coefficients are still insufficient for high precision.
For five-sine weak seed 0, **99.2% of the final executed residual energy lies
outside the five target sine/cosine pairs**. Its target amplitudes can therefore
look nearly correct while its total midpoint MSE remains $7.95\times10^{-6}$.
All mode coefficients, phase errors, and outside-mode energies are in
[the checkpoint records](analysis/checkpoints.json).

## Numerical meaning and limits of the refits

Refits use the original reference metric $D_{\rm ref}$ and the training grid,
with relative SVD cutoffs $10^{-10},10^{-12},10^{-14}$. Each saved fit includes
rank, coefficient norm, training MSE, and midpoint MSE. The primary figures use
$10^{-12}$. These are numerical conditional readout fits, not certificates of
the exact best approximation in the untruncated span.

The mixed weak seed-1 endpoint illustrates the sensitivity: refit MSE is
$9.78\times10^{-9}$, $4.29\times10^{-11}$, and $7.18\times10^{-12}$ across the
three cutoffs, while coefficient norms grow from about $1.07\times10^4$ to
$4.33\times10^5$ and $2.82\times10^6$. Its gap magnitude depends strongly on
the diagnostic cutoff. Runge's weak-arm refits also vary over orders of
magnitude at extremely small errors; every tested cutoff remains far below
executed error.

The main plateau and late-learning observations are more stable. Strong mixed
refits remain near the same $10^{-3}$ errors at all three cutoffs. Five-sine weak
seed 0's 100k refit is $7.376\times10^{-6}$, $7.371\times10^{-6}$, and
$7.371\times10^{-6}$, with ranks 512, 513, and 513. Its primary coefficient
norm is about $1.25\times10^5$, so even this well-resolved error comparison does
not imply that Adam will reach the fitted coefficients quickly.

The study shows useful late joint geometry adaptation while the median scale
stays far above $\lambda=0.25$. It also shows continuing parameter motion without
useful dictionary improvement. It does not causally separate slope motion
from center motion, erase the influence of early geometry selection, or test
higher-dimensional scale acquisition. Constant-rate oscillations remain part
of the measured optimizer behavior. Midpoint evaluation measures accuracy
between training samples, not held-out generalization.

## Verification and reproduction

The [execution audit](execution_audit.json) checks all 16 initializations and
configurations, 744 finite complete batched state snapshots, source hashes,
and final update counts. The eight old trajectories preserve their original
20k states and histories exactly. Focused tests check the two-arm selection
against nine-arm updates, full-state persistence across update age 20k, new
target normalization, physical rates, stable trailing-window calculations,
the reference-metric refit, and Fourier energy accounting. The full experiment
suite passed **144 tests with 5 skips**.

The [analysis verification](analysis/verification.json) confirms complete
histories, reconstructed training errors for all 336 dictionaries, orthonormal
Fourier modes, and projection/energy identities for all sinusoidal cases.
A [separate endpoint check](analysis/midpoint_audit.json) doubles the evaluation
grid to 65,536 midpoint samples: the largest relative change in executed MSE
is $6.58\times10^{-5}$, or 0.00658%. All 20 figures were rendered and inspected.

The jobs used the pinned JAX 0.11.1, NumPy 2.5.1, and SciPy 1.18.0 environment,
with at most two Modal H100 workers. The 400-update benchmarks advanced actual
campaign trajectories and their states were resumed. There were 1,440,000 new
individual-trajectory updates in total. The [benchmark](benchmark.json) and
[completed batch statuses](run.json) retain compute timings; the throughput
estimate excludes checkpoint I/O, startup, and analysis and is not total wall
time. Raw states remain under `phase-space-100k-v1` on Modal volume
`precision-mlps-lr-sweep-20k`, separate from the historical campaign.

The source files are the
[runner](../../../../experiments/expD06_fixed_center_scales/phase_space_100k.py),
[Modal launcher](../../../../experiments/expD06_fixed_center_scales/phase_space_100k_modal.py),
[checkpoint analysis](../../../../experiments/expD06_fixed_center_scales/phase_space_100k_analysis.py),
and [plotter](../../../../experiments/expD06_fixed_center_scales/phase_space_100k_plots.py).
The retained [neuron arrays and window curves](analysis/neurons.npz) are enough
to regenerate the figures without downloading optimizer states:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.phase_space_100k_plots
```

To reconstruct detached fits, retrieve the campaign into the existing report
directory, retain the historical local 20k inputs for the lineage checks, and
run the analysis:

```bash
.venv/bin/modal volume get precision-mlps-lr-sweep-20k phase-space-100k-v1 results/checkpoint_D_optimizers/expD06_fixed_center_scales/phase_space_100k --force
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.phase_space_100k_analysis
.venv/bin/python -m pytest tests/test_expD06_*.py -q
```

The compact [checkpoint CSV](analysis/checkpoints.csv),
[two-seed summaries and interval speeds](analysis/summary.json), and
[per-seed threshold times](analysis/endpoints.json) support numerical comparison.
The remaining inspected figures give the same diagnostics for every target:

| Diagnostic | Runge | Mixed | Three sines | Five sines |
|---|---|---|---|---|
| Center and slope histories | [Figure](figures/geometry_runge.png) | [Figure](figures/geometry_mixed.png) | [Figure](figures/geometry_three_sine.png) | [Figure 4](figures/geometry_five_sine.png) |
| Count and weighted scale CDFs | [Figure](figures/cdf_runge.png) | [Figure](figures/cdf_mixed.png) | [Figure](figures/cdf_three_sine.png) | [Figure 5](figures/cdf_five_sine.png) |
| Signed target-sine contributions | — | [Figure](figures/contributions_mixed.png) | [Figure 6](figures/contributions_three_sine.png) | [Figure 7](figures/contributions_five_sine.png) |
| Frequency errors, including phase | — | [Figure](figures/frequency_errors_mixed.png) | [Figure](figures/frequency_errors_three_sine.png) | [Figure 8](figures/frequency_errors_five_sine.png) |

Also retained are the [executed/refit error histories](figures/refit_histories.png),
[individual-neuron scale trajectories](figures/neuron_motion.png), and
[sorted-center gap distributions](figures/center_gaps.png). The gap-distribution
figure includes halos and pools the two seeds equally; Table 2 instead uses
center-free intervals inside the domain, separately for each seed.
