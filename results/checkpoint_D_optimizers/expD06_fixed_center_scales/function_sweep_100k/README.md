# Learning across sixteen functions at a fixed Adam base rate

All **64 trajectories reached 100,000 updates without a numerical failure**.
The study keeps the physical slope factor $1/h$, center factor $\sqrt h$, and
constant Adam base rate $10^{-3}$, and compares readout factors $h$ and $\sqrt h$
on sixteen unit-RMS functions with two paired seeds. Both settings learn their
centers. The [protocol](PROTOCOL.md) records the complete target definitions,
initialization, measurements and historical reuse.

The main result is that **the useful readout rate depends strongly on the
target**. Readout $\sqrt h$ substantially improves high-frequency and localized
oscillatory targets, and also the quadratic. Readout $h$ has lower final-window
error on the low-frequency sine, mixed target, broad Runge and several other
cases. Amplitudes and training duration change the comparison even when the
frequencies are unchanged.

There is clear useful geometry learning after startup. For the wavepacket with
readout $\sqrt h$, detached-refit MSE improves by factors of $1.65\times10^6$
and $4.80\times10^6$ between 20k and 100k. However, movement alone does not
identify that progress: readout $h$ often moves slopes further while producing
a much weaker dictionary. The scale distributions also depend on spatial
structure and on which neurons contribute to the output. The five-frequency
examples do not show five cleanly assigned frequency layers.

This is a descriptive comparison at one width and base rate, informed by the
[earlier base-rate campaign](../base_lr_100k/README.md). It provides no new
$1/h$ versus $1/h^2$ or GD comparison. Constant-rate joint Adam still does not
deliver uniformly high precision: none of the 64 trajectories has a complete
2k-update mean-MSE window below $10^{-10}$ by 100k.

The follow-up [cosine readout study](../cosine_readout_100k/README.md) is complete:
all 64 scheduled trajectories reached 100k. The late taper improves final-window
error over constant $\sqrt h$ in both seeds on twelve of sixteen targets,
usually with geometry close to the constant-rate trajectory. Early tapering
can delay useful acquisition. The original
[execution plan](#execution-plan-cosine-readout-schedules) is retained below.

## Model, rates and measurements

The physical model is

$$
f_\theta(x)=b+\sum_{j=1}^{512}c_j\tanh[\gamma_j(x-x_j)].
$$

Width 512 includes the construction's halo neurons; $N=467$ and $h=2/467$.
Signed slopes $\gamma_j$ and centers $x_j$ are trained directly, with no center
ordering constraint. Adam sees raw physical gradients, and the factors below
multiply its normalized updates. The moments use $\beta_1=0.9$,
$\beta_2=0.999$, and physical $\epsilon=10^{-8}$.

| Setting | Readout and bias LR | Slope LR | Center LR |
|---|---:|---:|---:|
| A: `h_inv_h` | $10^{-3}h=4.28266\times10^{-6}$ | $10^{-3}/h=0.2335$ | $10^{-3}\sqrt h=6.54420\times10^{-5}$ |
| C: `sqrt_h_inv_h` | $10^{-3}\sqrt h=6.54420\times10^{-5}$ | $10^{-3}/h=0.2335$ | $10^{-3}\sqrt h=6.54420\times10^{-5}$ |

Thus C changes only the readout/bias rate, increasing it by about 15.28 times.
Training is FP64, full batch, half-MSE on 7,473 endpoint-inclusive uniform
points in $[-1,1]$. Every reported error is MSE. There is no learning-rate
schedule, moment reset, live readout refit or early stopping.

Initialization is scale-aware and identical across all targets and settings
within a seed. For independent standard normal draws $z_j,\xi_j$, let
$s_W=\sqrt{2/(W+1)}$. Then

$$
\gamma_j=\frac53s_W|z_j|,\qquad
c_j=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j),\qquad b=0.
$$

Centers start in the construction formation, and the fixed allowances
$\alpha_j$ retain their construction values. The reference $\lambda=0.25$
used to build those allowances does **not** initialize or constrain
$h\gamma_j$; the slopes start at the small scale above and learn freely.

Three distinct errors appear in the report:

| Symbol | Meaning | Use |
|---|---|---|
| $W_t$ | Mean training MSE over the final 2,000 updates ending at $t$ | Primary accuracy and speed comparison |
| $E_t$ | Executed model's MSE at checkpoint $t$, on 32,768 midpoint samples | Vertical coordinate in phase space |
| $R_t$ | Detached readout-refit MSE at the same checkpoint and midpoint samples | Horizontal coordinate; dictionary diagnostic |

Refitting freezes the learned slopes and centers and solves only for readout
coefficients and bias. It never changes training. We use the existing reference
metric `g.d`, with relative SVD cutoffs $10^{-10},10^{-12},10^{-14}$; primary
plots use $10^{-12}$. This is a numerically truncated linear fit, not an exact
unrestricted approximation floor or a guarantee that Adam can reach its
coefficients. Ranks and coefficient norms accompany every fit.

The sixteen targets have continuous RMS one on $[-1,1]$, without mean
subtraction. In particular, amplitude changes in the sine mixtures preserve
total target RMS. The training and diagnostic grids measure approximation and
sampling sensitivity, rather than held-out generalization.

<figure>
  <img src="figures/target_shapes.png" alt="Sixteen normalized target functions on minus one to one">
  <figcaption>Figure 1. The target set spans separated frequencies, amplitude and phase changes, smooth localized structure, a chirp, a wavepacket and a nonsmooth cusp. Exact formulas are in the protocol.</figcaption>
</figure>

## Accuracy depends on target and training duration

Table 1 reports $W_{100k}$, with both seeds visible. The last column divides
the arithmetic mean of A's two errors by C's. A value above one favors C;
below one favors A. It is not a ratio of best-seed errors. There is no grand
average across this deliberately heterogeneous target set.

**Table 1. Final 2k-update mean training MSE.**

| Target | A, seed 0 | A, seed 1 | C, seed 0 | C, seed 1 | Mean A / mean C |
|---|---:|---:|---:|---:|---:|
| Sine 1 | 6.54e-8 | 4.84e-8 | 4.83e-7 | 5.80e-7 | 0.107 |
| Sine 4 | 5.23e-7 | 7.68e-8 | 3.40e-7 | 3.08e-7 | 0.927 |
| Sine 16 | 3.15e-2 | 1.30e-2 | 1.89e-6 | 1.87e-6 | 1.18e4 |
| Mixed, $s_1+0.1s_{10}$ | 7.58e-8 | 2.23e-7 | 5.68e-7 | 6.19e-7 | 0.252 |
| Equal sines 1 + 10 | 8.81e-7 | 6.02e-7 | 9.70e-7 | 1.32e-6 | 0.649 |
| Three sines | 3.29e-2 | 7.84e-3 | 5.11e-6 | 1.41e-6 | 6.25e3 |
| Five equal sines | 9.55e-6 | 9.51e-3 | 1.03e-6 | 1.20e-6 | 4.26e3 |
| Five decaying sines | 1.93e-7 | 6.53e-7 | 4.27e-7 | 6.57e-7 | 0.780 |
| Five phase-shifted sines | 5.64e-2 | 7.94e-3 | 2.41e-5 | 6.47e-6 | 2.11e3 |
| Quadratic | 2.80e-3 | 2.29e-3 | 1.44e-5 | 1.54e-6 | 318 |
| Runge | 2.06e-8 | 4.05e-9 | 2.26e-7 | 2.64e-7 | 0.0503 |
| Narrow shifted Runge | 2.77e-8 | 3.41e-7 | 3.70e-7 | 3.02e-7 | 0.549 |
| Chirp | 6.69e-5 | 2.41e-5 | 7.39e-7 | 9.31e-7 | 54.5 |
| Wavepacket | 5.34e-2 | 5.23e-2 | 1.00e-6 | 5.85e-7 | 6.66e4 |
| Tanh step | 9.91e-8 | 5.96e-7 | 2.80e-7 | 1.80e-7 | 1.51 |
| Cusp | 2.14e-6 | 2.91e-6 | 4.46e-6 | 3.10e-6 | 0.668 |

<figure>
  <img src="figures/final_accuracy.png" alt="Final-window MSE for both settings and both seeds on every target">
  <figcaption>Figure 2. Lower error lies to the left. Open circles and triangles are seeds 0 and 1; diamonds are arithmetic means. Connecting the two seed values shows their spread, not a confidence interval. Both A and C have moving centers.</figcaption>
</figure>

C wins by large margins in both seeds on sine 16, three equal sines, five
equal sines, five phase-shifted sines, quadratic, chirp and wavepacket. A wins
in both seeds on sine 1, mixed, equal sines 1 + 10, five decaying sines, Runge
and cusp, although some differences are small. Sine 4, narrow Runge and tanh
step have seed-dependent preferences.

Amplitude balance is particularly informative. Five equal sines favor C by
about 4,264 times in mean final-window MSE, but the same frequencies with
amplitudes proportional to $1/k$ slightly favor A; seed 1 is nearly tied.
Phase shifts raise the two-seed mean final error of each setting relative to
five equal unshifted sines. Maximum frequency alone does not predict performance, and
the quadratic's 318-fold preference for C rules out an explanation based only
on oscillations.

Speed and final accuracy are also different comparisons. For sine 4, the
mean-error ratio A/C goes from 8,550 at 20k to 3.98 at 50k and 0.927 at 100k.
The first complete window below $10^{-4}$ occurs at 34,278/27,328 updates for
A seeds 0/1, versus 6,291/13,751 for C. C learns much faster initially, while
A catches up. Equal sines 1 + 10 and five decaying sines also end with lower
A errors after substantial earlier advantages for C. The complete 20k/50k/100k
comparisons are in [paired_scores.csv](analysis/paired_scores.csv).

Across all trajectories, 53 ever reach a complete 2k window below $10^{-4}$,
35 below $10^{-6}$, one below $10^{-8}$, and none below $10^{-10}$. These are
first-passage counts, not persistent attainment. For example, wavepacket C
seed 0 first passes $10^{-6}$ at 88,654 updates, but its final window is
slightly above that threshold. The continuing fluctuations are visible in
Figure 3; the constant base rate was not reduced to settle them.

<figure>
  <img src="figures/learning_histories.png" alt="Trailing two-thousand-update MSE histories for all targets">
  <figcaption>Figure 3. Training histories retain both seeds: solid is seed 0 and dashed is seed 1. Blue is A and orange is C. These curves average training error over 2,000 updates; they are neither detached-refit errors nor single-checkpoint errors.</figcaption>
</figure>

## Phase space separates dictionary progress from executed accuracy

In every per-target phase plot, the horizontal axis is $R_t$ and the vertical
axis is $E_t$. Moving left means the current dictionary admits a better
numerical readout fit. Moving down means the model actually being trained
has improved. Near the diagonal $E=R$, the executed model is close to this
particular truncated-refit diagnostic. Far above it, the diagnostic readout
could reduce error considerably without changing geometry.

Neither location determines how quickly a run will learn. The trajectory and
the required refit coefficient scale matter. Moreover, $E_t$ is a single
checkpoint and can fluctuate sharply even when $W_t$ is much steadier.

The wavepacket provides a strong case of useful late geometry adaptation.
Between 20k and 100k, C's primary refit improves from order-one MSE to
$6.05\times10^{-7}$ and $1.76\times10^{-7}$ for seeds 0 and 1. A's final
refits remain at $4.92\times10^{-3}$ and $3.03\times10^{-3}$. The large
terminal advantage for C persists at all three SVD cutoffs. Its executed
window error also falls to roughly $10^{-6}$, while A remains around 0.053.

<figure>
  <img src="figures/details_wavepacket.png" alt="Wavepacket executed-refit trajectories, error histories and scale distributions">
  <figcaption>Figure 4. Wavepacket diagnostics, with one seed per row. Columns show the executed/refit phase trajectory, error history, final scale CDF and scale evolution. Phase markers identify 1k, 20k, 50k and 100k; arrows follow training. The history compares a training-error window with a checkpoint refit, whereas the phase plot compares two midpoint errors at the same checkpoint.</figcaption>
</figure>

Table 2 quantifies late dictionary improvement alongside net slope movement.
Let $\lambda_j=|h\gamma_j|$ and define

$$
\Delta_\lambda=
\sqrt{\frac1W\sum_j[\lambda_j(100k)-\lambda_j(20k)]^2}.
$$

This measures net change in slope magnitude, not accumulated path length.
Each cell lists seed 0 / seed 1. A gain above one means the refit improved.

**Table 2. Dictionary improvement and slope movement from 20k to 100k.**

| Target | Setting | $R_{20k}/R_{100k}$ | $\Delta_\lambda$ |
|---|---|---:|---:|
| Sine 16 | A | 50.7 / 122 | 2.04 / 2.03 |
| Sine 16 | C | 3.13e3 / 4.76e3 | 0.428 / 0.436 |
| Three sines | A | 1.72 / 3.15 | 1.53 / 1.37 |
| Three sines | C | 2.42e3 / 296 | 0.552 / 0.530 |
| Wavepacket | A | 87.5 / 11.2 | 2.29 / 2.07 |
| Wavepacket | C | 1.65e6 / 4.80e6 | 0.601 / 0.671 |

A moves slopes more in these examples, while C improves its dictionary much
more. For the wavepacket, the first 100 updates account for only about
0.11% of A's total slope path and 0.24–0.25% of C's. The observed adaptation
therefore extends well beyond the initial impulse. These runs jointly move
centers and slopes; the measurements do not isolate a causal slope effect.
All interval statistics are retained in [endpoints.json](analysis/endpoints.json),
with derived comparisons in [geometry_progress.csv](analysis/geometry_progress.csv).

The quadratic shows why a very low refit error is insufficient evidence of
easy optimization. At 100k, A's refit MSE is $3.95\times10^{-14}$ and
$2.09\times10^{-15}$, but its primary-refit coefficient norms are about
32,591 and 3,492. C's corresponding norms are only 33.5 and 50.3, and its
executed window errors are much lower. These are norms of the physical
readout including bias, using the same reference metric and cutoff. They
show very different coefficient demands, without proving a single cause
for the optimizer's behavior.

For quadratic A seed 0, the final checkpoint error is 0.0284, while the
final-window training MSE is 0.00280. That endpoint spike explains why its
phase location can look worse than its entry in Table 1. The very small
refit values depend on numerical cutoff and should not be treated as precise
unrestricted approximation limits.

<figure>
  <img src="figures/details_quadratic.png" alt="Quadratic phase trajectories showing a large executed-refit gap">
  <figcaption>Figure 5. The quadratic maintains a large executed/refit gap. Excellent numerical readout fits coexist with much higher executed errors and, for A, large refit coefficients. The scale axes are linear below 0.001 and logarithmic above it, retaining zero and near-zero slopes.</figcaption>
</figure>

The [mixed-target diagnostics](figures/details_mixed.png) provide a related
counterexample to ranking runs solely by refit. C has a much lower final
refit, but A has lower final-window executed error in both seeds. Broad
Runge already has extremely accurate detached fits early in training, so
further changes in tiny refit values do not imply a practically important
improvement in its trained output.

## Learned scales reflect frequency and spatial structure

A single average slope obscures the distinction between many weakly active
neurons and the neurons contributing most to the output. We therefore retain
every neuron's scale and position, count CDFs, and CDFs weighted by

$$
a_j=|c_j|\,\operatorname{std}_{x\in\text{midpoint grid}}
\{\tanh[\gamma_j(x-x_j)]\}.
$$

Weights are normalized separately for each case and checkpoint. This measures
the variation in individual contributions; cancellation means it is not an
additive decomposition of output energy or a unique importance assignment.
Larger $|h\gamma|$ corresponds to a narrower tanh transition at fixed $h$.

**Table 3. Final activity-weighted median $|h\gamma|$, seed 0 / seed 1.**

| Single-sine frequency | A | C |
|---|---:|---:|
| 1 | 0.0822 / 0.0858 | 0.0516 / 0.0616 |
| 4 | 0.596 / 0.604 | 0.288 / 0.222 |
| 16 | 2.08 / 2.13 | 0.933 / 0.950 |

For C, median scale divided by frequency lies between 0.0516 and 0.0720 in
these six cases. That is a descriptive, approximately proportional trend,
not an optimal-scale law. A ends substantially sharper, particularly on
sine 16, where its accuracy is much worse. For sine 4 under C, the ordinary
count medians are only 0.0753 and 0.0411; the activity-weighted medians in
Table 3 reveal a very different scale population.

The spatial plots add structure that neither median captures. In the chirp,
the active band generally sharpens from left to right, consistent with the
target's increasing instantaneous frequency. The narrow shifted Runge
concentrates sharper structure near $x=0.3$. The wavepacket develops an
active sharp group near $x=0.35$, with many less active broad neurons still
present. These associations are visible in the complete geometry gallery.

<figure>
  <img src="figures/geometry_chirp.png" alt="Every neuron's center and slope scale during chirp training">
  <figcaption>Figure 6. Chirp geometry at 1k, 20k, 50k and 100k. Rows are A seed 0, A seed 1, C seed 0 and C seed 1. Color is normalized activity, with a display floor of 1e-8. All 512 neurons, including halos, are shown on common axes; dotted vertical lines mark the target interval. Sharper contributing neurons tend to occur toward the high-frequency end.</figcaption>
</figure>

The multi-sine runs contain broad and sharp subpopulations, especially when
amplitudes decay, but do not establish one scale layer per frequency. To
check this, we project each neuron's contribution onto an orthonormal
sine/cosine pair for each target frequency. The pair magnitude weights a
frequency-specific scale CDF. Those CDFs overlap strongly in the five-sine
examples, including successful C runs. A neuron can participate in several
frequencies, with cancellations across neurons.

The associated residual diagnostic divides each residual pair magnitude by
the target pair magnitude, treating phase shifts consistently. Full signed
contributions and residual energy outside the specified target modes are
saved. The CDFs use magnitudes before cancellation and therefore cannot
uniquely assign a neuron to a frequency.

<figure>
  <img src="figures/frequency_five_sine.png" alt="Frequency-resolved residual errors and overlapping scale contribution CDFs for five equal sines">
  <figcaption>Figure 7. Five equal sines. Solid residual curves describe the executed model; dotted curves describe the detached refit. The adjacent CDFs weight scales by each neuron's sine/cosine contribution magnitude for the indicated frequency. Their strong overlap gives no evidence for five clean frequency-specific layers, even where the executed errors improve substantially.</figcaption>
</figure>

The cusp is a separate nonsmooth stress case. A has lower final-window error
in both seeds and primary refit MSE around $1.7$–$1.9\times10^{-8}$, versus
$1.6$–$2.4\times10^{-7}$ for C. Its spatial refit residual concentrates near
the corner at $x=0.25$; executed residuals also retain broader fluctuations.
This differs from the smooth targets whose refit errors can be many orders
smaller than the executed error.

<figure>
  <img src="figures/residual_cusp.png" alt="Executed and refitted absolute residuals around the cusp through training">
  <figcaption>Figure 8. Cusp residuals at 20k, 50k and 100k. Blue is the executed residual and orange is the detached-refit residual; these colors identify residual types here, rather than settings. Each row has a common vertical scale across ages. The display subsamples the stored midpoint residual arrays by eight.</figcaption>
</figure>

## Verification, provenance and limits

The completed matrix contains 46 fresh trajectories, four sine continuations
from 20k, and fourteen previously completed trajectories. Identity checks
preserve initialization, physical rates, moments, cached gradients, checkpoint
ages and trace prefixes. Benchmark updates were retained. The new work totals
4,920,000 case updates and used at most two H100 workers.

All 1,344 checkpoint dictionaries and 4,032 refits completed. Reconstructed
training losses agree with stored state; mode residual energies and signed
contribution sums pass their numerical checks. Every executed and refit error
at all 21 ages of the fourteen completed imports exactly reproduces the
historical analysis, with maximum relative difference zero.

At 100k, doubling the diagnostic midpoint grid from 32,768 to 65,536 changes
executed MSE by at most 0.0141% and refit MSE by at most 0.0382% across all
three cutoffs. This checks sampling sensitivity; it is not a formal continuum
error bound. The refits can require large cancelling coefficients, including
on oscillatory targets. The three cutoffs and coefficient norms should be
consulted before interpreting very small refit values as a stable floor.

The D06 test suite reports **176 passed, 5 skipped**. The full repository suite
reports **740 passed, 17 failed, 9 skipped**. All seventeen failure IDs match
the recorded previous-campaign baseline: unrelated accuracy checks, missing
datasets/dependencies and cross-experiment import issues. There are no new
failure IDs; the full suite is not green. Exact results and the comparison
are recorded in [test_audit.json](test_audit.json).

The two seeds support paired descriptive comparisons, without estimating
population uncertainty. The anchor targets influenced the earlier choice
of settings; the new targets broaden the evidence rather than forming a
fresh hyperparameter search. Width, base rate, center factor and slope factor
are fixed here. The report therefore supports target-dependent statements
about these two readout rates, not a universal optimizer or bandwidth rule.

## Complete figure gallery

Every target has both seeds, both settings and the same diagnostic ages.
“Phase and scales” links the four-column layout explained in Figure 4;
“geometry” shows every neuron; the last column resolves frequency errors for
sine targets and spatial residuals for the remaining functions.

| Target | Phase and scales | Geometry | Target-specific diagnostic |
|---|---|---|---|
| Sine 1 | [Open](figures/details_sine.png) | [Open](figures/geometry_sine.png) | [Frequency](figures/frequency_sine.png) |
| Sine 4 | [Open](figures/details_sine_4.png) | [Open](figures/geometry_sine_4.png) | [Frequency](figures/frequency_sine_4.png) |
| Sine 16 | [Open](figures/details_sine_16.png) | [Open](figures/geometry_sine_16.png) | [Frequency](figures/frequency_sine_16.png) |
| Mixed | [Open](figures/details_mixed.png) | [Open](figures/geometry_mixed.png) | [Frequency](figures/frequency_mixed.png) |
| Equal sines 1 + 10 | [Open](figures/details_two_sine_equal.png) | [Open](figures/geometry_two_sine_equal.png) | [Frequency](figures/frequency_two_sine_equal.png) |
| Three sines | [Open](figures/details_three_sine.png) | [Open](figures/geometry_three_sine.png) | [Frequency](figures/frequency_three_sine.png) |
| Five equal sines | [Open](figures/details_five_sine.png) | [Open](figures/geometry_five_sine.png) | [Frequency](figures/frequency_five_sine.png) |
| Five decaying sines | [Open](figures/details_five_sine_decay.png) | [Open](figures/geometry_five_sine_decay.png) | [Frequency](figures/frequency_five_sine_decay.png) |
| Five phase-shifted sines | [Open](figures/details_five_sine_phase.png) | [Open](figures/geometry_five_sine_phase.png) | [Frequency](figures/frequency_five_sine_phase.png) |
| Quadratic | [Open](figures/details_quadratic.png) | [Open](figures/geometry_quadratic.png) | [Residual](figures/residual_quadratic.png) |
| Runge | [Open](figures/details_runge.png) | [Open](figures/geometry_runge.png) | [Residual](figures/residual_runge.png) |
| Narrow shifted Runge | [Open](figures/details_runge_local.png) | [Open](figures/geometry_runge_local.png) | [Residual](figures/residual_runge_local.png) |
| Chirp | [Open](figures/details_chirp.png) | [Open](figures/geometry_chirp.png) | [Residual](figures/residual_chirp.png) |
| Wavepacket | [Open](figures/details_wavepacket.png) | [Open](figures/geometry_wavepacket.png) | [Residual](figures/residual_wavepacket.png) |
| Tanh step | [Open](figures/details_tanh_step.png) | [Open](figures/geometry_tanh_step.png) | [Residual](figures/residual_tanh_step.png) |
| Cusp | [Open](figures/details_cusp.png) | [Open](figures/geometry_cusp.png) | [Residual](figures/residual_cusp.png) |

## Artifacts and reproduction

- [Protocol](PROTOCOL.md) and [64-case manifest](manifest.csv).
- [Execution audit](execution_audit.json), [import preflight](import_preflight.json),
  and [historical error audit](historical_refit_audit.json).
- [Checkpoint records](analysis/checkpoints.json), [endpoint scores and motion](analysis/endpoints.json),
  [paired scores](analysis/paired_scores.csv), and [derived geometry comparisons](analysis/geometry_progress.csv).
- [Sampling sensitivity](analysis/sampling.csv), [numerical verification](analysis/verification.json),
  [figure audit](figure_audit.json), and [test audit](test_audit.json).
- [Runner](../../../../experiments/expD06_fixed_center_scales/function_sweep_100k.py),
  [Modal launcher](../../../../experiments/expD06_fixed_center_scales/function_sweep_100k_modal.py),
  [analysis](../../../../experiments/expD06_fixed_center_scales/function_sweep_100k_analysis.py),
  and [plotting](../../../../experiments/expD06_fixed_center_scales/function_sweep_100k_plots.py).

Raw full-state checkpoints and per-update traces are retained locally under
`function-sweep-100k-v1/` and on the Modal volume `precision-mlps-lr-sweep-20k`.
Local `analysis/` group NPZ caches retain full residual arrays, per-neuron
parameters and signed frequency contributions. These larger files are not
committed. Source hashes are in the execution audit. Production ran in
[this Modal app](https://modal.com/apps/kinematic-pretrain/main/ap-NwS3wF4qPM7HfqJyf7TRzA).

From the repository root, the entry points are:

```bash
.venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.function_sweep_100k_modal --phase run
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.function_sweep_100k_analysis --workers 2
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.function_sweep_100k_plots
```

The production command resumes the existing namespace; it does not create
independent new repetitions. Local analysis requires the downloaded raw groups
and their historical source groups for provenance checks. Derived geometry
comparisons are arithmetic combinations of checkpoint errors, final quantiles
and the endpoint motion intervals; Table 2 defines the net-movement statistic.

## Execution plan: cosine readout schedules

**Status: completed.** The [cosine study report](../cosine_readout_100k/README.md)
contains the four-arm results, geometry diagnostics and verification records.
The text below preserves the predeclared execution plan.
The question is whether changing the relative readout rate during training
controls useful scale acquisition, its subsequent adjustment, and the ability
to fit the acquired dictionary accurately. The intervention is a cosine taper
of the readout and bias rate from $\eta_0\sqrt h$ to $\eta_0h$. Compare an early
taper with an equally long late taper and the two completed constant-rate
controls. Final executed error, refit error and parameter movement have
different roles in answering this question.

### Run matrix and fixed setup

Use all sixteen targets from the [existing protocol](PROTOCOL.md#target-definitions):
`sine`, `sine_4`, `sine_16`, `mixed`, `two_sine_equal`, `three_sine`,
`five_sine`, `five_sine_decay`, `five_sine_phase`, `quadratic`, `runge`,
`runge_local`, `chirp`, `wavepacket`, `tanh_step` and `cusp`.
Keep their continuous unit-RMS normalization and use paired seeds 0 and 1.

**Table 4. Planned readout-factor schedules. Every row has 16 targets and two seeds; all trajectories end at global update 100,000.**

| Arm | Updates 1–50,000 | Updates 50,001–100,000 | Execution |
|---|---|---|---|
| A: constant $h$ | $h$ | $h$ | Reuse 32 completed controls |
| C: constant $\sqrt h$ | $\sqrt h$ | $\sqrt h$ | Reuse 32 completed controls |
| Early cosine | Cosine $\sqrt h\rightarrow h$ | Hold $h$ | 32 fresh trajectories |
| Late cosine | Hold $\sqrt h$ | Cosine $\sqrt h\rightarrow h$ | Branch 32 C checkpoints at 50k |

This is **64 new scheduled trajectories and 64 reused controls**, giving 128
trajectories in the comparison. New training totals
$32\times100{,}000+32\times50{,}000=4{,}800{,}000$ case updates, including
retained benchmark updates. Shared prefixes are not additional independent
repetitions; there are still only two initialization seeds per target.

Keep $W=512$, $N=467$, $h=2/467$, $\eta_0=10^{-3}$, FP64 full-batch Adam,
$\beta_1=0.9$, $\beta_2=0.999$ and physical $\epsilon=10^{-8}$. Use the same
7,473 training points and half-MSE objective. Physical slopes and centers
remain learnable, with constant rates

$$
\eta_\gamma=\eta_0/h=0.2335,\qquad
\eta_x=\eta_0\sqrt h=6.5441999100\times10^{-5}.
$$

Fresh early-taper runs use exactly the scale-aware physical initialization
specified above, including fixed construction allowances, zero bias and
construction centers. Within each seed, initial arrays must match the controls
for every target. Late-taper runs inherit their full C state at 50k. There is
no live readout refit, clipping, optimizer reset or adaptive stopping.

### Exact schedule and checkpoint semantics

Let $k$ be the one-based global update number. For a taper whose first and
last updates are $a$ and $b$, define

$$
s(k;a,b)=\min\left(1,\max\left(0,\frac{k-a}{b-a}\right)\right),
$$

$$
\eta_c(k)=\eta_0\left[
h+(\sqrt h-h)\frac{1+\cos\bigl(\pi s(k;a,b)\bigr)}{2}
\right].
$$

Use $(a,b)=(1,50{,}000)$ for early cosine and
$(a,b)=(50{,}001,100{,}000)$ for late cosine. This convention makes the first
and last updates of each 50k-update taper use the exact intended endpoints.
The physical readout rate goes from $6.5441999100\times10^{-5}$ to
$4.2826552463\times10^{-6}$ and applies to every readout coefficient and bias.

Evaluate the schedule from `state.step + 1` inside each optimizer update.
The current runner holds rates fixed within 200-update chunks; the new scan
must evaluate the changing readout rate at each step. Reuse the existing
physical Adam step, applying the rate after moment normalization. Moments
continue to accumulate raw physical gradients. The base rate, slope rate,
center rate and epsilon do not follow the cosine schedule.

Branch the late arm from the matching C checkpoint in
`function-sweep-100k-v1`, selected by target, seed and physical configuration.
All 32 required local 50k checkpoints were confirmed present while preparing
this plan. Copy parameters, first and second moments, cached gradients, global
age, failure status and accumulated motion. Preserve the trace and diagnostic
prefix through 50k, and record source checkpoint hashes and case indices.
The next update is 50,001; neither Adam bias correction nor schedule age resets.

### Implementation and execution order

1. **Record the matrix and implement the per-update rate.** Extend the direct
   experiment under `experiments/expD06_fixed_center_scales/`, reusing the
   existing targets, physical step, checkpoints and diagnostics. Use a separate
   namespace `cosine-readout-100k-v1` and a sibling result directory
   `results/checkpoint_D_optimizers/expD06_fixed_center_scales/cosine_readout_100k/`.
   Store schedule endpoints, global-age convention, physical rates, source
   hashes and lineage in each configuration. Keep the completed controls and
   their evidence intact.
2. **Verify before production.** Check the 128-case comparison matrix and the
   64 new cases; exact paired initialization; all four fixed/scheduled rate
   definitions; monotone taper and correct endpoints; unchanged slope and
   center rates; and post-Adam placement. A constant schedule must reproduce
   the existing kernel's parameter, moment and loss histories. Test a resumed
   run against uninterrupted training, including across the 50k boundary, and
   verify every imported state leaf and trace prefix. Check that changing the
   readout rate at a fixed input state affects the intended update while the
   current moment calculation and other parameter-group rates are preserved.
3. **Run a retained GPU smoke benchmark.** Execute early-cosine chirp seed 0
   through update 400 and late-cosine chirp seed 0 from 50k to 50,400. Verify
   GPU FP64, applied rates, finite state, checkpoint reconstruction and resume
   behavior. Retain these states for production. Estimate remaining compute,
   serialization and analysis time from measurements, accounting for larger
   late-training histories; do not infer runtime from training compute alone.
4. **Complete the bounded matrix on Modal.** Use the existing pinned image
   and volume with at most two H100 workers. Keep 200-update monitoring,
   full-state checkpoints every 1k, and volume publication every 5k and at
   terminal ages. Record the applied readout rate alongside per-update losses
   and motion. Resume interrupted cases from their saved global ages. Record
   the first nonfinite age and mask subsequent diagnostics for that case while
   continuing other cases. Stop each finite trajectory at 100k.
5. **Analyze and report.** Download the states and traces, run detached
   diagnostics with two CPU workers, inspect all figures, and write the
   interpretation directly in Markdown. Run the focused tests and full
   repository validation, distinguishing new failures from the current
   [recorded baseline](test_audit.json). Preserve raw artifacts locally and
   on Modal; retain curated results, source hashes and verification records.

### Measurements and comparisons

Keep the existing error definitions: $W_t$ is trailing 2k mean training MSE,
$E_t$ is executed checkpoint midpoint MSE, and $R_t$ is the detached-refit
midpoint MSE. Use the same 21 diagnostic ages, three SVD cutoffs, coefficient
norms and ranks, 32,768 midpoint samples and terminal 65,536-point audit.
Identical control and late-prefix diagnostics can be reused after provenance
checks. The new work at these ages comprises 992 dictionaries and 2,976
cutoff-specific refits; reused prefixes must remain explicitly identified.

Report $W_t$ at 20k, 50k and 100k, and the first complete windows below
$10^{-4},10^{-6},10^{-8},10^{-10}$. Show both seeds and paired ratios against
both constant controls. These thresholds describe attainment, not pass/fail
criteria, and first passage does not establish persistence. Do not select a
different schedule per seed or compress all targets into a grand mean.

Geometry evidence must include full neuron centers and signed slopes,
$|h\gamma_j|$ count and activity-weighted distributions, center displacement
and spacing, and accumulated versus net motion. Show the existing spatial
geometry panels at 1k, 20k, 50k and 100k, plus scale histories and executed/refit
phase trajectories with taper boundaries marked. Retain the existing early
motion intervals and compare 20k–50k, 50k–100k and 95k–100k explicitly. A
change in an activity-weighted median can arise from changing weights as well
as slopes; interpret it together with the underlying neuron arrays.

For the sine families, retain sine/cosine residual-pair errors and contribution
distributions. Use spatial residuals for the remaining targets, with the cusp
identified as a nonsmooth stress case. Keep the existing caution that
contribution magnitudes before cancellation are not unique frequency labels.

The primary comparisons are:

- **Late cosine versus C after 50k:** both start from exactly the same model
  and Adam state. Track whether the intervention changes $R_t$, the geometry
  distributions, and the executed/refit gap.
- **Early cosine versus A and C:** assess the entire acquisition trajectory,
  including whether an early rate decrease delays useful scale formation or
  enables continued adjustment and accurate fitting.
- **Early versus late cosine:** compare the effect of placing the same-length
  taper at different stages. The early arm has 50k further updates at $h$;
  the late arm finishes its taper at 100k. Their integrated readout rates
  differ, so this comparison does not isolate timing at fixed total rate.
- **Geometry at similar achieved error:** supplement equal-age comparisons
  with fixed error bands $q/2\le W_t\le q$ for
  $q\in\{10^{-2},10^{-4},10^{-6},10^{-8}\}$. Within each target and seed,
  select each arm's earliest checkpoint on the shared diagnostic-age grid
  lying in a band, with a complete 2k window, and report its actual age and
  error. The matched arms may have different ages. Compare arms only where
  both have such a point. Mark missing matches and do not interpolate parameters. These coarse
  matches help distinguish learning delay from a different geometry path.

The training grid fits the parameters; detached readouts fit that same grid
only for analysis. Midpoint grids evaluate approximation and sampling
sensitivity. There is no held-out model-selection split or generalization
claim, and these two schedules are fixed before inspecting their results.

### Interpretation and completion criteria

Look for geometry changes accompanied by improving refit quality, or a
similarly accurate fit with substantially smaller, cutoff-stable coefficients.
The latter is a conditioning signal rather than a complete conditioning
analysis. An improvement mainly in $E_t$ and $W_t$, with little change in
$R_t$ or geometry, supports improved readout fitting. Movement by itself
provides no evidence that the additional movement is useful. Examine
coefficient norms, cutoff sensitivity and numerical floors when making these
distinctions.

Completion means all 64 scheduled cases have recorded endpoints or failure
ages, the reused controls and prefixes pass identity checks, all available
diagnostics are verified, and the report compares both seeds across all four
arms. A negative scheduling result is a valid outcome. Report separately
whether scheduling changes acquisition speed, learned geometry, and executed
precision; none of these is required to improve for the experiment to succeed.
The 100k horizon leaves eventual convergence unresolved and includes no
automatic extensions or additional schedule search.
