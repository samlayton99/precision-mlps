# Adam base learning rates with learnable centers

**Base LR matters, but tuning it does not remove target dependence.** Readout
$h$ with centers $\sqrt h$ gives the best tested mean on Runge at base 0.001
and mixed at 0.003. Five-sine instead favors readout $\sqrt h$, also with
centers $\sqrt h$, at base 0.001. Its mean final-window MSE is
$1.116\times10^{-6}$, versus $4.759\times10^{-3}$ for the previous $h$-readout
setting. The individual improvements are 9.26-fold and about 7,912-fold, so the
large mean gain reflects a particularly difficult old seed, with improvement
in both seeds.

All **120 trajectories reached 100k without nonfinite failure**. The analysis
contains 2,520 saved dictionaries and 7,560 detached refits. The results support
keeping both readout prescriptions when broadening the target suite. They do
not support choosing $h$ readout universally or interpreting greater slope
displacement as automatically useful scale acquisition.

This study asks whether the readout and center-rate preferences survive tuning
Adam's shared base learning rate, with slope factor $1/h$ fixed. It compares
three targets, four prescriptions, five constant base rates, and two paired
seeds through 100,000 updates. The
[protocol](../../../../experiments/expD06_fixed_center_scales/BASE_LR_100K.md)
and [120-case manifest](manifest.csv) define the comparison.

## Measurements and experimental design

| Quantity | Meaning |
|---|---|
| Base LR $\eta_0$ | Shared scalar multiplying the three physical rate factors |
| Final-window score $\bar E_{2k}(100k)$ | Mean training MSE over updates 98,001–100,000; used for selecting rates |
| Executed error $E(t)$ | MSE of the actual trained network at update $t$, on 32,768 midpoint samples |
| Detached-refit error $R(t)$ | Midpoint MSE after fitting only the readout of that checkpoint's dictionary |
| Readout gap $E/R$ | Numerical improvement available from the detached fit, at the same centers and slopes |
| Scale $\lambda_j$ | $\lvert h\gamma_j\rvert$, using the original construction spacing $h$; larger values mean narrower tanh transitions |
| Contribution weight | $\lvert c_j\rvert\operatorname{std}_x[\tanh(\gamma_j(x-x_j))]$, normalized within each run |

**Every training run here learns its centers.** Executed and refit errors use
the same learned centers and slopes; only the diagnostic readout differs.
No refit enters training. The contribution weights describe output magnitude,
ignore cancellation, and are not unique importance scores.

The model is $b+\sum_j c_j\tanh(\gamma_j(x-x_j))$, with $W=512$ including halos,
$N=467$, and $h=2/467$. Full-batch FP64 Adam minimizes half-MSE on 7,473
endpoint-inclusive uniform samples of $[-1,1]$. Reported errors are MSE.
Betas are $(0.9,0.999)$ and physical epsilon is $10^{-8}$. All physical
parameters update simultaneously; centers can cross and leave the interval.

**Table 1. The four prescriptions.** Each factor multiplies Adam's normalized
direction after moments are computed from physical gradients. Readout and
bias use the same rate. At this width, $h=0.00428266$,
$\sqrt h=0.0654420$, and $1/h=233.5$.

| Setting | Readout/bias LR | Slope LR | Center LR |
|---|---:|---:|---:|
| A | $\eta_0h$ | $\eta_0/h$ | $\eta_0\sqrt h$ |
| B | $\eta_0h$ | $\eta_0/h$ | $\eta_0$ |
| C | $\eta_0\sqrt h$ | $\eta_0/h$ | $\eta_0\sqrt h$ |
| D | $\eta_0\sqrt h$ | $\eta_0/h$ | $\eta_0$ |

The tested base rates are $10^{-4},3\times10^{-4},10^{-3},3\times10^{-3},10^{-2}$.
For example, A at the previous base rate 0.001 uses physical readout rate
$4.28266\times10^{-6}$, slope rate 0.2335, and center rate
$6.54420\times10^{-5}$. Rates remain constant for all 100k updates. There are
no schedules, clipping, moment resets, or live readout solves.

Initialization remains the scale-aware `xavier_a_reference` initialization:
$s_W=\sqrt{2/(W+1)}$, $\gamma_j=(5/3)s_W|z_j|$,
$c_j=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j)$, zero bias, and
construction centers, with independent standard normal $z_j,\xi_j$ and the
original reference allowances $\alpha_j$. Physical arrays are exactly paired
across targets and prescriptions within each seed. Each new base rate starts
from these arrays.

Targets have unit continuous RMS. Runge is normalized $1/(1+25x^2)$; mixed is
normalized $\sin(2\pi x)+0.1\sin(20\pi x)$; five-sine is
$\sqrt{2/5}\sum_{k\in\{1,2,4,8,16\}}\sin(2\pi kx)$. Frequency is in cycles
per unit length. The highest frequency has 233.5 training intervals per cycle,
well below the training-grid Nyquist frequency of 1,868. This sampling statement
does not prove adequate resolution of every possible learned feature.

Six matching A/0.001 trajectories are reused from the
[earlier 100k study](../phase_space_100k/README.md). Twelve other Runge/mixed
trajectories at 0.001 continue their 20k parameters and complete Adam state.
The other 102 start from initialization. Import checks compare moments, cached
gradients, ages, motion accumulators, parameters, and histories against the
original artifacts. This reuse changes the work required, not the experiment.

For each target and setting, one base rate is selected by the arithmetic mean
of the two seeds' final-window scores. Both seeds must finish finitely; exact
ties select the lower rate. These same two seeds are used to select and compare
rates, so the results are descriptive rather than held-out estimates.

## Accuracy after tuning the base rate

![Final-window errors across all five base rates and four prescriptions](figures/rate_response.png)

**Figure 1. Base-rate response at 100k.** Lines join the two-seed arithmetic
means of final-window training MSE; faint dots and crosses show seeds 0 and 1.
The vertical guide marks the previous base rate, 0.001. Lower is better.
Compare both the settings at the same base rate and the minimum of each line.

**Table 2. Best tested base rate for each target and prescription.** Errors are
final-window training MSE, with both seeds shown separately. The final column
divides that setting's mean at 0.001 by its selected mean. A dagger marks a
boundary optimum whose preferred rate is not bracketed by this sweep.

| Target | Setting | Selected $\eta_0$ | Seed 0 | Seed 1 | Two-seed mean | Gain over own 0.001 |
|---|---|---:|---:|---:|---:|---:|
| Runge | A | 0.001 | $2.061\times10^{-8}$ | $4.054\times10^{-9}$ | $1.233\times10^{-8}$ | $1.00\times$ |
| Runge | B | 0.001 | $1.856\times10^{-8}$ | $2.119\times10^{-8}$ | $1.988\times10^{-8}$ | $1.00\times$ |
| Runge | C | 0.0001† | $2.164\times10^{-8}$ | $2.778\times10^{-8}$ | $2.471\times10^{-8}$ | $9.92\times$ |
| Runge | D | 0.0001† | $1.854\times10^{-8}$ | $2.579\times10^{-8}$ | $2.216\times10^{-8}$ | $14.96\times$ |
| Mixed | A | 0.003 | $5.318\times10^{-8}$ | $2.959\times10^{-8}$ | $4.138\times10^{-8}$ | $3.61\times$ |
| Mixed | B | 0.0003 | $2.293\times10^{-5}$ | $3.256\times10^{-7}$ | $1.163\times10^{-5}$ | $8.00\times$ |
| Mixed | C | 0.001 | $5.684\times10^{-7}$ | $6.186\times10^{-7}$ | $5.935\times10^{-7}$ | $1.00\times$ |
| Mixed | D | 0.0003 | $1.705\times10^{-7}$ | $1.028\times10^{-7}$ | $1.367\times10^{-7}$ | $4.80\times$ |
| Five sines | A | 0.001 | $9.545\times10^{-6}$ | $9.508\times10^{-3}$ | $4.759\times10^{-3}$ | $1.00\times$ |
| Five sines | B | 0.001 | $2.925\times10^{-2}$ | $1.648\times10^{-2}$ | $2.286\times10^{-2}$ | $1.00\times$ |
| Five sines | C | 0.001 | $1.031\times10^{-6}$ | $1.202\times10^{-6}$ | $1.116\times10^{-6}$ | $1.00\times$ |
| Five sines | D | 0.0003 | $2.455\times10^{-6}$ | $6.391\times10^{-6}$ | $4.423\times10^{-6}$ | $1.10\times$ |

For **Runge**, A remains best in the tested grid. However, much of the apparent
penalty for the larger readout factor at base 0.001 disappears when its rate is
reduced: C and D improve approximately 10-fold and 15-fold. A's advantage over
D falls from 26.9-fold at matched base 0.001 to 1.80-fold after tuning D.
Both larger-readout optima lie at the lower boundary, so this is not evidence
that A beats every possible base rate for C or D. The center comparison also
depends on the horizon: at base 0.001, B's two-seed 20k score is better than A's,
but A's 100k score is better.

For **mixed**, A at 0.003 is best in both seeds among the selected prescriptions.
It improves the previous A/0.001 mean by 3.61-fold and beats tuned D by
3.30-fold. Faster centers help the larger-readout prescription: tuned D is
4.34-fold better than tuned C. They do not give a universal benefit; B is
strongly seed-sensitive and its selected mean remains about 281 times worse
than A's. One B/0.001 seed stays near $1.86\times10^{-4}$, whereas the other
reaches $1.57\times10^{-7}$.

For **five-sine**, C is best in both seeds among the selected prescriptions.
Changing A's base rate within this grid does not rescue its slower learning;
0.001 remains A's best tested rate. C also selects 0.001, making the A–C
comparison a matched-base intervention on the readout factor alone. C beats
tuned D by 3.96-fold in the mean. Thus the best tested center factor is
$\sqrt h$ on all three targets, while the preferred readout factor changes.
This claim is limited to the two center factors and five base rates tested.

![Window-error histories at the selected and previous base rates](figures/selected_histories.png)

**Figure 2. Learning speed and horizon dependence.** Each panel is one target
and setting. Blue is its jointly selected base rate; orange is the previous
0.001 rate when different. Solid and dashed curves are seeds 0 and 1. Values
average the preceding 2k training updates and are plotted every 100 updates.
Vertical guides mark 20k and 50k. Selection uses the 100k score, so the blue
curve need not be better earlier in training.

**Table 3. Training horizons for the best tested prescription on each target.**
Each error is the two-seed mean of the trailing 2k-update training MSE at the
stated age. The last column is the 50k score divided by the 100k score.

| Target | Setting / base LR | 20k | 50k | 100k | Improvement, 50k–100k |
|---|---|---:|---:|---:|---:|
| Runge | A / 0.001 | $1.651\times10^{-7}$ | $3.361\times10^{-8}$ | $1.233\times10^{-8}$ | $2.72\times$ |
| Mixed | A / 0.003 | $2.962\times10^{-6}$ | $9.540\times10^{-8}$ | $4.138\times10^{-8}$ | $2.31\times$ |
| Five sines | C / 0.001 | $5.653\times10^{-3}$ | $3.170\times10^{-6}$ | $1.116\times10^{-6}$ | $2.84\times$ |

Selected Runge first reaches a complete 2k window below $10^{-6}$ at updates
7,256 and 8,441; selected mixed reaches it at 32,951 and 17,158. Selected
five-sine first reaches $10^{-4}$ at 20,244 and 29,299 but never reaches a
complete $10^{-6}$ window. Across the entire sweep, only three Runge cases
ever reach a $10^{-8}$ window, and **no case reaches a $10^{-10}$ window**.
First passage does not imply that the error stays below the threshold.
The full threshold accounting is in the endpoint records.

## What the executed/refit trajectories say

In the phase plots, moving left improves the numerical dictionary error $R$;
moving down improves the executed function error $E$. Arrows follow training.
Approaching $E=R$ can mean exploiting a useful dictionary, or it can accompany
a poor approximation plateau. A large gap means a detached numerical fit does
better, without showing that joint Adam can quickly realize that fit.
Panel ranges differ, so geometric path length on these plots is not a speed
measurement. Use Figure 2 and the window scores to compare learning speed.

Refits use the existing construction reference metric, an SVD of the scaled
training feature matrix, and relative singular-value cutoffs
$10^{-10},10^{-12},10^{-14}$. The primary plots use $10^{-12}$. All three
errors, coefficient norms, and numerical ranks are retained in the
[checkpoint records](analysis/checkpoints.json). Tiny refit errors can be
sensitive to the cutoff and finite precision; they are numerical diagnostics,
not exact approximation-capacity certificates.

![Runge executed and detached-refit errors through training](figures/phase_runge.png)

**Figure 3. Runge phase trajectories.** Columns are settings A–D and rows are
seeds 0–1. Colors identify base rates. Circles, squares, diamonds, and triangles
mark 1k, 20k, 50k, and 100k. The dotted equal-error line is outside these panels'
displayed ranges because the refit errors are far below the executed errors.
Both errors use the same midpoint grid and checkpoint geometry.

Runge leaves substantial numerical readout opportunity across the tested
settings. Better executed accuracy therefore need not coincide with a better
refit. For A/0.0001, seed 0 improves its executed error from 0.106 at 1k to
$2.36\times10^{-9}$ at 100k, while its primary refit worsens from
$8.81\times10^{-24}$ to $9.67\times10^{-20}$. The refit is still vastly below
the executed error. This example also illustrates why a single low endpoint
does not replace the final-window ranking.

![Mixed-target executed and detached-refit errors through training](figures/phase_mixed.png)

**Figure 4. Mixed phase trajectories.** Layout, colors, and age markers match
Figure 3. The dotted line is $E=R$. Several B trajectories approach poor
dictionary plateaus, while C and D can leave extremely small refit errors
unexploited. A at 0.003 improves both errors after 20k in both seeds.

The B/0.001 seed-0 plateau is especially informative. From 20k to 100k, executed
MSE changes from $1.93\times10^{-4}$ to $1.86\times10^{-4}$, while primary
refit MSE worsens from $1.25\times10^{-4}$ to $1.73\times10^{-4}$. The worsening
persists at all three cutoffs. Yet the RMS net change in $h\gamma$ is 0.239 and
86.9% of neurons change slope magnitude by more than 10%. Thus **continued
slope motion can coexist with little useful dictionary improvement**.

By comparison, selected A/0.003 improves the primary refit after 20k by
145-fold and 166-fold in seeds 0 and 1, alongside better executed errors.
Net RMS slope changes over that interval are 0.134 and 0.0598, smaller than in
the stalled B seed. Its net RMS center changes are $7.38h$ and $1.96h$.
This is evidence of useful joint adaptation over the measured interval;
it does not isolate the causal contributions of slopes and centers.

![Five-sine executed and detached-refit errors through training](figures/phase_five_sine.png)

**Figure 5. Five-sine phase trajectories.** Encoding matches Figures 3–4.
Selected C/0.001 moves down and left after 20k in both seeds. Some faster base
rates create very low refits while their executed error fluctuates; other
prescriptions remain close to much poorer dictionaries. A single gap value
does not distinguish these histories.

For C/0.001, from 20k to 100k, primary refit MSE falls from
$1.453\times10^{-5}$ to $1.485\times10^{-7}$ in seed 0 and from
$2.598\times10^{-3}$ to $4.604\times10^{-7}$ in seed 1: improvements of about
98-fold and 5,642-fold. Both improvements persist at all three cutoffs.
Executed midpoint errors finish at $6.075\times10^{-7}$ and
$6.463\times10^{-7}$, giving primary gaps of 4.09 and 1.40. These are exact
checkpoint errors; the higher final-window scores in Table 2 average the
ongoing fluctuations of constant-rate Adam.

The geometry continues changing after 20k: net RMS changes in $h\gamma$ are
0.236 and 0.444, and net RMS center changes are $2.11h$ and $4.51h$.
Contribution-weighted median scales actually decrease from 0.864 to 0.770
and from 0.811 to 0.737. Useful adaptation here is not continued growth of a
single slope scale. The primary refit coefficient norm reaches
$3.69\times10^6$ in seed 1, another reason to treat the small numerical gap as
a diagnostic rather than an easily attainable readout optimum.

## Scale distributions and frequency learning

The geometry plots retain every neuron, rather than compressing the model to
one RMS scale. A near-zero slope can have negligible executed contribution;
the count and contribution-weighted distributions therefore answer different
questions. Moreover, $h$ is the original spacing, while learned centers can
redistribute. The scale $|h\gamma|$ alone does not specify local feature overlap.

![Runge learned centers and individual slope scales at 100k](figures/geometry_runge.png)

**Figure 6. Runge geometry at 100k.** Columns are A–D; the top row uses base
0.001 and the bottom row each setting's selected base rate. Circles and
triangles distinguish seeds. Horizontal position is the learned center and
vertical position is $|h\gamma_j|$, with a linear region near zero and a log
scale above $10^{-3}$. Color is the normalized contribution weight within
each seed, clipped below $10^{-8}$ for display. Domain boundaries are dotted.
All neurons, including halos and nearly inactive features, remain visible.

![Mixed learned centers and individual slope scales at 100k](figures/geometry_mixed.png)

**Figure 7. Mixed geometry at 100k.** Encoding matches Figure 6. Several
settings show broad and narrow populations, whereas B/0.001 places most
contribution in the narrower population. These are distributions over learned
neurons, not a decomposition assigning each population to one target sine.

![Five-sine learned centers and individual slope scales at 100k](figures/geometry_five_sine.png)

**Figure 8. Five-sine geometry at 100k.** The same comparison exposes how base
rate and readout/center ratios change the learned dictionary. Columns have
their own axis ranges; compare numerical scales rather than apparent point
separation. The corresponding count and weighted cumulative distributions are
in Figure 14.

![Mixed frequency-component error at the previous and selected rates](figures/frequency_mixed.png)

**Figure 9. Mixed frequency learning.** Columns are settings and rows are
seeds. Color identifies frequency 1 or 10; solid lines use the selected base
rate and dashed lines use 0.001. Each value is the norm of the residual's sine
and cosine coefficients at that frequency, divided by the target sine
coefficient. This includes amplitude and phase error. Curves coincide when
the selected rate is 0.001.

![Five-sine frequency-component error at the previous and selected rates](figures/frequency_five_sine.png)

**Figure 10. Five-sine frequency learning.** Encoding matches Figure 9, now
with frequencies 1, 2, 4, 8, and 16. These errors describe the executed network,
not detached fits. They do not include error outside the target modes, which
is separately retained in the checkpoint records and contributes to total MSE.
Small errors in all five displayed modes need not mean equally small total
function error.

A tanh feature contributes to overlapping frequencies; a visible scale band
does not establish a frequency-specific layer. Neither five distinct bands nor
a particular value such as $\lambda=0.25$ was imposed or used for selection.
The complete neuron parameters and signed mode contributions are retained in
the local per-group analysis archives for closer inspection.

For five-sine C/0.001, the contribution-weighted median at 100k is about 0.75,
compared with 1.71 and 1.77 for the old A/0.001 seeds. Thus the previously
observed scale near 1.7 is not required by this target: changing only the
readout rate factor at the same base produces a broader, more accurate learned
dictionary. Figures 8 and 14 retain the spread around those medians. At the
selected endpoints, 99.67% and 99.88% of executed residual MSE lies outside
the five target sine/cosine pairs. Learning their coefficients accurately is
therefore only part of the remaining precision problem.

## Scope, verification, and reproduction

This is a fixed-width, fixed-horizon Adam comparison. At one width, the powers
of $h$ specify physical learning-rate ratios; they do not establish a scaling
law across widths. Tuning the shared base rate changes all three physical
rates. It is not a separate readout-only or geometry-only intervention.
The two seeds do not justify population-level confidence intervals, and the
100k endpoints do not establish convergence. Boundary optima remain unresolved.

The slope factor is $1/h$ throughout this study. These results do not compare
it against a separately tuned $1/h^2$ prescription, nor against GD or
pre-Adam gradient scaling. No extra rates, widths, targets, or trajectories
were added after inspecting results.

The implementation reuses the historical numerical update kernel. Checks
cover the complete case matrix, paired initialization, physical rate arrays,
finite histories, source-state imports, checkpoint loss reconstruction,
frequency contribution sums, and residual energy closure. Detached fits use
21 saved dictionaries per trajectory: initialization, 1k, 5k, 10k, 20k, and
every 5k afterward. New training retains complete states every 1k and publishes
them to the Modal volume every 5k; imported histories keep their original
sparse checkpoint schedule.

The [execution audit](execution_audit.json) accounts for 102 fresh trajectories,
12 continuations, six reused references, and 11,160,000 new case updates.
All 126 reused reference checkpoints reproduce the earlier executed errors
and all 378 refit errors exactly; their window scores and threshold times also
match. Per-group analysis caches record both analyzer and checkpoint hashes.

The experiment-family suite passed **155 tests, with 5 skipped**. The complete
repository suite had **719 passed, 17 failed, and 9 skipped**. All 17 failures
also occur in source revision `4ecd4f7b`; they concern existing numerical
thresholds, missing optional packages/data, and cross-test module collisions.
The baseline archive has one additional failure because it lacks Git metadata.
The [test audit](test_audit.json) records exact failure IDs and source hashes.
The full repository suite is therefore not clean, but this campaign introduces
no new failure IDs in that comparison.

Training ran in [this Modal application](https://modal.com/apps/kinematic-pretrain/main/ap-LAHObrWUi2oCKPkvJis7Fh)
with at most two H100 workers and the existing pinned FP64 environment.
Raw state, traces, configuration, environment, and lineage live in volume
`precision-mlps-lr-sweep-20k` under `base-lr-100k-v1`. Locally they are under
`base-lr-100k-v1/` beside this report. The
[launcher](../../../../experiments/expD06_fixed_center_scales/base_lr_100k_modal.py)
and [analyzer](../../../../experiments/expD06_fixed_center_scales/base_lr_100k_analysis.py)
provide the execution and reconstruction paths.

The main numeric evidence is the [paired rate table](analysis/paired_scores.csv),
[selected rates](analysis/selected.csv),
[per-seed endpoints and motion intervals](analysis/endpoints.json),
[checkpoint errors and diagnostics](analysis/checkpoints.json), and
[verification record](analysis/verification.json). Large raw states and
per-group array caches remain outside Git; retrieve them from the volume and
run the commands in the protocol to regenerate the analysis and figures.

## Full-grid and distribution views

![Window-error histories for every base rate](figures/all_histories.png)

**Figure 11. All five base rates through 100k.** Columns are settings A–D;
rows are targets. Color identifies base rate; solid/dashed lines identify
seeds 0/1. Each curve is trailing 2k-update training MSE. This view retains
slow and plateauing cases excluded by the per-setting rate selection.

![Runge count and contribution-weighted cumulative scale distributions](figures/cdf_runge.png)

**Figure 12. Runge scale distributions at 100k.** Columns are settings and
rows are seeds. Blue uses the previous base rate and orange the selected
rate. Solid lines count neurons equally; dashed lines accumulate normalized
contribution weights. A large count fraction near zero need not carry much
executed output. Curves overlap when the selected rate is unchanged.

![Mixed count and contribution-weighted cumulative scale distributions](figures/cdf_mixed.png)

**Figure 13. Mixed scale distributions at 100k.** Encoding matches Figure 12.
Comparing count and weighted curves prevents inactive or weakly contributing
neurons from being mistaken for an equally important scale population.

![Five-sine count and contribution-weighted cumulative scale distributions](figures/cdf_five_sine.png)

**Figure 14. Five-sine scale distributions at 100k.** Encoding matches Figure
12. Neither the count median nor the weighted median alone identifies which
target frequencies are represented or how accurately they are executed.
