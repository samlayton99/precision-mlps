# Readout-dependent slope learning: execution protocol

This study asks whether removing the explicit learned-readout magnitude from
the slope gradient improves useful geometry acquisition throughout training.
The rate ablation also tests whether the modified rules require different
overall rates or a different readout/slope balance. It follows the completed
[cosine study](../../results/checkpoint_D_optimizers/expD06_fixed_center_scales/cosine_readout_100k/README.md).

Every trajectory starts from the same paired physical initialization, with
zero Adam moments. No arm imports a trained state. Resuming a run's own exact
checkpoint is permitted; branching a historical method into another is not.
Correctness tests use synthetic inputs or short trajectories from initialization.

| Quantity | Definition |
|---|---|
| $c_j,\gamma_j,x_j$ | Physical readout, signed slope and center |
| $h$ | Construction spacing $2/467$ at total width 512, including halos |
| $\alpha_j$ | Fixed construction readout allowance for neuron $j$ |
| $S_j$ | Residual/feature-derivative contraction with $\partial_{\gamma_j}L=c_jS_j$ |
| $P_j$ | $1/\sqrt{c_j^2+(0.1\alpha_j)^2}$, evaluated before the update |
| $P_{j,0}$ | The same multiplier evaluated once at initialization and held fixed |
| $W_t$ | Arithmetic mean training MSE over updates $t-1999$ through $t$ |
| $E_t,R_t$ | Executed and detached-readout-refit midpoint-grid MSE |

## Fixed setup and intervention

Use FP64 full-batch Adam, half-MSE loss, $\beta_1=0.9$, $\beta_2=0.999$, and
physical numerical epsilon $10^{-8}$. Report MSE. Train on the established
7,473 uniform endpoint-inclusive points on $[-1,1]$, retaining each target's
continuous unit-RMS normalization without mean subtraction. Width is 512,
and seeds are 0 and 1. Each seed's physical arrays are identical across
targets, rules and rate settings. Retain construction-scaled Gaussian Xavier
readouts, small physical Xavier slopes and construction centers.

Only the slope update is modified. Readout, bias and center gradients remain
ordinary. Centers remain learnable in $x_j$; slopes remain signed physical
$\gamma_j$. This isolates slope acquisition before any extension of the
readout-dependent rule to center updates. There are no schedules, moment
resets, live readout solves, projection, clipping or gradient-norm matching.

With $r_a=\widehat f(x_a)-f(x_a)$, compute the factor-free signal directly:

$$
S_j=\frac1M\sum_a r_a(x_a-x_j)
\operatorname{sech}^2\!\left(\gamma_j(x_a-x_j)\right).
$$

Do not recover it by division by $c_j$. Use the existing stable tanh
derivative. Removing the explicit $c_j$ amplitude does not remove readout
dependence of the residual or vanishing signal due to feature saturation.

**Table 1. Six slope-update rules. Adam retains its own moment history under each rule. $\mathcal A$ denotes its normalized moment direction. Exact hard sign is gradient-side only, with $\operatorname{sign}(0)=0$.**

| Rule | Input to slope moments | Multiplier after normalization |
|---|---|---|
| Ordinary | $c_jS_j$ | 1 |
| Hard sign, pre | $\operatorname{sign}(c_j)S_j$ | 1 |
| Soft sign, pre | $c_jP_jS_j$ | 1 |
| Soft sign, post | $c_jS_j$ | $P_j$ |
| Frozen allocation, pre | $P_{j,0}c_jS_j$ | 1 |
| Frozen allocation, post | $c_jS_j$ | $P_{j,0}$ |

The two frozen-allocation controls train independently from update zero.
They separate an evolving coefficient-dependent allocation from its initial
allocation. For Adam, fixed input multipliers cancel when epsilon is zero;
with the fixed nonzero epsilon here, their threshold effect is part of the
comparison. Measure epsilon-dominated fractions. Post-Adam inverse factors
can strongly increase actual slope steps; they are not the same operation as
replacing the gradient's readout coefficient by a sign.

## Six explicit rate settings

Let $\eta_c=\eta A$ (also the bias rate), $\eta_\gamma=\eta B$ before any
post-Adam inverse factor, and $\eta_x=\eta\sqrt h$. The base-rate comparison
therefore changes all three rates; the readout/slope-factor ablation keeps
the center rate fixed at its base-$10^{-3}$ value. All coefficients remain
constant throughout a trajectory.

**Table 2. Common rate grid, applied identically to all six rules. The four base-$10^{-3}$ rows form a complete 2×2 readout/slope-factor comparison. The other two rows vary overall speed around the established anchor.**

| Cell | $\eta$ | Readout factor $A$ | Slope factor $B$ | Physical readout/bias rate | Physical slope rate | Physical center rate |
|---|---:|---|---|---:|---:|---:|
| R0 | 1e-3 | $\sqrt h$ | $1/h$ | 6.54420e-5 | 0.233500 | 6.54420e-5 |
| Rlow | 3e-4 | $\sqrt h$ | $1/h$ | 1.96326e-5 | 0.070050 | 1.96326e-5 |
| Rhigh | 3e-3 | $\sqrt h$ | $1/h$ | 1.96326e-4 | 0.700500 | 1.96326e-4 |
| Rh | 1e-3 | $h$ | $1/h$ | 4.28266e-6 | 0.233500 | 6.54420e-5 |
| Gsmall | 1e-3 | $\sqrt h$ | $1/\sqrt h$ | 6.54420e-5 | 0.015281 | 6.54420e-5 |
| Bothsmall | 1e-3 | $h$ | $1/\sqrt h$ | 4.28266e-6 | 0.015281 | 6.54420e-5 |

The base range brackets the previously useful $10^{-3}$ by factors of about
three. Reducing the slope factor by $\sqrt h$ tests whether removing the
readout gate permits smaller physical slope rates. It is not a prediction
that Adam must move farther after a gradient-amplitude change. At this one
width, these factors define physical rate choices, not evidence for a width
transfer law. The sparse design does not cross all three base rates with
every factor pair, and it does not claim an independently optimized global
rate for each rule. Report boundary selections; do not automatically expand.

## Two stages, at most 180 trajectories

1. **Rate ablation:** mixed and five equal sines, six rules, six rate cells,
   two seeds: 144 fresh trajectories to 100k.
2. **Fixed-setting transfer:** Runge, phase-shifted five equal sines and
   wavepacket, six rules, one selected cell per rule, two seeds: 36 fresh
   trajectories to 100k. Select before running these targets.

For each rule, select one cell by the geometric mean of its four
$W_{100k}$ values on the two rate-ablation targets and both seeds. Compute
this as the mean log score; target normalization is unchanged. This gives
the two functions equal weight in relative accuracy, instead of allowing
the larger absolute-error function alone to dominate. A candidate must be
finite in all four trajectories. Break exact ties in Table 2 order. If no
candidate is eligible, record that result and omit that rule's transfer
runs. No seed-specific or target-specific cell is selected. Report all
individual outcomes and rate sensitivities, not just the selection score.

The additional functions have appeared in earlier studies. This is transfer
of a preselected setting to additional known functions, not an unseen-target
generalization estimate. The same two seeds measure paired initialization
variability; there is no independent confirmation-seed phase. The midpoint
grid is an approximation diagnostic and never selects rates.

The maximum is 18 million new case updates. Short GPU benchmark updates are
retained within their own trajectories. Use the existing pinned Modal image
and volume with at most two H100 workers. Benchmark complete computation and
checkpoint publication before launching the matrix. Record nonfinite failures
at their first age, mask later diagnostics and continue other cases. No
automatic extension beyond 100k or extra hyperparameter search is included.

## Evidence and verification

Retain per-update loss, slope and center motion, physical gradient norms,
moment-input norms, normalized directions, applied gain, epsilon fractions
and small-readout fraction. Save full parameter/moment state at initialization,
100 updates, every 1k, and the terminal age; monitor every 200 updates and
publish resumable state and traces every 5k. Keep the initial multiplier in
every checkpoint. Record sign crossings and core/halo coefficient and gain
distributions at diagnostic checkpoints.

Use the same 21 diagnostic ages and fixed-metric detached refits as the
cosine study: ages 0, 1k, 5k, 10k, 20k, then every 5k through 100k; SVD
cutoffs $10^{-10},10^{-12},10^{-14}$, primary $10^{-12}$; 32,768 midpoint
samples and a 65,536-point terminal evaluation. Fit detached readouts only
on the original training grid with fixed $D=\operatorname{diag}(\sqrt\alpha)$.
Store retained rank and coefficient norm at all cutoffs. Each refit uses its
own trajectory's checkpoint, without changing live training.

Report both seeds' $W_{20k},W_{50k},W_{100k}$, first complete 2k windows below
$10^{-4},10^{-6},10^{-8},10^{-10}$, equal-rate paired comparisons and each
rule's selected-setting transfer. Plot rate sensitivities before comparing
selected methods. Include executed/refit paths, full signed slopes and
centers, count/activity scale distributions, per-frequency errors, and net
versus cumulative movement before and after the initial transient. Refit
improvement after 20k and 50k is especially relevant; neither increased
movement nor a particular $h\gamma$ is a success criterion.

Verify physical-gradient factorization against differentiation and a finite
difference, signed and zero-readout behavior, ordinary-kernel equivalence,
declared Adam moment inputs and post multipliers, unchanged readout/center
updates at a common initial state, rate vectors, paired starts, failure
masking, and exact continuation of each rule's own state. These are software
correctness checks, not trained-state interventions. Validate scoring and
selection on synthetic records, and verify detached-refit and sampling
provenance before interpreting precision differences.

The deliverable is the bounded matrix, verified numerical evidence and a
report separating executed accuracy, useful dictionary acquisition and
parameter movement. Negative results or different optimal cells across
rules are valid outcomes. Floor sensitivity, modifying center gradients,
GD, broader rate grids and width transfer are subsequent experiments, not
part of this first campaign.
