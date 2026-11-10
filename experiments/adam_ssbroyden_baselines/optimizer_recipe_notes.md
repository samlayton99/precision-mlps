# FP64 optimizer recipes: nine-hour campaign

The campaign starts on 2026-11-10 at 12:04:14 UTC and ends at 21:04:14 UTC.
Stop launching training at 20:34:14 UTC and reserve the last 30 minutes for
checkpoint verification, uploads, and figures. Together Slurm (`ssh slurm`)
may use at most four concurrent GPUs. W&B is
`hazy-research/precision-mlps-baselines`. This note supersedes the older
README's update budgets and higher-precision diagnostics for this campaign.

## Comparison contract

The core has 225 runs: five optimizer recipes, three targets, five actual
hidden widths, and three confirmation seeds. Targets on $[-1,1]$ are
$\sin(2\pi x)$, $\sin(2\pi x)+0.5\sin(6\pi x)+0.25\sin(14\pi x)$, and
$(1+25x^2)^{-1}$. Widths are 64, 128, 256, 512, and 1024. Development uses
seeds 0 and 1; frozen-recipe confirmation uses seeds 2, 3, and 4.

Adam and Muon have a cumulative 200,000-update cap. SOAP, SSBroyden, and
L-BFGS have a cumulative 30,000-update cap. Adam warm-up for the two
quasi-Newton finishers may use up to 10,000 separately counted updates.
Resets and resumptions do not replenish budgets. Capped and interrupted
trajectories are not labelled converged.

All model and optimizer arithmetic remains FP64. The same Glorot physical
initialization is shared across methods for each case. There is no boosting,
higher-precision training, or least-squares fitting in trained models.
Explicit QI and QUILLS are separate FP64 construction references. QUILLS'
least-squares coefficients never enter optimizer training. Count all halo
neurons and mark inadmissible construction widths explicitly.

Start with 4096 equally spaced training points including endpoints. Validation
uses 8192 cell midpoints, and selects the sole exported inference model.
Frozen reporting uses 8192 quarter-cell points and never selects recipes or
checkpoints. Compare 4096 and 8192 training samples on width-512 development
cases; promote 8192 for a target only if both development seeds improve beyond
FP64 replay tolerance. Ordinary and stable-pair evaluation of the same saved
weights are reported separately. The construction suite's historical
`sine=sin(4*pi*x)` alias must not replace this campaign's `sin(2*pi*x)`.

## Evidence at activation

The 12-case screen from commit `ebb55181`, Slurm array 851, completed and
verified all uploaded model and state artifacts. Its immutable parent is
`model-3225b95d5193:v3`, validation L2RE $2.431186229626317\times10^{-10}$.
Stable evaluation plus gradient-scaled SSBroyden reached
$2.425729533044071\times10^{-10}$ after 200 additional accepted updates and
was still active. W&B run `d6fe9c964d05` contains that result. It is a 0.22%
improvement on one rescued checkpoint, not a confirmed general recipe.
Actual-Hessian low-curvature projection produced only small gains in this
screen. Earlier repeated metric resets, especially gradient-scaled identity,
were useful; their transfer to fresh starts must remain explicit.

## Ordered trick catalogue

1. **Numerical floors and dtypes.** Separate curvature thresholds from scalar
   guards and line-search resolution. Test adaptive denominator epsilons
   $10^{-8},10^{-16},10^{-32}$, with epsilon inside the square root recorded
   separately. Preserve exact-zero handling. SOAP's reference implementation
   casts covariance/eigenbasis work to FP32, and original Muon uses BF16;
   neither cast is permitted here.
2. **Stable evaluation.** Evaluate nearby tanh differences directly and use
   stable first/second derivatives. Save frozen pairing metadata. A coordinate
   transform followed by ordinary evaluation is a separate experiment.
3. **SSBroyden.** Continue the stable winner within its remaining cumulative
   30k budget. Compare fresh starts with ordinary/stable evaluation, identity
   and gradient-scaled recovery, small guards, and Adam handoffs at 0/2k/10k.
4. **L-BFGS.** Histories 20/100/300; identity, secant-scaled, and gradient-scaled
   restart metrics; positive finite curvature pairs; bounded history resets;
   strong or approximate Wolfe search with explicit small tolerances.
5. **Adam.** Learning rates $10^{-4},3\cdot10^{-4},10^{-3},3\cdot10^{-3},10^{-2}$;
   epsilon, moments, constant/cosine/plateau-decay schedules, moment reset at
   decay, and separately identified EMA candidates.
6. **SOAP.** The Adam LR grid; epsilon; covariance refresh periods 1/10/50;
   momentum and covariance averaging; correct basis/moment bookkeeping;
   optional preconditioning of bias vectors. The first covariance-only call
   is not a parameter update.
7. **Muon.** Rates $10^{-3},3\cdot10^{-3},10^{-2},3\cdot10^{-2},10^{-1}$;
   auxiliary Adam rate ratios 0.03/0.1/0.3; normalization epsilon; momentum
   0.9/0.95/0.99; Nesterov; five Newton-Schulz steps versus labelled convergent
   polar refinement. Core Muon updates the native $W\times1$ hidden matrix;
   Adam updates biases and readout. This rank-one shape limits interpretation.
8. **Objective and coordinates.** Raw MSE, fixed normalized MSE, square-root
   and log objectives; diagonal scaling and neighboring coordinates. Always
   report raw error and reset incompatible state when changing the objective.
9. **Search and recovery.** Search limits 80/160 and curvature constants 0.9/0.3;
   evaluated-step retention; reject ascent/invalid curvature. Stop after three
   zero-progress recoveries, preserving the best model.
10. **Averaging and sampling.** Parameter EMA at 0.99/0.999 and then tail
    averaging; evaluate averaged models explicitly. Additional training
    samples require matched evidence before increasing sweep cost.

Lower-priority follow-ups are pairwise readout reductions, neuron ordering,
parameter-block LR multipliers, clipping for observed instability, separately
labelled generic initialization families, budgeted perturbation/restarts,
actual-Hessian hybrid rescues, and packed-affine Muon. These are candidates,
not a promise to exhaust every combination in nine hours.

## Selection, execution, and records

Tune on the three targets at widths 128/512. Screening rungs are
10k/50k/200k for Adam/Muon and 3k/10k/30k for the other methods. Retain the
best two and one additional late improver when distinct. Change one family
of settings at a time; rank geometric-mean validation-error ratios, breaking
ties by failures and then cost. Confirm finalists on development seed 1.
Stop new tuning trials at 14:34:14 UTC and freeze evaluated recipes by
15:04:14 UTC; unfinished candidates remain provisional.

Near-plateau windows are 2k/5k/10k for 30k methods and 10k/20k/40k for 200k
methods, with fractional training-MSE improvement tolerance $10^{-6}$.
Plateau-decay recipes reduce LR by ten before terminating, at most three
times within the same budget. Coverage proceeds through seed 2 before seeds
3 and 4. Add exponential and high-frequency sine targets only after verified
core coverage and if time remains.

Keep every update's raw train/validation history. W&B charts retain every
20th Adam/Muon update and every third 30k-method update, plus endpoints and
phase transitions, with network transmission batched about every 30 seconds.
Preserve the selected model, full resumable state, source/configuration hashes,
initialization/handoff hashes, and immutable artifact versions. Download and
verify selected models and continuation state. Show median and range across
three seeds, individual points, and a separately labelled best-of-three curve.
Report time, objective calls, failures, caps, and unfinished coverage alongside
accuracy. Negative or inconclusive results remain valid evidence.

## Evaluated selection and execution gap

The initial matrix completed all 144 cases, including downloaded model and
resume-state verification. It used six anchors per recipe: all three targets
at widths 128 and 512, seed 0. Adam/Muon were screened at 10k updates and the
other methods at 3k. The comparison ranked geometric-mean validation-error
ratios across those matched anchors. The frozen recipes below are provisional
winners of that screen, not fully tuned or seed-1-confirmed recipes.

| Method | Selected initial-screen settings |
| --- | --- |
| SSBroyden | Stable physical tanh evaluation; 10k Adam warmup at $10^{-3}$; custom update; curvature guard $10^{-32}$; scalar guard $10^{-50}$; legacy search; gradient-scaled metric recovery |
| L-BFGS | 2k Adam warmup at $10^{-3}$; history 300; secant initial metric; approximate Wolfe search; bounded history resets |
| SOAP | LR $10^{-2}$; moments $(0.9,0.999)$; epsilon $10^{-8}$; covariance decay 0.95; refresh every 10 updates; constant LR |
| Muon | Hidden-matrix LR $10^{-1}$; auxiliary Adam ratio 0.1; momentum 0.95 with Nesterov; five FP64 Newton–Schulz steps; epsilon $10^{-8}$; constant LR |
| Adam | LR $10^{-2}$; moments $(0.9,0.999)$; epsilon $10^{-8}$; constant LR |

Five SSBroyden continuations reached 10k updates before the second-stage
interruption. On sine at width 128, stable evaluation with 10k warmup reached
validation L2RE $5.363839240229263\times10^{-10}$. The earlier rescued
width-512 seed-1 trajectory reached $2.33041894492205\times10^{-10}$ and
stopped at 22,439 cumulative SSB updates after repeated search/recovery
failures. Neither observation establishes an optimizer-independent floor.

The second-stage array requested 90 continuations and 81 new trials. During
queue reordering, its pending tasks were held after 13:24 UTC and were not
released until 16:43 UTC. This execution gap consumed the tuning window.
Only the first five continuations trained; the remaining tasks hit the
predeclared start or tuning deadline. Their Slurm `COMPLETED`/`FAILED` states
must not be counted as completed experiments. In particular, the proposed
epsilon, transformed-objective, cosine, EMA, SOAP-moment, and additional Muon
trials had not been evaluated before the confirmation recipes were frozen.
Seed-1 transfer and 4096-versus-8192 sample checks were also not completed
before freezing, so confirmation retains 4096 training points.

The 225 confirmation cases were frozen from the original matched screen
without consulting confirmation seeds. Their source snapshot is `5a510702`,
and their status is explicitly `provisional` in `frozen-recipes.json`.
`selection-01.json` preserves the matched initial selection; later incomplete
continuations do not retroactively change that selection.

The current Together node actually reports **NVIDIA H100 80GB HBM3**, rather
than the H200 hardware assumed in the initial plan. Its normal QOS caps this
user at three GPUs; available concurrency also varies with other jobs.
Reference provenance records JAX/JAXlib 0.8.2, NumPy 2.5.4, and SciPy 1.18.1.
The 27 admissible FP64 reference models were downloaded and verified in
`fp64-campaign-construction-references:v0`; explicit QI is inadmissible at
width 64 under its default halo rule. These references remain separate from
all trained-model initialization and optimization.

After the core was frozen, a separate development follow-up array was queued
at 17:20 UTC. Slurm array 1366 depends on successful completion of all 225
confirmation tasks in array 1316; it cannot compete with them for GPUs. Its
117 tasks comprise 15 full-budget continuations of the frozen development
controls, 15 seed-1 transfer checks at width 512, six SSBroyden sample checks
using 8192 training points on seeds 0 and 1, and the 81 previously unstarted
numerical candidates. New candidates use their full method-specific caps;
continuations retain their accumulated update counts. Cosine and epsilon
tests precede the remaining numerical candidates. All follow-ups retain the
20:34:14 UTC training cutoff, so unfinished cases remain explicitly unfinished.
These are post-freeze development results. They cannot retroactively establish
that the confirmation recipes were fully tuned, or change those recipes.

## Completed provisional core sweep

All 225 confirmation tasks completed with exit code zero, including downloaded
model and resume-state verification. Slurm records the first start at
16:47:29 and the last finish at 19:27:54 on 2026-11-10: 2 hours 40 minutes
elapsed and 7.679 allocated GPU-hours, including uploads and verification.
Peak concurrency was three GPUs. Every saved model has finite FP64 physical
parameters, and all 45 target/width/seed anchors share exactly the same
initialization and data across the five optimizers. All 225 raw histories
passed the update-counter, phase-transition, and cumulative-budget audits.

The immutable result bundle is
`hazy-research/precision-mlps-baselines/fp64-campaign-20261110-results:v8`.
It contains the complete width/time figures, individual results, seed
statistics, stopping-progress audit, and scheduler accounting. Training uses
source `5a510702`; the analysis code is `6ff4fbdf`. Both ordinary and stable
evaluation are retained. The table below uses ordinary FP64 evaluation on the
8192-point report grid at **512 actual hidden neurons**. Trained rows are
medians across seeds 2, 3, and 4; the construction rows are deterministic.

| Method or separate reference | Sine | Sine mixture | Runge |
| --- | ---: | ---: | ---: |
| Adam to SSBroyden | $8.33\times10^{-10}$ | $8.63\times10^{-9}$ | $5.75\times10^{-10}$ |
| Adam to L-BFGS | $6.36\times10^{-6}$ | $7.79\times10^{-4}$ | $2.93\times10^{-6}$ |
| Adam | $6.29\times10^{-3}$ | $1.34\times10^{-1}$ | $1.16\times10^{-3}$ |
| Muon with auxiliary Adam | $6.34\times10^{-3}$ | $2.74\times10^{-2}$ | $2.85\times10^{-3}$ |
| SOAP | $5.91\times10^{-3}$ | $2.61\times10^{-1}$ | $2.25\times10^{-3}$ |
| Explicit QI, FP64 | $1.91\times10^{-12}$ | $1.57\times10^{-12}$ | $5.11\times10^{-13}$ |
| QUILLS, separate FP64 LS reference | $3.75\times10^{-15}$ | $1.15\times10^{-14}$ | $1.24\times10^{-14}$ |

The best SSBroyden report errors across all tested widths and seeds are
$5.0150\times10^{-11}$ for sine (width 128, seed 4),
$6.2392\times10^{-9}$ for the mixture (width 512, seed 3), and
$1.3207\times10^{-10}$ for Runge (width 128, seed 4). The sine winner is
`model-cb0c6aa00c92:v0`; it stopped after 28,893 SSB updates and 52 metric
resets, following 10,000 Adam updates. These are different trajectories from
the earlier width-512 seed-1 rescue. Width and initialization materially
affect the result; the sweep does not establish a universal error floor.

There were 179 update-cap stops, 32 plateau stops, and 14 SSBroyden search
failures after recovery. All 31 capped SSBroyden trajectories improved their
running best validation L2RE by more than 10% over their final 5000 updates;
33 of the 45 capped L-BFGS trajectories did so. Capped trajectories therefore
remain explicitly budget-limited. The other methods are also provisional
initial-screen recipes, and the development trials must be read separately
before drawing conclusions about tuning.

Across the 225 selected trained models, report/validation L2RE ratios range
from 0.99714 to 1.00294 using each recipe's evaluation method; validation/train
ratios range from 0.98432 to 1.00000. This checks agreement on the specified
finite grids. It does not establish a continuous-domain error bound or
replace the separate 4096-versus-8192 training-sample experiment.

## Post-freeze findings and bounded handoff

The training cutoff was 20:34:14 UTC on 2026-11-10. The original 117-case
follow-up matrix finished 83 experiments, interrupted three at the deadline,
and left 31 unstarted. All 86 started experiments have downloaded, verified
best-validation models and continuation states; their complete raw histories
passed the counter and budget audit. The three interrupted cases are the
Runge L-BFGS gradient-metric trial at 5120 updates and the no-warmup L-BFGS
sine/mixture trials at 5120/4608 updates. They are not ranked as completed
experiments. Remaining pending tasks were cancelled, and the campaign queue
was empty by 20:34:47 UTC.

Six additional width-512 seed-1 checks completed: three for Muon cosine decay
in job 1639 and three for the SSBroyden log objective in job 1652. Each job
temporarily used one of the three available GPU slots while the original
array continued with two; the original concurrency was restored on exit.
These checks used development data only and did not change the frozen core.
Including these checks, the follow-up evidence contains 89 completed and
three interrupted experiments. Stopping reasons are 71 update caps, nine
plateaus, nine search failures, and three deadline interruptions. All 92
started cases have verified artifacts and audited histories.

The strongest first-order improvement is Muon cosine decay from the selected
initial LR 0.1 to $10^{-4}$ times that rate over its 200k-update horizon.
Its width-512 validation L2RE improves on all three targets in both seeds:

| Target | Cosine, seed 0 | Error ratio to constant LR | Cosine, seed 1 | Error ratio to constant LR |
| --- | ---: | ---: | ---: | ---: |
| Sine | $2.277\times10^{-4}$ | 0.0405 | $2.496\times10^{-4}$ | 0.0387 |
| Sine mixture | $9.463\times10^{-3}$ | 0.3424 | $1.527\times10^{-2}$ | 0.5921 |
| Runge | $2.939\times10^{-4}$ | 0.0869 | $2.299\times10^{-4}$ | 0.0905 |

The seed-1 comparison verifies identical source, initial parameters, and
training/validation grids against the constant-LR controls. This is a
supported candidate for the next Muon sweep; the current 45 core Muon runs
still use the original constant rate. Cosine decay did not consistently
help Adam and worsened all three SOAP seed-0 results. Epsilons of $10^{-16}$
and $10^{-32}$ produced mixed results rather than a general improvement.
Adam with epsilon $10^{-32}$ is a candidate for further checking: its seed-0
error ratios are 0.656, 0.570, and 1.100 across the three targets, without a
matching seed-1 confirmation in this campaign.

There is a numerical comparability limitation in the seed-0 quasi-Newton
ablations. Full-budget controls resumed source `ddbd76c8`; fresh candidates
used `5a510702`, which includes the separate adaptive-moment age counter.
The warmup cache includes source hashes and was regenerated. Although the
warmup settings match, SSBroyden's sine and mixture handoffs differ in
relative parameter norm by 8.28% and 1.84%, respectively; Runge matches
exactly. L-BFGS's sine handoff differs by 0.256%, while its other two targets
match. The first recorded metric differences are at rounding scale, but the
longer warmup trajectories and selected parameters diverge. Therefore those
seed-0 comparisons do not isolate a finisher change. The archived
`warmup-handoff-audit.json` identifies the exact matches for every started
candidate with the same warmup settings.

The additional SSBroyden seed-1 checks remove that ambiguity: the source,
initialization, grids, and cached Adam handoff all match the MSE controls
exactly, and the only numerical recipe change is the log objective.

| Target | MSE control, validation L2RE | Log objective, validation L2RE | Error ratio |
| --- | ---: | ---: | ---: |
| Sine | $4.100\times10^{-10}$ | $3.824\times10^{-10}$ | 0.933 |
| Sine mixture | $4.944\times10^{-9}$ | $1.701\times10^{-9}$ | 0.344 |
| Runge | $5.328\times10^{-10}$ | $5.118\times10^{-10}$ | 0.961 |

Sine and mixture stop after search/recovery failure at 17,698 and 26,960
SSB updates; Runge reaches 30k. The log objective is a promising SSB recipe
change, particularly for the mixture, but it still needs checking at other
widths before an updated core sweep. Smaller curvature guards, square-root
loss, and approximate Wolfe search did not show a consistent advantage in
the completed seed-0 comparisons.

L-BFGS with a gradient-scaled initial metric reaches
$3.455\times10^{-7}$ on sine and $6.551\times10^{-5}$ on the mixture,
7.4 and 11.7 times lower than their full-budget controls. The mixture has
an identical handoff; sine has the source-related handoff difference above.
Runge is interrupted at 5120 updates, so this three-target candidate remains
incomplete. Smaller curvature tolerance worsened all three L-BFGS seed-0
results, while the log objective gave mixed results.

All six SSB training-sample checks completed. The 8192/4096 validation-error
ratios for seeds 0/1 are 2.043/1.793 on sine, 0.940/2.939 on the mixture,
and 1.037/0.867 on Runge. No target improved in both seeds, so the predeclared
rule retains 4096 training points. Seed-0 checks also span the two source
snapshots above; seed-1 checks use the same source. Validation and report
grids remain 8192 points each, and only validation selects the saved model.

Unfinished tuning is explicit: the L-BFGS warmup alternatives are incomplete;
Adam EMA and the extra LR trials, Muon auxiliary-rate/polar refinements and
extra LR trials, and SOAP moment/refresh/extra LR trials did not start.
The next useful work is to validate the improved Muon and SSB recipes at
width 128, finish the L-BFGS gradient-metric comparison with exact handoffs,
and complete those outstanding candidates before freezing another sweep.
This handoff supplies the complete provisional width/time comparison and
verified positive and negative development evidence. It does not claim
fully optimized baselines or convergence of capped trajectories.

The final downloaded and byte-verified analysis bundle is
`hazy-research/precision-mlps-baselines/fp64-campaign-20261110-results:v10`.
It contains the unchanged complete core figures, both additional seed-1
comparisons, the warmup audit, and `campaign-closeout.json` with every
completed, interrupted, and unstarted case. The campaign summary is
[available in W&B](https://forge.coreweave.com/wandb/hazy-research/precision-mlps-baselines/runs/09d3ddb680fb).

## Full BFGS development pilot

All 84 additional trajectories completed on 2026-11-10: 48 BFGS screening
runs, 12 BFGS seed-transfer runs, and 24 matched controls. Ordinary inverse
BFGS uses quadratic work and storage without SSBroyden self scaling. Training
source is frozen at `ec09461a4bb5185aabe95e676ddc2d06fcf78b2d`. The pilot uses
sine, sine mixture, and Runge; widths 128 and 512; development seeds 0 and 1;
4096 training points; and 8192 uniform validation midpoints. All physical
parameters train in FP64, without least-squares solves or higher-precision
training. Each finisher has a cumulative 30k-update cap, separate from Adam.

The eight screened recipes vary the objective, identity versus gradient-scaled
metric, line search, curvature guard, Adam warmup length, or evaluation formula.
Log loss lowers geometric-mean validation error by 98 times relative to MSE
on the six matched seed-0 cases. Approximate Wolfe with stable evaluation and
legacy Wolfe with ordinary evaluation advance to seed 1. The former wins the
pooled 12-case selection by 12.1%, although seed 1 alone favors the latter.
Thus the finalist comparison does not isolate a line-search effect. Smaller
curvature guards and shorter or absent warmups show no consistent advantage.

The selected recipe is Adam for 10k updates (LR $10^{-3}$, epsilon $10^{-8}$),
then full BFGS on log loss with stable evaluation, approximate Wolfe search,
and gradient-scaled identity initialization and recovery. The curvature guard
is $10^{-32}$ in the shared reference-scaled convention; scalar and minimum
step guards are $10^{-50}$. Three consecutive resets without accepted progress
end recovery. Resets do not replenish the update budget. SSBroyden and L-BFGS
with memory 300 use the same numerical settings and byte-identical Adam
handoffs. They are matched controls, not separately retuned optima.

The following validation L2RE values are geometric means over seeds 0 and 1:

| Target | Width | Full BFGS | SSBroyden | L-BFGS, memory 300 |
| --- | ---: | ---: | ---: | ---: |
| Sine | 128 | $2.85\times10^{-10}$ | $8.22\times10^{-11}$ | $1.00\times10^{-7}$ |
| Sine | 512 | $2.11\times10^{-9}$ | $1.16\times10^{-10}$ | $6.92\times10^{-8}$ |
| Sine mixture | 128 | $5.55\times10^{-7}$ | $3.77\times10^{-8}$ | $8.83\times10^{-5}$ |
| Sine mixture | 512 | $3.13\times10^{-8}$ | $3.08\times10^{-9}$ | $1.52\times10^{-4}$ |
| Runge | 128 | $1.49\times10^{-10}$ | $1.55\times10^{-10}$ | $3.62\times10^{-8}$ |
| Runge | 512 | $6.50\times10^{-10}$ | $1.96\times10^{-10}$ | $2.90\times10^{-8}$ |

SSBroyden wins 11 of 12 matched cases and has 5.57 times lower geometric-mean
error than BFGS. BFGS wins all 12 cases against L-BFGS, with 214 times lower
geometric-mean error. Its SSBroyden exception is Runge, width 128, seed 1:
$9.82\times10^{-11}$ versus $1.89\times10^{-10}$. Full BFGS is therefore worth
including as an additional baseline in a future width sweep, while SSBroyden
remains stronger overall in this pilot. These are development results only;
they do not add BFGS to the frozen confirmation sweep or establish fully
tuned L-BFGS performance.

Across all 84 trajectories, 50 stop after search recovery fails and 34 reach
the update cap; there are no Slurm failures or interrupted trajectories. The
selected BFGS recipe has nine search stops and three capped cases. All 22
capped cases in the matched 36-run comparison improve by more than 10% over
their final fifth of updates, so these endpoints do not establish convergence
or a universal accuracy floor. Selected-model validation/train error ratios
across the complete pilot range from 0.98695 to 0.99997 on the specified grids.

Every trajectory has a downloaded, replay-verified best-validation model and
continuation state; all 84 raw per-update histories pass the counter and budget
audit. Initialization, grids, and matching warmup handoffs agree exactly under
one source snapshot. The baseline test suite passes 118 tests with six skips;
the GPU gate passes 45 with five skips. The 84 training allocations take 90.0
minutes wall time and 4.02 H100 GPU-hours, including startup and artifact work,
with peak concurrency three. The source, launch inputs, environment, scheduler
accounting, individual results, and comparison figures are retained in the
`bfgs-pilot-20261110-manifest` and `bfgs-pilot-20261110-results` artifact collections,
linked from the [BFGS pilot summary](https://forge.coreweave.com/wandb/hazy-research/precision-mlps-baselines/runs/a725005e16e7).
