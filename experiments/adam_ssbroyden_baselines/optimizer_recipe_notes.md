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
trials are untested. Seed-1 transfer and 4096-versus-8192 sample checks were
also not completed, so confirmation retains 4096 training points.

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
