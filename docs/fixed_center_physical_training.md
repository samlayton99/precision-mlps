# Physical learning rates and readout-gated slope acquisition

**Question.** Does separating the physical learning rates of readouts and slopes improve fixed-center training, and does removing readout-amplitude suppression improve on that tuned baseline? The experiment tests these two effects separately under both GD and Adam. All methods start from the same physical network within each seed. Success means a controlled answer, including a negative result; larger slopes alone are not success.

**Status, October 2, 2026.** The physical updates, initialization, and proposed rate matrix have been checked locally in FP64. No paid training has been launched. This note is the complete specification for the next study; historical curves and discarded experiments are not inputs to its rate selection or verification.

**Notation.**

| Symbol | Meaning |
|---|---|
| $c_j,b$ | Physical neuron readout and output bias |
| $\gamma_j,t_j$ | Physical slope and fixed center |
| $h,\lambda_j=h\gamma_j$ | Center spacing and dimensionless bandwidth; $\lambda$ is a diagnostic, not an optimized coordinate |
| $\alpha_j$ | Fixed reference magnitude used only to initialize readout $j$ |
| $\eta_c,\eta_\gamma$ | Physical readout/bias and slope learning rates |
| $s_j$ | Residual correlation with the slope derivative after removing the readout factor |

## 1. Why this comparison answers the question

The model and objective are

$$
q(x)=b+\sum_{j=1}^{512}c_j\tanh\!\bigl(\gamma_j(x-t_j)\bigr),
\qquad L=\frac1{2M}\sum_{a=1}^{M}(q(x_a)-f(x_a))^2.
$$

The construction motivates local readouts of order $h$ and physical slopes of order $1/h$. These are **parameter scales**, not a derivation of optimal learning rates. Optimizing two parameter groups with very different useful scales motivates testing their rate balance.

There is also an exact gradient mechanism. With $r_a=q(x_a)-f(x_a)$,

$$
g_b=\frac1M\sum_a r_a,\qquad
g_{c_j}=\frac1M\sum_a r_a\tanh\!\bigl(\gamma_j(x_a-t_j)\bigr),
$$
$$
\partial_{\gamma_j}L=c_js_j,\qquad
s_j=\frac1M\sum_a r_a(x_a-t_j)
\operatorname{sech}^2\!\bigl(\gamma_j(x_a-t_j)\bigr).
$$

Small $|c_j|$ reduces that neuron's slope gradient for a given residual correlation. Increasing one global slope rate can compensate for a common small scale, but cannot remove differences in $|c_j|$ across neurons or their evolution. The proposed intervention replaces $c_js_j$ with $\operatorname{sign}(c_j)s_j$, preserving its sign and residual dependence. It does not replace the entire gradient by its sign.

The three comparisons, performed separately within each optimizer, are:

| Method | Comparison and interpretation |
|---|---|
| Ordinary gradients, shared rate $\eta_c=\eta_\gamma$ | Baseline without deliberate separation of physical rates |
| Ordinary gradients, independently selected rates | Tests the benefit of readout–slope rate balance |
| Direct-sign slope input, independently selected rates | Tests additional benefit beyond tuning ordinary gradients |

The ordinary and direct-sign searches use exactly the same initial candidate rate pairs and equal budgets for policy-local refinement. All shared-rate candidates, including their later refinements, are also eligible for the independent-rate ordinary baseline. This gives the baseline a small additional search allowance and prevents it from accidentally excluding its own shared-rate control. Results establish performance under the stated tuning budget, not globally optimal rates.

## 2. Geometry, target, and identical initialization

Use $f(x)=\sqrt2\sin(2\pi x)$ on $[-1,1]$. Its continuum RMS is one. The sine is chosen to isolate the optimization question with a resolved, deterministic target, not to establish transfer across functions.

The **total** neuron budget is $W=512$. Set $N=467$ intervals, $R=\lceil\sqrt N\rceil=22$ halo neurons per side, $h=2/467$, and centers $t_k=-1+kh$ for $k=-22,\ldots,489$. This gives 468 core and 44 halo neurons. Centers never move. The training grid contains $M=16N+1=7473$ equally spaced endpoint-inclusive points. The diagnostic grid contains 32,768 equally spaced midpoints on the same interval; it does not select learning rates or checkpoints.

The construction supplies positive reference magnitudes $\alpha_j$, evaluated at reference bandwidth $0.25$. Core and uncorrected-halo magnitudes are

$$
\alpha_{\rm core}=\frac{h}{2(1/4-\pi h/(2\cdot0.25))}
=0.009598436970346376.
$$

Boundary-corrected halo magnitudes extend up to $1.1347912492379604$. The complete fixed center/magnitude profile is supplied in [geometry.csv](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/geometry.csv); it is the experiment's input, independent of the target and optimizer. The reference bandwidth defines these magnitudes; it is not the initial bandwidth and is not a required value for every learned neuron.

For each seed, NumPy's `default_rng(seed)` draws a $(2,512)$ standard-normal array with rows $z,\xi$. Initialize

$$
b=0,\qquad
\gamma_j=\frac53\sqrt{\frac2{513}}\,|z_j|,\qquad
c_j=\alpha_j\operatorname{sign}(\xi_j)\operatorname{sign}(z_j).
$$

This folds the initial slope sign into its readout using tanh's odd symmetry. Every arm receives the exact same resulting arrays. No sign folding, clipping, or positivity constraint occurs during training; slopes can subsequently be negative. All optimizer moments start at zero.

The initial core readout RMS is **0.0095984**, halo RMS **0.339410**, and whole-network readout RMS **0.0999207**, excluding bias. Whole-network slope RMS is 0.10510 and 0.09575 for seeds 0 and 1, respectively; bandwidth RMS is approximately $4.5\times10^{-4}$ and $4.1\times10^{-4}$. Thus the initialization has small bandwidth, but the corrected halo readouts are not uniformly small. Core and halo statistics must remain separate. Initial-state hashes and all five seeds' statistics are in [verification.json](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/verification.json).

## 3. Exact physical updates

Define $v_j=c_js_j$ for ordinary gradients and $v_j=\operatorname{sign}(c_j)s_j$ for direct sign. Evaluate $s_j$ directly, including when $c_j=0$, where $\operatorname{sign}(0)=0$. Never divide a computed gradient by $c_j$.

For **GD**, simultaneously update

$$
b^+=b-\eta_cg_b,\qquad c_j^+=c_j-\eta_cg_{c_j},
\qquad\gamma_j^+=\gamma_j-\eta_\gamma v_j.
$$

These are physical rates on $b,c,\gamma$. No factors of $\alpha_j$, $h$, or $h^{-2}$ are inserted by a coordinate transformation. Bias uses the same physical rate as neuron readouts. Halo neurons use the same update rule as core neurons. The envelope affects initialization only.

For **Adam**, the input vector is $g=(g_b,g_{c_1},\ldots,g_{c_W},v_1,\ldots,v_W)$. Use separate moment entries for every physical parameter:

$$
m_n=0.9m_{n-1}+0.1g_n,\qquad
v^{\rm Adam}_n=0.999v^{\rm Adam}_{n-1}+0.001g_n^2,
$$
$$
\theta_n=\theta_{n-1}
-\eta_\theta\frac{m_n/(1-0.9^n)}
{\sqrt{v^{\rm Adam}_n/(1-0.999^n)}+10^{-8}}.
$$

Here $\eta_\theta=\eta_c$ for bias/readouts and $\eta_\gamma$ for slopes. Epsilon is $10^{-8}$ in physical-gradient units, outside the square root. Direct sign changes the slope input **before both moments**. Use no weight decay, gradient clipping, AMSGrad, schedules, or moment resets. GD has no momentum. Both methods use full-batch FP64 with simultaneous updates.

Adam's distinction matters: if a nonzero readout magnitude stayed constant, replacing $c_js_j$ by $\operatorname{sign}(c_j)s_j$ would rescale that neuron's gradient history by a fixed positive factor. With zero epsilon, Adam would cancel this factor exactly. A difference in this experiment can instead arise from evolving magnitudes, crossings through zero, moment history, and epsilon. Therefore, a positive Adam result would not by itself demonstrate removal of static small-gradient suppression.

## 4. Rate search, full-horizon selection, and confirmation

All runs start at update zero and take 320,000 updates at constant rates. This is a finite-budget comparison, not a claim of convergence. Saving and resuming the same run must retain parameters, optimizer state, update count, and rate; no method starts from another method's trained checkpoint.

**Initial physical rate grid. Each rectangle and the five diagonal pairs apply to both gradient policies.**

| Optimizer | Rectangle: $\eta_c$ | Rectangle: $\eta_\gamma$ | Additional shared diagonal rates |
|---|---|---|---|
| GD | $10^{-5},10^{-4},10^{-3}$ | $10^{-2},1,10^2,10^4$ | $10^{-5},10^{-4},10^{-3},10^{-2},10^{-1}$ |
| Adam | $10^{-6},10^{-5},10^{-4}$ | $10^{-2},10^{-1},1,10$ | $10^{-6},10^{-5},10^{-4},10^{-3},10^{-2}$ |

These are broad starting brackets, not claimed optima. GD's core readouts are order $10^{-2}$ and suppress its slope derivative; its slope grid consequently spans much larger physical gradient multipliers. Adam's rates multiply normalized moments, so its grid has a different numerical meaning. Its readout bracket covers approximately $0.01\%$–$1\%$ of the initial core readout magnitude per first update when epsilon is negligible, while its slope bracket extends from modest motion to deliberately aggressive steps. Both policies get the same range; no policy-specific norm matching is used.

The initial readout Hessian with slopes frozen has largest eigenvalue 3.05717 for seed 0, giving the local fixed-geometry GD limit $\eta_c<0.65420$. More generally $\|\Phi\|_F^2/M\le W+1$ gives the conservative sufficient fixed-geometry limit $\eta_c<2/(W+1)=0.0038986$ at any slopes. Here $\Phi$ contains the physical tanh features and the bias column at the training points. The rectangular GD readout grid lies below that sufficient limit; some shared-rate controls do not. Neither calculation certifies joint-training stability. The [initial-step audit](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/initial_step_scales.csv) records actual physical update scales for every candidate, without using their one-step behavior to select winners.

The complete [coarse run matrix](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/run_matrix.csv) contains 136 trajectories: 17 distinct rate pairs, two policies, two optimizers, and selection seeds 0–1. Sign runs on the diagonal are included to give both policies identical candidate sets; they are not an additional headline method.

For each method, minimize

$$
S=\frac1{2\cdot20{,}000}\sum_{s\in\{0,1\}}
\sum_{n=300001}^{320000}\operatorname{MSE}(q_{s,n}).
$$

This is an arithmetic mean over both seeds and every post-update MSE in the window. An exact tie selects the smaller $\eta_c$, then smaller $\eta_\gamma$. Any nonfinite trajectory makes its rate pair ineligible, with score infinity; incomplete runs cannot be scored. Record the failure age and last finite state. Do not prune finite candidates based on early loss, choose the best checkpoint, or use smoothing to change selection.

After the coarse stage, perform **one equal-effort refinement** around each ordinary-independent and sign winner. Multiply $\eta_c$ by $\{10^{-1/2},1,10^{1/2}\}$. Multiply $\eta_\gamma$ by $\{10^{-1},1,10\}$ for GD and by $\{10^{-1/2},1,10^{1/2}\}$ for Adam. Run the Cartesian product from initialization on both selection seeds. Around each ordinary shared-rate winner, test the two neighboring half-decades on the diagonal. Reuse exact duplicate configurations, and make all newly tested ordinary shared pairs eligible for ordinary independent selection. This adds at most 72 trajectories.

A minimum on an outer search or refinement edge is reported as **boundary-limited**, not fully tuned. Before claiming a tuned policy advantage, propose a costed extension: add one further half-decade readout row or a slope column one GD decade/Adam half-decade outward at the winning edge; apply the union of requested rows/columns to both policies. Shared minima require an outward half-decade diagonal point too. Extensions use the same seeds and horizon, require room in the newly authorized budget, and are excluded from the cost table below. If all candidates fail, inspect the failed updates and propose a smaller-rate grid; do not silently substitute another initialization or optimizer.

Freeze all six selected settings—three methods per optimizer—and run confirmation seeds 2–4 from initialization. This adds at most 18 trajectories; identical selected configurations share a run. Show all three paired seed outcomes. No confirmation result retunes rates. These seeds measure sensitivity to initialization on this target; there is no held-out target or generalization claim.

## 5. Measurements and the interpretation they support

The primary result is executed output error. Retain every training MSE, and plot the whole trajectory with fixed, nonoverlapping 1,000-update arithmetic means. Report final-window MSE with the same rule for every method. Evaluate the diagnostic midpoint grid at updates 0, 1,000, 10,000, and every 20,000 thereafter; this is a discretization/fit diagnostic, not model selection.

Record physical $c$ and $\gamma$ RMS and $|\lambda|$ quantiles separately for core and halo neurons, plus bias. Every 200 updates, aggregate actual readout and slope update norms, net displacements, and readout zero crossings. For Adam also aggregate the fraction with $\sqrt{\widehat v}\le10^{-8}$ separately for bias/readouts and slopes. This reveals when epsilon prevents its approximate scale cancellation.

At initialization and the final confirmed states, evaluate useful geometry using the frozen physical feature matrix $\Phi$ on the training grid, including bias. Compute a detached SVD readout fit at relative cutoffs $10^{-10},10^{-12},10^{-14}$, and the zero-readout GD forecast after $10^3,10^4,10^5$ steps with $\eta=1/(2\mu_{\max})$, where $\mu_{\max}=\lambda_{\max}(\Phi^\top\Phi/M)$. Both are diagnostics only; fitted coefficients never enter training. The forecast compares target-weighted readout accessibility at a common fraction of the stable step, not the executed joint optimizer's rate. Report its numerical sensitivity near the SVD cutoff. Better geometry, larger slopes, and better executed error are distinct observations.

Interpret outcomes as follows:

- If separate rates improve on a shared rate, the result supports rate balance within the searched ranges and horizon.
- If direct sign adds improvement after ordinary-rate tuning and on fresh seeds, it supports the intervention in this setting. It does not isolate spatial weighting from time-varying weighting.
- If slopes grow without improved output error or frozen accessibility, the intervention produced motion without demonstrated optimization benefit.
- If direct sign does not improve Adam, that is compatible with Adam already compensating much of the amplitude factor.

At this one width, $h$ and $1/h$ are constants absorbed into the learning rates. This study cannot establish a width-scaling law. A later study must transfer fixed prefactors across widths without retuning and specify how initialization is held comparable; it is not part of this run matrix.

## 6. Execution estimate, storage, and handoff

The proposed Modal device is an **H100**, with two CPU cores and 16 GiB host memory per container, at most two concurrent GPUs. Use the same pinned Python/JAX/Optax versions as the CPU verification, with the matching CUDA build of JAX. Compare the GPU's first updates with the CPU audit before production. The current deliverable contains an update kernel and CPU verifier; a persistent Modal runner has not yet been implemented or deployed.

After a fresh compute budget is authorized, the first allocation should be a benchmark capped at 120 GPU-seconds on one H100, including compilation and I/O. Compare batches of 1 and 4 independent cases, block until computations finish, and measure aggregate case-updates per GPU-second separately for all four optimizer/policy combinations. Before ending that allocation, save parameters and moments to a new Modal volume, reload them, and compare the next update against an uninterrupted copy. Benchmark trajectories cannot select rates or contribute result curves. Use the measured throughput to price the sweep before committing the full allocation.

The initial grid, one refinement, and confirmation total **at most 226 trajectories or 72.32 million case-updates**, excluding boundary expansions. There is no measured GPU throughput for this implementation yet. The following sensitivity calculation includes a provisional 20% allocation overhead and is **not a measured runtime forecast or confidence interval**.

**Cost scenarios for the complete proposed study, before credits.**

| Assumed aggregate case-updates/GPU-second | GPU-hours | Ideal elapsed hours on two GPUs | GPU + requested CPU/memory cost |
|---:|---:|---:|---:|
| 1,000 | 24.11 | 12.05 | $100.56 |
| 3,000 | 8.04 | 4.02 | $33.52 |
| 10,000 | 2.41 | 1.21 | $10.06 |

The estimate uses [Modal's published prices](https://modal.com/pricing), checked October 2, 2026: H100 $0.001097/s, CPU $0.0000131/core/s, and memory $0.00000222/GiB/s. It excludes the startup benchmark, search extensions, regional/non-preemptible premiums, storage/egress, and postprocessing. [cost_scenarios.json](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/cost_scenarios.json) records the calculation. Two GPUs reduce elapsed time, not total GPU-hours. No old budget is carried forward.

Retain one float64 MSE per update, 200-update scalar summaries, parameter snapshots every 20,000 updates, and the latest two resumable optimizer states. MSE alone is about 0.58 GB for 226 runs; reserve **2 GiB persistent experiment storage**, excluding the container image and temporary analysis arrays. Keep full training arrays on the new volume and download compact summaries, selected snapshots, and figures. Never retain per-update parameter arrays. Count allocation time, including compilation and I/O, against the future budget; persist incomplete runs rather than manufacture complete scores.

**Local verification completed.** The width-512 analytical physical gradients agree with autodiff to relative error below $4\times10^{-15}$ for both selection seeds. Three-step GD and Adam state updates agree with independent scalar-moment calculations to absolute error below $2\times10^{-16}$. Focused tests cover signed slopes, zero readouts, finite differences, physical bias rates, substitution before Adam moments, optimizer-state round-trip, matched initialization, candidate pairing, and exact tail-window/failure accounting. These checks establish implementation agreement, not the hypothesis's truth.

The focused suite passed all 34 tests. The repository-wide non-slow suite reported 678 passed, 17 failed, 9 skipped, and 4 deselected. Failures are in unchanged test files for other experiments and include unavailable datasets/packages, import-name collisions, a dtype mismatch, and precision assertions. They were not repaired or hidden by this study; a clean baseline-suite rerun was not performed. [validation_suite.json](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/validation_suite.json) records the commands and failing tests.

Work in the main `precision-mlps` checkout on `experiment/fixed-center-physical-study`. The abandoned sibling worktree and its dedicated local branch have been removed; no code, rates, checkpoints, or conclusions were imported from it. The next agent should read this note, inspect [physical_study.py](../experiments/expD06_fixed_center_scales/physical_study.py), and use the supplied matrix. There is no historical-reproduction gate. Stop before paid execution until a fresh budget is specified.

To repeat the local checks from the repository root:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_expD06_physical_study.py tests/test_expD06_fixed_center_scales.py
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.expD06_fixed_center_scales.physical_study --output results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study
```

The verifier writes numerical JSON/CSV artifacts only. The note is authored directly; numerical evidence is not automatically promoted to scientific conclusions.
