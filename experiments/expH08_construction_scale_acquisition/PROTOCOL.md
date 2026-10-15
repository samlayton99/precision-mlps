# Construction-informed scale acquisition with learned directions

This campaign tests whether the construction's initialization and fixed $h$-based
rates permit useful continuing scale acquisition while neurons discover input
directions. It corrects the scope mismatch in H07, whose generic rate grid and
readout initialization did not reproduce the construction-informed prescription.
A successful experiment provides trustworthy evidence, including negative
outcomes; neither increasing slopes nor reaching a particular $\gamma h$ is a
success criterion.

**Protocol fixed October 15, 2026.** There are 200 fresh trajectories, seeds 0
and 1, 100,000 updates each, and at most two concurrent Modal H100 workers.
No rate or checkpoint selection, schedules, gradient-sign changes, moment resets,
or automatic extensions are included. Benchmarks continue only their own states.

## Model, units and construction reference

Gaussian inputs are $x\sim\mathcal N(0,I_{16})$. Set $\widetilde x=x/4$ and train

$$
\widehat f(x)=b+\sum_{j=1}^{W}c_j\tanh[\gamma_j(u_j^\top\widetilde x-t_j)],
\qquad \|u_j\|_2=1.
$$

The normalized construction band is $[-1,1]$, or $[-4,4]$ in raw projection
units. Retain every Gaussian sample, including tails outside the band. Raw
slopes, centers and spacings are $\gamma_j/4$, $4t_j$ and $4h_j$, so their
bandwidth product remains $\gamma_jh_j$. Moments and epsilon are defined in
normalized training coordinates, not silently transformed from raw Adam.

Four initial direction bundles are fixed independently of target dimension.
The D06 formation gives $N$ core intervals and $R=\lceil\sqrt N\rceil$ halo
neurons on either side: width 512 uses four 128-neuron bundles with $N=105$,
$R=11$ and $\bar h=2/105$; width 1024 uses four 256-neuron bundles with $N=225$,
$R=15$ and $\bar h=2/225$. After initialization each neuron learns its own
direction, center and signed slope. Bundle membership is only a diagnostic.
Oracle bundles are assigned evenly to the true target directions and frozen;
all scalar initial arrays match the learned-direction arm, but functions differ.

Use the D06 reference allowances $\alpha_j$, including halo corrections,
computed separately in each bundle. With $s_W=\sqrt{2/(W+1)}$ and independent
standard-normal draws, initialize

$$
c_{j,0}=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j),\qquad
\gamma_{j,0}=\frac53s_W|z_j|,\qquad b_0=0.
$$

The Xavier factor uses total network width. The reference $0.25$ only defines
the allowance construction; slopes start small and their later bandwidths are
unconstrained. Gaussian cases use H07's separate random streams: target frame
20, readouts 30, slopes 31 and four initial directions 33. Scalar arrays and
learned directions are paired across targets and rate treatments within a seed.

The local-spacing experiment uses H02's smooth half-Gaussian density
$q(t)\propto\exp[-\tfrac12(0.75(t-1))^2]$ on $[-1,1]$. Compute its CDF on
20,001 points by trapezoidal integration and invert at $j/N$. Keep the D06 halo
count and continue the boundary gaps outside the core. Set
$h_j=(t_{j+1,0}-t_{j-1,0})/2$, with one-sided outer differences. Initialization
uses $\alpha_j^{\rm local}=\alpha_j^{\rm uniform}h_j/\bar h$ in both compared
rate treatments. This allowance extension is a hypothesis, not a proved
nonuniform halo bound. Global and local treatments share identical parameters.
Reference arrays never change when centers cross or directions diverge.

## Rates, targets and matrix

Full-batch FP64 Adam minimizes half-MSE with $(\beta_1,\beta_2)=(0.9,0.999)$
and $\epsilon=10^{-8}$. All reported errors are MSE. Ordinary physical gradients
enter the moments. The following constant factors multiply the normalized
Adam update and base $\eta_0=10^{-3}$. Here $H_j=\bar h$ for global rates and
$H_j=h_j$ for local rates.

**Table 1. The four prescribed treatments; center rates are matched across
the four uniform-grid treatments.**

| Treatment | Readout | Slope | Center |
|---|---:|---:|---:|
| Frozen slopes | $\sqrt{H_j}$ | $0$ | $\sqrt{H_j}$ |
| Equal rates | $\sqrt{H_j}$ | $\sqrt{H_j}$ | $\sqrt{H_j}$ |
| `sqrt_h_inv_h` | $\sqrt{H_j}$ | $1/H_j$ | $\sqrt{H_j}$ |
| `h_inv_h` | $H_j$ | $1/H_j$ | $\sqrt{H_j}$ |

Bias uses the nominal ordinary readout rate $\eta_0\bar h^{1/2}$ or
$\eta_0\bar h$, including in local treatments. Direction rate is $10^{-3}$
for learned directions and zero for oracle directions. Use H07's tangent
gradient projection, ambient coordinatewise moments, tangent projection of the
normalized update, and unit-vector retraction. Frozen coordinates receive zero
moment input. No parameter clipping or live readout solve is permitted.

Gaussian targets retain H07's analytic population normalization:

$$
f_{r,\kappa}(x)=r^{-1/2}\sum_{k=1}^{r}g_\kappa(v_k^\top x),\qquad
g_\kappa(z)=Z_\kappa^{-1}\sum_{\omega\in\{\kappa,2\kappa,4\kappa\}}\sin(\omega z).
$$

The nine targets cross $r\in\{1,2,4\}$ and $\kappa\in\{0.5,1,2\}$.
Focused comparisons use $(r,\kappa)=(1,2),(2,1),(4,1)$. Target directions
and dimension enter only target generation, oracle controls and diagnostics,
never learned initialization or updates.

**Table 2. The complete matrix totals 200 trajectories and 20 million updates.**

| Stage | Comparison | Runs |
|---|---|---:|
| Reproduction | Width 512; mixed/five-sine; two construction prescriptions; two seeds | 8 |
| Main | Width 512; nine targets; four prescriptions; learned/oracle; two seeds | 144 |
| Width | Width 1024; three focused targets; two construction prescriptions; learned/oracle; two seeds | 24 |
| Local | Width 512; three focused targets; two construction prescriptions; global/local rates on the same nonuniform mesh; learned directions; two seeds | 24 |

Reproduction embeds the original one-dimensional data along $e_1$ with zero
other coordinates and frozen directions $u_j=e_1$. It uses input scale one,
the original 512-neuron formation ($N=467$), original seed generator and
initialization, original continuously normalized targets, and 7,473 endpoint
training samples. Its validation/evaluation grids have 32,768 midpoints and
are sampling diagnostics, not independent generalization evidence.

Gaussian train/validation counts are 16,384 each, with the existing input
streams 10/11 and target frames. The test stream is newly declared tag 112,
with 65,536 samples. No fitted preprocessing is used. Validation monitors
training but chooses nothing. Test evaluation starts after all declared cases
finish or record numerical failure. The same two problem seeds recur across
targets; this is not new-seed confirmation.

## Evidence and execution checks

Record loss and step/gradient/epsilon diagnostics every update; evaluate
validation every 200 updates and at early states. Save complete parameters,
moments and cached gradients at 0, 1, 2, 5, 10, 20, 50, 100, 200, 500, every
1k, and 98,200 through 100,000 every 200 updates. Preserve resumable state and
trace prefixes. Record numerical failure at its first update without changing
rates or replacing the case.

Detached train-only SVD refits use ages 0, 10, 100, 500, 1k, 5k and every 10k,
with cutoffs $10^{-10},10^{-12},10^{-14}$, middle primary. Gaussian primary
fits use the unscaled feature matrix including bias; add construction-scaled
fits at 100k. Reproduction uses the historical fixed reference metric. Record
rank, coefficient norms, training and evaluation errors. Refits never alter
training. A refitted test error is not an optimization floor; inspect tail
extrapolation and cutoff sensitivity.

Every target and both seeds receive combined full-history and 50k–100k curves:
training/validation errors, slope and reference-bandwidth distributions,
direction alignment, executed/refitted errors and training readout gap. Plot
refitted test MSE horizontally and executed test MSE vertically, with update
arrows. Retain individual-neuron trajectories, centers, allowance-normalized
readouts, count/activity/fixed-terminal-activity summaries, and target
sine/cosine component errors. Report early and late net/cumulative movement,
including 90k–100k. Compare the algebraic Adam response to the actual first
gradient followed by zeros, without intervening on any trained state.

Verify the original one-dimensional reduction, explicit rate vectors, local
spacing and uniform reduction, paired starts, physical unit conversion,
gradients/tangent finite differences, frozen coordinates, unit norms,
batched/single agreement and exact resume. Run focused and repository fast
tests, distinguishing baseline failures. Benchmark declared 512/1024 cases
and representative train/validation refits before production, keeping their
states for their own continuation. No held-out test data enters benchmarks.

Use the existing pinned Modal image/volume, a separate
`construction-scale-direction-100k-v1` namespace and at most two H100 workers.
Keep H07 numerical source and checkpoints unchanged. Author the scientific
report directly after inspecting the evidence; large early motion, a low
endpoint or near equality of executed/refit error is not evidence of convergence
or sustained useful slope acquisition by itself.

## Commands and artifacts

Run the focused checks before launching. Execute the benchmark and audit before
production; the audit reads the retained 1k states without modifying them.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/test_expH08_construction_scale.py tests/test_expH08_runner.py -q
.venv/bin/modal run --detach -m experiments.expH08_construction_scale_acquisition.modal_run --phase benchmark
.venv/bin/modal run -m experiments.expH08_construction_scale_acquisition.modal_run --phase audit
.venv/bin/modal run --detach -m experiments.expH08_construction_scale_acquisition.modal_run --phase run
```

The `reproduction`, `main`, `width` and `local` phases can execute the same
declared subsets separately; `run` covers all of them. Never launch overlapping
phases concurrently. Each group saves the complete case configuration, numerical
source hashes, physical rate vectors and raw-unit update equivalents, fixed
reference arrays and initialization draws, actual target frame, training and
validation data, full states, per-update trace, validation history, environment,
timings and failure ages. The manifest contains 200 unique cases; benchmarks
add no cases. Raw checkpoints remain untracked.

After downloading benchmark artifacts, time detached fits using training and
validation only. The full analysis refuses test evaluation until all 200 cases
have completed or recorded failure.

```bash
.venv/bin/modal volume get precision-mlps-lr-sweep-20k construction-scale-direction-100k-v1 results/checkpoint_H_highdim/expH08_construction_scale_acquisition --force
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m experiments.expH08_construction_scale_acquisition.analysis --benchmark
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m experiments.expH08_construction_scale_acquisition.analysis --workers 2
```

The analysis writes numerical records and arrays only. It checks stored source
hashes, target reconstruction using the saved frame, reconstruction of training
loss, frozen coordinates, unchanged state/reference files, actual rate vectors,
paired initializations, split identities, and retention of the benchmark states
and trace prefixes. Per-group caches are bound to analysis source and raw input
hashes. Reproduction and Gaussian refit metrics remain explicitly distinguished.
All required snapshot files must be present. Every individual snapshot and the
configuration/endpoints metadata enter the cache fingerprint and unchanged-input
audit, so repairing an interrupted transfer invalidates affected cached analysis.

Generate the figures after the detached analysis:

```bash
.venv/bin/python -m experiments.expH08_construction_scale_acquisition.plots
.venv/bin/python -m experiments.expH08_construction_scale_acquisition.report_evidence
```

The latter command produces numerical comparison records in
`analysis/report_evidence.json`, including fixed-activity histories, paired
ratios and late-motion summaries. It does not generate report text or tables.

Every target/direction family gets a joint history, a full phase path, a
20k–100k phase path for the two construction prescriptions, and component-error
curves. Learned-direction families and reproduction also get neuron-level
geometry plots. Files preserve both seeds separately. The figure manifest
records the plotting source and numerical input hashes. Dotted target-frequency
references in geometry scatter plots are dimensional comparisons, not an
identification of a tanh slope with a sine frequency.
Phase axes use equal distances per decade. Readout CDF axes are linear within
$|c|/\alpha\leq10^{-3}$ and logarithmic beyond it; this is a display scale,
not a coefficient cutoff, and retains all neurons including zero readouts.

Full histories use raw saved training losses; late loss views use trailing 2k
means. The late scale panel shows quantiles of per-neuron changes in
$|\gamma|h_j$ from 50k under fixed terminal activity weights. The late direction
panel shows changes in alignment from 50k. These plotting choices expose late
motion without mixing startup losses into the first smoothed training point.
Interval records include both count-based and fixed-terminal-activity-weighted
net motion. Loss windows also retain time means of every recorded gradient,
update and epsilon-fraction diagnostic, alongside the complete per-update trace.
