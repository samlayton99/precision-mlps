# Two-seed replication with learnable centers

This campaign extends the [constant-rate sweep](LR_SWEEP.md) to seeds 0 and 1
and center factors $C\in\{0,h,\sqrt h,1\}$. It reuses the 162 completed
fixed-center seed-0 outcomes and adds 162 fixed-center seed-1 runs and 972
moving-center runs: 1,134 new trajectories and 1,296 outcomes in total.
Widths, targets, nine readout/slope prescriptions, 20,000 updates, FP64,
training samples, final-window scoring, and Adam conventions are unchanged.

All 1,134 new trajectories completed on October 3, 2026, with no numerical
failures. The [results and interpretation](../../results/checkpoint_D_optimizers/expD06_fixed_center_scales/center_wiggle_20k/README.md)
combine all 1,296 outcomes, paired comparisons, center diagnostics, and the
complete execution audit.

The model is $q(u)=b+\sum_jc_j\tanh(\gamma_j(u-x_j))$. Learn physical
$\gamma_j$ and $x_j$ directly. Center updates are
$\Delta x_j=-\eta_0 C v_j^x$, where $\eta_0=0.01$ for GD and $0.001$ for
Adam, and $v^x$ is the physical gradient or Adam's normalized moment direction.
The center factors act after Adam, independently of readout factors.

Centers start at their existing construction locations with no jitter.
Readouts and slopes use the existing construction-scaled Gaussian Xavier
initialization, with identical physical arrays within each width/seed across
all targets and prescriptions. All new trajectories start from initialization.
Every center, including halos, may cross other centers and leave the domain;
there is no projection, sorting, or movement penalty. Reference spacing $h$,
allowances $\alpha_j$, and initial core/halo identities remain fixed.

The numerical kernel accepts `seed` and `center_factor` in `setup` and
`manifest`, retaining seed 0 and frozen centers as defaults. Moving-center
states add physical centers, their moments and gradients, and cumulative RMS
center movement in units of $h$. The first ten trace columns preserve the
existing diagnostics; five additional columns record center steps, cumulative
movement, gradient and direction norms, and epsilon dominance.

Numerical checks:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/test_expD06_lr_sweep.py tests/test_expD06_center_sweep.py -q
```

## Execution and artifacts

Use at most two H100 workers with the same pinned numerical environment as
the original sweep. Run fixed-center seed 1 first, then benchmark six moving
sine groups (all widths and optimizers, seed 0, center factor 1) through 400
updates. The full moving-center phase resumes those same states; benchmark
steps are part of the 20,000-update horizon.

```bash
.venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.center_sweep_modal --phase fixed
.venv/bin/modal run -m experiments.expD06_fixed_center_scales.center_sweep_modal --phase benchmark
.venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.center_sweep_modal --phase centers
.venv/bin/modal volume get precision-mlps-lr-sweep-20k center-wiggle-20k-v1 results/checkpoint_D_optimizers/expD06_fixed_center_scales/center_wiggle_20k --force
```

Wait for each training phase to finish before launching the next. The output
directory created by the launch must exist before downloading; Modal retains
the remote `center-wiggle-20k-v1` directory name beneath it. Original
`xavier-20k-v1` results are reused by analysis, never resumed or overwritten.
New source hashes guard resumption within the new campaign.

Checkpoints retain centers and their moments. Center monitoring every 200
updates records cumulative and net displacement in units of $h$, sorted
spacing quantiles, adjacent inversions in original neuron order, initially
core centers leaving $[-1,1]$, and displacement by initial core/halo group.
Sorting is used only for detached spacing diagnostics. Nonfinite members
retain their failure step and last finite state while other cases finish;
missing measurements remain explicit. Run identities include seed and center
factor. The manifest records all 1,296 cases and marks the 162 reused ones.

## Paired analysis

After download, combine the new results with the original seed-0 baseline:

```bash
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.center_sweep_analysis --root results/checkpoint_D_optimizers/expD06_fixed_center_scales/center_wiggle_20k/center-wiggle-20k-v1 --baseline results/checkpoint_D_optimizers/expD06_fixed_center_scales/lr_sweep_20k/xavier-20k-v1
```

The default uses two CPU analysis workers and requires all 1,296 outcomes.
`--partial` processes downloaded groups that have reached 20k; incomplete
two-seed means remain missing. Original analyses are read without rewriting.
The endpoint evaluation and detached refits use saved learned centers and
slopes, with the same fixed reference metric and cutoffs $10^{-10}$,
$10^{-12}$, and $10^{-14}$. Initial decompositions are cached by width and seed.

Rank a prescription by the arithmetic mean of its two final-window MSEs.
Report individual seeds alongside that mean; a failed or absent seed never
silently becomes a one-seed average. The 32,768-point midpoint evaluation and
detached refits diagnose endpoints without selecting checkpoints. Two seeds
support a replication check, without strong statistical-confidence claims.

Outputs retain all outcomes, two-seed means, moving/frozen paired ratios, and
prescription comparisons for slope acceleration, readout slowing, and matched
halo allocation. Ratios use the same target, width, optimizer, and seed.
Convergence figures show the two-seed mean and the range between seeds, not a
confidence interval. Heatmaps compare ratios of two-seed mean MSEs. Center
motion plots show individual paired trajectories. Generate numerical tables
and figures with code, then inspect the evidence and author the report directly.

## Adam center-rate and bandwidth reanalysis

The saved Adam outcomes can also be compared after choosing a center factor
separately for every target, width, and readout/slope prescription. Use one
factor for both seeds, selected by their arithmetic mean final-window MSE.
Report the moving-only candidates and the candidate set including frozen
centers separately. This is post-hoc selection on the existing two seeds.
A complementary check chooses the factor on one seed and evaluates the other.

```bash
OPENBLAS_NUM_THREADS=2 JAX_PLATFORMS=cpu .venv/bin/python -m experiments.expD06_fixed_center_scales.adam_center_bandwidth_analysis
```

This performs local analysis only. It reconstructs endpoint bandwidths and
center gaps, checks spectral error on row 4, and crosses saved centers and
slopes between the $C=h$ and $C=\sqrt h$ row-4 dictionaries. The 36 new
detached readout solves retain the reference metric and all three cutoffs.
It also compares early slope growth with Adam's response to its actual initial
gradient followed by zero gradients. These diagnostics do not alter any
training trajectory. The script verifies endpoint predictions, bandwidths,
the spectral energy identity, and first-step physical slope increments.
