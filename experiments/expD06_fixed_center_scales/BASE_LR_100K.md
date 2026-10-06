# Base learning rates with learnable centers

This bounded comparison asks whether the readout and center-rate preferences
persist after tuning Adam's shared scalar learning rate. It contains 120
trajectories: three targets, two seeds, five base rates, and four prescriptions.
The slope factor remains $1/h$. A universal winner is not required.

The completed [120-trajectory report](../../results/checkpoint_D_optimizers/expD06_fixed_center_scales/base_lr_100k/README.md)
contains the selected rates, individual-seed scores, and executed/refit paths.

| Quantity | Values |
|---|---|
| Targets | Existing unit-RMS Runge, mixed, and five-sine functions |
| Width | $W=512$, including halos; $N=467$, $h=2/467$ |
| Seeds | 0 and 1, paired across targets and rates |
| Base LR | $10^{-4},3\times10^{-4},10^{-3},3\times10^{-3},10^{-2}$ |
| A | Readout $h$, centers $\sqrt h$ |
| B | Readout $h$, centers $1$ |
| C | Readout $\sqrt h$, centers $\sqrt h$ |
| D | Readout $\sqrt h$, centers $1$ |
| Horizon | 100,000 updates, constant rates |

Physical rate prefactors are $\eta_c=\eta_b=\eta_0 A$,
$\eta_\gamma=\eta_0/h$, and $\eta_x=\eta_0 C$. They multiply Adam's normalized
directions after moments are computed from physical gradients. Betas remain
$(0.9,0.999)$ and physical epsilon remains $10^{-8}$. Full-batch FP64 updates
minimize half-MSE on 7,473 endpoint-inclusive points. Signed slopes and all
physical centers train directly; centers may cross and leave the domain.

The existing `xavier_a_reference` initialization, reference allowances,
construction centers, zero output bias, and target definitions are unchanged
from the [100k protocol](PHASE_SPACE_100K.md). The five-sine frequencies are
$\{1,2,4,8,16\}$ with equal energy. Within each seed, initial physical arrays
are identical across all cases.

## Reuse and execution

Six matching $\eta_0=10^{-3}$, setting-A trajectories are already complete.
Twelve other Runge/mixed cases at that base rate resume from 20k with their
full Adam state. The remaining 102 cases start from initialization. Import
checks cover case identity, physical rates, numerical source, sampling,
initial arrays, saved ages, and trace consistency. Lineage records include
source hashes. A new base rate never starts from an old trained state.

`base_lr_100k.py` calls the unchanged physical update kernel. Its manifest
includes explicit base LR, physical rates, case identity, source age, and
storage group. Each group contains cases with a common target, seed, base
rate, and age. Completed references are imported into separate groups.

The Modal launcher uses the same pinned environment and volume as the 100k
study, with at most two H100 workers. Its benchmark advances one fresh
four-case batch and one resumed three-case batch by 400 updates. Those states
continue in production. Full checkpoints remain at every 1k; workers publish
their files to the shared volume every 5k and at each requested endpoint.
The benchmark exposed synchronous volume publication as the dominant overhead.
Finite runs reach 100k regardless of early loss;
nonfinite cases retain their first failure age and remain in the accounting.
There are no automatic grid extensions, schedules, moment resets, or live
readout fits.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=2 .venv/bin/python -m pytest tests/test_expD06_base_lr.py tests/test_expD06_lr_sweep.py tests/test_expD06_center_sweep.py tests/test_expD06_phase_space.py -q
.venv/bin/modal run -m experiments.expD06_fixed_center_scales.base_lr_100k_modal --phase benchmark
.venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.base_lr_100k_modal --phase run
.venv/bin/modal volume get precision-mlps-lr-sweep-20k base-lr-100k-v1 results/checkpoint_D_optimizers/expD06_fixed_center_scales/base_lr_100k --force
```

## Measurements and selection

Select one base rate for each target and setting by the arithmetic mean over
both seeds of training MSE at updates 98,001–100,000. Both seeds must finish
finitely. Exact ties select the smaller base rate. Compare matched rates as
well as each setting's best tested rate. Show individual seeds, 20k/50k/100k
window scores, late improvement, and first complete 2k windows reaching
$10^{-4},10^{-6},10^{-8},10^{-10}$. These error levels are descriptive landmarks.
Boundary optima remain explicitly unresolved.

Retain every update's loss and motion, geometry monitors every 200 updates,
and full resumable states every 1k new updates. Imported histories retain
their original sparse checkpoints. Detached fits occur at 0, 1k, 5k, 10k,
20k, and every 5k afterward. Fit on the training grid with the existing
reference metric and SVD cutoffs $10^{-10},10^{-12},10^{-14}$; $10^{-12}$ is
primary. Both executed and refitted errors use 32,768 midpoint points.
Refits are offline diagnostics and never affect training or selection.

Interpret error trajectories alongside startup and later slope/center motion,
neuron-count and contribution-weighted scale distributions, and per-frequency
residuals for mixed and five-sine. There is no prescribed optimal bandwidth.
A shrinking executed/refit gap can reflect worsening geometry, so report
both coordinates over time. Two seeds support paired descriptive comparisons;
there is no held-out final estimation or population-level claim.

Completion requires an accounted-for outcome for every case, verified histories
and lineage, consistent loss reconstruction and spectral accounting, numerical
artifacts, inspected figures, and a directly authored scientific report.

The CPU analysis reuses the established SVD metric and evaluates cached feature
rows in the same 4,096-row blocks as the historical diagnostic. It checks
imported state leaves and traces against their source artifacts, reconstructs
checkpoint training losses, and verifies frequency-energy closure. Per-group
caches include analysis and source-checkpoint hashes. Run:

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.base_lr_100k_analysis --workers 2
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.base_lr_100k_plots
```

`--group <manifest-group>` analyzes a completed group independently while other
training groups continue. The final collection requires all 120 outcomes.
