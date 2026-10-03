# Constant physical learning-rate sweep

This experiment compares nine fixed readout/slope rate prescriptions under GD
and post-normalization Adam. It uses total widths 256, 512, and 1024, unit-RMS
sine, mixed-frequency sine, and Runge targets, and seed 0. The complete matrix
has 162 runs of 20,000 updates; no rate selection seeds or automatic extensions
are part of this campaign.

All 162 runs completed on October 3, 2026. See the
[results and interpretation](../../results/checkpoint_D_optimizers/expD06_fixed_center_scales/lr_sweep_20k/README.md)
for the complete comparison, diagnostic refits, and verification evidence.

The [paired center-motion campaign](CENTER_SWEEP.md) reuses this seed-0
baseline, adds seed 1, and tests physical center learning rates.

The initial physical parameters are shared by every prescription at a width.
With independent standard-normal draws $z_j,\xi_j$ and
$s_W=\sqrt{2/(W+1)}$, initialize

$$
c_{j,0}=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j),\qquad
\gamma_{j,0}=\frac53s_W|z_j|,\qquad b_0=0.
$$

This is `core.initial_physical(..., "xavier_a_reference")`: Gaussian Xavier
coefficients in construction-scaled readout coordinates, with small physical
Xavier slopes. It supersedes the signed-envelope initialization for this sweep.
All centers, including halos, stay fixed; signed slopes remain unconstrained.

| Row | Readout factor | Slope factor |
|---|---|---|
| 1 | $1$ | $1$ |
| 2 | $\sqrt h$ | $h^{-1}$ |
| 3 | $h$ | $h^{-1}$ |
| 4 | $\sqrt h$ | $h^{-2}$ |
| 5 | $h$ | $h^{-2}$ |
| 6 | $\sqrt{\alpha_j}$ | $h^{-1}$ |
| 7 | $\alpha_j$ | $h^{-1}$ |
| 8 | $\sqrt{\alpha_j}$ | $h^{-2}$ |
| 9 | $\alpha_j$ | $h^{-2}$ |

The scalar anchor is $\eta_0=0.01$ for GD and $0.001$ for Adam. Uniform
prescriptions use $\eta_c=\eta_\gamma=\eta_0$. For $A_j=\alpha_j^p$, use
$\eta_c=\eta_0(h/\alpha_{\rm ordinary})^p$ to match ordinary-neuron rates to
the corresponding uniform prescription. Bias uses that same ordinary rate.
All factors remain constant. Adam's physical-gradient moments use
$(\beta_1,\beta_2)=(0.9,0.999)$ and $\epsilon=10^{-8}$; factors are applied
only after normalization.

Training uses simultaneous full-batch FP64 updates on half-MSE at $16N+1$
uniform samples, where $(W,N)=(256,225),(512,467),(1024,961)$ and $h=2/N$.
Targets are normalized by their continuous RMS, independently of the training
grid. Rank configurations by arithmetic mean executed MSE over updates
18,001–20,000. The midpoint grid and detached readout refits diagnose accuracy
and acquired features; they do not select checkpoints. There is no separate
selection/final-estimation seed split. These are single-seed comparisons at
prescribed rates, not optimal-rate or initialization-robustness claims.

Run the numerical checks with:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/test_expD06_lr_sweep.py -q
```

The Modal runner pins the numerical package versions, uses at most two H100
workers, and batches the nine prescriptions for each width/target/optimizer.
The benchmark advances the six sine groups to step 400; the complete sweep
resumes those exact states and initializes the other twelve groups. All 162
cases retain the declared horizon. Modal GPU jobs fail if FP64 or GPU execution
is unavailable. The runner does not reset optimizer moments on resumption.

```bash
.venv/bin/modal run -m experiments.expD06_fixed_center_scales.lr_sweep_modal --phase benchmark
.venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.lr_sweep_modal --phase run
.venv/bin/modal volume get precision-mlps-lr-sweep-20k xavier-20k-v1 results/checkpoint_D_optimizers/expD06_fixed_center_scales/lr_sweep_20k --force
```

Each group stores its physical rate vectors, configuration, initial arrays,
environment, full post-update MSE and step diagnostics, 200-update parameter
summaries, and state snapshots at 0, 1k, 5k, 10k, and 20k. `latest.pkl` is an
atomic restart checkpoint saved every 1k updates and at the benchmark endpoint.
It includes moments, cached physical gradients, cumulative motion, failure
steps, and histories. Numerical source hashes prevent incompatible resumption.
Only unpickle these locally generated artifacts.

An inactive failed batch member retains its last finite state and first failure
step, emits missing measurements thereafter, and applies no further updates.
Its batched arithmetic may still execute while healthy members finish.

After downloading, run detached CPU analysis:

```bash
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.lr_sweep_analysis --root results/checkpoint_D_optimizers/expD06_fixed_center_scales/lr_sweep_20k/xavier-20k-v1
```

The destination directory created by the launch must exist before downloading.
Modal's recursive download preserves the remote `xavier-20k-v1` directory name;
pass that child directory to the analysis command.

The default analysis requires all 162 outcomes through step 20k. `--partial`
analyzes completed groups during execution. Outputs are `summary.csv`,
`summary.json`, per-group `analysis.json`, and figures. Reference refits use
the same $D_{\rm ref}$ in every arm and report retained rank, coefficient norm,
training error, midpoint error, and cutoff sensitivity at $10^{-10}$,
$10^{-12}$, and $10^{-14}$. Training error is also re-evaluated in NumPy and its
difference from the recorded JAX result is retained. Analysis never writes
training parameters or optimizer state. Write the scientific interpretation
directly after inspecting these artifacts.
