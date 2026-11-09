# Adam → SSBroyden accuracy baselines

Establish the SSBroyden recipe first, then tune Adam and its handoff, investigate EMA, and rebuild relative-$L_2$-error-versus-width comparisons against the explicit QI construction. Optimize until near-complete plateau, numerical failure, or **20,000 accepted SSBroyden updates**, exporting the lowest finite **validation MSE** model. A still-active trajectory at the update cap requires reevaluation before extension; it is not classified as converged. Training-best state remains internal to the optimizer's plateau and line-search bookkeeping. Scheduler limits are resumable interruptions.

The approved execution destination is Together via `ssh slurm`; W&B is `hazy-research/precision-mlps-baselines`. The authenticated account `junmiao-hu` belongs to `hazy-research`; the initially proposed slug `hazy` was incorrect. The previous D35 Runpod endpoint is retired/unreachable. Select Together resources from live Slurm state rather than copying D35 partition/account settings. This branch starts at main `e4881d0e10e94a3d28f31f904b39c88183201117`.

## Numerical contract

The model is $b_0+\sum_{j=1}^W v_j\tanh(w_jx+b_j)$ on $[-1,1]$, with all $P=3W+1$ parameters trainable in FP64. The objective is full MSE, with no weight decay or target normalization. Initial weights use gain-one Glorot-uniform and zero biases; archive the exact physical arrays. Flat parameter order is slopes, hidden biases, readouts, output bias. Evaluation and training use the same deterministic model.

The [optimizer adapters](optimizers.py) distinguish two implementations:

- Custom SSB-II: algebra and shrink/grow search from `HazyResearch/continuous-mlps` revision `0ed1aeb38e9666da4215b6879f571d10844ffaba`, with consistent search endpoints, positive curvature, exposed scalar safeguards, explicit failures, and best evaluated model retention. Search exhaustion ends the trajectory; it never applies an unevaluated step with a previous trial's gradient. Non-descent directions require a separately identified reset experiment.
- Library SSBroyden: source `IvanBioli/ssbroyden_optimistix` at `4c87785c68f0fec6b09000f474daef76fb181eea`, Optimistix submodule `8cd4931713658f8dfe4423ead6f11b348b675540`. Verify the source hash and use the accepted step in self-scaling. The uncorrected integration remains a labeled forensic control. The library has a special first curvature scaling update and Zoom search; it is not algebraically identical to the custom recipe.

The old custom implementation's tolerance change `b12c60d` lowered several guards to `1e-50`. D16's PyTorch port retains different guards, scaling, and Wolfe settings; its short budget does not establish saturation. D06's [adapter](../expD06_fixed_center_scales/higher_order.py) contains an optional accepted-step correction but defaults to the old integration; this experiment defaults explicitly to the correction.

Curvature thresholds have different units from dimensionless scalar guards. Test them separately, including machine-epsilon controls and `1e-32`/`1e-50`. A negative secant product is never treated as valid positive curvature. Keep the true objective gradient in secant pairs. Metric reset, filtered gradients, and objective scaling must not silently change a recipe.

Focused checks cover non-unit accepted steps, exhausted searches, tiny/negative curvature, nonmonotone and nonfinite best-model retention, ill-conditioned objectives, Rosenbrock, small MLPs, and an independent 80-digit inverse-update calculation. They establish correctness, not a favorable accuracy outcome.

## First recipe study

Start with raw-amplitude `sine` ($\sin(2\pi x)$), `sine_mixture` ($\sin(2\pi x)+0.5\sin(6\pi x)+0.25\sin(14\pi x)$), and `runge` ($(1+25x^2)^{-1}$); widths 32, 128, 512; development seeds 0 and 1. Confirm the selected recipe on seeds 2–6 before expansion.

Archive shared Adam handoffs generated with 2,000 steps, rate `1e-3`, moments `(0.9,0.999)`, epsilon `1e-8` outside the square root, and zero epsilon inside it. This fixes the starting point for the SSBroyden comparison; it does not define the final Adam cutoff. Use the best training-loss Adam model for handoff and initialize fresh curvature state. Do not select it using an independent evaluation grid.

Tune safeguards first, then identity versus gradient-scaled initial metric, Wolfe/search settings, and explicit repair forks. Start with `(c1,c2)=(1e-4,0.9)`, step 1, 80 search trials, and small step guards; retain the historical alternatives `(1e-3,0.3)`, step 0.5, search limits 40/160, and maximum-step 1 as named controls. Rank terminal validation-selected models, record training error at those same parameters, and report failures; still-improving runs have provisional endpoints.

The initial plateau policy requires less than `1e-6` fractional improvement in best training MSE over successive windows of 10,000, 20,000, and 40,000 accepted updates. A larger improvement resets the assessment. Calibrate this policy against late-improving development runs before declaring a final recipe saturated. Exact zero loss is a distinct terminal condition. Search failure, nonfinite arithmetic, non-descent direction, and no representable movement remain separate outcomes, not convergence claims.

The user subsequently imposed a 20,000-update reevaluation cap. It counts accepted SSBroyden updates cumulatively across invocations, excluding the Adam warmup and rejected search trials. The final compiled chunk is shortened to stop exactly at the cap. Because the full plateau policy needs at least 70,000 updates, a default capped run cannot establish that plateau criterion: its outcome is `update_cap_reached`, with `reevaluation_required=true`. Inspect its late improvement, curvature guards, and failures before deciding whether to change the recipe or explicitly extend it. Preserve both the validation winner and resumable optimizer state.

## Sampling and selection

Use exactly 4,096 equally spaced training points including endpoints. Compare 2,048 and 8,192 using matched initializations and the established recipe, each run to its own terminal condition. Validation uses 8,192 fixed, equally spaced cell midpoints on $[-1,1]$, disjoint from the default training grid. Export only the best validation-MSE model, recording its training error as well. Validation inspects every Adam and accepted SSBroyden iterate, plus new training-winning rejected trials; it does not inspect every rejected line-search trial. It never changes the training objective, the existing Adam handoff, or plateau decision. Close training and validation errors do not guarantee the same minimizing iterate.

Log `train_l2re` and `validation_l2re` for the **current parameters** at every accepted SSBroyden update, starting at the archived Adam handoff (update zero). W&B explicitly uses `accepted_updates` as the x-axis for both curves. The compiled chunk size controls device/host transfers and filesystem checkpoints, not metric sampling: each chunk returns every accepted update's two losses. `best_validation_l2re` is a separately named running minimum. These are SSBroyden curves; rejected search evaluations and the preceding Adam warmup are not counted as accepted SSBroyden updates.

Per-update recording is separate from network transfer. All points are staged in the local JSONL history and W&B's local run stream; the SDK uploader sends batches asynchronously. W&B 0.31.0 is pinned because this experiment explicitly sets its internal `x_file_stream_transmit_interval` to 30 seconds. This rate-limits normal history transmissions while retaining every point; run finalization drains pending data. Model/checkpoint artifact uploads remain on their separate five-minute/final schedule. Do not combine several updates into one `wandb.log(..., commit=False)` row, which would overwrite the intermediate scalar values.

The former 65,536-point evaluation was a quadrature-resolution check for errors between validation points. It is unnecessary for routine learning curves and is disabled during training. For a frozen model, `inspect_model --audit-points 16384` optionally checks grid resolution; use a larger grid only if that comparison changes the reported accuracy materially.

Adopt 8,192 where both development seeds improve dense-grid L2RE beyond evaluation uncertainty; otherwise retain 4,096. Extend the density study if improvement continues. Do not compare training MSE values from different grids as if they were the same objective. Confirm resolution by doubling the evaluation grid on frozen models.

L2RE is $\sqrt{\sum_i(\widehat f_i-f_i)^2/\sum_i f_i^2}$. Record MSE and maximum error separately. Near roundoff, reevaluate the same FP64 weights and analytic targets in 80-digit arithmetic to distinguish approximation error, label rounding, and forward-evaluation error.

## Evidence and continuation

Keep the best finite parameters from every evaluated training point, including rejected line-search trials, with accepted/trial provenance. Save the last valid optimizer state separately: a trial winner cannot inherit an incompatible inverse Hessian. Keep failure evidence even when the best earlier model is excellent.

Store portable FP64 model arrays, immutable configuration/source hashes, initialization/handoff hashes, full optimizer, plateau, and validation-selection state, accepted-update and evaluation counters, traces, and failure information. Checkpoint downloads must reproduce the selected validation model and its train/validation losses; restored state must match uninterrupted continuation. W&B model artifacts contain `best-validation.npz`, with immutable versions in subsequent figures. Online runs upload model and optimizer snapshots at the first logging event, every five minutes, and at termination. A filesystem archive remains independently usable. Earlier artifacts are preserved as historical evidence. Earlier offline pilots did not track validation winners; their best-training checkpoints cannot recover a historical validation optimum.

## Running and verifying

Install JAX/Optax, Equinox, Lineax, NumPy, pytest, mpmath, W&B, and the pinned Optimistix checkout. The tested local environment uses Python 3.12, JAX 0.8.2, Optax 0.2.6, Equinox 0.13.8, and Lineax 0.1.0. GPU launches use the corresponding JAX CUDA 12 extra. Capture the actual installed environment in every run. Clone the external source at the revision above and update its submodule before installation; a standard PyPI Optimistix installation does not supply this Zoom implementation.

```bash
JAX_ENABLE_X64=true SSBROYDEN_SOURCE=/path/to/ssbroyden \
  python -m pytest -q tests/test_baseline_ssbroyden.py tests/test_baseline_runner.py

python -m experiments.adam_ssbroyden_baselines.run \
  --output /path/to/runs/sine128-custom --source /path/to/ssbroyden \
  --target sine --width 128 --samples 4096 --implementation custom \
  --wandb-mode online --require-gpu

python -m experiments.adam_ssbroyden_baselines.study \
  --root /path/to/runs --source /path/to/ssbroyden --stage guards \
  --wandb-mode online --require-gpu

python -m experiments.adam_ssbroyden_baselines.inspect_model \
  /path/to/runs/sine128-custom --mp-points 256
```

Reinvoke the same command/output directory to resume below the cumulative cap. `--max-updates` and `--seconds` bound one invocation and produce `resource_interrupted`; they never label a run saturated. `--update-cap` defaults to 20,000 in both runner and study commands. Reinvoking a capped run does not advance it; after reevaluation, an explicit larger `--update-cap` on the single-run command can extend its saved state. The study skips capped trajectories and proceeds to other cases. `--handoff-from <run>` reuses archived Adam parameters. `--reset-from <run>` creates a separately identified child with the parent's last valid parameters and fresh curvature. Changed numerical configurations or source/environment hashes cannot silently resume an existing run. Use `--wandb-mode disabled` for local tests or explicitly `offline` when online logging is unavailable.

The launch script accepts `BASELINE_CODE` for an immutable exported code directory; it defaults to `$BASELINE_ROOT/code`. Preserve the code used by an active run. Submit `sync.sbatch` as a CPU-only job with `afterany:<training-job>` to upload completed offline streams to `hazy-research`, overriding the original incorrect `hazy` destination. An upload does not change the selected model or optimizer state.

For the guard pilot, submit an array `--array=0-5%2` with `--stage guards --targets sine --widths 32 --seeds 0 --handoff-from /path/to/archived/run` and a new output root. Each task selects one recipe with `--only-recipe`, so a slow large-tolerance control cannot prevent the small-tolerance comparisons from starting. Tasks 0–3 cover custom/library at `1e-32` and `1e-50`; tasks 4–5 retain machine-epsilon controls. Independent jobs must load one archived Adam handoff and verify matching hashes: matching seeds alone did not produce bitwise-identical Adam endpoints on the allocated GPUs. Set `BASELINE_ENV_READY=1` after validating the shared environment to avoid concurrent package installation. The array concurrency cap bounds simultaneous GPU use; it does not alter scientific stopping conditions.

The study driver runs the six implementation/curvature controls first. Subsequent `scaling`, `search`, `sampling`, and `confirmation` stages require `--recipe <json>` containing the selected runner flags, for example `["--implementation", "library", "--curvature", "1e-50"]`. This avoids automatically promoting provisional outcomes. Development is seeds 0–1; confirmation defaults to 2–6. Sampling compares 2,048/4,096/8,192. `--dry-run` prints the exact matrix without writing data. Shared handoffs match target, width, seed, sample count, and initialization hash.

`state.npz` contains array leaves reconstructed against the matching optimizer template; it is the live resumable state, including internal train-best bookkeeping. `best-validation.npz` is the sole selected inference model and records validation MSE, training MSE at those same parameters, and origin step; origin codes are 0=handoff, 1=accepted iterate, 2=training-winning trial, 3=Adam iterate. `adam-validation.npz` preserves validation selection when sharing an Adam handoff. `last-model.npz` is the valid physical endpoint; `failure.npz` retains the failed trial and curvature/step diagnostics. `summary.json` exposes terminal reasons and counters; `history.jsonl` contains current train/validation errors at update zero and every subsequent accepted update, without repeated padding after failure. Library objective counts include the extra loss-only audit evaluation but exclude validation forward passes. Best-model and plateau updates occur inside the compiled loop at every step.

The independent evaluator may differ at roundoff from training's fused residual arithmetic. Inspect that difference rather than requiring identical floating-point reductions across evaluation contexts. Exact-resume tests compare the same backend and compiled computation.

## Subsequent stages

Once SSBroyden is established, tune Adam epsilon/rate and handoff age, then parameter EMA. Evaluate raw and averaged handoffs with fresh curvature states. Keep gradient filtering out of SSBroyden's secant oracle. Apply the same 20,000-update reevaluation cap to competitive continuations; extend only after reviewing their evidence.

Expand to `sine_8pi`, `tanh_steep`, `exp`, `poly5`, and nonanalytic control `abs_cubed`, and widths 4–2048 by powers of two. Add widths equal to actual emitted construction neuron counts for grid resolutions 32–1024. Count every halo neuron: construction resolution $N$ is not width $W$.

Use the [generic high-precision QI constructor](../../src/construction/qi_mpmath.py), auditing coefficient precision, halo, truncation, and boundary handling, and retain the newer [sine construction](../expD06_fixed_center_scales/construction_reference.py) separately. Rescale its unit-RMS sine to this campaign's raw amplitude. Do not extend sine-specific corrections to arbitrary targets without verification.

Plot L2RE against actual width, with frozen/global and per-cell tuned recipes, five-seed spread, failed-run accounting, and explicit construction families. Choose best models across seeds by validation loss. Disclose all recipe/seed search effort. Least-squares refits, construction initialization, fixed-center training, and multi-stage rescue recipes have separate labels.

New results belong under `results/checkpoint_D_optimizers/adam_ssbroyden_baselines/`, with large checkpoints in the remote evidence store and W&B. A scientifically valid negative result is a completed study; improving or interrupted cells remain provisional.
