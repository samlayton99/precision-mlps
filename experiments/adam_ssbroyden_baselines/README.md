# Adam → SSBroyden accuracy baselines

Establish the SSBroyden recipe first, then tune Adam and its handoff, investigate EMA, and rebuild relative-$L_2$-error-versus-width comparisons against the explicit QI construction. Optimize until near-complete plateau or numerical failure, keeping the lowest finite **training MSE** parameters throughout. Iteration and scheduler limits are resumable interruptions, not precision ceilings.

The approved execution destination is Together via `ssh slurm`; W&B is `hazy/precision-mlps-baselines`. The previous D35 Runpod endpoint is retired/unreachable. Select Together resources from live Slurm state rather than copying D35 partition/account settings. This branch starts at main `e4881d0e10e94a3d28f31f904b39c88183201117`.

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

Tune safeguards first, then identity versus gradient-scaled initial metric, Wolfe/search settings, and explicit repair forks. Start with `(c1,c2)=(1e-4,0.9)`, step 1, 80 search trials, and small step guards; retain the historical alternatives `(1e-3,0.3)`, step 0.5, search limits 40/160, and maximum-step 1 as named controls. Rank terminal best training losses and report failures; still-improving runs have provisional endpoints.

The initial plateau policy requires less than `1e-6` fractional improvement in best training MSE over successive windows of 10,000, 20,000, and 40,000 accepted updates. A larger improvement resets the assessment. Calibrate this policy against late-improving development runs before declaring a final recipe saturated. Exact zero loss is a distinct terminal condition. Search failure, nonfinite arithmetic, non-descent direction, and no representable movement remain separate outcomes, not convergence claims.

## Sampling and selection

Use exactly 4,096 equally spaced training points including endpoints. Compare 2,048 and 8,192 using matched initializations and the established recipe, each run to its own terminal condition. Independent evaluation uses 65,536 cell midpoints and explicit endpoints. Select model parameters only by training MSE; this grid measures approximation quality and sample sufficiency.

Adopt 8,192 where both development seeds improve dense-grid L2RE beyond evaluation uncertainty; otherwise retain 4,096. Extend the density study if improvement continues. Do not compare training MSE values from different grids as if they were the same objective. Confirm resolution by doubling the evaluation grid on frozen models.

L2RE is $\sqrt{\sum_i(\widehat f_i-f_i)^2/\sum_i f_i^2}$. Record MSE and maximum error separately. Near roundoff, reevaluate the same FP64 weights and analytic targets in 80-digit arithmetic to distinguish approximation error, label rounding, and forward-evaluation error.

## Evidence and continuation

Keep the best finite parameters from every evaluated training point, including rejected line-search trials, with accepted/trial provenance. Save the last valid optimizer state separately: a trial winner cannot inherit an incompatible inverse Hessian. Keep failure evidence even when the best earlier model is excellent.

Store portable FP64 model arrays, immutable configuration/source hashes, initialization/handoff hashes, full optimizer and plateau state, accepted-update and evaluation counters, traces, and failure information. Checkpoint downloads must reproduce the model; restored optimizer state must match uninterrupted continuation. W&B uses `best-train` model artifacts, with immutable versions in subsequent figures. A filesystem archive remains independently usable.

## Subsequent stages

Once SSBroyden is established, tune Adam epsilon/rate and handoff age, then parameter EMA. Evaluate raw and averaged handoffs with fresh curvature states. Keep gradient filtering out of SSBroyden's secant oracle. Run all competitive continuations to the declared termination policy rather than a short fixed budget.

Expand to `sine_8pi`, `tanh_steep`, `exp`, `poly5`, and nonanalytic control `abs_cubed`, and widths 4–2048 by powers of two. Add widths equal to actual emitted construction neuron counts for grid resolutions 32–1024. Count every halo neuron: construction resolution $N$ is not width $W$.

Use the [generic high-precision QI constructor](../../src/construction/qi_mpmath.py), auditing coefficient precision, halo, truncation, and boundary handling, and retain the newer [sine construction](../expD06_fixed_center_scales/construction_reference.py) separately. Rescale its unit-RMS sine to this campaign's raw amplitude. Do not extend sine-specific corrections to arbitrary targets without verification.

Plot L2RE against actual width, with frozen/global and per-cell tuned recipes, five-seed spread, failed-run accounting, and explicit construction families. Choose best models across seeds by training loss. Disclose all recipe/seed search effort. Least-squares refits, construction initialization, fixed-center training, and multi-stage rescue recipes have separate labels.

New results belong under `results/checkpoint_D_optimizers/adam_ssbroyden_baselines/`, with large checkpoints in the remote evidence store and W&B. A scientifically valid negative result is a completed study; improving or interrupted cells remain provisional.
