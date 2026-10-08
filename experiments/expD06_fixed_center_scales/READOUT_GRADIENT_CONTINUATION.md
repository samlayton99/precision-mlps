# Readout-dependent slope learning through 300k

Continue the sixteen approved trajectories to distinguish persistent geometry
advantages from differences in acquisition timing. Compare ordinary Adam,
hard-sign pre-Adam, soft-sign pre-Adam and fixed-initial-gain pre-Adam on
`five_sine` and `five_sine_phase`, seeds 0 and 1. Retain every outcome.

Each run continues its own 100k parameters, first and second moments, Adam age,
initial gain, gradient cache and full trace. No method changes at the boundary.
The 100k campaign remains immutable; continuation uses a separate namespace.
All sixteen use R0: base $10^{-3}$, readout factor $\sqrt h$, slope factor
$1/h$ and center factor $\sqrt h$, with $h=2/467$ and total width 512.
The physical rates remain $6.54420\times10^{-5}$, $0.2335$ and
$6.54420\times10^{-5}$, respectively. Centers remain learnable. Data,
normalization, FP64 arithmetic, loss and Adam coefficients remain unchanged.

This is 3.2 million additional case updates, ending at 300k. Use the existing
pinned image and at most two H100 workers. A four-case 5k continuation
benchmark is retained in those same trajectories. Check exact restoration
and disk resume, and audit numerical consistency when extracting a single
case from the earlier six-rate batch. Preserve failures rather than retuning.

Save states every 1k and publish every 5k. Refit at 100k and every 10k through
300k using the existing fixed-metric SVD and all three cutoffs; verify the
100k join against the original evidence. Retain the earlier history, evaluate
on 32,768 midpoint points, and double that grid at 300k. Use at most two CPU
analysis workers. Detached fits never modify training.

Compare executed trailing-2k MSE, detached error, their gap, threshold ages,
coefficient norms, frequency errors, slope/center distributions and net versus
cumulative movement. Show both seeds and ratios to ordinary Adam at 100k,
150k, 200k, 250k and 300k. Examine whether error gaps widen, persist or close;
continued movement alone is not evidence of improved geometry. Treat a
constant-rate executed plateau separately from continued detached improvement.

These are continuations of already examined targets and selected rates, with
no new selection or held-out generalization estimate. Two seeds characterize
paired variability. A negative result, a catch-up by ordinary Adam, or a
competitive fixed-gain control is a valid outcome. No extension beyond 300k,
rate changes, additional targets or extra seeds is included.
