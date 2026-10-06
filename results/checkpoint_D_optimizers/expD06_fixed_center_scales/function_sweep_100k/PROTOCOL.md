# Function sweep at a fixed physical Adam base rate

## Question and scope

Which target structures permit continuing improvement of the learned dictionary,
and how does the readout rate affect the resulting error and geometry? The study
compares amplitude balance, frequency content, localization and smoothness. It
does not tune a new learning rate or assume an optimal slope scale or number of
bandwidth clusters.

There are **64 trajectories: 16 targets, two readout settings, two paired seeds**.
The common base rate is $\eta_0=10^{-3}$, with 100,000 constant-rate updates.
Width is $W=512$, including halos; $N=467$ and $h=2/467$.

| Setting | Readout and bias LR | Physical slope LR | Physical center LR |
|---|---:|---:|---:|
| A, `h_inv_h` | $\eta_0h=4.2826552463\times10^{-6}$ | $\eta_0/h=0.2335$ | $\eta_0\sqrt h=6.5441999100\times10^{-5}$ |
| C, `sqrt_h_inv_h` | $\eta_0\sqrt h=6.5441999100\times10^{-5}$ | $\eta_0/h=0.2335$ | $\eta_0\sqrt h=6.5441999100\times10^{-5}$ |

Adam receives raw physical gradients, with factors applied after its moment
normalization; $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$. Training uses
FP64 and full-batch half-MSE on 7,473 endpoint-inclusive uniform samples of
$[-1,1]$. All reported errors are MSE. Signed $\gamma_j$ and centers $x_j$ are
trained directly. Centers may cross or leave the interval. There is no schedule,
clipping, moment reset, live refit or plateau stopping.

## Target definitions

Write $s_k(x)=\sin(2\pi kx)$. Every raw function below is divided by its
continuous RMS on $[-1,1]$, without subtracting its mean. Normalization constants
are fixed in the runner and saved in each configuration. Existing evaluators
retain their exact historical operation order. Analytic normalization and
independent adaptive quadrature checks prevent grid-dependent normalization.

| ID | Raw function | Comparison |
|---|---|---|
| `sine` | $s_1$ | Low frequency anchor |
| `sine_4` | $s_4$ | Intermediate frequency |
| `sine_16` | $s_{16}$ | High frequency anchor |
| `mixed` | $s_1+0.1s_{10}$ | Unequal amplitudes |
| `two_sine_equal` | $s_1+s_{10}$ | Equal amplitudes |
| `three_sine` | $s_1+s_4+s_{16}$ | Three separated frequencies |
| `five_sine` | $s_1+s_2+s_4+s_8+s_{16}$ | Five equal amplitudes |
| `five_sine_decay` | $\sum_{k\in\{1,2,4,8,16\}}s_k/k$ | Five decaying amplitudes |
| `five_sine_phase` | $\sum_{j=0}^4\sin(2\pi2^jx+j\pi/7)$ | Shifted phases |
| `quadratic` | $x^2$ | Smooth nonoscillatory target |
| `runge` | $1/(1+25x^2)$ | Broad localized anchor |
| `runge_local` | $1/[1+400(x-0.3)^2]$ | Narrow shifted localization |
| `chirp` | $\sin[2\pi(8.5x+3.75x^2)]$ | Instantaneous frequency 1 to 16 |
| `wavepacket` | $e^{-[(x-0.35)/0.15]^2}\sin(32\pi x)$ | Localized oscillations |
| `tanh_step` | $\tanh[20(x-0.2)]$ | Localized transition |
| `cusp` | $\lvert x-0.25\rvert$ | Separate nonsmooth stress test |

## Initialization and historical reuse

Both settings and every target share exactly the same physical initial arrays
within a seed. With $s_W=\sqrt{2/(W+1)}$, independent standard normal draws
$z_j,\xi_j$ give $\gamma_j=(5/3)s_W\lvert z_j\rvert$ and
$c_j=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j)$. The bias is zero, and
centers and fixed $\alpha_j$ allowances retain the construction formation.
The reference $\lambda=0.25$ is used to construct these fixed allowances; it is
not the initialized or constrained value of $h\gamma_j$. Initial slopes follow
the small Xavier-scale formula above and subsequently remain unconstrained.

Reuse consists of 12 completed Runge/mixed/five-sine A/C trajectories from the
base-rate campaign, two completed three-sine A trajectories from the phase-space
campaign, and four sine A/C trajectories continued from 20k in the moving-center
campaign. The remaining 46 start fresh. That is 4,920,000 new case updates in
26 active training batches, plus eight groups of completed imports.

Imports are selected by physical identity, including initialization, actual
rates, epsilon, placement, schedule, dtype, seed and training grid. Source hashes,
initial arrays, every state leaf, checkpoint and trace prefix are checked.
Moments, cached gradients, ages and cumulative motion are preserved. No selected
case receives a restarted optimizer.

## Execution and measurements

Use the pinned existing Modal image and volume under `function-sweep-100k-v1`,
with at most two H100 workers. Benchmark the fresh chirp seed-0 pair for 400
updates and the sine seed-0 continuation pair for 400 additional updates; retain
both states for production. Save full state every 1k, monitor every 200 updates,
and preserve per-update losses and motion. Publish the volume every 5k and at
terminal ages. Analyze completed groups with two CPU workers while training
continues. Preserve first failure ages and mask subsequent measurements.

Primary accuracy is the trailing 2k mean training MSE at 20k, 50k and 100k.
Record the first complete 2k window below $10^{-4},10^{-6},10^{-8},10^{-10}$;
first passage does not imply persistence. Compare A/C within each seed and by
the ratio of two-seed arithmetic means for each target. Do not select a different
setting per seed or aggregate all targets into one grand mean.

Detach and refit the readout at 21 ages: 0, 1k, 5k, 10k, 20k, and every 5k
thereafter to 100k. Use the existing reference metric `g.d`, SVD relative cutoffs
$10^{-10},10^{-12},10^{-14}$, and $10^{-12}$ for primary plots. Keep rank and
coefficient norms. Compare the executed checkpoint error $E$ and refitted error
$R$ on 32,768 midpoint samples. At 100k repeat executed and all three refitted
errors on 65,536 midpoints. These grids measure sampling sensitivity, not
held-out generalization. The refits never feed training.

Retain neuron coefficients, signed slopes, centers and contribution measures at
every refit age, plus executed and primary-refit residual arrays. Plot geometry
at 1k, 20k, 50k and 100k, including count-weighted and contribution-weighted
bandwidth distributions and spatial center structure. Report cumulative motion
over 0–100, 100–1k, 1k–20k, 20k–50k, 50k–100k and 95k–100k, and net movement
between stored checkpoints. Movement is useful evidence only in conjunction
with improving dictionary/refit quality; it does not isolate a causal slope
effect from joint center/readout adaptation.

For all nine sine-family targets, resolve residuals into orthonormal sine/cosine
pairs at the target frequencies and the energy outside those modes. Normalize
each mode-pair error by the magnitude of its target sine/cosine coefficient
pair, so phase shifts and pure cosine targets are handled correctly. Retain
per-neuron signed mode contributions. Use spatial residual evolution for the
other seven targets, especially localization and the nonsmooth cusp.

## Checks and completion

Before production, check the exact matrix, rates, continuous unit RMS,
NumPy/JAX agreement, shared initialization, faithful imports, uninterrupted vs
resumed updates, phase-invariant mode errors and residual energy closure.
The unchanged kernel's existing tests cover failure isolation and post-Adam
moment semantics. Reconstruct checkpoint losses and audit imported trace/state
prefixes during analysis. Run the D06 tests and full repository suite, comparing
failures with the previous campaign's recorded baseline.

Completion means 64 recorded terminal outcomes, all available detached refits,
inspected figures, sampling-sensitivity measurements, and a directly authored
report with both seeds visible. Two seeds support descriptive comparisons;
this study does not establish population uncertainty or a universal rate rule.
Keep raw states and caches locally and on Modal, commit curated evidence and
code in coherent slices, and do not launch additional studies from the ranking.
