# Adam geometry and readout trajectories through 100k

This experiment tests whether continued joint learning improves the executed
function, the dictionary available to a detached readout fit, or both. It also
tests whether separated target frequencies receive distinguishable contributions
from different learned scales. Neither five scale clusters nor convergence toward
$\lvert h\gamma\rvert=0.25$ is a success criterion.

## Fixed comparison

There are 16 trajectories: four targets, two seeds (0 and 1), and two slope
factors. All use Adam, $W=512$, readout factor $h$, and center factor $\sqrt h$.
The slope factors are $1/h$ (`h_inv_h`) and $1/h^2$ (`h_inv_h2`). The eight Runge
and mixed trajectories continue the exact Figure 10 runs from 20k to 100k total
updates. The eight new sine trajectories train from initialization to 100k.

The new targets on $[-1,1]$ are

$$
f_S(x)=\sqrt{\frac{2}{\lvert S\rvert}}\sum_{k\in S}\sin(2\pi kx),
\qquad S_3=\{1,4,16\},\quad S_5=\{1,2,4,8,16\}.
$$

All phases are zero. Each target has unit continuous RMS and equal energy per
mode. Shared frequencies consequently have different amplitudes in the two
targets. The historical Runge and mixed definitions are unchanged.

The construction has $N=467$, $h=2/467$, and 512 neurons including halos. Training
uses 7,473 uniformly spaced points including endpoints. The sampling interval is
$1/3736$ and the Nyquist frequency is 1,868 cycles per unit length. The largest
new frequency is 16: 233.5 training intervals and 14.59375 reference center
spacings per cycle. Evaluation uses 32,768 midpoint samples.

Initialization is the existing `xavier_a_reference` physical initialization:
$s_W=\sqrt{2/(W+1)}$, independent standard normal $z_j,\xi_j$,
$\gamma_j=(5/3)s_W\lvert z_j\rvert$, and
$c_j=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j)$, with zero bias and
construction centers. Each seed has identical initial parameters across targets
and slope factors. The continuation preserves parameters, first and second
moments, cached gradients, update count, failure flags, paths, and all original
per-update history.

All physical parameters $c,b,\gamma,x_j$ update simultaneously in FP64. Adam has
base rate 0.001, betas $(0.9,0.999)$, and epsilon $10^{-8}$. Factors multiply
the normalized Adam directions. Constant physical rates are:

| Parameter | Rate |
|---|---:|
| Readout and bias | $0.001h=4.2826552463\times10^{-6}$ |
| Centers | $0.001\sqrt h=6.5441999100\times10^{-5}$ |
| Slopes, `h_inv_h` | $0.001/h=0.2335$ |
| Slopes, `h_inv_h2` | $0.001/h^2=54.52225$ |

There is no rate schedule, moment reset, intervention, or live readout refit.
Unfavorable and nonfinite trajectories remain part of the comparison. This
experiment does not repeat the earlier pre-Adam placement or center-rate sweep.

## Execution and evidence

The runner is `phase_space_100k.py`. The numerical update kernel remains the
historical `lr_sweep.py`. New artifacts belong to `phase-space-100k-v1` on the
existing Modal volume. The Modal launcher uses the historical pinned environment
and at most two H100 workers. The 400-update benchmarks advance one continuation
batch and one fresh batch; production resumes those states.

Every update has a trace; monitors retain the 200-update cadence. Full states are
saved every 1k new updates. Historical snapshots are copied at 0, 1k, 5k, 10k,
and 20k. Detached readouts are fitted at those times and every 5k after 20k,
giving 21 diagnostics per trajectory. Fits use the training grid and reference
metric, with relative SVD cutoffs $10^{-10},10^{-12},10^{-14}$; $10^{-12}$ is
primary. Rank, coefficient norm, training error, and midpoint error accompany
each fit. A cutoff-sensitive refit is not an exact capacity certificate.

The analysis will include:

- Per-seed executed/refit midpoint-error histories and phase-space paths, with
  arrows, time labels, and a marked 20k continuation boundary.
- Trailing 2k-update training MSE, 20k/50k/100k comparisons, and the first complete
  2k window reaching $10^{-4},10^{-6},10^{-8},10^{-10}$; unreached levels remain
  explicit. Learning speed is measured over stated intervals, not inferred
  from proximity to the diagonal.
- Joint center/slope distributions, neuron-count and centered-contribution
  weighted scale CDFs at 1k/20k/50k/100k, sorted neighbor gaps, and individual
  neuron scale motion. Contribution weights are $\lvert c_j\rvert
  \operatorname{std}(\tanh(\gamma_j(x-x_j)))$; this descriptive proxy ignores
  cancellation and is not a unique measure of neuron importance.
- For each sinusoidal target, executed and refitted sine/cosine projection
  errors at each target frequency and residual energy outside those modes.
  Signed frequency contributions at 20k/50k/100k use the axis label “Net
  target-sine amplitude supplied by neurons included so far.” Neurons are
  included in increasing $\lvert h\gamma_j\rvert$; the horizontal axis is not
  time, and contributions can cancel or exceed the target amplitude.

Checks cover target normalization and resolution, the exact 16-case matrix,
paired initialization, physical rates, full-state import, selected two-arm
updates against the original nine-arm batch, persisted versus uninterrupted
Adam updates across age 20k, saved-error reconstruction, and Fourier energy
accounting. The old sweep and center tests remain required.

## Interpretation

A trajectory near executed = refit is useful when both errors decrease. A
stationary diagonal point can instead indicate a dictionary limitation. A large
gap indicates an available numerical readout improvement; it does not determine
how fast joint training will exploit it. A closing gap can also result from a
worsening refit. These cases must be distinguished using the time trajectories.

Distribution structure is evidence to investigate, not proof that one
preconditioner is superior. Persistent motion near the inherited high-scale
regime establishes adaptation within that regime, not the ability to acquire
arbitrary useful scales. Two seeds support descriptive comparisons, not broad
statistical or higher-dimensional claims. Midpoint errors assess between-sample
accuracy, not held-out generalization.
