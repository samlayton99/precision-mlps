# Loss-budget bounds for the learned slope scale

This study asks whether a conditional upper bound on the learned RMS slope
remains well below the QUILL construction scale across initialization and
training choices. The GD campaign is running. In the first collected subset
of 448 trajectories completed through 200k updates, all post-30k intervals
passed the numerical premise audit. Their constant ceilings were between
0.45% and 27.0% of the construction reference, with a median of 6.4%.
These are interim results from an incomplete, unbalanced subset of the
5,760-run GD matrix. Adam and the longer-horizon checks remain pending.

**Table 1. Quantities used throughout this report.** Slopes use the physical
input coordinate $x\in[-1,1]$.

| Symbol or term | Meaning |
|---|---|
| $W$ | Number of hidden tanh units |
| $\gamma_{\mathrm{RMS}}$ | $\|\gamma\|_2/\sqrt W$, the sole model-scale outcome |
| $L$ | Half mean squared training residual |
| $E$ | $\sqrt{2L}$, the training residual RMS |
| $K_T$ | Largest measured gradient-direction ratio over the audited interval |
| $U_T$ | Constant RMS-slope ceiling for that interval |
| $\gamma_Q$ | Explicit QUILL construction reference $N/8$ |
| Valid | Every update passed the numerical premises, with no unresolved check |
| Unresolved | At least one premise could not be distinguished from FP64 rounding |

## What is being tested

The [supplied note](source_note.pdf) bounds outward slope motion using the
remaining loss decrease. For GD with constant learning rate $\eta$, its
conditions are checked on every update, including

$$
L_n-L_{n+1}\ge\frac\eta2\|g_n\|^2,\qquad
k_n=\frac{E_n[-\langle\gamma_n,g_{\gamma,n}\rangle]_+}{\|g_n\|^2}.
$$

For each trajectory and horizon, we take
$K_T=\max_{n_0\le n<T}k_n$ and compute

$$
U_T=\sqrt{\gamma_{\mathrm{RMS},n_0}^2+
\frac{4K_TE_{n_0}+\eta E_{n_0}^2}{W}}.
$$

The primary interval starts at $n_0=30{,}000$, matching the note's restart
convention. A separate audit starts at initialization. The experiment also
evaluates the tighter endpoint expression using the actual loss decrease.
The constant ceiling bounds the whole audited interval if its premises hold.

There is no globally fitted $K$ and no tuning of this constant to secure a
desired outcome. The measured $K_T$ is the smallest admissible constant for
the recorded interval. The scientific questions are how large it is, how it
changes with the horizon, and whether the resulting ceiling is informative.
A shared-$K$ sensitivity curve is a secondary descriptive analysis.

The [general-direction proof](../../../../experiments/expD34_readout_race/gamma_budget_theory.md)
also covers Adam conditionally. It uses the actual bias-corrected Adam
direction, checks its alignment with the gradient and sufficient decrease,
and includes a measured coefficient for the squared slope step. The proof
was completed and checked within the 30-minute limit. The empirical
applicability of those additional conditions remains to be measured.

## Training protocol

The model is $q(x)=b+\sum_j w_j\tanh(\gamma_jx+\beta_j)$. All parameters
are trained jointly in FP64, using full-batch updates on 1,024 midpoint
samples. Each target is normalized to unit RMS on that training grid.
There is no stochastic layer or separate inference intervention. This is
a study of training dynamics, with no held-out accuracy claim.

The full primary matrix is 32 targets, three widths, six initializations,
five seeds, and two learning rates: 5,760 trajectories per optimizer. The
constant rates are $10^{-4}$ and $10^{-3}$, with 200k updates per trajectory.
Adam uses $(\beta_1,\beta_2)=(0.9,0.999)$, $\epsilon=10^{-8}$, and no weight
decay. Bound restarts preserve all model and optimizer state.

The initializations are genuine FP64 PyTorch Linear defaults; the same draw
with slopes and hidden biases scaled by two or four; the paper's Xavier
draw; and that Xavier draw with slopes, hidden biases, and readout weights
scaled by $5/3$ or four. Readouts are unchanged in the two first-layer-only
scalings. Initial arrays are paired across targets and optimizers.

**Table 2. Construction references at matched hidden-unit budgets.**
Here $h=2/N$, $\lambda=1/4$, and $W=N+2R+1$.

| $W$ | $N$ | Halo $R$ per side | $\gamma_Q$ |
|---:|---:|---:|---:|
| 196 | 147 | 24 | 18.375 |
| 705 | 512 | 96 | 64 |
| 1409 | 1024 | 192 | 128 |

The 23 existing D34 targets span polynomials and polynomial mixtures,
oscillations, localized oscillations, a chirp, Runge, exponentials,
Gaussians, compact bumps, smooth steps, and kinks. Nine additions are
$\sin(32\pi x)$, $\sin(64\pi x)$, $\tanh(40(x-.31))$,
$\tanh(80(x-.31))$, $1/(1+100x^2)$, $1/(1+400x^2)$,
$\exp(-((x-.42)/.03)^2)$, $\operatorname{Ai}(8x)$, and $J_0(30x)$.
The exact target definitions are in the
[experiment source](../../../../experiments/expD34_readout_race/gamma_budget.py).
The note's original 24 definitions were unavailable; this is a new suite.

The predetermined longer-horizon subset contains mixed sine, moment9,
Runge, gauss_right, bump_right, step_right, kink_abs, and Airy, with seeds
0–1 and the same width, initialization, and learning-rate combinations.
Those continuations retain the 30k restart and extend to 500k and 1M.
The grid check doubles the sample count for mixed sine, step_right, and
Airy at widths 196 and 1409, seed 0, all six initializations, and rate
$10^{-3}$. It retains the original target normalization.

## Interim GD evidence

The currently collected 448 complete trajectories have no detected premise
failures or unresolved checks over 30k–200k. Every evaluated ceiling is
below its construction reference. The largest ratio is 0.26974, for the
Bessel target at width 196, seed 0, default initialization, and rate
$10^{-3}$. Its $K_T$ is 1219.48, illustrating why exceeding the note's
shared constant does not itself make a run's bound uninformative.

The largest observed RMS slope in this subset is 12.62% of its reference.
The maximum measured endpoint slope minus its loss-dependent bound is
$-3.33\times10^{-7}$. Coverage is still incomplete across both seeds and
initializations, so these values do not describe the complete campaign.

<figure>
  <img src="gd_analysis/gd_ceilings.png" alt="Interim GD slope ceilings relative to QUILL at three widths, with valid and available run counts" style="max-width: 100%;">
  <figcaption>Interim 30k–200k intervals. Colored points show valid constant ceilings divided by the matched QUILL reference. Black marks show median observed maximum RMS slopes. The dashed line is the reference scale. Labels expose the incomplete coverage.</figcaption>
</figure>

<figure>
  <img src="gd_analysis/gd_K_horizons.png" alt="Measured K across three horizons for the same completed trajectories" style="max-width: 100%;">
  <figcaption>Running maxima K are summarized over the same finite-K trajectories at each horizon. Solid lines are medians and dotted lines maxima. These are summaries across targets and seeds, not confidence intervals. Larger K can coexist with a useful ceiling because the ceiling also depends on residual, width, and initial slopes.</figcaption>
</figure>

## Verification and numerical interpretation

Eight local checks passed: native GD/Adam agreement with PyTorch, agreement
with an independent NumPy gradient and running-maximum calculation,
initializer pairing and target normalization, stationary states, deliberate
descent failures, unresolved tiny gradients, restart semantics, and on-disk
checkpoint continuation. The H100 pilot passed at all three widths. Its
largest normalized slope-energy identity discrepancy was
$2.47\times10^{-16}$, and its interrupted continuations matched the
uninterrupted runs within the stated FP64 tolerances.

The production kernel audits every update; 1k trace sampling and 10k
checkpoint storage do not subsample the premise checks. The code records
first failures, counts, extrema, and states surrounding detected failures.
Near-zero decrease slacks are separately marked unresolved using the
rounding scale documented in the proof. No diagnostic denominator is
replaced by a numerical regularizer.

This is a numerical audit, not an outward-rounded mathematical certificate.
The bounds apply to the checked intervals, and the observed $K_T$ may grow
on longer intervals. The reported comparison concerns the RMS slope scale.

## Reproducibility and execution

The [GD configuration](configuration_gd.json) fixes the run matrix and
source hashes. [Pilot evidence](pilot.json),
[per-interval measurements](gd_intervals.csv), and
[group summaries](gd_analysis/group_summary.csv) accompany the figures.
Full optimizer checkpoints and traces are stored in Modal Volume
`gamma-loss-budget`, under `gamma-20261113`.

The [GD Modal run](https://modal.com/apps/kinematic-pretrain/main/ap-gGMKZShHw71Q9EGCpzCt93)
uses at most four H100 workers. The total authorized cap is $300, allocated
as $120 each for primary GD and Adam, $40 for continuations/grid checks,
and $20 for pilot and analysis overhead. Reservations are recorded before
submitting calls and are not refunded automatically. The pilot estimated
$67.49 for the primary GD computation before overhead; this is not an invoice.

From an environment containing the pinned dependencies, use:

```bash
modal run --profile kinematic-pretrain -m experiments.expD34_readout_race.gamma_budget_modal --phase collect_gd
python -m experiments.expD34_readout_race.gamma_budget_analysis --input results/checkpoint_D_optimizers/expD34_readout_race/gamma_loss_budget/gd_intervals.csv --output results/checkpoint_D_optimizers/expD34_readout_race/gamma_loss_budget/gd_analysis
python -m pytest tests/test_gamma_budget.py -q
```

Collection reads existing evidence. Reissuing an already submitted training
phase is refused while its budget ledger exists. Reports are authored
directly in Markdown after inspecting numerical outputs and figures.
