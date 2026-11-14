# Loss-budget bounds for the learned slope scale

This study asks whether a conditional upper bound on the learned RMS slope
remains well below the QUILL construction scale across initialization and
training choices. The GD campaign is running. Among 1,520 trajectories
collected through 200k updates, 1,508 post-30k intervals passed the numerical
premise audit and 12 were unresolved. The constant ceiling exceeds QUILL
in one valid Xavier run. The tighter bound using the actual loss decrease
is below 14.5% of QUILL for every valid interval collected so far.
These are interim results from an incomplete, unbalanced subset of the
3,456-run GD matrix. Adam and the longer-horizon checks are queued behind GD.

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
| $V_T$ | RMS-slope bound retaining the actual loss decrease over the interval |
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
evaluates

$$
V_T=\sqrt{\gamma_{\mathrm{RMS},n_0}^2+
\frac{4K_T(E_{n_0}-E_T)+2\eta(L_{n_0}-L_T)}{W}}.
$$

Loss monotonicity means this final-time expression bounds every earlier
RMS slope in the same audited interval. Thus
$\max_{n_0\le t\le T}\gamma_{\mathrm{RMS},t}\le V_T\le U_T$ when the
premises hold. The distinction matters: $U_T$ allocates the entire remaining
loss, whereas $V_T$ uses only the loss actually spent during the interval.
Neither use of a measured $K_T$ extrapolates beyond the audited horizon.

There is no globally fitted $K$ and no tuning of this constant to secure a
desired outcome. The measured $K_T$ is the smallest admissible constant for
the recorded interval. The scientific questions are how large it is, how it
changes with the horizon, and whether the resulting ceiling is informative.
A [shared-$K$ sensitivity curve](gd_analysis/gd_K_coverage.png) is a
secondary descriptive analysis.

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

The launched primary matrix is 32 targets, three widths, six initializations,
three seeds, and two learning rates: 3,456 trajectories per optimizer. The
constant rates are $10^{-4}$ and $10^{-3}$, with 200k updates per trajectory.
Adam uses $(\beta_1,\beta_2)=(0.9,0.999)$, $\epsilon=10^{-8}$, and no weight
decay. Bound restarts preserve all model and optimizer state.

The predeclared budget gate selects five, three, or one paired seeds from
pilot timings with an Adam allowance. It selected three before submission.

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

Of the currently collected 1,520 complete trajectories, 1,508 have valid
30k–200k intervals and 12 are unresolved because the predicted decrease is
too small for the FP64 difference-of-losses check. No resolved premise
failure has been detected in this subset. Of the valid intervals, 1,507
have $U_T<\gamma_Q$. Their median $U_T/\gamma_Q$ is 0.0340.

The exception is moment5, width 196, seed 1, Xavier initialization, and
rate $10^{-3}$. Its $K_T=54{,}439.39$ gives $U_T=31.0188$, above the
reference $18.375$. Its residual RMS decreases only from 0.8660229471 to
0.8660229321. Retaining this small decrease gives $V_T=0.0970847$, while
the observed RMS slope reaches 0.0970416. This is an informative bound on
the recorded interval even though the full remaining-loss ceiling is loose.

The gap between the two squared GD bounds is exactly
$U_T^2-V_T^2=(4K_TE_T+\eta E_T^2)/W$. In this case, nearly all the residual
present at the restart remains at 200k. Discarding that terminal residual
accounts for the large ceiling. This improvement uses the stronger
inequality already present in the supplied note.

<figure>
  <img src="xavier_case.png" alt="The diagnosed Xavier ceiling and all five initialization controls for the same target, width, seed, and learning rate" style="max-width: 100%;">
  <figcaption>The moment5 counterexample and its initialization controls, chosen after inspecting the broad sweep. Left: the constant ceiling U. Right: observed RMS gamma and the stronger bound V from the same theorem. Both panels use the same scale and the dashed QUILL reference. All six post-30k intervals pass the numerical premises. Some bound and observed curves nearly coincide. The 1k plotting cadence summarizes an audit performed at every update.</figcaption>
</figure>

Across all 1,508 valid intervals, $V_T/\gamma_Q$ ranges from 0.000813 to
0.144235, with median 0.01808. The largest observed RMS slope in the full
1,520-run subset is 0.12615 of its reference. No measured interval maximum
exceeds $V_T$; the closest margin is $-1.65\times10^{-14}$ in RMS-slope units.
Coverage is still incomplete across seeds and initializations, so these
values do not describe the complete campaign.
The [status figure](gd_analysis/gd_status.png) includes all available runs.

<figure>
  <img src="gd_analysis/gd_ceilings.png" alt="Interim GD slope ceilings relative to QUILL at three widths, with valid and available run counts" style="max-width: 100%;">
  <figcaption>Interim 30k–200k intervals. Colored points show valid constant ceilings divided by the matched QUILL reference. Black marks show median observed maximum RMS slopes. The dashed line is the reference scale. Labels expose the incomplete coverage.</figcaption>
</figure>

<figure>
  <img src="gd_analysis/gd_loss_budget.png" alt="GD bounds retaining the measured loss decrease, relative to QUILL at three widths" style="max-width: 100%;">
  <figcaption>The loss-dependent bound V remains below the reference in every valid interval collected so far. It bounds the maximum RMS slope over the entire recorded interval. Its tighter value is especially consequential when the residual barely decreases after the restart. Unresolved intervals are excluded from bound dots and retained in the displayed denominators.</figcaption>
</figure>

<figure>
  <img src="gd_analysis/gd_K_horizons.png" alt="Measured K across three horizons for the same completed trajectories" style="max-width: 100%;">
  <figcaption>Running maxima K are summarized over the same finite-K trajectories at each horizon. Solid lines are medians and dotted lines maxima. These are summaries across targets and seeds, not confidence intervals. Larger K can coexist with a useful ceiling because the ceiling also depends on residual, width, and initial slopes.</figcaption>
</figure>

## Adam numerical pilot

The [short Adam pilot](pilot_adam.json) passed FP64 checkpoint-continuation
checks at all three widths. In the interval from initialization through
2,000 updates, 34 of its 48 trajectories violated the general-direction
theorem's premises. There were no unresolved checks in this pilot. This
shows that the extension's assumptions need explicit empirical testing for
native Adam. The main post-30k intervals have not yet been collected.

| Width | Pilot runs | Runs with a detected premise failure |
|---:|---:|---:|
| 196 | 16 | 9 |
| 705 | 16 | 11 |
| 1409 | 16 | 14 |

## Verification and numerical interpretation

Eleven local checks passed: native GD/Adam agreement with PyTorch, agreement
with an independent NumPy gradient and running-maximum calculation,
initializer pairing and target normalization, stationary states, deliberate
descent failures, unresolved tiny gradients, restart semantics, and on-disk
checkpoint continuation, independent saved-state diagnostics, and the
phase-order, worker-limit, and budget gates. The H100 pilot passed at all
three widths. Its
largest normalized slope-energy identity discrepancy was
$2.47\times10^{-16}$, and its interrupted continuations matched the
uninterrupted runs within the stated FP64 tolerances.

An [independent CPU recheck](gd_state_rechecks.json) examined 15 peak-$K$
states, selected by the largest valid constant ceiling in each available
width/initialization group, and the first flagged state of each of the 12
unresolved runs. NumPy long double on this worker has 63 fraction bits.
The recomputed peak ratios agree with the GPU audit to a maximum relative
difference of $9.76\times10^{-13}$. All 27 local extended-precision steps
have resolved positive sufficient-decrease slack. These are diagnostics at
selected saved states, using an extended-precision gradient and update;
they do not certify or relabel the production intervals.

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

The [GD configuration](configuration_gd.json) and
[Adam configuration](configuration_adam.json) fix the paired run matrices
and source hashes. [Pilot evidence](pilot.json),
[per-interval measurements](gd_intervals.csv), and
[group summaries](gd_analysis/group_summary.csv) accompany the figures.
Full optimizer checkpoints and traces are stored in Modal Volume
`gamma-loss-budget`, under `gamma-20261113`.
Initial arrays were generated with PyTorch 2.4.1 and NumPy 2.5.1. The
numerical environment uses JAX 0.11.1 and SciPy 1.18.0; the launcher uses
Modal 1.5.5, and figures use Matplotlib 3.11.0.

The [GD Modal run](https://modal.com/apps/kinematic-pretrain/main/ap-gGMKZShHw71Q9EGCpzCt93)
uses at most four H100 workers. The total authorized cap is $300, allocated
as $120 each for primary GD and Adam, $40 for continuations/grid checks,
and $20 for pilot and analysis overhead. Reservations are recorded before
submitting calls and are not refunded automatically. The pilot estimated
$40.50 for the three-seed GD computation before overhead; this is not an invoice.
Reservations use $0.00118492 per worker-second for an H100, four physical
CPU cores, and 16 GiB of RAM at the
[published Modal rates](https://modal.com/pricing), checked November 13, 2026.

The [queued Adam phase](https://modal.com/apps/kinematic-pretrain/main/ap-4VBfBJqp6twAk1a4Mjid0R)
waits for every GD worker to complete. The
[queued continuation/grid phase](https://modal.com/apps/kinematic-pretrain/main/ap-5O6pu6JniBGz93RTDM3vlY)
waits for both primary phases, then receives only their unreserved budget
allocations in addition to its original allocation. Waiting phases reserve
no GPU time. A completed reservation remains fully charged in the ledger.

The [final numerical collection](https://modal.com/apps/kinematic-pretrain/main/ap-8pnl5SRrtTRF5W4EMdpOHV)
is queued on CPU. It will preserve every recorded status, create the final
CSV summaries and figures in the Volume's `gamma-20261113/analysis`
directory, and download them to the local `completed` subdirectory.
This inspected report describes the interim snapshot above; later numerical
artifacts do not automatically rewrite its interpretation.

From an environment containing the pinned dependencies, use:

```bash
modal run --profile kinematic-pretrain -m experiments.expD34_readout_race.gamma_budget_modal --phase collect_gd
python -m experiments.expD34_readout_race.gamma_budget_analysis --input results/checkpoint_D_optimizers/expD34_readout_race/gamma_loss_budget/gd_intervals.csv --output results/checkpoint_D_optimizers/expD34_readout_race/gamma_loss_budget/gd_analysis
python -m pytest tests/test_gamma_budget.py -q
```

Collection reads existing evidence. Reissuing an already submitted training
phase is refused while its budget ledger exists. Reports are authored
directly in Markdown after inspecting numerical outputs and figures.
