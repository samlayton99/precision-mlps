# Appendix G.3 every-update audit

The audit is complete for all 58 original GD continuations over global updates 25,000–125,000: 5,800,000 audited updates and 5,800,058 states, including both endpoints. No diagnostic-envelope, radius, output, slope-ceiling, error-floor, or residual-cap violation exceeds the declared FP64 tolerance. Recomputing the discrete comparisons with actual per-update diagnostics leaves all 174 reported durations unchanged, including every Table 5 entry and the 79k minimum primary target-refined duration. The numerical conclusions stand; the missing between-record verification is now supplied by replay.

## Existing verification gap and preserved scope

The available implementation before this audit did **not** verify diagnostic envelopes between saved records. The inspected `paper/population-acquisition` branch still points to `4c8cc5a0b201e80d6aff9aa2579a707f3a2ac2a7`; all 12 recovered source files match that snapshot. The original execution hashes also match the recovered numerical kernels. [audit_provenance.json](audit_provenance.json) identifies the current manuscript, submission version (67), and its SHA-256.

`population_window_run.py:76` records diagnostics every 100 updates through global update 30,000 and every 500 afterward. Lines 89–104 evaluate diagnostics only at those records and retain sparse parameter states. Keys `case{i}_gd_5000`, `case{i}_gd_10000`, and `case{i}_gd_60000` identify the global 25k restart and the 30k and 80k validation states. The archive's 130k endpoint is outside this audit and was not replayed.

`population_concentration_analysis.py:70–74` uses raw linear interpolation for the structural fields; line 87 does the same for tracking. There is no interpolation-error allowance or verified interval maximum. Lines 82 and 94 still implement the archived continuous-time comparisons. A discrete helper exists in `population_concentration.py:89`, but that postprocessor does not call it. No newer implementation establishing the between-record inequalities was found in the inspected branches and worktrees. Sparse-state checks and thinning the same records do not establish those inequalities.

This audit uses the **discrete** recurrence (G.6) from the current paper, implemented in [analyze.py](../../../../experiments/expD34_readout_race/g3_audit/analyze.py). Its interpolated-input reconstruction reproduces all 174 archived durations and the published Table 5 summaries. That reconstruction establishes the baseline; the independent per-update replay supplies the missing evidence.

The original development, panel30, panel31, confirmation, and widths collections yield exactly 46 primary, six confirmation, and six wider trajectories. Effective-flow variants and width-177 runs are excluded because they are outside the paper's 58-run evaluation. The 23 distinct targets, original target arrays and normalization, midpoint grid, and archived initialization trajectories are preserved.

| Quantity | Definition or setting |
|---|---|
| Training | Original full-batch joint half-MSE GD; FP64; $\eta=0.002$ |
| Training measure | 2,048 midpoint samples on $[-1,1]$; original target scaling |
| Primary / confirmation | Width 705; reference spacing $h=2/512$ |
| Wider | Width 1,409; reference spacing $h=2/1024$ |
| $M_h$ | Sum of squared slopes, hidden biases, and readout weights; excludes output bias |
| $\chi_k$ | Original normalized neuron-energy moment, recorded as `Ck` |
| $R_n$ | Original full affine-tracking gradient component |
| $B_n$, $Q_n(B_n)$ | Discrete radius comparison (G.6), shared non-affine-output bound (G.5) |
| Restart | $B_0=\sqrt{M_h(\theta_{25000})}$; $E_0$ is the original training residual RMS |
| Normalized slope | $h\|\gamma_n\|/\sqrt W$, compared with $hB_n/\sqrt W$ |
| Relative error | Training residual RMS divided by target training RMS |
| Informative criteria | Slope ceiling $<1/4$ and relative error floor $>0.01$ |
| Duration | Last original checkpoint strictly before the first failed criterion, or 100,000 updates |

The three published gradient bounds and their common output bound are unchanged. Inputs at state $n$ advance the recurrence to $n+1$. Updates 25,000–124,999 are executed; state 125,000 is checked without an extra update. Error floors are compared with the **training** error on the original 2,048-point grid, not the archive's separate 8,192-point evaluation error.

## Replay validation and tolerance

[manifest.json](manifest.json) maps every case to its original metadata, checkpoint keys, source hashes, and recovered input file. [original_source.zip](original_source.zip) retains the numerical implementation. [replays/production](replays/production) contains 58 NPZ files with every state's diagnostics and 58 JSON execution records. The NPZ files also retain the replayed 30k, 80k, and final 125k parameter states.

Before relying on each replay, the uninstrumented original kernel is run from the archived 25k state to the archived 30k state. The instrumented version is compared with that kernel and the archived 30k and 80k states. Its 5,000-update result is bitwise identical to the original kernel in all 58 runs. The largest archived-parameter discrepancy is $8.33\times10^{-17}$ for the original-kernel check and $2.22\times10^{-16}$ for the instrumented checks. All saved-diagnostic comparisons pass. An independent NumPy calculation checks the five disputed diagnostics at each restart. [completed_replay_screen.json](completed_replay_screen.json) records these aggregate results; the per-run JSON files retain full precision.

[component_validation.json](component_validation.json) additionally checks the diagnostic formulas, unchanged GD update, all three scalar recurrences against the original formulas, duration indexing, and separation of raw rounding discrepancies from substantive violations. The small independent CPU replay is retained as supplementary evidence; the complete audit uses the 58 GPU replays.

A positive inequality discrepancy is substantive when it exceeds

$$
256\epsilon_{64}\max(1,|\mathrm{lhs}|,|\mathrm{rhs}|),\qquad \epsilon_{64}=2^{-52}.
$$

Raw signed discrepancies and run/update locations are retained. Parameter replay gates use absolute tolerance $10^{-12}$ plus relative tolerance $10^{-10}$; saved-diagnostic gates use absolute tolerance $10^{-12}$ plus relative tolerance $10^{-9}$. These establish numerical agreement at FP64 precision, not outward-rounded certificates of exact real-arithmetic inequalities.

## Diagnostic envelopes and residual cap

No diagnostic-envelope violation exceeds the declared tolerance in any run. The table lists the largest raw undershoot, actual minus interpolated, over the full interval. The moment extrema occur at saved checkpoints; the separate interior check below addresses the gap between them.

| Diagnostic | Largest raw undershoot | Run | Global update | Tolerance there |
|---|---:|---|---:|---:|
| $\chi_4$ | $1.3323\times10^{-15}$ | `primary_moment3_w705_s31` | 32,000 | $7.6020\times10^{-14}$ |
| $\chi_6$ | $1.7764\times10^{-14}$ | `primary_bump_left_w705_s31` | 121,500 | $5.7991\times10^{-13}$ |
| $\chi_{10}$ | $3.4106\times10^{-12}$ | `primary_bump_left_w705_s31` | 123,000 | $6.2223\times10^{-11}$ |
| $\chi_{14}$ | $6.1118\times10^{-10}$ | `primary_bump_left_w705_s31` | 123,000 | $9.0306\times10^{-9}$ |
| $\|R_n\|$ | $9.9942\times10^{-16}$ | `primary_moment9_w705_s30` | 43,360 | $5.6843\times10^{-14}$ |

Between saved checkpoints, the largest moment undershoots are $8.88\times10^{-16}$, $2.22\times10^{-15}$, $5.33\times10^{-15}$, and $1.42\times10^{-14}$. All occur in `wider_moment5_w1409_s31`, at updates 26,796, 25,201, 28,701, and 28,701, respectively. The tracking maximum is already an interior point. [independent_input_and_cap_screen.json](independent_input_and_cap_screen.json) retains exact values, inputs, and tolerances. Raw interpolation should not be described as an exact certified upper envelope.

The total-residual and fine-residual caps pass at every state. The largest total-residual ratio to $E_0$ is 1.0000000000000002, at the restart; the largest fine-residual ratio is 0.9999999999999919. The minimum coarse-Gram eigenvalue is 1.269607659508499, at the restart of `primary_localized_sine_w705_s30`, so the decomposition remains numerically invertible throughout.

## Scalar comparisons and manuscript implications

The checks below are evaluated separately at every state for each of the three gradient-bound choices. They use both the reconstructed interpolated-input recurrence and the recurrence recomputed from actual per-update inputs.

| Check | Interpolated-input violations | Actual-input violations |
|---|---:|---:|
| $\sqrt{M_h(\theta_n)}\le B_n$ | 0 | 0 |
| $\|q_H(\theta_n)\|_Z\le Q_n(B_n)$ | 0 | 0 |
| Measured normalized RMS slope $\le hB_n/\sqrt W$ | 0 | 0 |
| Relative training-error floor $\le$ measured relative training error | 0 | 0 |

The largest raw radius excess is $4.440892098500626\times10^{-16}$, at the restart of `primary_moment4_w705_s30`, below the rounding tolerance. The output, slope, and error-floor inequalities have no raw positive excess. The smallest observed margins are approximately $1.3171\times10^{-3}$, $5.4895\times10^{-5}$, and $1.4366\times10^{-3}$, respectively. [comparison_checks.csv](analysis/comparison_checks.csv) retains the per-run, per-model results, finite-comparison counts, and worst-case inputs.

Some comparisons become uninformative during the continuation, as reflected in the published durations. At the endpoint, 117 of the 174 run/model combinations have overflowed radius ceilings represented by $+\infty$, for both input methods. These are retained as vacuous upper bounds with zero error floors, not omitted trajectories or finite certificates. The audit checks every finite comparison and distinguishes loss of informativeness from a violated inequality.

**Table 1. Old-versus-verified Table 5. Durations count updates after the 25k restart using the original checkpoint convention; full coverage means all 100,000 updates.**

| Panel | Gradient bound | Old median | Verified median | Old full coverage | Verified full coverage |
|---|---|---:|---:|---:|---:|
| Primary | Generic | 16,500 | 16,500 | 0/46 | 0/46 |
| Primary | Affine-projected | 87,750 | 87,750 | 8/46 | 8/46 |
| Primary | Target-refined | 100,000 | 100,000 | 32/46 | 32/46 |
| Wider | Affine-projected | 100,000 | 100,000 | 6/6 | 6/6 |

The minimum primary target-refined duration is **79,000 updates under both calculations**. All 174 individual reported durations match the archive, not just these aggregates. Seventeen exact first-failed-criterion indices move later by one update with actual inputs; none crosses an original recording checkpoint, so none changes a reported duration. Those differences are retained in [independent_verification.json](analysis/independent_verification.json).

[table5_comparison.csv](analysis/table5_comparison.csv) includes every cohort and all three gradient bounds. In the confirmation cohort, the generic, affine-projected, and target-refined median durations remain 16,500, 86,250, and 100,000, with full coverage 0/6, 1/6, and 4/6. In the wider cohort, generic and target-refined medians remain 35,250 and 100,000, with full coverage 0/6 and 6/6. [durations.csv](analysis/durations.csv) contains every run/model result. Independent aggregation with Python's ordinary median confirms all 27 archived/interpolated/per-update group summaries.

No reported numerical conclusion needs to change. The smallest substantive manuscript correction is to replace the opening interpolation sentence of G.3 with the following, leaving the restart definitions, theorem, thresholds, tables, and interpretation intact:

```latex
We evaluate (G.6) at every update using the actual $\chi_k$ and
$\|R_n\|$, recovered by replaying the archived GD trajectories.
The replay audit verifies the residual cap, the radius and output
comparisons, and (G.7) at every iterate to float64 tolerance;
all durations in Table~5 are unchanged from the interpolated calculation.
```

There are no missing runs or nonfinite measured diagnostics. [summary.json](analysis/summary.json) gives the complete status; [diagnostic_envelopes.csv](analysis/diagnostic_envelopes.csv), [residual_and_gram_checks.csv](analysis/residual_and_gram_checks.csv), and [replay_checks.csv](analysis/replay_checks.csv) preserve the distinct verification layers. [checkpoint_curves.npz](analysis/checkpoint_curves.npz) stores the resulting curves at the original checkpoints for inspection; these saved curves were not used to estimate the every-update extrema.

## Execution and reproduction

Production app `ap-2q3b832UBjJkZuxZDkiST5` completed all six replay tasks on Modal H100 workers after the three-case pilot passed. The user approved a $20 cap. The conservative full-timeout reservation ledger totals $19.6316096, including both pilot reservations and a $2 allowance; this is a reservation, not an invoice. [modal_budget.json](modal_budget.json), [modal_pilot.json](modal_pilot.json), [modal_production.json](modal_production.json), and the corresponding logs preserve execution evidence. Replay used JAX 0.11.1 and NumPy 2.5.1. No Slurm replay ran: pending job 552 was cancelled after a nine-hour estimated queue wait. An initial Modal import failure was fixed before the successful pilot; its log is retained separately.

From the project root, the completed evidence can be reanalyzed without additional training or remote compute:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  experiments/expD34_readout_race/g3_audit/analyze.py \
  --root results/checkpoint_D_optimizers/expD34_readout_race/g3_every_update_audit \
  --replays results/checkpoint_D_optimizers/expD34_readout_race/g3_every_update_audit/replays/production
```

Preparation and the focused validation used these commands:

```bash
.venv/bin/python experiments/expD34_readout_race/g3_audit/prepare.py \
  --original /private/tmp/precision-mlps-gamma-budget \
  --output results/checkpoint_D_optimizers/expD34_readout_race/g3_every_update_audit
.venv/bin/python experiments/expD34_readout_race/g3_audit/verify.py \
  --source /private/tmp/precision-mlps-gamma-budget \
  --output results/checkpoint_D_optimizers/expD34_readout_race/g3_every_update_audit/component_validation.json
```

The completed launch commands were `.venv/bin/python -m modal run experiments/expD34_readout_race/g3_audit/launch_modal.py --phase pilot` and the same command with `--phase production`. They are recorded for provenance, not required for reanalysis. The launcher prevents repeated execution into the same evidence files and reserves costs before submitting work. The original source archive and recovered target arrays/checkpoints are retained locally and do not depend on the continued existence of the temporary original checkout.
