# Appendix G.3 every-update audit

The available implementation does not verify the interpolated diagnostic inputs between saved records. Reconstructing the discrete recurrence described in submission version (67) reproduces all entries of Table 5 and its minimum primary target-refined duration. Full every-update verification is not yet complete: all 58 original restart states were recovered, but the GPU replay is awaiting permission to use Modal after automatic approval review rejected that upload. No Modal replay has launched. Slurm job 552 was cancelled while pending; the scheduler estimated approximately nine hours before it could start.

A local CPU check replayed one primary degree-five trajectory over global updates 25,000–30,000. Its final parameters agree with the archived state within $2.09\times10^{-16}$ in maximum absolute error. In this limited interval, no diagnostic-envelope, radius, non-affine-output, slope, or error-floor discrepancy exceeds the stated arithmetic tolerance. This result does not establish the other trajectories or the remaining interval.

**Quantities and scope.**

| Quantity | Meaning |
|---|---|
| $M_h$ | Sum of squared slopes, hidden biases, and readout weights; excludes the output bias |
| $\chi_k$ | Normalized neuron-energy moment, recorded as `Ck` |
| $R$ | Full affine-tracking gradient component, recorded as `tracking_norm` |
| $B_n$ | Discrete radius comparison from equation (G.6) |
| $Q_n(B_n)$ | Shared non-affine-output upper bound from equation (G.5) |
| Duration | Last original checkpoint strictly before the first failed informative-bound criterion, or 100,000 updates |
| Full audit scope | 58 GD trajectories; states 25,000 through 125,000 and updates 25,000 through 124,999 |

## Source recovery and current verification gap

The inspected `paper/population-acquisition` branch still points to `4c8cc5a0b201e80d6aff9aa2579a707f3a2ac2a7`. The available numerical kernels in the gamma-budget checkout match the original execution hashes. Their exact source is retained in [original_source.zip](original_source.zip); [manifest.json](manifest.json) records the original absolute locations, hashes, case indices, target definitions through source references, and restart keys.

In `population_window_run.py`, line 76 records diagnostics every 100 updates through offset 10,000 and every 500 thereafter. Lines 89–104 evaluate diagnostics only at those offsets and retain sparse parameter states. Offset 5,000 corresponds to global update 25,000, so `case{i}_gd_5000` is the required restart. The original data collections are development, panel30, panel31, confirmation, and widths. Selecting native GD with learning rate 0.002 and width at least 705 gives precisely 46 primary, six confirmation, and six wider trajectories.

In the available `population_concentration_analysis.py`, lines 70–74 linearly interpolate the structural fields without an error allowance. Line 87 interpolates tracking in the same way. Lines 82 and 94 still implement the archived continuous-time comparisons. A discrete helper exists in `population_concentration.py:89`, but the archived analysis does not call it. No subsequent implementation or supporting data establishing interval upper envelopes was found in the inspected branches and worktrees. The sparse-state checks and diagnostic thinning do not supply the missing between-record inequalities.

For this audit, [analyze.py](../../../../experiments/expD34_readout_race/g3_audit/analyze.py) implements the discrete recurrence in the current paper directly, with the three published gradient-bound choices and their common output bound. The restart values, target arrays and normalization, reference spacing, learning rate, thresholds, and duration convention are preserved. The optional fourth polynomial-shape comparison and continuous-time formulas are excluded.

## Reproduced Table 5; verification still pending

**Table 1. Published and reconstructed discrete-interpolation summaries. These are reproducibility results, not verified-input results.**

| Panel | Comparison | Published median | Reconstructed median | Published full coverage | Reconstructed full coverage |
|---|---|---:|---:|---:|---:|
| Primary | Generic | 16,500 | 16,500 | 0/46 | 0/46 |
| Primary | Affine-projected | 87,750 | 87,750 | 8/46 | 8/46 |
| Primary | Target-refined | 100,000 | 100,000 | 32/46 | 32/46 |
| Wider | Affine-projected | 100,000 | 100,000 | 6/6 | 6/6 |

The minimum primary target-refined duration remains 79,000 updates. Full precision and all three cohorts appear in [interpolated_durations.csv](interpolated_durations.csv) and [interpolated_summary.json](interpolated_summary.json). No verified-input replacement for these table entries is claimed yet.

## Completed replay and component checks

[component_validation.json](component_validation.json) records independent NumPy diagnostic checks, instrumented-versus-original updates, all three scalar recurrences compared with the original bound formulas, and endpoint/duration indexing tests. The original update and the instrumented update agree exactly in the small component test.

[cpu_replay_probe.json](cpu_replay_probe.json) records an original-kernel replay from 25k to the archived 30k state for `primary_moment5_w705_s30`. [cpu_partial_audit.json](cpu_partial_audit.json) and [cpu_partial_audit.npz](cpu_partial_audit.npz) retain every-state diagnostics for the corresponding 5,000-update instrumented replay and the separate inequality checks. The maximum parameter discrepancy is $2.0816681711721685\times10^{-16}$ in both replays. The component and replay checks use the original half-MSE joint GD, not a reconstructed optimizer.

For arithmetic inequality checks, a discrepancy is marked substantive if it exceeds $256\epsilon_{64}\max(1,|\mathrm{lhs}|,|\mathrm{rhs}|)$, with $\epsilon_{64}=2^{-52}$. Raw signed discrepancies and their indices remain recorded. Parameter replay gates use absolute tolerance $10^{-12}$ plus relative tolerance $10^{-10}$; saved diagnostic checks use absolute tolerance $10^{-12}$ plus relative tolerance $10^{-9}$. These are numerical reproducibility and rounding assessments, not outward-rounded certificates.

In the completed degree-five subinterval, the largest raw moment-input undershoots are $1.33\times10^{-15}$, $2.66\times10^{-15}$, $1.95\times10^{-14}$, and $1.71\times10^{-13}$ for $\chi_4,\chi_6,\chi_{10},\chi_{14}$, respectively. The largest raw tracking undershoot is $3.12\times10^{-16}$ at global update 29,462. All are below the specified scale-dependent tolerance. All three interpolated and actual-input comparisons pass the radius, non-affine-output, slope, and training-error checks on this subinterval. No extrapolation to the rest of the study follows.

The total-residual and fine-residual caps also pass at all 5,001 states in that subinterval. The minimum coarse-Gram eigenvalue is 1.350436446728238, so the required invertibility is resolved there.

## Remaining execution and manuscript implications

The original artifacts are available; no missing target or checkpoint prevents the audit. The outstanding work is execution: replay all 58 original intervals, confirm the later archived parameters and saved diagnostics, check the residual cap and coarse-Gram invertibility at every state, then recompute comparisons using actual per-update inputs. [replay.py](../../../../experiments/expD34_readout_race/g3_audit/replay.py) and the analysis code implement those separate checks. The planned workload is 5.8 million updates, with no new initialization or extension beyond global update 125,000.

Until that work completes, the strongest supported manuscript clarification is that Table 5 uses interpolated structural diagnostics whose between-record upper-envelope property has not been verified. The existing evidence does not establish a failure of the final slope ceilings or error floors. An old-versus-verified Table 5 comparison, a full-interval violation count, and a conclusion about whether the numerical claims change remain unperformed.

## Reproduction

Run these commands from the project root. The original source checkout is identified explicitly because it contains the archived numerical implementation absent from the active checkout's experiment directory.

```bash
.venv/bin/python experiments/expD34_readout_race/g3_audit/prepare.py \
  --original /private/tmp/precision-mlps-gamma-budget \
  --output results/checkpoint_D_optimizers/expD34_readout_race/g3_every_update_audit
.venv/bin/python experiments/expD34_readout_race/g3_audit/verify.py \
  --source /private/tmp/precision-mlps-gamma-budget \
  --output results/checkpoint_D_optimizers/expD34_readout_race/g3_every_update_audit/component_validation.json
.venv/bin/python experiments/expD34_readout_race/g3_audit/analyze.py \
  --root results/checkpoint_D_optimizers/expD34_readout_race/g3_every_update_audit \
  --baseline-only
```

The prepared Modal launcher targets app and volume `g3-every-update-audit`, with at most four H100 workers and a $20 reservation cap. Its first phase checks three 5k replays, and production is gated on their success. The launch was rejected before uploading or execution. The existing Slurm staging directory is `/data/home/jhu/precision-mlps-g3-audit`; it retains the recovered inputs and code. No Slurm replay ran.
