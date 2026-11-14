# Appendix G.4 rebuttal tables

These tables use the completed 32-function, one-paired-seed study: 288 unique trajectories, with 32 functions in each learning-rate and initialization group. The network width is 196, with 1,024 training points and full-batch FP64 tanh GD. Backend-validation duplicates are excluded.

Displayed values are rounded: six decimal places for the minimum decrease coefficient, two for allowances, and three for RMS slopes and ceilings. The CSV exports retain full available FP64 precision. Every median is the ordinary median of 32 per-trajectory values, averaging the two middle values.

**Table R1. Quantities entering the theorem over the 30k–400k interval. The minimum decrease coefficient covers every executed update from 30,000 through 399,999 in the group. Each trajectory's allowance is first maximized over that interval; the median and maximum then aggregate those 32 allowances.**

| Learning rate | Initialization | Minimum $c_n$ | Median $K_{\mathrm{obs}}$ | Maximum $K_{\mathrm{obs}}$ |
|---|---|---:|---:|---:|
| $10^{-2}$ | Default (1×) | 0.999935 | 806.22 | 11331.82 |
| $10^{-2}$ | 2× | 0.999963 | 879.85 | 2559.84 |
| $10^{-2}$ | 4× | 0.999971 | 804.92 | 2224.49 |
| $10^{-3}$ | Default (1×) | 0.999950 | 210.21 | 5177.88 |
| $10^{-3}$ | 2× | 0.999981 | 280.30 | 1496.93 |
| $10^{-3}$ | 4× | 0.999958 | 317.15 | 976.98 |
| $10^{-4}$ | Default (1×) | 0.999994 | 58.56 | 1127.13 |
| $10^{-4}$ | 2× | 0.999975 | 66.76 | 209.48 |
| $10^{-4}$ | 4× | 0.999972 | 61.25 | 314.32 |

**Table R2. Measured RMS slopes and loss-budget ceilings for the same 30k–400k interval. Measured slopes are RMS across neurons at the state after 400,000 completed updates. Each ceiling uses that trajectory's 30k reference state and observed allowance before aggregation across the 32 functions.**

| Learning rate | Initialization | Median measured RMS slope | Median RMS ceiling | Maximum RMS ceiling |
|---|---|---:|---:|---:|
| $10^{-2}$ | Default (1×) | 0.873 | 2.716 | 14.128 |
| $10^{-2}$ | 2× | 1.374 | 2.996 | 6.919 |
| $10^{-2}$ | 4× | 2.355 | 3.034 | 6.014 |
| $10^{-3}$ | Default (1×) | 0.644 | 1.626 | 9.572 |
| $10^{-3}$ | 2× | 1.160 | 1.915 | 4.772 |
| $10^{-3}$ | 4× | 2.246 | 2.624 | 4.865 |
| $10^{-4}$ | Default (1×) | 0.569 | 1.127 | 4.789 |
| $10^{-4}$ | 2× | 1.119 | 1.474 | 2.322 |
| $10^{-4}$ | 4× | 2.228 | 2.301 | 3.016 |

All nine groups contain exactly 32 unique trajectories. The saved block extrema cover all 106,560,000 updates in the evaluation intervals. Every run satisfies sufficient decrease throughout its prefix; the global minimum coefficient is 0.9999351019803431. There are no missing, nonfinite, stationary, unresolved, failed-decrease, or failed-audit cases. All 288 per-run ceilings are below the QUILL RMS-slope reference of 18.375.

The reported medians and maximum ceilings agree with the current figure endpoints to FP64 rounding precision. The minimum decrease coefficients agree exactly with Figure 2's source summaries, and maximum allowances agree exactly with the retained every-update maximum envelopes. Recorded per-run ceilings were independently recomputed from the specified formula; the maximum absolute difference is $1.77636\times10^{-15}$. No values were adjusted.

Exports: [Table R1 CSV](table_R1.csv), [Table R2 CSV](table_R2.csv), [all 288 trajectories](per_trajectory.csv), and [verification details and absolute source paths](verification.json).

The extractor reuses the existing figure-analysis checkpoint audits in [analyze.py](../../../../../experiments/expD34_readout_race/gd_rms_budget/analyze.py). Its sources are the immutable 30k and 400k checkpoints in [runs](../runs/), [the scientific manifest](../manifest.json), [current median and maximum-ceiling figure data](../group_quantiles.npz), [every-update maximum envelopes](../group_curves.npz), and [group summaries](../summary.json). The per-trajectory CSV retains the recorded FP64 ceiling after the independent formula check; it does not construct a ceiling from group-level medians.

Run the [extraction script](../../../../../experiments/expD34_readout_race/gd_rms_budget/rebuttal_tables.py) from the repository root:

```bash
JAX_ENABLE_X64=true .venv/bin/python -m experiments.expD34_readout_race.gd_rms_budget.rebuttal_tables results/checkpoint_D_optimizers/expD34_readout_race/g4_gd_rms_seed0
```

The script reads completed results and writes CSV/JSON evidence only. No additional training or figure regeneration is performed. These Markdown tables are authored directly and checked against the CSV exports.
