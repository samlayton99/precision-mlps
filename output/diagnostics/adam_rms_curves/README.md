# Adam RMS-slope growth and training error

The recovered Adam trajectories show substantial slope acquisition. The largest endpoint RMS slope in this slice is 10.3764, or 56.47% of the QUILL construction reference, 18.375. Within most individual Adam trajectories, larger RMS slopes accompany lower training error. Across different targets at 200k, the association has the opposite sign: larger RMS slopes correlate with higher remaining error. These descriptive comparisons do not isolate a causal effect of slope growth.

**Glossary. Every slope statistic is computed across neurons within one network.**

| Quantity | Definition |
|---|---|
| $s_n$ | RMS slope, $\sqrt{196^{-1}\sum_j\gamma_{j,n}^2}$ |
| $L_n$ | Half mean-squared training error |
| L2RE | Training relative $L^2$ error, $\lVert q-y\rVert_2/\lVert y\rVert_2$ |
| $\rho$ | Spearman rank correlation; negative values mean larger slopes accompany lower error |
| QUILL reference | Construction RMS slope 18.375, not a proved necessary scale for every accurate network |

## Cohort and measurement

This analysis uses all 32 target functions in the earlier campaign's width-196, default-initialization, seed-0 slice, at learning rates $10^{-4}$ and $10^{-3}$. There are 64 matched GD/Adam pairs, hence 128 trajectories. Each completed 200k full-batch FP64 updates on the original 1,024-point training grid. It is a subset of the earlier 3,456-run Adam campaign; it is not an Adam counterpart to the newer 400k G.4 study.

The saved histories record actual states every 1,000 updates. The endpoint comparison uses the state after 200k updates. Temporal correlations use the 171 saved states at 30k, 31k, ..., 200k. No interpolation or smoothing enters the statistics. The figures connect saved states with straight segments and include the initial state. They do not resolve fluctuations between records.

Targets have unit discrete training RMS, up to FP64 rounding. Consequently $\mathrm{L2RE}=\sqrt{2L}$ and $\mathrm{MSE}=2L=\mathrm{L2RE}^2$ to that accuracy. The calculation divides by each target's measured training RMS. Spearman correlations with MSE and L2RE agree because their ordering is the same. These are training errors, with no held-out accuracy claim.

## The construction reference

<figure>
  <img src="adam_vs_gd_rms_curves_with_quill.png" alt="Paired GD and Adam RMS-slope trajectories with the QUILL reference at 18.375" style="max-width: 100%;">
  <figcaption>Figure 1. All 32 targets at each learning rate. Thin curves show individual networks, thick curves show medians across functions, and the dashed gray line shows the matched QUILL construction reference. The former zoomed overview is retained separately. The reference is above every recorded RMS value in this slice; this observation is not a future Adam ceiling.</figcaption>
</figure>

The narrow-Gaussian run at $\eta=10^{-4}$ grows from RMS 0.555184 at initialization to 10.376390 at 200k. This is substantial growth even though it remains below the reference. Its continued growth through the endpoint also prevents treating the displayed horizon as proof of an eventual plateau.

## Correlations answer different questions

**Table 1. Rank correlations in the complete displayed slice. Each row includes 32 trajectories. The temporal column is the median of 32 separately calculated within-run correlations, not a correlation obtained by pooling all times and functions. Displayed values are rounded.**

| Optimizer | Learning rate | Across-target $\rho$ at 200k | Median within-run $\rho$, 30k–200k | Runs with negative within-run $\rho$ |
|---|---|---:|---:|---:|
| GD | $10^{-4}$ | -0.617 | -1.000 | 29/32 |
| GD | $10^{-3}$ | -0.376 | -1.000 | 29/32 |
| Adam | $10^{-4}$ | +0.551 | -0.999995 | 31/32 |
| Adam | $10^{-3}$ | +0.472 | -0.805 | 28/32 |

For Adam, increasing slopes and decreasing error usually accompany one another along a trajectory. These trends share the training clock, so a strong temporal correlation alone does not demonstrate causation. At a fixed endpoint across targets, more slope does not imply lower error. Differences in target difficulty and in the learned feature configuration can affect both quantities; this analysis does not identify their separate contributions.

<figure>
  <img src="slope_error_scatter.png" alt="Endpoint RMS slope versus training relative L2 error for every target under GD and Adam" style="max-width: 100%;">
  <figcaption>Figure 2. Each point is one network at 200k; colors distinguish optimizers and panels distinguish learning rates. Errors use a logarithmic axis. The narrow Gaussian and runge400 are labeled because they are the two largest Adam endpoint slopes at learning rate 1e-4. Correlations in Table 1 are computed separately by optimizer and learning rate, not from the pooled cloud.</figcaption>
</figure>

In all 64 matched optimizer comparisons, Adam has both a larger endpoint RMS slope and lower endpoint training error than GD. The median GD/Adam L2RE ratio is 49.84 at $10^{-4}$ and 65.59 at $10^{-3}$. Changing optimizer changes all parameter dynamics, so this paired association also does not isolate the effect of slope growth.

## Interpreting the prolonged-growth “wave”

We also compare each 1,000-update RMS increment with the reduction in log L2RE over the same interval. The median within-run rank correlation is +0.786 for Adam at $10^{-4}$ and +0.161 at $10^{-3}$; 30/32 and 31/32 runs, respectively, have positive correlations. Faster slope growth often accompanies faster relative error reduction in these records, especially at the smaller learning rate. These increments remain temporally dependent, and these exploratory statistics are not significance tests or a mechanism identification.

Tapering RMS growth does not imply that fitting has ended. For the ordinary Runge target at $10^{-4}$, RMS changes only from 2.324919 to 2.359102 between 100k and 200k, a 1.47% increase. Over the same interval, L2RE falls from 0.00147341 to 0.000506106, a factor of 2.91. Readout weights, biases, and the distribution of individual slopes can continue changing while their aggregate RMS changes little.

Larger RMS is not sufficient to rank two fits even for the same target. At 200k, the narrow Gaussian gives:

**Table 2. Two Adam fits of the same narrow Gaussian, with the same initialization and training budget. These are measured endpoint values, not bounds.**

| Learning rate | RMS slope | Training L2RE |
|---|---:|---:|
| $10^{-4}$ | 10.376390 | 0.10670533 |
| $10^{-3}$ | 7.418201 | 0.00446372 |

<figure>
  <img src="adam_slope_error_examples.png" alt="Adam slope and error histories for the narrow Gaussian and two Runge targets, showing continued error improvement after slope growth tapers" style="max-width: 100%;">
  <figcaption>Figure 3. RMS slope above and training L2RE below for three illustrative targets. The examples were chosen after inspection: the two largest endpoint slopes at learning rate 1e-4, plus the ordinary Runge target to illustrate late error improvement with little RMS growth. Colors identify learning rates. The faint guide marks 30k, and all statistics retain the complete 32-target groups. At learning rate 1e-3, visible error spikes coexist with very smooth RMS trajectories.</figcaption>
</figure>

The “wave” analogy describes periods of sustained slope acquisition. The evidence supports coupling between slope acquisition and fitting in many trajectories, while showing that the duration of RMS growth alone does not determine final error or when useful optimization stops.

## Evidence and reproduction

No training was launched. The original manifests and 200k checkpoints were recovered from Modal Volume `gamma-loss-budget`, under `gamma-20261113/{gd,adam}/W196_s0`. [downloads.json](downloads.json) records the exact checkpoint paths and hashes. The archived execution/analysis source is preserved at revision `c35ec6e44c5b1b39191dbdb4c8ed9c38bb4943a9`.

All 128 endpoint RMS values agree with direct recomputation from saved parameter tensors. Their comparison with the archived population CSV has maximum absolute discrepancy $1.78\times10^{-15}$. An independent NumPy forward evaluation on every endpoint reproduces the saved half-MSE with maximum relative discrepancy $2.04\times10^{-13}$. The analysis retains all 25,728 state records, with zero missing, nonfinite, or undefined-correlation cases.

Full precision is retained in [state histories](rms_histories.csv), [per-run metrics](slope_error_per_run.csv), [group correlations](slope_error_correlations.csv), [matched optimizer pairs](slope_error_pairs.csv), and [the structured summary](slope_error_summary.json). [curve_summary.json](curve_summary.json) records the numerical loss checks. Original RMS checks are in [verification.json](verification.json).

From the repository root, reproduce the extraction/figures and correlation analysis with:

```bash
MPLCONFIGDIR=/private/tmp/quill-adam-mpl .venv/bin/python experiments/expD34_readout_race/plot_adam_rms_history.py output/diagnostics/adam_rms_curves
MPLCONFIGDIR=/private/tmp/quill-adam-mpl .venv/bin/python experiments/expD34_readout_race/analyze_adam_slope_error.py output/diagnostics/adam_rms_curves
```

The sources are [the history plotter](../../../experiments/expD34_readout_race/plot_adam_rms_history.py) and [the correlation analysis](../../../experiments/expD34_readout_race/analyze_adam_slope_error.py). The conclusions are restricted to this paired seed, initialization, width, target set, learning rates, and finite horizon. No p-values are reported, and the 171 temporal samples per run are not treated as independent experimental replicates.
