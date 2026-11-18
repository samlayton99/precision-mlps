# Appendix G.4: GD RMS-slope budget study

All 288 intended runs completed 400,000 updates. Every run satisfies the sufficient-decrease premise throughout the common 30k–400k analysis window, and every resulting RMS-slope ceiling lies below the QUILL construction reference of 18.375. At 400k, group median ceilings range from 6.1% to 16.5% of that reference; the largest individual ceiling is 76.9%. The largest measured network RMS slope is 3.30045, or 17.96% of the reference.

These are conditional bounds on the measured finite trajectories, using one paired initialization seed. Some slopes grow during training. The evidence establishes an informative RMS ceiling over these trajectories; it does not establish that slopes never grow, robustness over seeds, or behavior beyond the measured horizon.

The [G.4 tutorial](tutorial.md) explains the diagnostics, telescoping proof, a worked numerical example, the scope of the completed evidence, and the remaining obstacle for Adam.

**Glossary. Per-network quantities are evaluated before aggregation across functions.**

| Quantity | Meaning |
|---|---|
| $s_n$ | RMS of the 196 slopes **within one network**, $\sqrt{\sum_j\gamma_{j,n}^2/196}$ |
| $K_{\mathrm{obs}}(T)$ | Largest gradient-direction allowance over updates $30000,\ldots,T-1$ of one run |
| $c_{\min}(T)$ | Smallest sufficient-decrease coefficient over the same nonzero-gradient updates |
| $B_T$ | RMS ceiling computed from that run's own 30k state and $K_{\mathrm{obs}}(T)$ |
| $D_T$ | Signed slack of the refined squared-slope inequality |
| QUILL reference | Construction RMS slope 18.375 |

## Results for the paper

Suggested empirical paragraph for G.4:

> We evaluated the GD slope budget on all 32 benchmark functions, using three learning rates, three initialization scales, and one paired initialization seed. All 288 runs completed 400,000 full-batch FP64 updates. Starting from the common 30,000-update reference state, we measured the gradient-direction allowance and sufficient-decrease coefficient at every update and audited the refined slope inequality. Every observed prefix satisfied the required decrease condition, and no substantive arithmetic-audit violations occurred. At both evaluation horizons, every applicable RMS-slope ceiling remained below the QUILL construction reference. At 400,000 updates, median ceilings within the learning-rate and initialization groups were 6.1–16.5% of that reference, while the largest individual ceiling was 76.9%. The largest observed network RMS slope was 18.0% of the construction reference. Thus the measured loss budget yields informative finite-trajectory bounds across this benchmark and these initialization scales.

The numerical comparisons below should accompany this paragraph. The allowances are measured from the same prefixes being bounded, so the experiment validates a conditional theorem along observed trajectories rather than predicting future training from initialization alone.

## Quantities and protocol

The study tests whether measured allowances and loss budgets yield applicable RMS ceilings below the construction reference across the specified initialization scales. A failed decrease premise makes that run's formula inapplicable; an applicable ceiling at or above the reference would fail this quantitative comparison. All configurations are retained, with no selection by their outcomes. These are training-trajectory measurements. No held-out generalization claim or model selection is involved; the validation runs below check numerical correctness.

The model is $q_\theta(x)=a_0+\sum_{j=1}^{196}a_j\tanh(\gamma_jx+b_j)$, with loss $L=\tfrac12\operatorname{mean}(q-y)^2$. All parameter blocks use the same constant learning rate, with zero momentum and weight decay, no clipping, and no schedule. The 1,024 training points are the original midpoint grid on $[-1,1]$; targets have unit training RMS. All 32 registered targets, parameters, domains, and normalization conventions were preserved. The polynomial target basis retains its original 2,048-point construction grid.

There are $32\times3\times3=288$ unique scientific runs, at learning rates $10^{-4},10^{-3},10^{-2}$ and initialization scales $1,2,4$. One native FP64 PyTorch-default network was generated once. Its exact tensors were cloned across functions and learning rates. Only its first-layer weights and biases were multiplied by the initialization scale; both readout tensors were preserved. Those scaled parameter values were trained directly.

Training uses JAX FP64 gradients of each run's own half-MSE, mapped independently across batches of 16. There is no average over the run dimension. Literal independent PyTorch comparisons verify the loss, each gradient block, update, RMS slope, $k_n$, and $c_n$.

At every actual update, before mutating the parameters, the implementation computes

$$
G_n=\|\nabla L_n\|_2^2,\qquad E_n=\sqrt{2L_n},\qquad
k_n=\frac{E_n[-\langle\gamma_n,g_{\gamma,n}\rangle]_+}{G_n}.
$$

The inner product is summed with its sign before taking its positive part. The full gradient norm includes slopes, hidden biases, readout weights, and output bias. After the update, the next residual supplies the cancellation-resistant diagnostic

$$
\Delta L_n=\tfrac12\operatorname{mean}[(r_n-r_{n+1})(r_n+r_{n+1})],\qquad
c_n=\frac{\Delta L_n}{\eta G_n}.
$$

No epsilon is added to either denominator. Raw diagnostics are retained. A valid prefix requires $c_n\geq\tfrac12$ at every nonzero-gradient step, with failures retained permanently. An exactly zero gradient is handled as stationary, with $k_n=0$ and undefined $c_n$; a nonzero update lost to rounding is separately recorded as unresolved. Neither case occurred in the scientific analysis prefixes.

The budget origin is the state after exactly 30,000 updates, with fixed $A_0,L_0,E_0,s_0$. After each completed update, including the current $k_n$ in $K_{\mathrm{obs}}$, the runner evaluates

$$
B_{n+1}=\sqrt{s_0^2+\frac{4K_{\mathrm{obs}}(n+1)E_0+\eta E_0^2}{196}}
$$

and audits

$$
D_{n+1}=A_0+4K_{\mathrm{obs}}(n+1)(E_0-E_{n+1})
       +2\eta(L_0-L_{n+1})-A_{n+1}\geq0,
\qquad s_{n+1}\leq B_{n+1}.
$$

For completeness, the one-step argument is $A_{n+1}-A_n\leq2\eta K G_n/E_n+\eta^2G_n$. Sufficient decrease gives $\eta G_n/E_n\leq2(E_n-E_{n+1})$ and $\eta^2G_n\leq2\eta(L_n-L_{n+1})$. Summation, with the prefix maximum replacing each $k_n$, gives the refined inequality above. Stationary zero-loss states need no division by $E_n$.

The 200k snapshot uses exactly updates 30000–199999 and retains its own $K_{\mathrm{obs}}$. The 400k snapshot uses 30000–399999. The terminal residual is evaluated to close the last update; a gradient at the endpoint does not contribute to the prefix maximum.

## Figures

<figure>
  <img src="figures/figure1_rms_slope_budget.png" alt="Median running gradient-direction allowances and median per-network RMS slopes, with ceiling bands extending from the median to the maximum across functions; every maximum ceiling remains below the QUILL reference" style="max-width: 100%;">
  <figcaption>Figure 1. Columns show initialization scales 1, 2, and 4. Main curves show medians across the 32 functions at one learning rate and initialization scale. The upper row summarizes each run's largest gradient-direction allowance observed so far. The lower row shows the median current per-network RMS slope (solid), the median applicable per-run RMS ceiling (dashed), and the QUILL construction RMS reference (gray). Shading is used only for the median-to-maximum ceiling range, with thin upper boundaries marking the maximum. RMS slopes, temporal allowance maxima, and ceilings are calculated separately for each network before aggregation. All 32 functions remain eligible in every group throughout the plotted window, and every maximum ceiling remains below the reference. The faint vertical guide marks 200k updates. One paired initialization seed is shared across all configurations; the shaded ranges describe variation across functions, not uncertainty across seeds.</figcaption>
</figure>

Exports: [vector PDF](figures/figure1_rms_slope_budget.pdf), [SVG](figures/figure1_rms_slope_budget.svg), [600-dpi PNG](figures/figure1_rms_slope_budget.png).

<figure>
  <img src="figures/figure2_loss_decrease.png" alt="Cumulative minimum loss-decrease coefficients at 200k and 400k are near one, above the required one-half threshold, for every group" style="max-width: 100%;">
  <figcaption>Figure 2. Minimum loss-decrease coefficient across all 32 functions and every update after the 30k origin, grouped by learning rate and initialization scale. Hollow markers show the 200k prefix and filled markers the 400k prefix. Every group exceeds the requirement of 0.5. The two horizons' minima are equal at the displayed precision because their controlling minima already occur before 200k. No failed-condition values are excluded.</figcaption>
</figure>

Exports: [vector PDF](figures/figure2_loss_decrease.pdf), [SVG](figures/figure2_loss_decrease.svg), [600-dpi PNG](figures/figure2_loss_decrease.png).

Both figures use measured artifacts exclusively. Figure 1 uses per-run scalar histories stored every 500 updates, including the exact 30k, 200k, and 400k states. Its per-run temporal maxima and validity flags incorporate every actual update, including updates between plotting records. Quantiles pool all 32 individual runs across both compute backends; neither backend medians nor separately aggregated allowance and residual factors are substituted for per-run values. The original every-update group maxima remain in the evidence artifacts, and maxima at both horizons remain in the tables below. Figure 2 retains the minimum decrease coefficient over every function and update to audit the theorem premise. Both figures are laid out for the draft's approximately 5.5-inch text width, with ticks and legends approximately 8 pt at that placement size and 600-dpi PNG exports. PDFs were rendered with Poppler and inspected at paper width for clipping, tick-label overlap, legend legibility, and separation of hollow and filled markers.

## Grouped endpoint tables

Within each row, slope statistics are calculated across 32 per-network RMS values. Ceiling statistics use the 32 applicable per-run ceilings. Percentages divide by 18.375. The applicability and below-reference columns are counts out of 32. Every group has 32 completed runs, zero nonfinite or incomplete runs, zero failed-decrease runs, and zero unresolved or failed-audit runs. Full precision, losses, allowances, event indices, and update counts are in [summary_tables.csv](summary_tables.csv) and [per_run_metrics.csv](per_run_metrics.csv).

### After 200,000 updates

**Table 1. Function-level aggregates at 200k with the common 30k budget origin. All groups have applicable ceilings below the construction reference.**

| Learning rate | Init scale | RMS slope: mean / median / max | Ceiling: median / max | Ceiling %: median / max | Minimum $c_n$ | Applicable | Below QUILL |
|---|---:|---|---|---|---:|---:|---:|
| $10^{-4}$ | 1 | 0.562 / 0.560 / 0.574 | 0.979 / 1.825 | 5.33 / 9.93 | 0.999994 | 32 | 32 |
| $10^{-4}$ | 2 | 1.116 / 1.115 / 1.129 | 1.388 / 2.030 | 7.55 / 11.05 | 0.999975 | 32 | 32 |
| $10^{-4}$ | 4 | 2.225 / 2.223 / 2.235 | 2.276 / 2.611 | 12.39 / 14.21 | 0.999972 | 32 | 32 |
| $10^{-3}$ | 1 | 0.621 / 0.601 / 0.737 | 1.402 / 4.956 | 7.63 / 26.97 | 0.999950 | 32 | 32 |
| $10^{-3}$ | 2 | 1.164 / 1.140 / 1.300 | 1.870 / 4.249 | 10.18 / 23.13 | 0.999981 | 32 | 32 |
| $10^{-3}$ | 4 | 2.254 / 2.239 / 2.318 | 2.439 / 4.375 | 13.28 / 23.81 | 0.999958 | 32 | 32 |
| $10^{-2}$ | 1 | 0.859 / 0.826 / 1.470 | 2.148 / 14.128 | 11.69 / 76.89 | 0.999935 | 32 | 32 |
| $10^{-2}$ | 2 | 1.402 / 1.329 / 1.886 | 2.467 / 5.065 | 13.43 / 27.56 | 0.999963 | 32 | 32 |
| $10^{-2}$ | 4 | 2.419 / 2.302 / 2.850 | 2.933 / 5.571 | 15.96 / 30.32 | 0.999971 | 32 | 32 |

### After 400,000 updates

**Table 2. Function-level aggregates at 400k with the same 30k budget origin. All 288 configurations remain complete and applicable.**

| Learning rate | Init scale | RMS slope: mean / median / max | Ceiling: median / max | Ceiling %: median / max | Minimum $c_n$ | Applicable | Below QUILL |
|---|---:|---|---|---|---:|---:|---:|
| $10^{-4}$ | 1 | 0.569 / 0.569 / 0.629 | 1.127 / 4.789 | 6.13 / 26.07 | 0.999994 | 32 | 32 |
| $10^{-4}$ | 2 | 1.122 / 1.119 / 1.160 | 1.474 / 2.322 | 8.02 / 12.63 | 0.999975 | 32 | 32 |
| $10^{-4}$ | 4 | 2.228 / 2.228 / 2.243 | 2.301 / 3.016 | 12.52 / 16.42 | 0.999972 | 32 | 32 |
| $10^{-3}$ | 1 | 0.677 / 0.644 / 0.884 | 1.626 / 9.572 | 8.85 / 52.09 | 0.999950 | 32 | 32 |
| $10^{-3}$ | 2 | 1.196 / 1.160 / 1.341 | 1.915 / 4.772 | 10.42 / 25.97 | 0.999981 | 32 | 32 |
| $10^{-3}$ | 4 | 2.280 / 2.246 / 2.381 | 2.624 / 4.865 | 14.28 / 26.47 | 0.999958 | 32 | 32 |
| $10^{-2}$ | 1 | 0.982 / 0.873 / 2.342 | 2.716 / 14.128 | 14.78 / 76.89 | 0.999935 | 32 | 32 |
| $10^{-2}$ | 2 | 1.530 / 1.374 / 2.599 | 2.996 / 6.919 | 16.30 / 37.66 | 0.999963 | 32 | 32 |
| $10^{-2}$ | 4 | 2.508 / 2.355 / 3.300 | 3.034 / 6.014 | 16.51 / 32.73 | 0.999971 | 32 | 32 |

The largest ceiling, 14.127922, belongs to `blend_m010` at learning rate $10^{-2}$ and default initialization, at both horizons. The largest measured RMS slope at 400k, 3.300450, belongs to `gauss_narrow` at learning rate $10^{-2}$ and initialization scale 4. The largest allowance is 11,331.8193. The historical allowance threshold of 1,000 is not a success criterion: each run's measured allowance enters its own quantitative ceiling.

## Verification and outcome accounting

**Table 3. Complete cohort accounting at both horizons, including every update in each analysis prefix.**

| Horizon | Completed | Applicable | Applicable ceiling below reference | Nonfinite / incomplete / failed decrease / unresolved | Audited updates |
|---|---:|---:|---:|---|---:|
| 200k | 288 | 288 | 288 | 0 / 0 / 0 / 0 | 48,960,000 |
| 400k | 288 | 288 | 288 | 0 / 0 / 0 / 0 | 106,560,000 |

The 200k audit is a prefix of the 400k audit; the counts should not be added. The global minimum decrease coefficient is 0.9999351019803431. The smallest raw refined slack is $6.00750\times10^{-10}$ and the smallest scale-normalized slack is $3.39556\times10^{-12}$. The smallest ceiling-minus-RMS gap is $1.44507\times10^{-9}$. All are positive. There are zero stationary updates and zero arithmetic-audit failures in the analysis prefixes.

The arithmetic audit uses $128\epsilon_{64}$ times the sum-of-absolute-terms scale (at least one) to classify rounding-level discrepancies. It retains raw and normalized slack minima and associated inputs. This tolerance never changes $k_n$, $c_n$, or the decrease-premise flag.

The [11 verification tests](../../../../tests/test_g4_gd_rms_budget.py) cover independent single-run PyTorch calculations, batching, every-update offline reconstruction, endpoint indexing, exact resume behavior, retained earlier snapshots, stationary gradients, deliberately failing decrease, unresolved nonzero updates, and nonfinite-run isolation. Nine validation configurations were also duplicated on both GPU backends through 31k. Their checked parameter, gradient, loss, reference, allowance, decrease, ceiling, and slack arrays matched bitwise. Independent PyTorch gradient checks at those states had maximum absolute error $1.90\times10^{-16}$. Validation duplicates are excluded from the 288 scientific runs.

The final artifact audit checks all 576 run/horizon snapshots, block extrema against cumulative extrema, retained 30k references, initial tensors, endpoint RMS and ceiling formulas, and the scalar inputs associated with the smallest refined slack. Independent endpoint forward calculations agree with saved residuals and losses. All 18 group/horizon maxima agree with aggregation of the per-run metrics. The revised figure's medians and interquartile endpoints also agree with independent endpoint aggregation for all 18 group/horizon combinations. Its maximum-ceiling bands agree exactly with the original every-update maxima at all 6,660 saved group/state combinations after the origin. See [validation.json](validation.json), [artifact_checks.csv](artifact_checks.csv), [median aggregation checks](median_aggregation_checks.csv), [completion.json](completion.json), and [verification.log](verification.log).

## Runtime and execution

The actual instrumented implementation was benchmarked before launch with 16 runs per batch and three 20k-update windows after the 30k origin. These timings include every-update diagnostics and checkpoint I/O.

**Table 4. Measured instrumented throughput and its linear per-batch extrapolation, before scheduling and startup overhead.**

| Backend | GPU | Median seconds per 20k batch window | Estimated seconds for one 16-run batch at 200k / 400k |
|---|---|---:|---|
| Modal | H100 80GB HBM3 | 4.701 | 47.01 / 94.02 |
| Together Slurm | H100 80GB HBM3 | 2.799 | 27.99 / 55.98 |

The full study was partitioned into nine Modal and nine Slurm batches, with disjoint scientific runs: 144 per backend. Modal used at most eight concurrent workers; Slurm used the normal-QOS limit of three concurrent GPUs. The prelaunch estimates for all 288 endpoint snapshots to become available were 2.35 minutes at 200k and 3.13 minutes at 400k, accounting for successive batches continuing through 400k. Actual reconstructed times were **3.53 minutes to all 200k snapshots** and **4.20 minutes to all 400k endpoints**, measured from the first training batch start. These times include scheduling between batches but exclude initial staging, validation, and result downloads; they are not the total task turnaround time. Aggregate worker time through 400k was 27.14 GPU-minutes across both backends.

The [runtime estimates](runtime_estimates.json) retain every pilot timing and the candidate batch splits. [Actual runtime](actual_runtime.json) is reconstructed from per-batch progress and timing records. The Modal budget ledger reserves $46.58 conservatively against the authorized $100 cap; it is **not an invoice or measured spend**. Its resource rate and reservation rules are recorded in [modal_budget.json](modal_budget.json) and the launcher, using [Modal pricing](https://modal.com/pricing).

All scientific jobs completed successfully. A later bulk-download helper exceeded its memory limit while serializing checkpoint archives. That helper was stopped, collection was changed to streaming volume downloads, and all artifacts were recovered without rerunning scientific trajectories.

## Reproducibility and artifact index

The fixed paired seed is **0**, taken from the original benchmark timing pilot. The original target-source revision is `c35ec6e44c5b1b39191dbdb4c8ed9c38bb4943a9`. The scientific execution revision is **`bebdd27c57cb162eab3f9215dbc66d7335e7eef1`**. Later commits add collection fixes and reporting without changing the scientific kernel or runner used in these jobs.

FP64 initialization used PyTorch 2.4.1. Both GPU backends used JAX 0.11.1, NumPy 2.5.1, and SciPy 1.18.0. Modal used Python 3.12.10 and Slurm Python 3.12.7; exact platform and device records accompany each batch. The frozen input SHA-256 is `f1f20acc80aff038b745230ed6fec8011a7c82ad8c3eed8e295063040addbda0`. Preparation verified bitwise equality of every target array and normalizer with the original registry.

**Artifact index. Paths refer to this completed campaign; source links resolve within the repository.**

| Artifact | Contents |
|---|---|
| [Runner and source](../../../../experiments/expD34_readout_race/gd_rms_budget/) | Kernel, exact target definitions, configuration, preparation, validation, launchers, analysis, plotting |
| [Configuration](config.json), [provenance](provenance.json) | Scientific design, target list, source hashes, software, initialization provenance |
| [Frozen inputs](inputs.npz) | One base initialization, its three scaled copies, training grid, all target arrays and normalizers |
| [Original sources](registry_sources.zip), [launch source capsule](source_capsule.tar.gz) | Original benchmark modules and the exact code/input package staged for execution |
| [Manifest](manifest.json), [assignment](assignment.json) | All 288 unique run identifiers, actual status, backend, task, and checkpoint location |
| [Per-run metrics](per_run_metrics.csv), [group tables](summary_tables.csv) | 576 endpoint rows and 18 grouped rows, including validity and exception accounting |
| [Rebuttal tables R1 and R2](rebuttal_tables/tables.md) | Paste-ready 400k summaries, full-precision table and per-trajectory CSVs, and verification against the current figures |
| [Checkpoints and histories](runs/) | One directory per 16-run batch, retaining all cases in the order of its `batch.json` |
| [Exact group curves](group_curves.npz) | Every-update group maxima and eligible/alive counts; regenerated by analysis |
| [Group quantiles](group_quantiles.npz), [aggregation checks](median_aggregation_checks.csv) | Cross-function medians, 25th–75th percentiles, and maximum ceilings at saved states; per-run temporal maxima remain unchanged |
| [Jobs](jobs.json), [Slurm accounting](slurm_accounting.psv) | Launch identifiers, remote roots, job status, elapsed time, and log locations |
| [Pilot evidence](pilots/), [validation](validation.json) | Instrumented benchmarks and paired-backend checks, outside the scientific cohort |
| [Figure source](../../../../experiments/expD34_readout_race/gd_rms_budget/plot.py) | Both measured-data layouts, with PDF, SVG, and PNG exports |

Each batch retains parameter checkpoints at `step_0000000.npz`, `step_0030000.npz`, `step_0200000.npz`, and `step_0400000.npz`; rolling checkpoints are also written every 10k during execution. Per-run scalar histories are saved every 500 updates, alongside block extrema covering every intervening update. The checkpoint contains the original reference quantities, cumulative validity and event state, first-failure information, update counts, and every-update batch envelopes. Per-run array indices are specified by `batch.json`. Resume loads this state without recomputing its origin or resetting accumulated diagnostics. Local Slurm downloads omit redundant `latest.npz` and `previous.npz`; immutable milestone checkpoints and their full histories are present. Full remote rolling checkpoints remain available.

Modal scientific artifacts are in volume `g4-gd-rms-seed0`, under `/evidence/runs`, and the [completed production app](https://modal.com/apps/kinematic-pretrain/main/ap-Qd4edBpInoSDxkiLBWC1S6) provides its logs. Slurm artifacts are under `slurm:/data/home/jhu/precision-mlps-g4/evidence/runs`; logs are `/data/home/jhu/precision-mlps-g4/logs/gd-311_%a.log`. Production array 311 used indices `1,3,5,7,9,11,13,15,17%3`. Setup job 308, pilot 309, production 311, and collection job 321 all completed. Local collected checkpoints are linked above. Large checkpoints and duplicate download archives are retained on disk and remote storage rather than committed to Git.

The launch commands are retained in [launch_commands.json](launch_commands.json). To regenerate analysis and figures from the collected artifacts, run from the repository root:

```bash
JAX_ENABLE_X64=true .venv/bin/python -m experiments.expD34_readout_race.gd_rms_budget.analyze results/checkpoint_D_optimizers/expD34_readout_race/g4_gd_rms_seed0
MPLCONFIGDIR=/private/tmp/g4-mpl .venv/bin/python -m experiments.expD34_readout_race.gd_rms_budget.plot results/checkpoint_D_optimizers/expD34_readout_race/g4_gd_rms_seed0
JAX_ENABLE_X64=true .venv/bin/python -m pytest -q tests/test_g4_gd_rms_budget.py
```

Status: **complete**. No intended scientific runs are pending, failed, or omitted.
