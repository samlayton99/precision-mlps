# Initialization sensitivity of the population growth bound

The population comparison in QUILL Appendix F is strongly sensitive to initialization. Giving the same Xavier draws four times the amplitude, or using order-one fan-in hidden weights, makes the output-error lower bound zero at widths 177 and 705 in every tested initial state. The loss of sharpness survives a 25,000-update GD warm-up. For the mixed-sine, width-705, seed-30 example, the strongest weight-norm bound doubles after 1,671 further updates with fourfold Xavier and after 181 with fan-in initialization, while the measured norms grow only 0.33% and 0.31% over 5,000 updates. These are failures of quantitative usefulness under the theorem's satisfied conditions; the inequalities themselves pass the numerical checks.

**Table 1. Quantities use Euclidean parameter norms and the empirical training probability measure.**

| Symbol or term | Meaning |
|---|---|
| $W$ | Total number of hidden tanh neurons, including the initialization's halo units. |
| $M_h$, $s$ | $M_h=\sum_j(\gamma_j^2+\beta_j^2+w_j^2)$; $s=\sqrt{M_h}$. Output bias is excluded. |
| $\chi_k$ | $W^{k/2-1}\sum_j r_j^k/M_h^{k/2}$, with $r_j^2=\gamma_j^2+\beta_j^2+w_j^2$; a concentration measure invariant under common rescaling. |
| $F$, $R$ | The exact decomposition $\nabla L=F+R$: $F$ preserves affine output to first order, and $R$ is the remaining affine-tracking gradient. |
| $B_n$, $Q_n(B_n)$ | Upper bounds on the hidden parameter norm and non-affine output RMS. |
| $E_0$ | Total residual RMS at the restart, used as a constant upper bound on the subsequent non-affine residual RMS. |
| Error floor | $[\|f_\perp\|-Q_n(B_n)]_+/\|f\|$. A value of zero is the trivial lower bound on relative error. |

## What was tested

The reference is **Theorem F.1, page 47, equations (F.6)–(F.7)** of the local `QUILL.pdf`, together with the four force allowances in Lemma F.0.1, equation (F.4), page 46. The main-text summary is Theorem 3.3. The model is

$$
q_\theta(x)=b+\sum_{j=1}^W w_j\tanh(\gamma_jx+\beta_j),\qquad
L=\tfrac12\|q_\theta-f\|_Z^2.
$$

All parameters evolve under ordinary full-batch GD with shared step size $0.002$. Hidden biases are free; centers are not fixed. At each actual GD iterate the experiment measures $\chi_4,\chi_6,\chi_{10},\chi_{14}$ and $\|R_n\|$, and evaluates the native discrete recurrence

$$
B_0=s_0,\qquad B_{n+1}=B_n+0.002\{V_n(B_n)+\|R_n\|\}.
$$

Three comparisons are retained: the generic allowance, the minimum of generic and affine-projected allowances, and the minimum of **all four** allowances, including the cubic and quintic target refinements. References below to the strongest bound mean that last comparison. Thus a poor generic estimate alone is insufficient for the reported conclusion.

These are retrospective conditional evaluations using structural quantities from every training update. There is no interpolation between sparse saved states. Supplying these measured quantities makes the test favorable to the bound, while retaining its distinction from a prediction based only on the restart. The output floor, parameter bound, residual condition, coarse-Gram invertibility, and force/capacity inequalities are checked on the same empirical measure as GD.

The experiment reports the first zero output floor and the steps at which $B_n$ doubles its initial value or exceeds ten times the actual norm. Doubling is a descriptive measure of looseness, not a theorem failure or a universal definition of an uninformative norm bound. The scalar replay continues beyond loss of the output floor, stopping computation when $B_n/B_0$ would exceed $10^6$. The plotted range ends at $10^3$. Neither cutoff is interpreted as divergence of the network.

## Paired initialization and data

The paper baseline draws all slopes, hidden biases, and readouts uniformly from $[-u,u]$, where $u=\sqrt{6/(W+1)}$, using the existing Xavier random streams. The output bias starts at zero in all arms. The six initializations are:

- The paper's Xavier draw, reproduced exactly against the upstream initializer.
- The same three hidden-parameter blocks multiplied by $5/3$, $2$, or $4$.
- Fan-in uniform: the paired slope and hidden-bias draws rescaled to $[-1,1]$, and readouts to $[-W^{-1/2},W^{-1/2}]$.
- A concentration control: retain the first approximately $W/16$ neurons, set the others to zero, and rescale the retained parameters to preserve the exact original $M_h$.

The gain intervention includes hidden biases as well as both weight blocks. The fan-in arm explicitly uses zero output bias; it is not claimed to reproduce every framework's default initialization. The concentration control changes the represented initial function and effective active width while isolating the starting total norm.

Two targets are used on $[-1,1]$:

$$
f_{\mathrm{sine}}(x)\propto \sin(2\pi x)+\tfrac12\sin(6\pi x)+\tfrac14\sin(14\pi x),
\qquad f_{\mathrm{step}}(x)\propto\tanh(14(x-0.31)).
$$

Each is normalized to unit RMS on its own symmetric midpoint training grid. All errors here are training errors; this is an optimization and theorem audit, with no model selection or held-out generalization claim.

The initial-state sweep uses 2,048 samples, widths 177, 705, and 1,409, and ten paired seeds. It comprises 180 networks evaluated against two targets, giving 360 target-state cases. The main continuation panel uses width 705, 512 samples, three seeds, both targets, and Xavier, $5/3$ gain, $4$ gain, and fan-in initialization. Each runs 25,000 warm-up updates followed by 5,000 audited updates. The 512-point grid differs from the paper's 2,048-point training grid; the initial-state sweep uses the paper's resolution, and two trajectory controls double the main grid to 1,024 points. Four seed-30 continuations reuse their warm-up states and extend the Xavier and $5/3$ arms to the paper's 100,000-update continuation budget.

## Initial-state evidence

**Table 2. Width-705 initial states: medians over ten seeds. Zero-floor counts include both targets, giving 20 cases per row. The same network parameters are paired across targets.**

| Initialization | $M_h$ | $\sqrt{\chi_6}$ | Zero error floors |
|---|---:|---:|---:|
| Xavier | 6.03 | 1.36 | 0 / 20 |
| Xavier $\times5/3$ | 16.74 | 1.36 | 0 / 20 |
| Xavier $\times2$ | 24.10 | 1.36 | 0 / 20 |
| Xavier $\times4$ | 96.40 | 1.36 | 20 / 20 |
| Fan-in | 476.04 | 1.52 | 20 / 20 |
| Same norm, approximately 1/16 active | 6.03 | 21.80 | 0 / 20 |

Fan-in gives zero floors in all 60 target-state cases across the three widths. Fourfold Xavier gives zero floors for both targets at widths 177 and 705; at width 1,409 it retains a positive floor for mixed sine and usually loses it for smooth step. The observed loss therefore depends on both target and width. Concentration can also erase usefulness without increasing total norm: the same-norm concentration control has zero floors in all ten width-177 smooth-step cases.

<figure>
  <img src="analysis/initial_output_floors.png" alt="Initial theorem error floors across six initialization families, three widths, and two targets" style="max-width: 100%;">
  <figcaption>Figure 1. Initial output-error floors using the sharper capacity envelope in (F.5), on 2,048 training samples. Dots show medians and lines show the full ten-seed range. Crosses indicate that all ten floors are zero. Larger width helps the Xavier gain arms, but every fan-in case remains vacuous.</figcaption>
</figure>

## Population growth after the warm-up

The following individual example connects a rapidly growing comparison to the actual weights. Numerically, all three comparisons bound the measured norms in these runs.

**Table 3. Mixed sine, width 705, seed 30, starting after 25,000 updates. Times are further GD updates. The last column is the observed norm change over 5,000 further updates.**

| Initialization | Restart error floor | Strongest $B_n$ first doubles $B_0$ | Strongest $B_n$ first exceeds $10s_n$ | Actual norm change |
|---|---:|---:|---:|---:|
| Xavier | 0.9094 | Not within 5,000 | Not within 5,000 | -0.0304% |
| Xavier $\times5/3$ | 0.8895 | Not within 5,000 | Not within 5,000 | -0.0224% |
| Xavier $\times4$ | 0 | 1,671 | 1,957 | +0.3343% |
| Fan-in | 0 | 181 | 241 | +0.3081% |

The actual errors remain substantial: the fourfold-Xavier error decreases from 0.9050 to 0.9023, and the fan-in error from 0.7817 to 0.7759. A zero theorem floor therefore does not indicate successful approximation. Warm-up also does not restore the large-amplitude bounds in this example.

Across all six target/seed cases per initialization, fourfold Xavier's strongest norm bound doubles in 1,473–2,175 updates and exceeds ten times the measured norm in 1,739–2,705. The actual norm changes by only +0.334% to +0.566% over 5,000 updates. For fan-in, the corresponding times are 178–462 and 236–612 updates, with actual changes of +0.053% to +0.308%. All twelve error floors are zero at the post-warm-up restart. Xavier and the $5/3$ gain retain positive floors in all twelve of their short continuations.

At the large-amplitude restarts, the tracking term contributes at most $1.04\times10^{-5}$ of the strongest radius-growth allowance. The large nonlinear-force allowance is already sufficient to explain the rapid comparison growth; a large unfitted affine residual is not needed for this observation.

<figure>
  <img src="analysis/population_norm_bounds.png" alt="Observed and bounded hidden parameter norms after warm-up for both targets and four initialization families" style="max-width: 100%;">
  <figcaption>Figure 2. Every curve uses the native GD recurrence and measured structural coefficients at every update. Width is 705 and seed is 30. The black curves are observed norms; colored curves are the three scalar upper bounds. Some colored curves coincide. The rapidly growing comparisons coexist with nearly constant actual norms in the fourfold-Xavier and fan-in columns.</figcaption>
</figure>

## A moderate gain change over 100,000 updates

The longer continuations show that the dependence is already material for a $5/3$ gain. They extend four existing seed-30 runs, rather than adding independent seeds. Their first 5,001 recorded states agree with the corresponding short runs within FP64 tolerance.

**Table 4. Strongest of all four force allowances, width 705, seed 30, following the same 25,000-update warm-up. The endpoint is 100,000 further updates. “Beyond 100,000” is a censored observation, not a claim of indefinite usefulness.**

| Target | Initialization | First zero error floor | Endpoint floor | Endpoint actual error | Actual norm change |
|---|---|---:|---:|---:|---:|
| Mixed sine | Xavier | Beyond 100,000 | 0.901342 | 0.912548 | -0.525% |
| Mixed sine | Xavier $\times5/3$ | 38,826 | 0 | 0.912460 | +0.071% |
| Smooth step | Xavier | 90,480 | 0 | 0.489396 | +4.923% |
| Smooth step | Xavier $\times5/3$ | 29,486 | 0 | 0.307601 | +38.310% |

For mixed sine, the gain-$5/3$ norm has actually decreased by 0.103% when its floor first reaches zero. Its norm bound doubles at 37,678 updates and exceeds ten times the actual norm at 41,363. The corresponding Xavier bound still gives a 0.9013 floor after 100,000 updates. This is a particularly direct example of initialization-dependent loss of bound sharpness with little change in actual training behavior.

The smooth-step case also shows why the conclusion should concern the bound's useful regime, rather than assert that all trajectories behave alike. Gain $5/3$ eventually enables appreciable parameter growth and error reduction. Nevertheless, its floor already reaches zero when actual norm growth is only 2.97% and actual error is 0.4841. Even the original Xavier comparison expires within the tested horizon for this target. Initialization, target, and horizon all matter.

<figure>
  <img src="analysis/extended_error_floors.png" alt="The strongest error lower bound expires earlier under gain five thirds, compared with executed GD errors over one hundred thousand updates" style="max-width: 100%;">
  <figcaption>Figure 3. Actual relative training RMS errors are solid; the strongest theorem floors are dashed. Both initializations use the same seed and target within each panel. The gain-$5/3$ floor becomes trivial much earlier on both targets. The mixed-sine errors barely separate, while smooth-step training eventually changes appreciably. These are one-seed extensions; the three-seed comparisons in Figure 2 cover the shorter 5,000-update interval.</figcaption>
</figure>

## Why initialization changes the bound

The generic nonlinear-force allowance is

$$
V^{\mathrm{gen}}=\frac{C_3E_0\sqrt{\chi_6}}{W}B^3,\qquad C_3=\frac{\sqrt6}{2}.
$$

Under a common gain $g$, the initial norm scales by $g$, $M_h$ by $g^2$, and the concentration factors remain unchanged. At fixed $E_0$, the generic allowance scales by $g^3$ and its size relative to the norm by $g^2$. The capacity terms scale by $g^4$ and $g^6$. This explains why concentration alone cannot characterize the useful regime. The comparison also replaces signed vector movement by norm bounds, so its positive growth need not occur in the actual parameters.

For the paper's Xavier scaling, $\mathbb E M_h=6W/(W+1)$ is bounded as width grows. For the fan-in arm, $\mathbb E M_h=2W/3+1/3$. Substituting the latter into $M_h^{3/2}/W$ gives order $\sqrt W$, so the generic absolute-force allowance does not become small with width. The fan-in concentration remains modest, but the energy scaling needed for a useful width suppression has changed.

The capacity envelope is already very loose at the measured initial states: at width 705 its median ratio to actual non-affine output RMS is about 73 for fourfold Xavier and 5,196 for fan-in. The global polynomial inequalities remain valid at these amplitudes, but they permit much more nonlinear output than the network produces. The zero error floor is a direct consequence.

## Verification and scope

Nineteen focused checks pass. They verify the initialization against the upstream random streams, the efficient gradient and $F+R$ decomposition against the existing full-Jacobian implementation and autodiff, the formulas against the existing bound evaluator, and the native recurrence against an independent short GD loop. The existing tests also check the global tanh inequalities across small and large amplitudes.

Every recorded update in the 24 main continuations, four extensions, and two grid controls passes the numerical conditions. The smallest force-bound/force ratio is 2.0806 and the smallest capacity-bound/non-affine-output ratio is 1.9671. The residual bound holds throughout; all measured loss changes are negative. The minimum coarse-Gram eigenvalue is 1.3237, and the largest absolute gradient-splitting discrepancy is $9.04\times10^{-16}$. Independent scalar replay agrees with the original informative prefixes, continues the population comparison after the output floor vanishes, and retains the norm and error inequalities. Exact numerical summaries are in [verification.json](verification.json).

Doubling the training grid from 512 to 1,024 samples in the seed-30 mixed-sine Xavier and fan-in cases changes endpoint errors by 0.00136% and 0.00579%, respectively. Endpoint squared parameter norms change by less than 0.00071%. The fan-in norm bound still doubles at update 181 and exceeds ten times the actual norm at update 241; its floor remains zero. These controls support the reported comparison at the tested resolutions. They are not a full sampling-convergence study for every target and initialization.

The evaluation uses ordinary FP64 arithmetic, without outward-rounded certification. It supplies trajectory-dependent structural coefficients, so it does not establish an initial-state-only forecast. The 100,000-update extensions use one seed per target/initialization, while the broader initialization sweep uses ten seeds and the shorter trajectory panel uses three. The evidence supports a dependence on initialization and finite horizon; it does not locate a universal gain threshold or characterize every initialization family.

For the paper, the useful claim is the conditional one already present in the formal theorem. Its empirical interpretation should state the initializer and starting total energy, report concentration alongside energy, and give the useful time interval. This experiment does not support presenting slow acquisition as an initialization-insensitive consequence of width alone.

## Reproducibility and evidence

The original paper source is local `docs/drafts/QUILL.pdf`, SHA-256 `a8e497ba6d0160efe44a3209f7ab8006c967ce2b1661a4dfc403e95d221f6595`. The experiment branch starts from research revision `4c8cc5a0`. The audited implementation is committed in `019ddb6a`; scalar replay and plots are in `ba5198cc`.

- [Experiment runner](../../../../experiments/expD34_readout_race/population_initialization_bounds.py).
- [Scalar replay and plotting](../../../../experiments/expD34_readout_race/population_initialization_analysis.py).
- [Existing population-bound formulas](../../../../experiments/expD34_readout_race/population_concentration.py).
- [Focused implementation checks](../../../../tests/test_population_initialization_bounds.py).
- [Initial-state evidence](static/initial_states.csv) and [run configuration](static/manifest.json).
- [Main continuation evidence](primary/continuations.csv) and [run configuration](primary/manifest.json).
- [Replayed population comparisons](analysis/comparison_summary.csv).
- [Doubled-grid evidence](resolution_check/continuations.csv) and [run configuration](resolution_check/manifest.json).
- [Extended-continuation configuration](extended/manifest.json); its numerical outcomes are in the replayed comparison CSV.

Raw per-update traces and restart parameters are retained as compressed NumPy archives in the local run folders. The compact CSVs, manifests, and figures are sufficient to inspect the reported measurements; the runners reproduce the raw data. Execution uses CPU FP64, Python 3.12.10, JAX 0.11.1, and NumPy 2.5.1. Seeds are 30–39 for the initial sweep and 30–32 for the main panel. The original resolution keys for the three widths are 128, 512, and 1,024, matching the paper initialization's random streams.

From the repository root, using its Python environment:

```bash
export JAX_ENABLE_X64=true
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/precision-mlps-mplconfig
D34_INIT_RESULTS=results/checkpoint_D_optimizers/expD34_readout_race/initialization_bounds
python -m experiments.expD34_readout_race.population_initialization_bounds --mode static --samples 2048 --seeds 30 31 32 33 34 35 36 37 38 39 --output "$D34_INIT_RESULTS/static"
python -m experiments.expD34_readout_race.population_initialization_bounds --output "$D34_INIT_RESULTS/primary"
python -m experiments.expD34_readout_race.population_initialization_bounds --samples 1024 --seeds 30 --families xavier fan_in --targets mixed_sine --output "$D34_INIT_RESULTS/resolution_check"
python -m experiments.expD34_readout_race.population_initialization_analysis --root "$D34_INIT_RESULTS" --extend
python -m experiments.expD34_readout_race.population_initialization_analysis --root "$D34_INIT_RESULTS"
python -m pytest -q tests/test_population_initialization_bounds.py tests/test_population_concentration.py
```
