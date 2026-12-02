# What moves Adam’s slopes?

Adam increased RMS slope at all 12 sampled in-training states on the 32- and
64-cycle sine targets. Applying just the slope part of its next step improved
the target sine at two states and reduced total training loss at all 12.
The rest of the waveform gave Adam a reason to move even when its fit to
the oscillation got worse. On networks trained on the other 29 functions,
the two ends of the interval predicted the sign of every sampled
32- and 64-cycle change under the full step.

**Quantities measured on each network’s original training grid.**

| Quantity | Meaning |
|:--|:--|
| RMS slope | Root mean square of the hidden slopes across neurons in one network. |
| Target amplitude | In-phase sine coefficient divided by the coefficient of the target. A perfect match gives 1. |
| Uniform steepening | Increase every slope by the same percentage, holding the readout fixed. In the native slope coordinates the hidden biases stay fixed. |
| Adam slopes only | Apply each neuron’s own signed Adam slope change and hold all other parameters fixed. The full step also updates hidden biases and the readout. |

## The high-frequency targets

We evaluated the next Adam update at 30k, 50k and 100k on each of two learning
rates. All 12 high-frequency states underestimated the target amplitude.
Uniform steepening with biases fixed improved it to first order in every case.
The rest of the waveform opposed that improvement in every case.

For prediction `q` and pure-sine target `y`, the amplitude is
`b = mean(q*y)/mean(y*y)`. The residual splits exactly into `(b-1)*y`
and `q-b*y`. The latter contains phase error and every other frequency.
Their inner products with a proposed output change give their separate
first-order contributions to half-MSE.

**Counts out of six in-training states per target. The last three columns use
the full finite size of the archived optimizer step.**

| Cycles | Uniform steepening helps target | Adam increases RMS slope | Adam slopes alone help target | Full Adam step helps target |
|--:|--:|--:|--:|--:|
| 32 | 6/6 | 6/6 | 2/6 | 2/6 |
| 64 | 6/6 | 6/6 | 0/6 | 2/6 |

We projected Adam’s slope change onto the current slope vector. This component
steepens all neurons proportionally and accounts for the first-order change in
RMS slope. It helped the target sine at all 12 states. The remaining,
neuron-specific slope changes reversed its contribution to the sine amplitude
in 10 of the 12. On the 64-cycle target all six slope-only updates reduced
total loss while worsening the target amplitude.

For example, take the 64-cycle run at 50k and learning rate 0.0001. The
uniform component added 1.44 × 10⁻⁷ to the sine amplitude to first order.
The neuron-specific component subtracted 4.71 × 10⁻⁷. Together the slopes
grew in RMS by 7.21 × 10⁻⁶ while the amplitude fell by 3.27 × 10⁻⁷.

Across the longer interval, the fitted amplitude increased between every pair
of saved ages on all four trajectories. By 200k the two 32-cycle runs had
captured 1.28% and 1.69% of their target amplitude. The 64-cycle runs had
captured 0.267% and 0.286%. The signs above describe individual updates.

## What the endpoints predict

For each full Adam step we evaluated the exact output change at the two ends
of the interval. We joined those changes by a straight line and measured the
line’s sine coefficient on the training grid. On the matching high-frequency
sine targets it gave the correct sign on 12/12 steps. Its largest relative
error was 2.34% at 32 cycles and 0.363% at 64 cycles.

<figure>
  <img src="adam_endpoint_response.png" alt="The exact output change under one full Adam step and its endpoint line have different shapes. Median sine-coefficient error of the endpoint line drops with frequency on 29 other targets." style="max-width:100%;">
  <figcaption>Left, the 64-cycle target at 50k updates and learning rate 0.0001. Its full-step sine coefficient changed by −4.28394 × 10⁻⁷. The line gave −4.28277 × 10⁻⁷. Right, each median uses 174 in-training checkpoints per frequency. Uniform steepening uses the local derivative; the Adam curves use the finite update.</figcaption>
</figure>

**Transfer to the other 29 training functions. Each frequency probes the same
174 full Adam steps, across both learning rates and three ages. Relative
errors use the magnitude of the measured change as denominator.**

| Sine cycles | Correct signs | Positive measured changes | Median relative error | Largest relative error |
|--:|--:|--:|--:|--:|
| 2 | 158/174 | 83 | 16.98% | 197,294% |
| 8 | 167/174 | 86 | 3.255% | 1,497% |
| 32 | 174/174 | 85 | 0.0667% | 229.76% |
| 64 | 174/174 | 85 | 0.0095% | 4.84% |

The endpoint calculation explains how a smooth change can register at high
frequency. In the continuous sine integral, one integration by parts gives a
term proportional to the difference of the endpoint values divided by frequency.
A second integration by parts leaves an integral involving curvature divided
by frequency squared. A straight line reproduces the endpoint term exactly.
The table tests the approximation on the actual discrete grid. Its accuracy
concerns one sine coefficient. The waveform itself can have a different shape,
as the example shows.

## Cancellation and RMS growth

The original fixed-center experiment supplies a direct comparison on a
two-cycle sine. Six Adam and six GD trajectories use the same target and
five in-training ages. Each optimizer includes native and construction-scaled
parameterizations at its own archived learning rates.

**Uniform steepening at fixed neuron centers. Opposition means that the
target amplitude improves while the remaining waveform worsens. A reversal
means that their sum increases half-MSE to first order.**

| Optimizer | States | Amplitude below target | Opposition | Net reversals |
|:--|--:|--:|--:|--:|
| GD | 30 | 30 | 27 | 14 |
| Adam | 30 | 23 | 10 | 5 |

With the individual Adam slope changes, only 3/30 fixed-center states
showed the same opposition, with zero net reversals to first order. The
finite slope-only step decreased half-MSE at 28/30.

Across all 32 jointly trained targets we also asked whether loss decreasing
under uniform, bias-fixed steepening predicts an increase in RMS slope on
Adam’s next step. At learning rate 0.0001 the sign agreed in 93/96 cases,
including all three contractions. At 0.001 it agreed in 75/96, including
5/14 contractions. Overall it got 168/192 signs right and identified 8/17
contractions. Always predicting growth got 175/192 right. Against the
recorded change over the following 1,000 updates, the uniform signal got
166/192 signs right and growth occurred at 183/192.

The direction’s magnitude carried more information. We ranked the 32
functions by the signed RMS-slope velocity under the current negative
gradient, `-dot(gamma, grad_gamma)/(width * RMS_slope)`, then compared
that ranking with their measured RMS growth over the next 1,000 updates.
Each comparison holds learning rate and training age fixed.

**Spearman rank correlation across 32 functions. The final column uses
each function’s previous 1,000-update RMS change to predict its next 1,000.**

| Rate | Gradient at 30k | Gradient at 50k | Gradient at 100k | Previous growth, range across ages |
|--:|--:|--:|--:|--:|
| 0.0001 | 0.946 | 0.923 | 0.803 | 0.994–1.000 |
| 0.001 | 0.585 | 0.421 | 0.438 | 0.984–0.998 |

The saved moments let us split the actual outward step into a contribution
from the previous first moment and one from the current gradient, with the
actual updated second moment in the denominator. At all 12 high-frequency
sine states, the current target-amplitude error supplied an outward term
and the remaining waveform supplied an inward term. The latter outweighed
the former in three states. The stored first moment contributed outward
motion in all 12. This identifies two ways the simple sign prediction can
fail, through competition in the current residual and through the optimizer’s
history. The readout and individual feature changes also affect what a given
increase in RMS slope achieves. These comparisons leave open why some
trajectories eventually build a large population of steep features.

## Data and numerical checks

The joint cohort used all 32 targets in the earlier Adam archive, width 196,
native default initialization, one paired seed, learning rates 0.0001 and
0.001, and FP64 half-MSE on 1,024 midpoints of the interval from −1 to 1.
The targets have unit training RMS. There are 64 trajectories and 192
in-training checkpoints. We also evaluated the next direction proposed by
the 64 terminal states at 200k. At that horizon 55/64 proposed steps grew
RMS slope, the uniform sign agreed in 53/64, and the endpoint line got
115/116 high-frequency signs on the other 29 targets. Those prospective
steps are excluded from the primary counts.

The fixed-center cohort used width 559, an 8,193-point endpoint-inclusive
grid, two paired seeds, native Adam at 0.001 and scaled Adam at 0.001 and
0.01. Its in-training ages are 100, 1k, 20k, 80k and 160k. Six 320k
terminal proposals are archived separately in the same CSV. The matched GD
counts use the same ages. Both studies evaluate training-grid behavior and
contain repeated observations of the same trajectories. [Fixed-center archive](../../../results/checkpoint_D_optimizers/expD06_fixed_center_scales/stall_analysis/) · [Earlier GD measurements](../gd_fourier_slope_signs/fixed_center_states.csv)

We used the archived first and second moments, gradient and global clock
with Adam’s original coefficients (0.9, 0.999) and epsilon 10⁻⁸. All 256
joint updates matched an independent FP64 PyTorch Adam step to a maximum
absolute parameter difference of 2.23 × 10⁻¹⁶. Recomputed gradient blocks
matched the archive within 1.58 × 10⁻¹⁵. In the fixed-center study the
stored displacement reproduced the separately archived state after the first
update in all six runs. Loss tangents were checked against archived gradient
dot products and centered parameter perturbations. One terminal uniform
probe required fourfold finer perturbations to resolve its loss sign. Finite
Fourier changes were checked using both direct subtraction and the tanh
addition identity. Every sign in the transfer table was resolved.

The raw results contain each parameter-direction measurement, its sine
projection and its endpoint prediction. The archive record identifies the
Modal volume and SHA-256 hashes of all 18 joint input files. [Joint states](joint_states.csv) · [Direction measurements](joint_directions.csv) · [Sine projections](joint_modes.csv) · [Fixed-center measurements](fixed_sine.csv) · [Grouped results](summary.json) · [Archive hashes](joint_archive.json)

From the repository root, with the archived input files in place, run
the following commands. [Fixed-center source](../../../experiments/expD34_readout_race/fourier_slope_signs/adam_fixed.py) · [Joint source](../../../experiments/expD34_readout_race/fourier_slope_signs/adam_joint.py) · [Analysis and plotting](../../../experiments/expD34_readout_race/fourier_slope_signs/adam_summary.py)

```sh
p=experiments.expD34_readout_race.fourier_slope_signs
.venv/bin/python -m "$p.adam_fixed"
.venv/bin/python -m "$p.adam_joint"
.venv/bin/python -m "$p.adam_summary"
```
