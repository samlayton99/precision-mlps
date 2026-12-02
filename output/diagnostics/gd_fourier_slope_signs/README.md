# When does steepening help a Fourier mode?

Uniformly steepening a trained tanh network can improve an underfit sine
and simultaneously make the rest of the waveform worse. This happened at
31 of 36 fixed-center GD checkpoints. The periodic model predicts the
sign of each effect under equal slopes. On a finite interval, the
prediction can reverse even at the same checkpoint, depending on whether
steepening holds neuron biases or centers fixed. At high frequencies, the
change at the two endpoints explained most of the sine response.

**Quantities measured at one checkpoint.** The readout is held fixed
during each slope perturbation.

| Quantity | Meaning |
|:---------|:--------|
| Sine amplitude | In-phase coefficient. Matching the target gives 1. |
| Outward signal | Drop in half-MSE per unit fractional steepening, locally. |
| Response | Output change per unit fractional steepening, locally. |

## The idealized prediction

Take a periodic staircase whose jumps have fixed centers and readouts.
Smoothing all jumps into tanh transitions with the same slope magnitude
multiplies each nonconstant Fourier coefficient by `u/sinh(u)`, where
`u = pi*abs(angular frequency)/(2*slope magnitude)`. Differentiating
this multiplier gives the response to steepening. For one unit-RMS sine
or cosine with current amplitude `q` and target amplitude `y`, it gives

```text
outward signal = (u/tanh(u) - 1) * q * (y - q).
```

The factor is positive. An in-phase underfit sine favors steeper slopes,
an unwanted harmonic favors shallower slopes, and a completely missing
frequency stays missing under this perturbation. The Fourier multiplier
follows from the tanh transform. The sign prediction is our differentiation
at fixed centers. [Xu et al., Eq. 25](https://arxiv.org/pdf/1901.06523#page=10)

**Controlled test.** We used four matched draws of 12 pairs of tanh jumps
and two base slopes (2 and 8). We independently changed the boundary or
spread individual slopes between one quarter and four times the base value.
All cases used the same 1,024-point midpoint grid and two-cycle sine target.

| Boundary | Slopes | Target sign correct | Deleted frequency reappeared |
|:---------|:-------|--------------------:|----------------------------:|
| Periodic | Equal | 8/8 | 0/8 |
| Periodic | Unequal | 7/8 | 8/8 |
| Finite interval | Equal | 7/8 | 8/8 |
| Finite interval | Unequal | 7/8 | 8/8 |

In all eight exact controls the predicted full output response agreed
with direct differentiation to relative RMS error below `6.8e-13`.
Changing either assumption alone was enough for steepening to generate
a previously absent frequency.

## What happened in trained networks?

The fixed-center sine study supplied 36 snapshots from six width-559 GD
trajectories, including ordinary and preconditioned GD. The in-phase sine
was underfit at all 36. Its amplitude error favored steepening in 34,
and the rest of the waveform opposed steepening in 32. The two effects
had those signs together in 31 states. In 25 of those, the remaining
waveform offset at least half the sine benefit, and in 18 it reversed
the sign of the total signal. For ordinary GD alone, the sine favored
steepening at 10 of 12 snapshots, including both seeds at update 100.

The wider target comparison used all 288 width-196 GD trajectories in
the 32-target benchmark, at updates 30k, 200k and 400k. For each trained
network we tried two changes. **Fixed biases** scales only the input
weights, the radial direction in the actual GD slope coordinates.
**Fixed centers** scales the input weights and hidden biases together,
steepening each neuron about its current center. This gives two
measurements of the same state.

**Underfit pure sines.** Entries count states where steepening improved
the target amplitude. Each column has 27 observations from nine training
configurations at three ages, sharing one seed.

| Perturbation | 2 cycles | 32 cycles | 64 cycles |
|:-------------|---------:|----------:|----------:|
| Fixed biases | 11/27 | 27/27 | 27/27 |
| Fixed centers | 25/27 | 1/27 | 1/27 |

Two further tests exposed failures of the ideal rule. In **49/81**
fixed-bias cases and **76/81** fixed-center cases, at least one
non-target harmonic favored steepening. For example, on the two-cycle
target at 200k updates (rate 0.001, default initialization), steepening
with biases fixed reduced the unwanted one-cycle loss at rate **0.11063**.

We also removed both phases of the target frequency by the smallest
Euclidean change to the readout, including its bias. The resulting
amplitude was below `5e-15` of target RMS across the archived cases.
With this modified readout held fixed, steepening generated the missing
frequency in all 36 fixed-center study states and all 81 pure-sine
benchmark states under either direction. A 1% steepening restored a
median of **0.03445%** of target RMS in the fixed-center study and
**0.01031%** in the benchmark's native slope direction. The median
readout changes used to delete the frequency were 7.99% and 3.95% of
the original readout norm, respectively.

## Why the high-frequency sign changed

With biases fixed, multiplying slopes by `1+t` gives exactly
`q_t(x) = q((1+t)*x)`. The local response is therefore
`v(x) = x*q'(x)`. A straight line joining `v(-1)` and `v(1)` already
has a nonzero projection onto these sines when its endpoints differ.
We projected that line onto each sine on the original training grid and
compared it with the projection of the full response. This was a follow-up
to the observed sign reversal.

On the 32- and 64-cycle training targets, the line gave the correct
sign in all **108/108** state-direction checks. Its largest relative
error was **0.1384%** with biases fixed and **0.6792%** with centers
fixed. These networks had captured median target amplitudes of just
0.183% and 0.054% at 32 and 64 cycles. An outward signal on those
targets can arise almost entirely from tilting the output across the
interval, even when very little of the oscillation has been fitted.

**Transfer to 29 other targets.** We probed four sine frequencies on 783
additional states. These measurements concern the change in a probe
amplitude. The networks were trained on their own original targets.

| Cycles | Correct, biases | Correct, centers | Median error, biases / centers |
|-------:|----------------:|-----------------:|:------------------------------|
| 2 | 595/783 | 596/783 | 40.02% / 69.58% |
| 8 | 758/783 | 754/783 | 1.820% / 2.820% |
| 32 | 783/783 | 781/783 | 0.083% / 0.105% |
| 64 | 783/783 | 783/783 | 0.020% / 0.024% |

<figure>
  <img src="sine_signal_tests.png" alt="Counts of outward sine responses by perturbation on trained sine targets, and decreasing median error of the endpoint prediction at higher frequencies on the other 29 targets." style="max-width:100%;">
  <figcaption>Left, the two steepening directions applied at the same pure-sine checkpoints. Right, endpoint-prediction errors on other targets. Lines show medians and shading shows the middle half of the 783 relative errors at each frequency.</figcaption>
</figure>

## How much can the periodic rule predict?

Across all 864 benchmark states, we tried using the network's RMS slope
as the single slope in the periodic multiplier and summing the predicted
frequency contributions. With biases fixed, this gave the correct total
sign in **513/864** states (59.4%). Simply predicting outward at every
state gave **742/864** (85.9%). The multiplier identified 512 of 742
outward states and 1 of 122 inward states. With centers fixed it got
613/864 signs correct, against 840/864 for always outward. The median
agreement of individual nonconstant frequency signs, weighted by their
absolute measured contributions within each state, was 96.3% and 94.7%
respectively. Correct signs on many individual contributions can coexist
with an incorrect sign for their sum when their sizes are wrong.

The periodic rule explains one way that readout and slope motion interact.
On the finite interval, the signed response to steepening depends on the
individual slopes, the treatment of centers, and the endpoints. The
endpoint prediction held across both positive and negative high-frequency
responses. These observations concern individual trained states, with
repeated measurements of the same trajectories.

**Verification and reproduction.** We used the archived FP64 training
inputs, residuals, readouts, slopes and gradients. The fixed-center grid
contains 8,193 points including both endpoints. Its six positive ages
are 100, 1k, 20k, 80k, 160k and 320k, with two paired seeds, ordinary GD
at 0.01 and scaled GD at 0.01 and 0.1. The 32-target benchmark uses 1,024
midpoints, three initialization scales and three learning rates. All
perturbations are local evaluations of saved parameters.

Centered fractional perturbations of 0.0001 and 0.00005 independently
checked the derivatives. Each reported observed sign cleared four times
the larger finite-difference discrepancy plus a floating-point allowance.
All reported target, remainder and total signs were resolved. Analytic
total signals agreed with the archived gradient dot products to within
`3.7e-15`. On the midpoint grid the Fourier decomposition includes both
phases, the mean and the Nyquist bin. On the endpoint-inclusive grid the
sine and remainder are computed by direct projection on the native samples.

From the repository root, run the three modules in order.

```sh
probe=experiments.expD34_readout_race.fourier_slope_signs
.venv/bin/python -m "$probe.controls"
.venv/bin/python -m "$probe.checkpoints"
.venv/bin/python -m "$probe.summarize"
```

[Analysis source](../../../experiments/expD34_readout_race/fourier_slope_signs/)
and [grouped results](summary.json). Per-case evidence covers the
[controls](controls.csv), [fixed-center sine](fixed_center_states.csv),
[32-target benchmark](joint_states.csv), [unwanted harmonics and endpoints](sine_endpoint_and_harmonic_checks.csv)
and [other-target transfer check](chord_transfer.csv).
The original [fixed-center checkpoints](../../../results/checkpoint_D_optimizers/expD06_fixed_center_scales/stall_analysis/)
and [benchmark manifest](../../../results/checkpoint_D_optimizers/expD34_readout_race/g4_gd_rms_seed0/manifest.json)
identify the source states.
