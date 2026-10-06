# Slope movement, center movement, and frequency sharing

**The $1/h^2$ trajectories are not generally stuck because their slopes stop
moving.** Between 20k and 100k, their absolute slope-magnitude displacement is
larger than under $1/h$ on every target and in both seeds. What distinguishes
$1/h$ on mixed and the multisine targets is much greater center redistribution
and better sustained improvement of the learned dictionary. This is an
association within the saved trajectories, not a causal separation of slope,
center, readout, or Adam-history effects.

The scale populations also do not resolve into one group per target sine.
Mixed under $1/h$ has visible small- and large-slope populations, but both
frequencies draw on both populations. Three and five sines predominantly use
a shared population of sharp transitions with broad Fourier response. Their
different frequencies are assembled through position, coefficient signs, and
cancellation. The analysis uses the existing 16 trajectories and two seeds;
no additional training or refit solves were performed.

**Table 1. Definitions used in this follow-up.** Movement quantities preserve
neuron identity; no sorting or matching of neurons is used across time.

| Quantity | Meaning |
|---|---|
| $h=2/467$ | Original construction spacing; it remains the reference after centers move |
| $\lambda_j=\lvert h\gamma_j\rvert$ | Dimensionless slope magnitude; larger values mean sharper spatial transitions |
| Net slope-magnitude movement | RMS of $\lambda_j(t_1)-\lambda_j(t_0)$ across all 512 neurons |
| Signed slope path | Sum over updates of RMS $h\Delta\gamma_j$; it includes reversals and oscillation |
| Center movement | RMS or median of $\lvert x_j(t_1)-x_j(t_0)\rvert/h$, as specified |
| $E$, $R$ | Executed and detached-refit midpoint MSE, at the same learned geometry |
| $B_{50,j}$ | Whole-line half-amplitude Fourier bandwidth of the normalized tanh derivative, in cycles per unit $x$ |
| Projection magnitude weight | A neuron's sine/cosine projection magnitude, normalized separately for each frequency |
| Projection overlap | Shared mass between two normalized distributions over neuron identities; 0 means disjoint and 1 identical |

The [parent report](../README.md) gives the complete setup: Adam, $W=512$,
readout factor $h$, center factor $\sqrt h$, constant base rate 0.001, and
slope factors $1/h$ and $1/h^2$ applied after normalization. Every trajectory
learns its centers. The primary refit uses relative SVD cutoff $10^{-12}$.
Midpoint measurements diagnose approximation between training samples;
these are optimization results, not held-out generalization claims.

## How much movement is occurring?

**Table 2. Movement from 20k to 100k.** Each cell lists **seed 0, seed 1**,
not a confidence interval. Slope movement uses magnitudes, so a sign reversal
alone does not count as a bandwidth change. The fraction column counts
$|\Delta\lambda_j|>0.1\max(\lambda_j(20k),10^{-12})$. All neurons are included.

| Target | Slope factor | RMS $\Delta\lambda$ | Neurons changing magnitude by >10% | RMS center displacement / $h$ |
|---|---|---|---|---|
| Runge | $1/h$ | 0.0180, 0.0131 | 71.3%, 69.7% | 4.23, 1.08 |
| Runge | $1/h^2$ | 0.1733, 0.1912 | 34.2%, 36.9% | 0.61, 0.55 |
| Mixed | $1/h$ | 0.2022, 0.2587 | 85.5%, 86.7% | 4.58, 7.99 |
| Mixed | $1/h^2$ | 0.3701, 0.4265 | 27.7%, 30.1% | 0.35, 0.40 |
| Three sines | $1/h$ | 1.5325, 1.3725 | 95.5%, 95.9% | 19.07, 24.13 |
| Three sines | $1/h^2$ | 3.0710, 3.0886 | 75.2%, 75.2% | 0.82, 0.70 |
| Five sines | $1/h$ | 1.3265, 1.0905 | 96.3%, 94.9% | 35.13, 24.36 |
| Five sines | $1/h^2$ | 2.5171, 2.9855 | 68.8%, 71.5% | 1.68, 1.36 |

The weaker slope factor changes a larger fraction of the population, while
the stronger factor produces larger absolute changes. These are compatible
because their starting scales differ greatly. For example, mixed with $1/h$
has median $\lambda$ changing from 0.052 to 0.408 in seed 0 and from 0.023
to 0.327 in seed 1. With $1/h^2$, the medians change only from about 1.44
to 1.46–1.47, even while parts of the distribution move substantially.

Center movement is uneven. Under $1/h$, the median absolute center movements
for mixed, three sines, and five sines are respectively **1.53/1.45,
1.43/1.49, and 3.11/1.53** grid spacings. A minority of farther-traveling
neurons makes the RMS much larger. Restricting to neurons initially inside
$[-1,1]$ preserves the difference: their center RMS movements are
4.20/8.33, 19.27/25.13, and 35.97/22.46 under $1/h$, compared with
0.37/0.42, 0.77/0.73, and 1.71/1.42 under $1/h^2$.
Weighting by the sum of the two endpoint contribution magnitudes also
preserves the difference. These controls are retained in [motion.json](motion.json).

<figure>
  <img src="figures/motion_intervals.png" alt="Slope displacement, center displacement, and refit error through training for all four targets and both seeds" style="max-width: 100%;">
  <figcaption><strong>Figure 1.</strong> Top: signed slope RMS displacement between saved checkpoints, divided by interval length in thousands of updates. Middle: the matching center movement. Bottom: numerical dictionary error. Blue is slope factor 1/h, orange 1/h²; solid and dashed distinguish seeds. Motion is plotted at the interval midpoint. Vertical ranges differ by target. On mixed, slope motion persists while the strong arm's centers become much less mobile and its refit stalls. The weak arm continues reducing refit error with smaller absolute late slope displacement.</figcaption>
</figure>

The distinction persists late in training. From 95k to 100k on mixed,
signed slope net RMS is 0.00233/0.00344 under $1/h$ and
0.01179/0.01200 under $1/h^2$. The latter's cumulative signed slope paths
are 0.241/0.719 over those same 5k updates, much larger than its net change.
Center net RMS is 0.142/0.158 under $1/h$ versus 0.0073/0.0079 under
$1/h^2$. Thus “near the refit line” does not mean parameter immobility;
in this case it accompanies continued slope motion with much greater total
travel than net displacement, and little dictionary improvement.

Runge remains a counterexample to a universal preference for $1/h$: the
strong arm improves its mean refit error 24.8-fold from 20k to 100k and
retains better smoothed executed accuracy. The weak arm's refit is already
near $10^{-21}$, where its continued parameter motion should not be read as
large useful dictionary improvement. Comparing visual phase-path lengths
without accounting for these different error scales is misleading.

## Relating tanh width to sine frequency

A sine with frequency $k$ cycles per unit $x$ has wavelength $1/k$.
A tanh transition has spatial width proportional to $1/|\gamma|$.
Consequently, increasing $\gamma$ makes the spatial transition narrower
and its Fourier response broader. A tanh is not a band-pass atom centered
at one frequency, and $\gamma=k$ is not a meaningful matching rule.

For a reproducible reference, normalize the magnitude of its derivative:

$$
p_j(x)=\frac{|\gamma_j|}{2}
\operatorname{sech}^2(|\gamma_j|(x-x_j)),
\qquad \int_{\mathbb R}p_j(x)\,dx=1.
$$

This is a logistic density with scale $1/(2|\gamma_j|)$, using the density
and scale convention in the [SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.logistic.html).
With Fourier convention $\exp(-2\pi i kx)$, direct integration gives

$$
\widehat p_j(k)=e^{-2\pi i kx_j}\frac{q}{\sinh q},
\qquad q=\frac{\pi^2|k|}{|\gamma_j|}.
$$

For example, substituting $u=(1+e^{-2|\gamma_j|(x-x_j)})^{-1}$ turns the
integral into $e^{-2\pi i kx_j}\mathrm B(1-ia,1+ia)$ with
$a=\pi k/|\gamma_j|$; the beta-function value is $\pi a/\sinh(\pi a)$.
Independent quadrature checks the magnitude and the factors of $2\pi$.

Define $B_{50}$ by $|\widehat p_j(B_{50})|=1/2$. Solving
$q/\sinh q=1/2$ gives $q=2.177318985$, hence

$$
B_{50,j}=0.220608537|\gamma_j|
         =51.5120933\lambda_j.
$$

**Table 3. Reference slopes whose derivative bandwidth equals a target
frequency.** These are neither optimum slopes nor requirements for fitting
that sine. The transfer function decays smoothly; there is no hard cutoff.

| Sine frequency $k$ | 1 | 2 | 4 | 8 | 10 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| Wavelength $1/k$ | 1 | 0.5 | 0.25 | 0.125 | 0.1 | 0.0625 |
| $\lambda$ with $B_{50}=k$ | 0.0194 | 0.0388 | 0.0777 | 0.1553 | 0.1941 | 0.3106 |

This whole-line derivative bandwidth describes transition sharpness. It does
not substitute for the tanh's actual Fourier coefficients on $[-1,1]$:
boundaries, center placement, signs, and cancellation all matter. The
frequency-contribution analysis below uses the actual finite-domain features.
In particular, integration by parts introduces an endpoint term in a tanh's
finite-domain Fourier coefficients. A unit with small $B_{50}$ can therefore
have higher-frequency projections that cancel against other units. A single
neuron need not obey the periodic boundary behavior of the target sum.

## Individual trajectories for all targets

<figure>
  <img src="figures/slope_trajectories_runge.png" alt="Individual Runge slope magnitudes from 1k to 100k for both slope factors and both seeds" style="max-width: 100%;">
  <figcaption><strong>Figure 2.</strong> Runge. Each faint line follows the same neuron from 1k through 100k; black is the unweighted median. Both seeds are separate. The weak arm maintains several small-scale populations, while the strong arm stays concentrated near lambda 1.4 with gradual broadening of some units. The broad separation of their slope scales persists despite continued movement.</figcaption>
</figure>

<figure>
  <img src="figures/slope_trajectories_mixed.png" alt="Mixed-target slopes with reference levels for frequencies 1 and 10" style="max-width: 100%;">
  <figcaption><strong>Figure 3.</strong> Mixed. Small- and large-slope populations are visible under 1/h. Neurons continue entering the larger-scale population after 20k while some already-steep units broaden. Dashed horizontal lines show B50 equal to 1 and 10; they are reference levels, not inferred frequency assignments. The strong arm remains concentrated at substantially sharper transitions.</figcaption>
</figure>

<figure>
  <img src="figures/slope_trajectories_three_sine.png" alt="Three-sine slope trajectories and derivative-bandwidth references" style="max-width: 100%;">
  <figcaption><strong>Figure 4.</strong> Three sines. The weak arm recruits many small-slope neurons into a common larger-scale population, then its median slope decreases in the later part of training. A few nearly flat or intermediate units remain. There are no three prominent populations aligned with the three reference levels. The strong arm also has substantial slope movement, at larger scales.</figcaption>
</figure>

<figure>
  <img src="figures/slope_trajectories_five_sine.png" alt="Five-sine slope trajectories and derivative-bandwidth references" style="max-width: 100%;">
  <figcaption><strong>Figure 5.</strong> Five sines. The same recruitment and later broadening pattern occurs. The large jump in the seed-0 median shortly after 20k reflects enough individual neurons joining the upper population to move the median; it is not a simultaneous jump of every neuron. The strong seed-0 trajectory has a burst of late slope movement, so a universal description of this arm as motionless is particularly inappropriate.</figcaption>
</figure>

**Table 4. Matching center–slope snapshots from the parent analysis.** Each
linked figure shows learned center on the horizontal axis and $|h\gamma_j|$
on the vertical axis at 1k, 20k, 50k, and 100k, with both seeds and contribution
weights. These complement the identity-preserving time histories above.

| Runge | Mixed | Three sines | Five sines |
|---|---|---|---|
| [Center–slope snapshots](../figures/geometry_runge.png) | [Center–slope snapshots](../figures/geometry_mixed.png) | [Center–slope snapshots](../figures/geometry_three_sine.png) | [Center–slope snapshots](../figures/geometry_five_sine.png) |

## Do different frequencies use different populations?

For each neuron and target frequency, let $a_{jk}$ and $b_{jk}$ be the
projections of its executed output $c_j\tanh(\gamma_j(x-x_j))$ onto
$\sqrt2\sin(2\pi kx)$ and $\sqrt2\cos(2\pi kx)$, respectively. The inner
product is the mean over the same 32,768 midpoint samples as the parent report.
Define

$$
w_{jk}=\frac{\sqrt{a_{jk}^2+b_{jk}^2}}
{\sum_\ell\sqrt{a_{\ell k}^2+b_{\ell k}^2}},
\qquad O_{kr}=\sum_j\min(w_{jk},w_{jr}).
$$

The magnitude weights give a monotone population summary and include phase
leakage. They deliberately ignore cancellation and do not allocate explained
energy or error reduction. $O_{kr}$ compares the actual neuron identities,
so similar scale distributions alone cannot force high overlap.

**Table 5. Bandwidth medians weighted by frequency-projection magnitudes at
100k, for $1/h$.** Frequencies are in the listed order; all bandwidths use
cycles per unit $x$. Despite different target frequencies, the contributing
populations have very similar median bandwidths within each run.

| Target | Frequencies | Seed 0 bandwidth medians | Seed 1 bandwidth medians |
|---|---|---|---|
| Mixed | 1, 10 | 27.3, 28.6 | 28.2, 27.9 |
| Three sines | 1, 4, 16 | 110.9, 107.9, 111.2 | 93.0, 92.5, 94.2 |
| Five sines | 1, 2, 4, 8, 16 | 88.7, 88.6, 84.9, 80.1, 86.6 | 90.6, 91.0, 92.7, 91.7, 96.1 |

For $1/h$, pairwise neuron overlaps are 0.799–0.808 on mixed,
0.690–0.735 on three sines, and 0.688–0.838 on five sines, with ranges
taken over the measured pairs and both seeds. These are shared populations,
not nearly disjoint frequency groups. The strong arm also has substantial
overlap: 0.833, 0.676–0.767, and 0.652–0.884, respectively.

<figure>
  <img src="figures/bandwidth_contributions_mixed.png" alt="Cumulative frequency-projection magnitudes versus neuron bandwidth on mixed at 100k" style="max-width: 100%;">
  <figcaption><strong>Figure 6.</strong> Mixed at 100k. Each colored curve accumulates projection magnitudes from neurons with bandwidth below the horizontal threshold, normalized separately for that frequency. Dotted lines mark the target frequencies; shading spans their range. The weak arm has a smaller-bandwidth contribution population, but both frequency curves pass through it. This supports multiscale structure without a clean low-frequency/high-frequency assignment.</figcaption>
</figure>

On mixed with $1/h$, neurons with $B_{50}\le10$ account for about 21–29%
of the projection magnitude, depending on frequency and seed. Their net
normalized sine amplitudes are only $(-0.015,-0.004)$ for seed 0 and
$(0.153,0.075)$ for seed 1, in frequency order $(1,10)$. Thus visible
small-scale structure does not mean it independently supplies the low sine;
much of its output cancels.

<figure>
  <img src="figures/bandwidth_contributions_three_sine.png" alt="Three-sine frequency contributions share a common larger-bandwidth population at 100k" style="max-width: 100%;">
  <figcaption><strong>Figure 7.</strong> Three sines at 100k. The curves for all three frequencies overlap strongly, and their main rise lies beyond the largest target frequency. Under 1/h, more than 98.8% of each frequency's projection magnitude comes from neurons with B50 above 16. The strong arm uses an even broader range of derivative bandwidths.</figcaption>
</figure>

<figure>
  <img src="figures/bandwidth_contributions_five_sine.png" alt="Five-sine frequency contributions share a common larger-bandwidth population at 100k" style="max-width: 100%;">
  <figcaption><strong>Figure 8.</strong> Five sines at 100k. All five curves rise within strongly overlapping bandwidth ranges. Under 1/h, more than 99.2% of every frequency's projection magnitude is supplied by neurons with B50 above 16. Similar curves do not imply equally accurate runs: the two weak-arm seeds have very different executed and refit errors.</figcaption>
</figure>

Cancellation is sizeable, especially for low frequencies. In five-sine
$1/h$ seed 0, the sum of absolute sine-1 projections is 22.6 times the
target sine-1 coefficient, while their signed sum is approximately one
target coefficient. For frequency 16, the corresponding absolute sum is
about 1.4. These are coordinated superpositions of broad-spectrum units;
the five target frequencies do not map to five separate slope bands.
The [signed contribution plots](../figures/contributions_five_sine.png)
and [frequency-error plots](../figures/frequency_errors_five_sine.png)
remain necessary complements to the magnitude distributions.

## What this says about the optimization mechanism

The evidence supports **greater useful joint adaptation** under $1/h$ on the
sinusoidal targets. It does not support equating useful adaptation with a
larger slope displacement: $1/h^2$ often moves slopes farther and has worse
dictionary progress. The stronger center redistribution under $1/h$ is a
concrete candidate for part of its advantage, alongside the different
scale populations and readout dynamics.

Sharper units have narrower spatial gradient support:

$$
\frac{\partial f}{\partial x_j}
=-c_j\gamma_j\operatorname{sech}^2(\gamma_j(x-x_j)),
\qquad
\frac{\partial f}{\partial\gamma_j}
=c_j(x-x_j)\operatorname{sech}^2(\gamma_j(x-x_j)).
$$

This makes an effect of feature overlap on useful geometry gradients
plausible. However, the center derivative also grows in peak magnitude
with $|\gamma|$, and the actual update depends on coefficients, residuals,
and Adam moments. The saved movement correlations do not identify which
effect causes the difference. Separating them would require a controlled
intervention at a shared checkpoint, rather than assigning causality from
these trajectories alone.

The observations also distinguish two hypotheses: **task-dependent scale
acquisition is visible**, while **one distinct slope population per sine
frequency is not**. A distribution can contain multiple layers without
those layers being independent frequency modules. Neither returning every
unit to $\lambda=0.25$ nor splitting into exactly the target's number of
sines is required by the representation.

## Evidence and verification

This is a post-hoc analysis of all 16 saved trajectories. No run was selected
or excluded based on its outcome. Movement records cover 0k–20k, 20k–100k,
50k–100k, and 95k–100k; bandwidth records cover 20k, 50k, and 100k. The
figures preserve both seeds separately. The parent report's SVD-cutoff
sensitivity and two-seed limitations continue to apply.

[motion.json](motion.json) contains all 64 interval records, including
signed and magnitude displacement, per-update paths, direction of magnitude
change, sign reversals, and center controls. [bandwidth.json](bandwidth.json)
contains 48 checkpoint summaries, quantiles, overlap matrices, and signed
and unsigned per-frequency accounting. [verification.json](verification.json)
records constants, checks, and hashes of both inputs and the analysis script.

Verification checks Fourier-response quadrature, half-amplitude scaling,
phase/translation invariance of the response magnitude, shared versus
disjoint synthetic frequency populations, reconstruction of saved mode
coefficients, and net-displacement bounds from the accumulated paths.
The experiment test suite passed **146 tests with 5 skips**; both focused
bandwidth tests also pass after the final analysis changes. All eight new
figures were inspected, including common-axis bounds for both slope factors.

From the repository root, regenerate the evidence and figures with:

```sh
.venv/bin/python -m experiments.expD06_fixed_center_scales.phase_space_bandwidth
.venv/bin/python -m pytest -q tests/test_expD06_bandwidth.py
```

The [analysis source](../../../../../experiments/expD06_fixed_center_scales/phase_space_bandwidth.py)
consumes only the curated checkpoint JSON and neuron NPZ from the parent
study. It produces data and figures; this report is authored directly.
