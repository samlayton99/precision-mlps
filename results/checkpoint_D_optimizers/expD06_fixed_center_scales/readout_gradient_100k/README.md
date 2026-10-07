# Readout-dependent slope learning from paired initialization

This experiment asks whether removing the explicit readout magnitude from
the slope update makes useful scale acquisition easier, and whether doing
so changes the appropriate base rate and readout/slope balance. The comparison
starts every method at the same physical parameters and zero Adam moments.
Each method then builds its own complete trajectory and moment history.

**Completed October 7, 2026:** 144 rate-ablation trajectories and 36
fixed-setting transfer trajectories, all finite at 100k. Removing or softening
the readout gate changes later geometry movement, and can accelerate useful
acquisition, but does not give a uniform accuracy improvement across targets
and seeds. The fixed-initial-gain pre control is competitive, making Adam's
epsilon effect an essential part of the interpretation.

Every rule selects base rate $10^{-3}$ and readout factor $\sqrt h$ in the
declared search. The pre-Adam rules retain slope factor $1/h$; both post-Adam
rules need the smaller $1/\sqrt h$ factor. Evolving post gains materially help
on phase-shifted five sines, but their early dictionary acquisition and later
recovery must be distinguished from uninterrupted improvement. None of the
180 trajectories reaches a complete 2k training window below $10^{-8}$ under
this constant-rate protocol.

**Table 1. Quantities used in this report. Training differentiates half-MSE; all reported errors are MSE.**

| Quantity | Meaning |
|---|---|
| $c_j,\gamma_j,x_j$ | Physical readout, signed slope and center |
| $h=2/467$ | Construction spacing at total width 512, including halos |
| $\lambda_j=\lvert h\gamma_j\rvert$ | Absolute relative scale; larger values mean narrower tanh transitions |
| $W_t$ | Arithmetic mean training MSE over the last 2,000 updates ending at $t$ |
| $E_t$ | Executed checkpoint MSE on 32,768 midpoint samples |
| $R_t$ | MSE on the same midpoint grid after a detached readout refit, primary SVD cutoff $10^{-12}$ |
| Activity | $\lvert c_j\rvert\operatorname{std}[\tanh(\gamma_j(x-x_j))]$ on the midpoint grid |
| Net / path motion | RMS displacement between two states / sum of per-update RMS displacements |
| Initial gain | A multiplier computed once from the initial readouts; slopes and centers still train |

## Controlled intervention

The model remains

$$
\widehat f(x)=c_0+\sum_{j=1}^{512}c_j\tanh\bigl(\gamma_j(x-x_j)\bigr).
$$

All methods use full-batch FP64 Adam, $\beta_1=0.9$, $\beta_2=0.999$ and
the same numerical epsilon $10^{-8}$. Centers train directly in $x_j$ and
slopes in signed $\gamma_j$. Only the slope update changes. Readout, bias and
center moments receive ordinary physical gradients. Rate coefficients are
constant; the evolving post-Adam gain is explicitly state dependent. There
are no schedules, optimizer resets, clipping, projections or live refits.

With residual $r_a=\widehat f(x_a)-f(x_a)$, the physical slope gradient is

$$
\partial_{\gamma_j}L=c_jS_j,\qquad
S_j=\frac1M\sum_a r_a(x_a-x_j)
\operatorname{sech}^2\!\bigl(\gamma_j(x_a-x_j)\bigr).
$$

The implementation computes $S_j$ directly, using the established stable
tanh derivative. It never divides a gradient by a potentially zero readout.
Define

$$
P_j(c_j)=\frac1{\sqrt{c_j^2+(0.1\alpha_j)^2}},\qquad
P_{j,0}=P_j(c_j(0)),
$$

where $\alpha_j$ is the fixed construction allowance, including the existing
halo corrections. The evolving gain is evaluated before each update. The
output bias is excluded from this slope multiplier.

**Table 2. Six independently trained rules. “Pre” modifies the input to Adam's slope moments; “post” multiplies the resulting normalized direction.**

| Rule | Slope moment input | Gain after Adam |
|---|---|---|
| Ordinary | $c_jS_j$ | 1 |
| Hard sign, pre | $\operatorname{sign}(c_j)S_j$ | 1 |
| Soft sign, pre | $c_jP_jS_j$ | 1 |
| Soft sign, post | $c_jS_j$ | $P_j$ |
| Initial gain, pre | $P_{j,0}c_jS_j$ | 1 |
| Initial gain, post | $c_jS_j$ | $P_{j,0}$ |

Hard sign uses $\operatorname{sign}(0)=0$. The two initial-gain controls train
from update zero and retain their initial gain throughout. They test whether
the evolving allocation adds value beyond its initial allocation. They do
not freeze the geometry or import a trained state.

For a fixed positive gain $P_{j,0}$ and zero initial moments, multiplying
every gradient input by that gain rescales the first moment by $P_{j,0}$ and
the second by $P_{j,0}^2$. Dividing through shows that its effect is equivalent
to replacing the physical slope epsilon by $\epsilon/P_{j,0}$. It cancels
when epsilon is zero. Evolving gains can also change the balance of past and
present gradients. A post-Adam gain directly enlarges the step and need not
behave like the corresponding pre-Adam rule.

The actual initial gains have medians 256 and 208 in seeds 0 and 1. The
equivalent physical-epsilon medians for the initial-gain pre control are
$3.91\times10^{-11}$ and $4.80\times10^{-11}$, versus ordinary Adam's
$10^{-8}$. The [initial-gain audit](initial_gain_audit.json) records the full
quantile summaries. This is a substantial threshold change, not a control
that must be numerically identical to ordinary Adam.

These modifications remove or soften the explicit coefficient magnitude in
the update. They do not remove the residual's readout dependence, nor the
loss of derivative signal when a feature saturates. More slope movement
alone therefore cannot establish a better learning rule.

## Rates, targets and paired starts

Let $\eta_c=\eta A$ apply to every readout and the bias,
$\eta_\gamma=\eta B$ before any post-Adam gain, and
$\eta_x=\eta\sqrt h$. Changing the base rate changes all three rates.
Changing the readout or slope factor at base $10^{-3}$ leaves the center
rate fixed.

**Table 3. Identical six-cell search for every rule. R0, Rh, Gsmall and Bothsmall form the complete 2×2 readout/slope-factor comparison at base $10^{-3}$.**

| Cell | Base $\eta$ | Readout $A$ | Slope $B$ | Physical readout/bias rate | Physical slope rate | Physical center rate |
|---|---:|---|---|---:|---:|---:|
| R0 | 1e-3 | $\sqrt h$ | $1/h$ | 6.54420e-5 | 0.233500 | 6.54420e-5 |
| Rlow | 3e-4 | $\sqrt h$ | $1/h$ | 1.96326e-5 | 0.070050 | 1.96326e-5 |
| Rhigh | 3e-3 | $\sqrt h$ | $1/h$ | 1.96326e-4 | 0.700500 | 1.96326e-4 |
| Rh | 1e-3 | $h$ | $1/h$ | 4.28266e-6 | 0.233500 | 6.54420e-5 |
| Gsmall | 1e-3 | $\sqrt h$ | $1/\sqrt h$ | 6.54420e-5 | 0.015281 | 6.54420e-5 |
| Bothsmall | 1e-3 | $h$ | $1/\sqrt h$ | 4.28266e-6 | 0.015281 | 6.54420e-5 |

This is a bounded physical-rate search at one width. It neither tests a width
scaling law nor establishes globally optimal rates for each rule. The base
range brackets the previous $10^{-3}$ anchor by roughly three. The smaller
slope factor reduces the physical slope coefficient by $\sqrt h\approx0.0654$.
Post-Adam gains can still make the applied steps much larger than those of
ordinary Adam at that smaller coefficient. A boundary selection is reported
without automatically expanding the grid.

For ordinary construction neurons, typical initial readouts and the soft
floor are $O(h)$, hence $P_j=O(1/h)$. Combining this post-Adam gain with
$B=1/h$ gives an effective startup multiplier of order $1/h^2$. This scale
calculation explains why adding the gain can recreate a large initial
displacement. It does not predict the eventual bandwidth, and a pre-Adam
gain does not obey the same step-size calculation because Adam normalizes
its moment input.

Rate discovery uses `mixed` and `five_sine`: six rules × six cells × two
targets × seeds 0 and 1 = 144 trajectories. Each rule then selects **one**
cell by the geometric mean of its four $W_{100k}$ values across both targets
and seeds. Eligibility requires four finite complete trajectories. Exact
ties follow Table 3 order. Neither detached refits nor midpoint errors enter
selection. The selected cell is fixed before training `runge`,
`five_sine_phase` and `wavepacket`, giving another 36 trajectories if every
rule has an eligible cell.

The exact target formulas and continuous unit-RMS normalizations are retained
from the [function-sweep protocol](../function_sweep_100k/PROTOCOL.md#target-definitions).
Mixed contains frequencies 1 and 10 with unequal amplitudes. The five-sine
targets use frequencies 1, 2, 4, 8 and 16, with phases zero or $j\pi/7$.
All targets use the same 7,473 uniform endpoint-inclusive training points on
$[-1,1]$, without mean subtraction. Transfer functions have appeared in
earlier studies; this measures transfer of a fixed setting to additional
known functions, rather than unseen-target generalization. The same two
seeds provide paired initialization variability, not a separate confirmation
seed set.

Every trajectory uses the scale-aware physical initialization. With
$s_W=\sqrt{2/(W+1)}$ and independent standard-normal draws $z_j,\xi_j$,

$$
\gamma_j(0)=\frac53s_W\lvert z_j\rvert,\qquad
c_j(0)=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j),\qquad c_0(0)=0.
$$

Centers begin in the existing construction formation. Each seed's arrays
are identical across targets, rules and cells, with zero Adam moments.
Construction reference scale 0.25 defines the allowances; it does not set
the initial or desired learned $h\gamma$. Short benchmark updates are retained
within their own trajectories. Exact resumes preserve the same run's state;
no modified method starts from another method's trained checkpoint.

## Interpreting the diagnostics

Moving left in an $(R,E)$ plot improves the detached approximation available
from the current geometry. Moving down improves the executed model. The
diagonal is $E=R$. A small gap can describe a good dictionary or a poor one;
its meaning depends on the absolute refit error and its change with age.
The phase plot uses instantaneous checkpoint errors, while $W_t$ averages
training oscillations. A favorable executed endpoint need not imply a good
last-2k score.

Detached refits use the original training points and fixed metric
$D=\operatorname{diag}(\sqrt\alpha)$, with relative SVD cutoffs
$10^{-10},10^{-12},10^{-14}$. The primary diagnostic is $10^{-12}$.
Retained ranks and physical coefficient norms accompany every error.
Cutoff-dependent gains or gains requiring very large coefficients need that
qualification; $R$ is not an exact global lower bound. None of these fits
changes live training or Adam moments.

There are 21 refit ages: 0, 1k, 5k, 10k, 20k, then every 5k to 100k.
Every terminal executed model and all three terminal refits are additionally
evaluated on 65,536 midpoint samples. These grids diagnose approximation
and sampling sensitivity; they are not a model-selection split.

Full parameter and moment states are saved at initialization, 100 updates,
every 1k and the terminal age. Per-update traces retain loss, slope/center
motion, physical gradient norms, factor-free slope signal, moment-input norm,
applied gain and epsilon-dominated fractions. The latter count coordinates
whose bias-corrected second-moment square root is at most $10^{-8}$. Trace
gradient quantities refer to the state before the update; trace loss refers
to the state after it.

Epsilon fractions use each rule's actual moment input, so input rescaling can
change the fraction directly. The common-unit factor-free signal $S_j$ is
shown separately. Signal norms also depend on the current residual and
feature derivatives; neither norm nor epsilon fraction is a standalone
measure of useful geometry.

Startup and later net movements are compared with cumulative path length.
Count-weighted and activity-weighted scale distributions supplement the
signed neuron slopes and centers. Changing activity weights can move a
weighted median without changing any slope, which is why the raw geometry
panels and net displacements remain necessary.

Refit changes measure the joint effect of slopes and centers. Although only
the slope rule is modified, the resulting residual changes subsequent center
and readout gradients as well. This campaign does not isolate a causal slope
contribution from a center contribution after the trajectories diverge.

For sine-family targets, frequency errors measure the sine/cosine coefficient
pair jointly, relative to that frequency's target amplitude. Contribution
CDFs use the magnitude of each neuron's frequency-pair contribution before
cancellation. They describe which scales contribute; they do not assign
each tanh neuron a unique frequency or establish five independent layers.
The projection uses the finite interval, so boundary contributions from
individual tanh features can overlap across frequencies and cancel in the
sum. Nearly coincident magnitude CDFs do not establish identical functional
roles for the neurons.

The [execution protocol](../../../../experiments/expD06_fixed_center_scales/READOUT_GRADIENT_STUDY.md)
records the complete scope and selection rule. The
[endpoint CSV](analysis/all_endpoints.csv) retains both seeds' $W_{20k}$,
$W_{50k}$, $W_{100k}$ and first complete windows below every declared
threshold. The [numeric summary](analysis/summary.json) adds 314 paired
comparisons, motion intervals and terminal refits; the
[checkpoint evidence](analysis/all_checkpoints.json) retains all three
cutoffs and their coefficient norms throughout each trajectory.

## Rate ablation: the placement changes the appropriate slope rate

All 144 discovery trajectories reach 100k with finite states. Every rule
selects base rate $10^{-3}$ and readout factor $\sqrt h$. Ordinary Adam and
the three pre-Adam rules select R0, retaining slope factor $1/h$. Both
post-Adam rules select Gsmall, with slope factor $1/\sqrt h$.

**Table 4. Geometric mean of the four discovery $W_{100k}$ values, with equal weight for both targets and both seeds. Bold marks the selected cell within each rule. Individual outcomes remain separate in Figures 1 and 2.**

| Rule | R0 | Rlow | Rhigh | Rh | Gsmall | Bothsmall |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | **1.02e-6** | 1.32e-4 | 3.55e-6 | 1.90e-6 | 2.13e-4 | 1.59e-3 |
| Hard sign, pre | **9.40e-7** | 1.84e-4 | 4.23e-6 | 1.68e-5 | 1.61e-3 | 7.77e-4 |
| Soft sign, pre | **9.12e-7** | 2.16e-4 | 4.04e-6 | 2.36e-5 | 1.03e-3 | 1.95e-3 |
| Soft sign, post | 6.72e-4 | 8.86e-5 | 1.53e-3 | 4.78e-3 | **8.82e-7** | 5.90e-4 |
| Initial gain, pre | **7.27e-7** | 3.75e-5 | 3.69e-6 | 2.26e-5 | 2.43e-3 | 2.25e-3 |
| Initial gain, post | 8.10e-4 | 2.27e-4 | 1.78e-3 | 5.78e-3 | **5.54e-6** | 3.19e-3 |

Retuning the slope factor changes the post-Adam result substantially. For
soft sign after Adam, moving from R0 to Gsmall lowers the pooled error by
about 762×. For the initial-gain post control, the reduction is about 146×.
Both choose the smallest slope coefficient in this grid, so the study does
not locate their optimum below that boundary.

The selected evolving rules give only modest pooled improvements over
ordinary Adam on discovery. The initial-gain pre control has the lowest
pooled score. These four-outcome scores do not establish a general ranking
or show that an evolving allocation is necessary. The transfer stage fixes
the selected cells before examining the additional functions.

The readout-factor result is also conditional on target and horizon. With
ordinary Adam, switching from R0 to Rh improves mixed's final-window error
in both seeds, but worsens five sines in both. The pooled selection therefore
retains $\sqrt h$. Slowing the readout cannot be classified as uniformly
better from this 100k comparison.

<figure>
  <img src="figures/rates_window.png" alt="Final trailing-window MSE for every rule and rate cell, with separate panels for each discovery target and seed" style="max-width: 100%;">
  <figcaption>Figure 1. All 144 discovery outcomes. The common six-cell grid exposes the different rate sensitivity of pre- and post-Adam rules. Smaller values are better; color scales are shared across panels.</figcaption>
</figure>

<figure>
  <img src="figures/rates_refit.png" alt="Detached terminal refit MSE for every discovery rule and rate cell on both targets and seeds" style="max-width: 100%;">
  <figcaption>Figure 2. Available detached accuracy at the terminal geometries, using the primary cutoff 10⁻¹². These errors did not select the rates. Small values must be read together with the other cutoffs and coefficient norms.</figcaption>
</figure>

## A common-rate check: movement and useful geometry differ

Mixed at R0 provides a direct comparison with the established rates:
$\eta=10^{-3}$, readout factor $\sqrt h$, slope factor $1/h$ and center
factor $\sqrt h$. The post-Adam gains produce much larger initial
displacements and much poorer final errors. They also continue to move
later. The important observation is the almost unchanged refit floor,
rather than literally frozen parameters.

**Table 5. Mixed at common rate cell R0. Each entry is seed 0 / seed 1. Net motion is RMS signed $h\gamma$ displacement over the stated interval. A refit ratio above one means improvement from 50k to 100k at the primary cutoff.**

| Rule | $W_{100k}$ | Net slope motion, 0–100 | Net slope motion, 50k–100k | $R_{50k}/R_{100k}$ |
|---|---:|---:|---:|---:|
| Ordinary | 5.68e-7 / 6.19e-7 | 0.00977 / 0.00828 | 0.0297 / 0.0430 | 81.1 / 9.47 |
| Hard sign, pre | 4.81e-7 / 6.20e-7 | 0.00857 / 0.00685 | 0.121 / 0.102 | 0.149 / 12.3 |
| Soft sign, pre | 8.03e-7 / 6.51e-7 | 0.00912 / 0.00742 | 0.0819 / 0.0695 | 0.259 / 0.166 |
| Soft sign, post | 4.24e-5 / 5.18e-6 | 2.90 / 2.66 | 0.228 / 0.213 | 1.00 / 1.01 |
| Initial gain, pre | 5.90e-7 / 6.00e-7 | 0.00978 / 0.00829 | 0.0825 / 0.0861 | 239 / 19.4 |
| Initial gain, post | 4.25e-5 / 5.17e-6 | 2.70 / 2.50 | 0.135 / 0.110 | 1.00 / 1.00 |

Hard and soft sign before Adam produce more late slope movement here, but
they do not consistently improve executed accuracy or the primary refit.
The very small refit differences require a cutoff qualification: hard sign
in seed 0 improves from 50k to 100k by factors 5.73 and 6.15 at cutoffs
$10^{-10}$ and $10^{-14}$, even though it worsens at $10^{-12}$.
This is not a cutoff-independent ranking of the dictionaries. The
post-Adam plateau, by comparison, is present at all three cutoffs.

The initial-gain pre control also has substantially more late motion than
ordinary Adam while retaining similar executed accuracy. Its algebraic
equivalence to a smaller coordinate-dependent epsilon means that extra
motion alone cannot establish a benefit from an evolving allocation.

Distributions matter as well. For mixed seed 0 at R0, hard sign raises the
count median scale from ordinary Adam's 0.0436 to 0.135, while its
activity-weighted median is 0.211 versus ordinary Adam's 0.242. Growing more
neurons to larger scales is not the same as moving the scales carrying most
of the activity weight. The full neuron panels and contribution CDFs retain
that distinction.

## Five sines: useful acquisition can precede executed fitting

The five-sine comparison shows both the promise and the seed dependence of
removing the readout gate. At the common R0 rates, hard sign in seed 0 has
much worse executed fitting at 20k, but a substantially better detached
dictionary. By 100k it also has lower executed error. Seed 1 reverses the
terminal ranking: hard sign is worse in both executed and refit error.
The terminal refit ranking against ordinary Adam is the same at all three
cutoffs in each seed, although its magnitude depends on the cutoff.

**Table 6. Five equal sines at R0. Each entry is seed 0 / seed 1. The 20k and 100k columns distinguish acquisition of available dictionary accuracy from fitting it during training.**

| Rule | $W_{20k}$ | $R_{20k}$ | $W_{100k}$ | $R_{100k}$ |
|---|---:|---:|---:|---:|
| Ordinary | 1.18e-4 / 1.13e-2 | 2.22e-5 / 9.91e-4 | 1.75e-6 / 1.78e-6 | 8.28e-7 / 1.02e-6 |
| Hard sign, pre | 1.50e-3 / 4.22e-3 | 4.27e-7 / 2.83e-4 | 5.51e-7 / 4.77e-6 | 3.41e-8 / 3.53e-6 |
| Soft sign, pre | 4.29e-3 / 7.49e-3 | 2.85e-6 / 1.98e-4 | 1.04e-6 / 1.27e-6 | 3.36e-7 / 6.26e-7 |
| Initial gain, pre | 4.81e-5 / 3.81e-3 | 8.39e-6 / 1.11e-5 | 9.08e-7 / 8.66e-7 | 3.35e-7 / 2.45e-7 |

Soft sign before Adam improves final executed fitting over ordinary Adam
in both seeds here, but the fixed initial-gain pre control does at least as
well. Both evolving pre rules keep changing slope magnitudes after 50k;
their net RMS changes are 0.110 / 0.177 for hard sign and 0.155 / 0.247 for
soft sign, versus 0.0696 / 0.109 for ordinary Adam. The fixed initial-gain
control moves by 0.219 / 0.222. Continued movement is present in all four,
and greater movement does not give a consistent accuracy ordering.

Hard sign's two activity-weighted terminal median scales are almost equal,
0.534 and 0.533, despite a roughly 103× difference in primary refit error.
A typical bandwidth therefore does not summarize the quality of the joint
slope/center dictionary. The full distributions and neuron locations remain
necessary to interpret a trajectory.

The refits also require large readouts. For example, seed 0's terminal
primary coefficient norms are $3.16\times10^6$ for ordinary Adam and
$4.54\times10^5$ for hard sign. These diagnostics compare dictionaries
under the stated truncated solve; they do not promise that live readout
optimization can realize the reported errors easily.

At the smaller Gsmall slope rate, soft sign after Adam follows a different
trajectory. Its seed-0 primary refit is already $2.55\times10^{-6}$ at 1k,
worsens to $1.87\times10^{-5}$ at 20k, then improves to
$4.35\times10^{-6}$ at 50k and $1.74\times10^{-6}$ at 100k. Seed 1 has
the same deterioration-and-recovery pattern. Thus there is real late
improvement, but substantial available accuracy was also obtained at
startup. It is not evidence of uniformly improving acquisition throughout
training. The initial-gain post control instead plateaus near
$3.18\times10^{-3}$ in seed 0, while seed 1 reaches a
$2.19\times10^{-6}$ final training window. The evolving post gain helps
especially in the unfavorable seed; this does not make it the best method
overall.

<figure>
  <img src="figures/details_five_sine_selected.png" alt="Both five-sine seeds with each rule's selected rates, showing executed/refit trajectories, loss histories and scale distributions" style="max-width: 100%;">
  <figcaption>Figure 3. Five-sine trajectories at the discovery-selected cells. The pre-Adam rules use R0 and post-Adam rules use Gsmall. Hard sign's terminal advantage reverses between seeds. The initial-gain post plateau in seed 0 remains close to its detached refit.</figcaption>
</figure>

<figure>
  <img src="figures/geometry_five_sine_selected_s0.png" alt="All 512 signed slopes and centers in five-sine seed zero at four ages for each selected rule" style="max-width: 100%;">
  <figcaption>Figure 4. The corresponding seed-0 neuron geometry. Color measures executed activity, and crosses mark negative slopes. Most activity lies in a broad band of relatively narrow transitions. These panels do not show five distinct frequency-specific layers. Both seeds and per-frequency diagnostics are linked below.</figcaption>
</figure>

## Fixed-setting transfer

**Table 7. Final trailing-2k training MSE at each rule's single selected cell. Each entry is seed 0 / seed 1. Mixed and five sines selected the cells; the other three targets used those fixed choices. These are executed errors, not detached refits.**

| Rule and selected cell | Mixed | Five sines | Runge | Phase-shifted five sines | Wavepacket |
|---|---:|---:|---:|---:|---:|
| Ordinary, R0 | 5.68e-7 / 6.19e-7 | 1.75e-6 / 1.78e-6 | 2.68e-7 / 2.64e-7 | 1.04e-4 / 6.47e-6 | 6.01e-7 / 5.90e-7 |
| Hard sign, pre, R0 | 4.81e-7 / 6.20e-7 | 5.51e-7 / 4.77e-6 | 3.26e-7 / 3.32e-7 | 2.57e-6 / 1.54e-5 | 5.89e-7 / 1.48e-6 |
| Soft sign, pre, R0 | 8.03e-7 / 6.51e-7 | 1.04e-6 / 1.27e-6 | 3.49e-7 / 3.25e-7 | 1.39e-5 / 1.36e-5 | 5.92e-7 / 5.58e-7 |
| Soft sign, post, Gsmall | 4.07e-7 / 3.79e-7 | 2.37e-6 / 1.65e-6 | 3.63e-7 / 3.52e-7 | 3.77e-6 / 2.73e-6 | 1.31e-6 / 9.61e-7 |
| Initial gain, pre, R0 | 5.90e-7 / 6.00e-7 | 9.08e-7 / 8.66e-7 | 3.10e-7 / 3.07e-7 | 5.46e-6 / 3.57e-6 | 5.76e-7 / 5.43e-7 |
| Initial gain, post, Gsmall | 3.69e-7 / 3.67e-7 | 3.18e-3 / 2.19e-6 | 3.24e-7 / 3.60e-7 | 2.60e-3 / 3.85e-4 | 6.00e-7 / 6.23e-7 |

Runge is a counterexample to interpreting continued motion as useful
acquisition by itself. Ordinary Adam gives the lowest final-window error in
both seeds, $2.68\times10^{-7}$ and $2.64\times10^{-7}$. All modified rules
finish between $3.07\times10^{-7}$ and $3.63\times10^{-7}$. Yet from 50k to
100k, hard sign moves the slopes by 0.0549 / 0.0465 and soft sign by
0.0465 / 0.0385 in net RMS $h\gamma$, compared with ordinary Adam's
0.00697 / 0.00744. The greater motion does not improve the executed score.

All 12 Runge dictionaries already have very small terminal primary refit
errors, between $4.27\times10^{-24}$ and $7.13\times10^{-21}$. Their refit
coefficient norms are only 0.371–2.40. Thus the large executed/refit gap here
does not require enormous detached coefficients. Available approximation
capacity is much better than the constant-rate optimizer's executed fit.
Ranking the tiny refits within this range is not a useful way to rank the
training rules; the cutoff and numerical evaluation affect those values.

The Runge path lengths also exceed net displacements substantially. For
hard sign in seed 0, the late slope path is 1.82 while the net displacement
is 0.0549. A long accumulated path cannot be counted as acquisition of a
correspondingly large new scale. The signal plots show that the pre rules
substantially change Adam's moment inputs and epsilon fractions, but the
common-unit factor-free signal and executed accuracy do not inherit a
matching improvement.

<figure>
  <img src="figures/details_runge_selected.png" alt="Runge phase trajectories and distributions under all six selected rules, with large executed versus detached-refit gaps in both seeds" style="max-width: 100%;">
  <figcaption>Figure 5. Runge at the fixed selected settings. All rules have far more detached fitting capacity than their executed errors use. Continued changes in the count median scale do not produce a corresponding decrease in the training window.</figcaption>
</figure>

Phase-shifted five sines gives a different result. At the shared Gsmall
rates, evolving soft-post gains reduce $W_{100k}$ relative to initial gains
held fixed by about 689× in seed 0 and 141× in seed 1. The improvement also
appears in the detached geometry at all three cutoffs. The fixed-gain runs
remain close to poor refit floors, while the evolving-gain runs reach
primary refits $3.19\times10^{-6}$ and $2.16\times10^{-6}$.

This is evidence that gain evolution matters within the tested post-Adam
family. It does not isolate local neuron allocation from overall step
moderation: both change together. For example, seed 0's median core gain
falls from 261 at initialization to 47.9 at 1k, 15.1 at 20k and 13.2 at
100k. Holding the initial gain fixed omits that substantial reduction in
the slope multiplier. A global gain schedule trained from scratch would
be a separate control for that distinction.

The soft-post trajectory again acquires a strong dictionary very early,
then loses and recovers accuracy. In seed 0 its primary refit changes from
$3.22\times10^{-6}$ at 1k to $9.89\times10^{-4}$ at 20k, then
$2.83\times10^{-5}$ at 50k and $3.19\times10^{-6}$ at 100k. Its late
improvement is real, but does not substantially surpass its 1k capacity.
The late gain should therefore be described as recovery, not evidence of
monotonically improving scale acquisition.

Hard sign before Adam improves on ordinary Adam in seed 0 but worsens in
seed 1, as on unshifted five sines. Soft sign before Adam also reverses
between seeds on this target. The initial-gain pre control improves on
ordinary Adam in both seeds. Evolving pre-Adam readout dependence is
therefore not needed for every observed improvement in this comparison.

<figure>
  <img src="figures/details_five_sine_phase_selected.png" alt="Phase-shifted five-sine trajectories, with initial-gain post plateaus and evolving soft-post recovery in both seeds" style="max-width: 100%;">
  <figcaption>Figure 6. Phase-shifted five sines at the selected cells. The evolving post gain escapes the poor late refit floor of the initial-gain post control. The full history also shows that its final available accuracy is close to what it had already attained at 1k.</figcaption>
</figure>

The wavepacket separates acquisition timing from the final score. In seed 0,
ordinary Adam remains near unit error at 20k in both executed and detached
fitting. Hard sign has reached a primary refit of $1.48\times10^{-7}$ by
then, although its training window is still 0.937. Its first-100-update net
slope displacement is only 0.00175, versus 0.00102 for ordinary Adam, and
both refits are still near one at 1k. This is acquisition after the initial
transient. It precedes the substantial improvement in executed fitting.

**Table 8. Wavepacket learning speed at the selected settings. Entries are the update ending the first complete 2k window below the threshold, seed 0 / seed 1. “Not reached” means no such window through 100k.**

| Rule | First $W_t<10^{-4}$ | First $W_t<10^{-6}$ |
|---|---:|---:|
| Ordinary | 46,168 / 33,578 | 69,686 / 63,114 |
| Hard sign, pre | 32,096 / 39,099 | 55,323 / not reached |
| Soft sign, pre | 35,812 / 31,605 | 53,369 / 48,334 |
| Soft sign, post | 26,756 / 21,091 | not reached / 94,945 |
| Initial gain, pre | 37,712 / 33,346 | 60,295 / 52,288 |
| Initial gain, post | 14,658 / 14,380 | 36,028 / 39,367 |

Hard sign's timing advantage reverses in seed 1. Soft sign before Adam
reaches the $10^{-6}$ window sooner in both seeds, with only small terminal
accuracy changes. The fixed initial-gain pre control also accelerates that
threshold in both seeds and has slightly lower final-window errors. The
benefit cannot therefore be assigned solely to evolving readout dependence.

Both post rules fit the wavepacket sooner at the $10^{-4}$ threshold, but
their early geometry is already substantially different. Their first-100
net slope displacements are 0.210–0.294, versus 0.00086–0.00175 for the
ordinary and pre rules. Soft-post seed 0 already has a primary refit of
$1.29\times10^{-8}$ at 1k; its terminal refit is worse,
$7.66\times10^{-7}$. The initial-gain post control, which performed poorly
on the sine targets, is the fastest wavepacket rule at both displayed
thresholds. This is another reason not to infer a universal ranking from
one target's trajectory.

There is continued useful late change on wavepacket: every rule improves
its refit from 50k to 100k in both seeds, with the direction of improvement
consistent at all three cutoffs. The primary reductions range from 2.42× to
16.2×. Late net slope changes range from 0.0443 to 0.263. These observations
establish later joint geometry improvement; they do not assign that
improvement exclusively to slopes or imply that every run surpasses its
own early best dictionary.

<figure>
  <img src="figures/geometry_wavepacket_selected_s0.png" alt="Wavepacket seed-zero geometry, showing delayed emergence of narrow transitions near the packet under ordinary and pre-Adam rules and earlier emergence under post-Adam rules" style="max-width: 100%;">
  <figcaption>Figure 7. Wavepacket seed 0. A localized group of sharper transitions emerges near the packet under every rule, at different ages. Hard sign has developed that structure by 20k while ordinary Adam has not. The post rules have already developed it by 1k, so their early and late improvements need separate interpretation.</figcaption>
</figure>

## What this supports next

The rate ablation supports retaining $10^{-3}$, readout $\sqrt h$ and slope
$1/h$ as the pre-Adam starting rates in this setup. Adding an inverse-readout
gain after Adam requires retuning the slope rate; even Gsmall is a boundary
choice, not a located optimum. More room for the slopes to move does not
automatically make smaller pre-Adam slope rates preferable.

The mechanism evidence has three distinct cases. Mixed and Runge already
have much more detached capacity than their executed fits exploit. The
sine families show meaningful dictionary differences, seed reversals and
post-gain deterioration followed by recovery. Wavepacket shows delayed
acquisition whose timing can improve without a comparable terminal gain.
Neither cumulative motion nor a single bandwidth statistic orders these
outcomes reliably.

Before attributing the pre-rule improvements to evolving allocation, the
next controlled comparison should retain the initial-gain pre arm and test
ordinary Adam with smaller physical slope epsilons, all from the same fresh
starts. For the post family, a fresh-start global gain schedule would
separate common rate moderation from local readout-dependent allocation.
Those controls are motivated by this evidence and are not executed here.
Combining a geometry rule with readout cosine decay is also a separate
experiment: this campaign retains constant readout rates throughout.

The present campaign does not establish a general winning geometry rule.
Among the 60 selected-setting outcomes, 56 reach a complete window below
$10^{-4}$ and 37 below $10^{-6}$. None of the full 180-run matrix reaches
$10^{-8}$ or $10^{-10}$ in a complete 2k window. Claims about high-precision
executed training therefore remain limited by this finite horizon and rate
protocol, even when a detached dictionary has much smaller error.

## Figure index

The rate maps retain every discovery outcome separately:
[last-2k MSE](figures/rates_window.png) and
[detached refit MSE](figures/rates_refit.png).
Each trajectory sheet shows both seeds, executed/refit paths, training
windows, count/activity scale CDFs and median-scale histories. All six rules
share the rate cell named in the following table.

| Discovery target | R0 | Rlow | Rhigh | Rh | Gsmall | Bothsmall |
|---|---|---|---|---|---|---|
| Mixed | [View](figures/details_mixed_R0.png) | [View](figures/details_mixed_Rlow.png) | [View](figures/details_mixed_Rhigh.png) | [View](figures/details_mixed_Rh.png) | [View](figures/details_mixed_Gsmall.png) | [View](figures/details_mixed_Bothsmall.png) |
| Five equal sines | [View](figures/details_five_sine_R0.png) | [View](figures/details_five_sine_Rlow.png) | [View](figures/details_five_sine_Rhigh.png) | [View](figures/details_five_sine_Rh.png) | [View](figures/details_five_sine_Gsmall.png) | [View](figures/details_five_sine_Bothsmall.png) |

The common-R0 neuron panels compare all six rules at 1k, 20k, 50k and 100k,
with common axes and all 512 neurons retained:
mixed [seed 0](figures/geometry_mixed_R0_s0.png) /
[seed 1](figures/geometry_mixed_R0_s1.png), and five sines
[seed 0](figures/geometry_five_sine_R0_s0.png) /
[seed 1](figures/geometry_five_sine_R0_s1.png).

The next table uses each rule's single discovery-selected rate cell. Geometry
panels show centers, absolute scale, slope sign and activity. Frequency panels
show mode-pair errors and scale-contribution CDFs; residual panels show spatial
errors for the two targets without a fixed sine decomposition.

| Target | Trajectories and distributions | Slope signal and Adam input | Neuron geometry | Frequency or spatial residual |
|---|---|---|---|---|
| Mixed | [Both seeds](figures/details_mixed_selected.png) | [Both seeds](figures/signals_mixed.png) | [Seed 0](figures/geometry_mixed_selected_s0.png), [seed 1](figures/geometry_mixed_selected_s1.png) | [Seed 0](figures/frequency_mixed_s0.png), [seed 1](figures/frequency_mixed_s1.png) |
| Five equal sines | [Both seeds](figures/details_five_sine_selected.png) | [Both seeds](figures/signals_five_sine.png) | [Seed 0](figures/geometry_five_sine_selected_s0.png), [seed 1](figures/geometry_five_sine_selected_s1.png) | [Seed 0](figures/frequency_five_sine_s0.png), [seed 1](figures/frequency_five_sine_s1.png) |
| Runge | [Both seeds](figures/details_runge_selected.png) | [Both seeds](figures/signals_runge.png) | [Seed 0](figures/geometry_runge_selected_s0.png), [seed 1](figures/geometry_runge_selected_s1.png) | [Seed 0](figures/residual_runge_s0.png), [seed 1](figures/residual_runge_s1.png) |
| Phase-shifted five sines | [Both seeds](figures/details_five_sine_phase_selected.png) | [Both seeds](figures/signals_five_sine_phase.png) | [Seed 0](figures/geometry_five_sine_phase_selected_s0.png), [seed 1](figures/geometry_five_sine_phase_selected_s1.png) | [Seed 0](figures/frequency_five_sine_phase_s0.png), [seed 1](figures/frequency_five_sine_phase_s1.png) |
| Wavepacket | [Both seeds](figures/details_wavepacket_selected.png) | [Both seeds](figures/signals_wavepacket.png) | [Seed 0](figures/geometry_wavepacket_selected_s0.png), [seed 1](figures/geometry_wavepacket_selected_s1.png) | [Seed 0](figures/residual_wavepacket_s0.png), [seed 1](figures/residual_wavepacket_s1.png) |

## Reproduction and verification

The numerical implementation is in
[readout_gradient_kernel.py](../../../../experiments/expD06_fixed_center_scales/readout_gradient_kernel.py),
the matrix and exact-resume runner in
[readout_gradient_100k.py](../../../../experiments/expD06_fixed_center_scales/readout_gradient_100k.py),
and the bounded two-H100 launch in
[readout_gradient_100k_modal.py](../../../../experiments/expD06_fixed_center_scales/readout_gradient_100k_modal.py).
The analysis, numeric comparison and figure modules share that filename
prefix. They produce evidence artifacts; this report and its tables are
authored directly in Markdown.

From the repository root, the original launch sequence was:

```bash
.venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.readout_gradient_100k_modal --phase benchmark
.venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.readout_gradient_100k_modal --phase discovery
.venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.readout_gradient_100k_modal --phase transfer
```

Keep each local entrypoint alive until its phase completes. Discovery writes
the selection file only after all 144 outcomes are available; transfer reads
that file. Existing trajectories resume only their own saved state, and the
runner rejects changed source or configuration. These commands reuse the
existing namespace; they do not silently create new repetitions.
The 5k benchmark is only run before production: rerunning it after these
trajectories have passed 5k is deliberately rejected. Reanalysis of the
completed campaign uses the saved data and commands below.

Raw states and full traces remain in Modal volume
`precision-mlps-lr-sweep-20k`, under `readout-gradient-100k-v1`, and in the
matching local subdirectory. They are not added to Git. To restore that raw
directory and regenerate the numerical evidence:

```bash
.venv/bin/modal volume get precision-mlps-lr-sweep-20k readout-gradient-100k-v1 results/checkpoint_D_optimizers/expD06_fixed_center_scales/readout_gradient_100k/readout-gradient-100k-v1 --force
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.readout_gradient_100k_analysis --stage all --workers 2
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.readout_gradient_100k_summary
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.expD06_fixed_center_scales.readout_gradient_100k_plots
```

The focused experiment suite passes **198 tests, with 5 skipped**. The full
repository suite gives **762 passed, 17 failed and 9 skipped**. The 17 failure
identifiers exactly match the preceding cosine study; no new failure
identifier appears. The [test audit](test_audit.json) records the comparison
and log hashes. The new rule tests cover physical-gradient factorization,
finite differences, signed and zero readouts, ordinary-kernel equivalence,
moment placement, unchanged ordinary updates at a common initial state,
failure masking, exact own-state continuation and the declared selection rule.

Production evidence checks verify each saved start, zero moments, source
hashes, trace/state agreement, the retained initial gain, direct slope-gradient
factorization and reconstructed checkpoint MSE. Detached refits use the same
verified implementation and evaluation arithmetic as the preceding study.

The [execution audit](execution_audit.json) confirms 180 paired fresh starts,
18 million retained case updates, 3,780 checkpoint dictionaries, 11,340
detached refits and the independently reproduced selection. It records raw
source/checkpoint fingerprints and the Modal applications. All 48 figures
were visually inspected; the [figure audit](figure_audit.json) records hashes
of the inspected versions. Doubling the terminal midpoint grid changes
executed MSE by less than 0.026% and refit MSE by less than 0.14% across all
cases and cutoffs. This checks sampling sensitivity, not refit conditioning.

One discovery application was cancelled while the local downloader also
reported a DNS error; the initiating cause was not established. The campaign
resumed each affected trajectory's own saved state without changing the
numerical sources or resetting moments. The attempt logs are retained.
The [benchmark continuation audit](benchmark_continuation_audit.json) confirms
that the 60,000 short-benchmark case updates are present in their own final
traces. Retained updates are not a billing estimate or an exact count of
physically executed work: recovery can repeat unpublished updates.
