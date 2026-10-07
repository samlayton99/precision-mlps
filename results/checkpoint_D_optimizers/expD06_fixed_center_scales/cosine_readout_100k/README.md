# Cosine readout schedules and useful geometry movement

This experiment asks whether reducing the readout learning rate during training
can retain the early acquisition speed of $\sqrt h$ while permitting useful
later geometry adjustment. It compares two predeclared cosine schedules with
constant $h$ and $\sqrt h$ controls across sixteen target functions and two
paired initialization seeds. **All 64 new trajectories reached 100k without
numerical failure; the full comparison contains 128 trajectories.**

The late taper improves final-window training error over constant $\sqrt h$
in both seeds on twelve of sixteen targets. Its strongest gains often come
with geometry close to the constant-rate trajectory, supporting improved
readout settling rather than a general improvement in scale acquisition.
Early tapering can substantially delay useful geometry formation. Amplitudes,
phases and spatial localization change the outcome, and none of the four
arms reaches a complete 2k-update window below $10^{-10}$ MSE. These results
describe two fixed schedules at width 512, base rate $10^{-3}$ and a 100k
horizon; eventual convergence remains unresolved.

**Table 1. Quantities used in the experiment. Errors are MSE, even though training differentiates half-MSE.**

| Symbol or term | Meaning |
|---|---|
| $W_t$ | Mean training MSE over the last 2,000 updates ending at $t$ |
| $E_t$ | Executed checkpoint MSE on 32,768 midpoint samples |
| $R_t$ | MSE on the same midpoint grid after a detached readout refit; primary relative SVD cutoff $10^{-12}$ |
| $h$ | Construction spacing $2/467$; width is 512 including halos |
| $\gamma_j,x_j,c_j$ | Signed physical slope, physical center and readout coefficient of neuron $j$ |
| $\lambda_j$ | Absolute scale $\lvert h\gamma_j\rvert$; larger values mean narrower tanh transitions |
| Activity | $\lvert c_j\rvert\operatorname{std}[\tanh(\gamma_j(x-x_j))]$, evaluated on the midpoint grid |
| Path / net motion | Sum of per-update RMS displacements / RMS displacement between two saved states |
| A / C | Constant readout factors $h$ / $\sqrt h$ |
| Early / late | Cosine taper during updates 1–50,000 / 50,001–100,000 |

## Controlled intervention

The model is

$$
\widehat f(x)=c_0+\sum_{j=1}^{512}c_j\tanh\bigl(\gamma_j(x-x_j)\bigr).
$$

All arms use FP64 full-batch physical Adam, base rate $\eta_0=10^{-3}$,
$\beta_1=0.9$, $\beta_2=0.999$ and $\epsilon=10^{-8}$. Slopes and centers are
trained directly, with constant rates $\eta_\gamma=\eta_0/h=0.2335$ and
$\eta_x=\eta_0\sqrt h=6.5441999100\times10^{-5}$. The changing readout rate
applies equally to all readout coefficients and the bias, after Adam's moment
normalization. Moments receive raw physical gradients. No other rate is
scheduled, and no run uses live refits, clipping or optimizer resets.

**Table 2. Fixed comparison matrix. Each arm contains all sixteen targets and seeds 0 and 1, ending at global update 100,000.**

| Arm | First 50k updates | Last 50k updates | New training |
|---|---|---|---:|
| A | $\eta_0h$ | $\eta_0h$ | Reuse 32 completed controls |
| C | $\eta_0\sqrt h$ | $\eta_0\sqrt h$ | Reuse 32 completed controls |
| Early | Cosine $\eta_0\sqrt h\to\eta_0h$ | Hold $\eta_0h$ | 32 × 100k |
| Late | Identical C prefix | Cosine $\eta_0\sqrt h\to\eta_0h$ | 32 × 50k |

For one-based global update $k$, taper bounds $(a,b)$ are $(1,50000)$ or
$(50001,100000)$. The rate is evaluated inside every optimizer update:

$$
s=\operatorname{clip}\left(\frac{k-a}{b-a},0,1\right),\qquad
\eta_c(k)=\eta_0\left[h+(\sqrt h-h)\frac{1+\cos(\pi s)}2\right].
$$

The endpoints are applied exactly: the first taper update uses
$6.5441999100\times10^{-5}$ and the last uses $4.2826552463\times10^{-6}$.
Late branches inherit every C state leaf at 50k, including parameters, both
moments, cached gradients, global age and accumulated motion. Their next Adam
update is 50,001. Shared prefixes are not independent repetitions.

<figure>
  <img src="figures/readout_schedules.png" alt="Constant h and square-root-h readout rates compared with early and late cosine tapers over 100,000 global updates" style="max-width: 100%;">
  <figcaption>Figure 1. Only the readout and bias rate changes. Early cosine reaches h at 50k and then holds it; late cosine reaches h at 100k. The schedules therefore differ in both timing and integrated readout rate.</figcaption>
</figure>

All sixteen targets retain their continuous unit-RMS normalization without
mean subtraction: `sine`, `sine_4`, `sine_16`, `mixed`, `two_sine_equal`,
`three_sine`, `five_sine`, `five_sine_decay`, `five_sine_phase`, `quadratic`,
`runge`, `runge_local`, `chirp`, `wavepacket`, `tanh_step` and `cusp`.
Their exact formulas and normalization are in the
[control protocol](../function_sweep_100k/PROTOCOL.md#target-definitions).
Training uses the same 7,473 endpoint-inclusive uniform points on $[-1,1]$.

Fresh early runs use the paired scale-aware initialization. With
$s_W=\sqrt{2/(W+1)}$ and independent standard-normal draws $z_j,\xi_j$,

$$
\gamma_j=\frac53s_W|z_j|,\qquad
c_j=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j),\qquad c_0=0.
$$

Centers and fixed allowances $\alpha_j$ retain their construction formation.
The reference scale 0.25 defines those allowances; it does not initialize or
constrain $h\gamma_j$ to 0.25. Each seed has identical initial arrays across
all targets and arms.

## Reading the evidence

The primary executed score is $W_t$, which averages transient Adam
oscillations. The phase plots instead use instantaneous $E_t$ against $R_t$;
a favorable single checkpoint can coexist with a larger trailing-window
score. In that plane, moving left improves the detached fit available from
the current geometry; moving down improves the executed model. Neither
motion nor a larger scale is, by itself, evidence of useful geometry.

Refits train only a detached linear readout on the original training grid,
with fixed metric $D=\operatorname{diag}(\sqrt\alpha)$ and relative SVD cutoffs
$10^{-10},10^{-12},10^{-14}$. We retain ranks, physical coefficient norms and
all three refit errors. A better refit that needs enormous coefficients or
changes greatly with the cutoff requires a different interpretation from a
stable, well-resolved fit. $R_t$ is a cutoff-dependent diagnostic, not an exact
global lower bound. These refits never affect the training trajectory.

Diagnostic ages are 0, 1k, 5k, 10k, 20k, and every 5k from 25k through 100k.
Midpoint grids evaluate approximation and sampling sensitivity; they are not
a held-out model-selection split. Every terminal executed model and all three
terminal refits are also evaluated on 65,536 midpoint samples.

Scale CDFs show both neuron counts and activity weights. A change in the
activity-weighted median can reflect coefficient changes even when slopes
barely move, so we also retain signed neuron slopes, centers, activity,
spacing, displacement, and cumulative versus net motion. Spatial geometry
panels compare 1k, 20k, 50k and 100k. Early runs additionally save the 100-update
state; the historical controls do not provide that state for every case, so
their first-100-update net displacement is unavailable. Per-update cumulative
motion remains available in every trace.

For the nine sine-family targets, residual errors use the joint sine/cosine
coefficient pair at each target frequency, normalized by that pair's target
amplitude. Frequency contribution CDFs use neuron contribution magnitudes
before cancellation. They do not assign each neuron a unique frequency.
Signed contributions remain available in the analysis arrays. The other
seven targets have spatial executed and refit residual plots; the cusp is a
separate nonsmooth stress case.

The supplementary comparison at similar achieved error uses predeclared bands
$q/2\le W_t\le q$, for $q\in\{10^{-2},10^{-4},10^{-6},10^{-8}\}$. Each arm
contributes its earliest saved diagnostic age with a complete 2k window in
that band. Comparisons require both arms to have a match; actual ages and
errors are retained, missing matches remain missing, and parameters are never
interpolated. These are coarse error matches. A C/late match entirely before
50k compares their identical prefix and cannot reveal a scheduling effect.

The first complete windows below $10^{-4},10^{-6},10^{-8},10^{-10}$ describe
attainment, not a pass/fail rule or persistent accuracy. There is no per-seed
schedule selection. Two seeds support descriptive paired comparisons; this
study does not establish a general schedule optimum or asymptotic convergence.

## Accuracy across the complete matrix

Late cosine has lower $W_{100k}$ than C in both seeds on twelve targets,
splits the seeds on three equal sines, and is worse in both seeds on phased
five sines, the quadratic and the cusp. Against constant $h$, it is lower in
both seeds on eleven targets, splits three, and is worse on the lowest sine
and cusp. It also beats early cosine in both seeds on fifteen targets; the
decaying-amplitude five-sine case splits the seeds. These counts describe
this fixed matrix and do not weight the very different improvement sizes.

First-passage results agree with a precision benefit that remains limited.
Of each arm's 32 trajectories, A/C/early/late have 16/19/15/22 complete
windows below $10^{-6}$ and 1/0/2/4 below $10^{-8}$. None reaches $10^{-10}$.
The four late-taper cases below $10^{-8}$ are both seeds of Runge and the
tanh step. A first passage does not guarantee the error stays below the
threshold afterward.

**Table 3. Final trailing-window training MSE $W_{100k}$. Each cell is seed 0 / seed 1, without seedwise selection. Smaller is better. All 128 comparison trajectories are finite. A and C are the reused constant-rate controls.**

| Target | A: constant $h$ | C: constant $\sqrt h$ | Early cosine | Late cosine |
|---|---:|---:|---:|---:|
| Sine, $k=1$ | 6.54e-8 / 4.84e-8 | 4.83e-7 / 5.80e-7 | 1.84e-7 / 3.97e-7 | 1.14e-7 / 1.64e-7 |
| Sine, $k=4$ | 5.23e-7 / 7.68e-8 | 3.40e-7 / 3.08e-7 | 5.99e-8 / 1.22e-7 | 2.19e-8 / 6.04e-8 |
| Sine, $k=16$ | 3.15e-2 / 1.30e-2 | 1.89e-6 / 1.87e-6 | 5.28e-6 / 7.07e-6 | 1.72e-6 / 1.64e-6 |
| Mixed | 7.58e-8 / 2.23e-7 | 5.68e-7 / 6.19e-7 | 5.68e-7 / 1.92e-7 | 1.75e-7 / 1.80e-7 |
| Two equal sines | 8.81e-7 / 6.02e-7 | 9.70e-7 / 1.32e-6 | 3.32e-6 / 1.24e-5 | 6.58e-7 / 9.95e-7 |
| Three equal sines | 3.29e-2 / 7.84e-3 | 5.11e-6 / 1.41e-6 | 1.36e-4 / 1.29e-5 | 5.86e-6 / 1.07e-6 |
| Five equal sines | 9.55e-6 / 9.51e-3 | 1.03e-6 / 1.20e-6 | 5.46e-6 / 5.01e-5 | 6.50e-7 / 8.63e-7 |
| Five decaying sines | 1.93e-7 / 6.53e-7 | 4.27e-7 / 6.57e-7 | 6.84e-8 / 1.68e-7 | 3.84e-8 / 2.25e-7 |
| Five phased sines | 5.64e-2 / 7.94e-3 | 2.41e-5 / 6.47e-6 | 4.50e-3 / 1.60e-3 | 4.84e-5 / 8.49e-6 |
| Quadratic | 2.80e-3 / 2.29e-3 | 1.44e-5 / 1.54e-6 | 1.95e-4 / 4.62e-5 | 2.13e-5 / 1.61e-6 |
| Runge | 2.06e-8 / 4.05e-9 | 2.26e-7 / 2.64e-7 | 5.17e-9 / 3.07e-9 | 1.56e-9 / 1.90e-9 |
| Local Runge | 2.77e-8 / 3.41e-7 | 3.70e-7 / 3.02e-7 | 6.63e-8 / 9.68e-8 | 3.39e-8 / 4.26e-8 |
| Chirp | 6.69e-5 / 2.41e-5 | 7.39e-7 / 9.31e-7 | 5.42e-6 / 5.56e-6 | 3.22e-7 / 5.00e-7 |
| Wavepacket | 5.34e-2 / 5.23e-2 | 1.00e-6 / 5.85e-7 | 1.03e-1 / 8.66e-7 | 7.11e-7 / 2.82e-7 |
| Tanh step | 9.91e-8 / 5.96e-7 | 2.80e-7 / 1.80e-7 | 2.67e-8 / 6.07e-8 | 1.78e-9 / 3.77e-9 |
| Cusp | 2.14e-6 / 2.91e-6 | 4.46e-6 / 3.10e-6 | 1.23e-4 / 1.99e-5 | 7.74e-6 / 3.46e-6 |

The complete [endpoint table](analysis/endpoints.csv) retains $W_{20k}$,
$W_{50k}$, $W_{100k}$ and all four first-passage ages for every trajectory.
The [paired comparisons](analysis/paired_scores.csv) retain ratios at each
age against both controls and between the two schedules. These are paired
descriptions of two seeds, not significance tests.

<figure>
  <img src="figures/final_accuracy.png" alt="Final-window MSE for all sixteen targets, all four arms and both seeds, with larger early-cosine seed separation on the wavepacket" style="max-width: 100%;">
  <figcaption>Figure 2. Final-window accuracy across the full matrix. Circles and triangles are seeds 0 and 1; joining lines show their spread, not confidence intervals. Late cosine often shifts left of constant square-root-h, especially on Runge and the tanh step, but not on the phased sines, quadratic or cusp. Early tapering has large penalties on several oscillatory targets and strong seed dependence on the wavepacket.</figcaption>
</figure>

<figure>
  <img src="figures/learning_histories.png" alt="Windowed training-MSE histories for sixteen targets, with all four arms and both seeds through 100,000 updates" style="max-width: 100%;">
  <figcaption>Figure 3. Learning histories, with solid seed 0 and dashed seed 1 curves. The dotted 50k line ends the early taper and starts the late taper; C and late are identical before it. Early tapering delays the large error drop on high-frequency, phased and localized oscillatory targets. On Runge and the tanh step, late tapering improves final precision after the initial fit is already accurate. Each panel has its own error range.</figcaption>
</figure>

## What changes in the geometry

The most direct intervention comparison is late versus C: at 50k they have
identical parameters and Adam history. On `mixed`, the late taper lowers
$W_{100k}$ by factors 3.25 and 3.43 in seeds 0 and 1. Its activity-weighted
scale medians and net slope and center motion remain close to C. This supports
an interpretation of improved readout settling, with a smaller change in the
geometry. It does not establish that the geometry is completely unchanged.

<figure>
  <img src="figures/details_mixed.png" alt="Both mixed-target seeds: executed versus refit trajectories, error histories, final scale distributions and median scale histories for all four arms" style="max-width: 100%;">
  <figcaption>Figure 4. Mixed target, both seeds. Late cosine lowers the trailing-window training error relative to constant square-root-h while their scale distributions and scale histories remain close. Phase coordinates use instantaneous midpoint MSE, so their vertical fluctuations differ from the windowed histories. C and late share the entire prefix through the 50k diamond.</figcaption>
</figure>

**Table 4. Geometry and primary detached-refit error for mixed and five equal sines. Each cell lists seed 0 / seed 1. Scale medians use activity weights at 100k. Net motion is RMS displacement from 50k to 100k in signed $h\gamma$ and in $x/h$, respectively; it is not accumulated path length.**

| Target | Arm | $R_{100k}$ | Median $\lvert h\gamma\rvert$ | Net slope motion | Net center motion |
|---|---|---:|---:|---:|---:|
| Mixed | C | 9.80e-14 / 8.32e-13 | 0.242 / 0.194 | 0.0297 / 0.0430 | 1.28 / 2.38 |
| Mixed | Early | 1.50e-12 / 5.16e-15 | 0.264 / 0.211 | 0.0629 / 0.0420 | 2.56 / 1.47 |
| Mixed | Late | 3.28e-13 / 1.03e-12 | 0.241 / 0.191 | 0.0290 / 0.0431 | 1.37 / 2.41 |
| Five equal sines | C | 1.49e-7 / 4.60e-7 | 0.770 / 0.737 | 0.0857 / 0.0826 | 1.11 / 0.714 |
| Five equal sines | Early | 3.82e-6 / 1.97e-5 | 0.804 / 0.815 | 0.122 / 0.246 | 2.46 / 4.40 |
| Five equal sines | Late | 1.85e-7 / 5.90e-7 | 0.774 / 0.744 | 0.0867 / 0.0808 | 1.27 / 0.869 |

For five equal sines, late cosine improves $W_{100k}$ over C by factors 1.58
and 1.39, but its final detached-refit MSE is worse in both seeds at all three
cutoffs. Early cosine ends with 5.30 and 41.7 times C's training error and
25.7 and 42.9 times C's primary refit error. Its larger net motion does not
produce a better dictionary within this horizon. The continued refit
improvement of C after 50k is actually larger: factors 3.27 and 4.40, versus
2.63 and 3.44 for late cosine. Reducing the readout rate therefore does not
automatically release a new stage of useful geometry adjustment.

The same distinction appears on the single frequency $k=16$: late cosine
slightly lowers final training error in both seeds while worsening the
primary refit, whereas early cosine has 2.80 and 3.77 times C's training
error. On three equal sines, early cosine has 26.7 and 9.13 times C's
training error despite more net slope and center motion after 50k. Late
cosine is seed dependent there: it worsens seed 0's training error and
improves seed 1's, while its refit is worse in both seeds at all cutoffs.

These comparisons distinguish three observations: a trajectory can keep
moving; its dictionary can keep improving; and it can improve more slowly
than a comparator. All three can occur together. A smaller final
executed/refit gap is not sufficient evidence of better scale acquisition.

Net and accumulated motion also distinguish progress from repeated movement.
For mixed seed 0, slope net/path motion over 20k–50k is 0.119/0.590 for early
cosine and 0.0760/0.675 for C. Over 50k–100k it is 0.0297/0.975 for C and
0.0290/0.969 for late cosine. Even in 95k–100k, those values are
0.00260/0.0883 and 0.00235/0.0760: slopes have not stopped moving, but the
accumulated path is much larger than the net displacement. Late cosine's
50k–100k center net/path motion is similarly $1.37h/23.7h$ in seed 0 and
$2.41h/21.4h$ in seed 1. A flat median does not mean frozen parameters, and
large accumulated motion does not by itself imply efficient adaptation.
All targets' early, middle and terminal intervals are retained in the
[endpoint evidence](analysis/endpoints.json).

<figure>
  <img src="figures/details_five_sine.png" alt="Both equal-five-sine seeds showing early cosine above constant square-root-h and late cosine in executed and refit error, with similar late and constant scale distributions" style="max-width: 100%;">
  <figcaption>Figure 5. Five equal sines at frequencies 1, 2, 4, 8 and 16, both seeds. Early cosine retains larger errors through 100k. Late cosine lowers windowed training error relative to C but finishes with a worse detached refit in both seeds. The scale distributions of late and C remain close. A's seed-0 error falls sharply late in training, while seed 1 has not reached that regime.</figcaption>
</figure>

<figure>
  <img src="figures/geometry_five_sine_s0.png" alt="All 512 signed-slope neurons plotted by center and absolute scaled slope at four training ages for the five equal sine target, seed zero" style="max-width: 100%;">
  <figcaption>Figure 6. Five equal sines, seed 0, all neurons at 1k, 20k, 50k and 100k. The high-activity population sits at larger absolute scaled slopes under A than under C or either taper. C and late agree exactly through 50k and remain visually close at 100k. Circles and crosses distinguish nonnegative and negative slopes; color is the normalized activity share. The vertical dotted lines mark the domain boundaries. Seed 1 and the other targets are linked below.</figcaption>
</figure>

Runge gives a much larger executed-precision benefit. Late cosine reduces
$W_{100k}$ from C's $2.26\times10^{-7}$ and $2.64\times10^{-7}$ to
$1.56\times10^{-9}$ and $1.90\times10^{-9}$: factors 145 and 139. It also
beats constant $h$ in both seeds. The dictionaries already refit far below
the executed errors with coefficient norms of order one. The taper makes
the executed optimization more accurate without needing a qualitatively
new scale distribution.

The quadratic shows why this cannot be reduced to a gap-based rule. Its
geometries also admit excellent detached fits, but late cosine has 1.47 and
1.04 times C's final training error, and early cosine has 13.5 and 30.0 times
C's error. A large executed/refit gap identifies unused fit capacity; it does
not by itself identify which rate change will realize that capacity.

The tanh step has a similar precision benefit to Runge: late cosine improves
$W_{100k}$ over C by factors 157 and 47.6, reaching $1.78\times10^{-9}$ and
$3.77\times10^{-9}$. Its refits were already extremely accurate, and net
slope and center motion after 50k is smaller than C's in both seeds. Better
executed precision here does not require more geometry movement.

The wavepacket exposes a different failure mode. Both early-taper seeds are
still near unit error at 20k. At 100k, seed 0 remains at $W=0.103$, compared
with C's $1.00\times10^{-6}$, while seed 1 has caught up to
$8.66\times10^{-7}$, closer to C's $5.85\times10^{-7}$. Seed 0's geometry
continues moving substantially: net slope displacement over 50k–100k is
1.54 in $h\gamma$, versus C's 0.128. Its primary refit improves during that
interval but ends at 0.0121, versus C's $6.05\times10^{-7}$. This is delayed,
less useful acquisition within 100k, not literally frozen parameters. Late
cosine improves executed error in both seeds while retaining scales and
motion close to C. The [wavepacket plots](figures/details_wavepacket.png)
also show why count medians miss the active, spatially localized population.

The nonsmooth cusp should be read separately. Constant $h$ has the lowest
final-window error in both seeds. Early cosine worsens both executed and
detached-fit errors relative to C. Late cosine also worsens the final-window
error in both seeds, although seed 0 obtains a better refit and smaller
coefficient norms at every cutoff. This is another separation between a
geometry improvement and the accuracy actually executed by joint Adam.

<figure>
  <img src="figures/details_runge.png" alt="Both Runge seeds showing large late-cosine reductions in windowed error with similar scale distributions and tiny detached-refit errors" style="max-width: 100%;">
  <figcaption>Figure 7. Runge, both seeds. Late cosine sharply improves the windowed executed error after 50k, while all learned dictionaries already admit very accurate refits. Scale medians and CDFs change modestly. The tiny horizontal refit coordinates are sensitive numerical diagnostics; their fluctuations should not be read as orders-of-magnitude differences in practically usable geometry.</figcaption>
</figure>

## At similar achieved training error

The fixed bands expose seed dependence and learning delay without assuming
equal age means equal progress. On mixed seed 0, early cosine enters the
$[5\times10^{-7},10^{-6}]$ band later than C, with a better primary refit but
a larger coefficient norm. On seed 1 it enters earlier, with a better refit
and a smaller coefficient norm. On two equal sines seed 0, late cosine reaches
the band earlier while its geometry has a worse refit. For phase-shifted five
sines seed 0, early cosine reaches the much coarser $[0.005,0.01]$ band 40k
updates later than C, with larger activity-weighted scales and a worse refit.
These examples do not support a single geometry advantage at matched error.

**Table 5. Selected coarse error-band comparisons, always scheduled arm / C within the named seed. Ages are thousands of global updates. $q$ denotes the band $[q/2,q]$; each point is the earliest eligible saved checkpoint. Norms and refits use cutoff $10^{-12}$. Values in the same band are similar, not identical.**

| Target, seed, arm | $q$ | Ages | Actual $W_t$ | $R_t$ | Median $\lvert h\gamma\rvert$ | Refit coefficient norm |
|---|---:|---:|---:|---:|---:|---:|
| Mixed, 0, early | 1e-6 | 85 / 50 | 8.08e-7 / 9.44e-7 | 2.60e-12 / 7.94e-12 | 0.266 / 0.250 | 1.49e5 / 8.06e4 |
| Mixed, 1, early | 1e-6 | 40 / 60 | 7.60e-7 / 8.52e-7 | 1.14e-13 / 4.00e-12 | 0.222 / 0.189 | 3.42e4 / 9.05e4 |
| Two equal sines, 0, late | 1e-6 | 80 / 100 | 8.77e-7 / 9.70e-7 | 2.59e-10 / 4.59e-11 | 0.487 / 0.482 | 6.73e5 / 2.97e5 |
| Five phased sines, 0, early | 1e-2 | 75 / 35 | 8.97e-3 / 6.08e-3 | 2.68e-3 / 1.38e-3 | 1.160 / 0.883 | 9.09e7 / 7.46e7 |

The complete [band-matching table](analysis/error_band_matches.csv) includes
missing points and all five predeclared arm comparisons. There are 122 matched
pairs among 640 target/seed/comparison/band candidates; 518 lack a match in
one or both arms. Of the matched pairs, 24 compare identical C/late prefixes.
For example, C in
phase-shifted five-sine seed 1 skips the $[0.005,0.01]$ band between saved
diagnostic checkpoints, so there is no comparison in that band. Late/C
matches at or before 50k are their identical prefix; they contain no evidence
about the taper. The matching analysis supplements the equal-age trajectories
and cannot replace them.

## Frequency structure and conditioning limits

The amplitude pattern changes the scheduling result even with the same five
frequencies. With amplitudes $1/k$, early cosine improves $W_{100k}$ over C
by factors 6.25 and 3.92; late cosine improves it by 11.1 and 2.93. On the
equal-amplitude version, early cosine instead has the large penalties above.
The final activity-weighted median scale under C is about 0.30–0.32 for
decaying amplitudes and 0.74–0.77 for equal amplitudes. Thus a rule based only
on the maximum target frequency would miss a substantial difference in the
learned geometry and schedule response.

Phases matter as well. The phase-shifted five-sine target preserves the five
equal amplitudes and frequencies, but late cosine has 2.01 and 1.31 times
C's final training error; early cosine has 187 and 247 times C's error. Both
tapers have worse refits than C in both seeds at all three cutoffs. At 50k,
C still has window errors $1.38\times10^{-3}$ and $6.18\times10^{-5}$ and
continues to improve strongly through 100k. The observation is consistent
with tapering before acquisition has progressed enough for this target;
it does not establish a universal acquisition threshold or an adaptive rule.

The frequency contribution CDFs still overlap strongly. Neither taper
produces five well-separated frequency-specific scale groups in this
diagnostic. The visible low- and high-scale neuron populations do not imply
one population per sine. In particular, the large low-scale population in
neuron counts can have little activity, and each tanh contributes to several
frequency projections. Contribution magnitudes also omit cancellation.

<figure>
  <img src="figures/frequency_five_sine_s0.png" alt="Frequency residual histories and final contribution-magnitude scale distributions for five equal sines in all four arms, seed zero" style="max-width: 100%;">
  <figcaption>Figure 8. Five equal sines, seed 0. Left: relative residual error in each sine/cosine coefficient pair; solid curves are executed, dotted curves are detached refits. Right: final cumulative contribution magnitudes versus absolute scaled slope. The five colored CDFs largely overlap, including for the scheduled arms; these plots do not support five distinct scale layers.</figcaption>
</figure>

Refit rankings must retain their cutoff qualification. On mixed, late cosine
has a worse primary refit than C in both seeds, but at cutoff $10^{-14}$ it
has a slightly better refit in both. At $10^{-10}$ the seed ordering is mixed.
For five equal sines, C's primary refits require coefficient norms
$1.45\times10^7$ and $3.69\times10^6$, rising to $4.53\times10^8$ and
$3.13\times10^8$ at the smallest cutoff. The late refit remains worse at all
three cutoffs, but the size of the gap depends on the regularization. These
are useful dictionary probes, not evidence that Adam could readily execute
those large-coefficient solutions. Very small sine refit errors also reach
numerical floors and should not be ranked as meaningful geometry gains.

There are favorable geometry signals in individual targets. For local Runge,
early cosine has lower terminal refit error and smaller coefficient norms
than C in both seeds at all three cutoffs. At the primary cutoff, errors
change from $6.97\times10^{-15}/5.35\times10^{-15}$ to
$3.09\times10^{-15}/9.97\times10^{-16}$, and coefficient norms from
1,614/1,631 to 1,121/368. This is a modest conditioning signal, not a general
schedule advantage. Those refit errors remain far below the executed errors,
and the early arm's seed-0 refit does not improve between 50k and 100k.

Doubling the terminal midpoint grid changes executed MSE by at most 0.0141%
relative to the 32,768-point estimate. Across all three refit cutoffs, the
largest relative change is 0.0382%, occurring at a refit error near
$9.2\times10^{-22}$. The largest absolute changes are $2.25\times10^{-8}$
for executed MSE and $2.27\times10^{-8}$ for refits, both in the much less
accurate constant-$h$ three-sine seed 1. The
[sampling audit](analysis/sampling.csv) supports the reported grid resolution;
it does not remove SVD-cutoff sensitivity or floating-point limitations.

## Target-specific diagnostics

Every linked diagnostic uses the same four arms, physical rates, 100k horizon
and paired seeds. The overview contains both seeds; each geometry link shows
all neurons at four ages. The last column shows frequency-pair errors and
contribution CDFs for sine targets, or spatial executed/refit residuals for
the other functions. These supplement the selected examples above.

**Table 6. Diagnostic index for the full target matrix. Seed links are ordered 0, then 1.**

| Target | Phase, error and scale histories | Geometry | Frequency or spatial residuals |
|---|---|---|---|
| Sine, $k=1$ | [Both seeds](figures/details_sine.png) | [0](figures/geometry_sine_s0.png), [1](figures/geometry_sine_s1.png) | [0](figures/frequency_sine_s0.png), [1](figures/frequency_sine_s1.png) |
| Sine, $k=4$ | [Both seeds](figures/details_sine_4.png) | [0](figures/geometry_sine_4_s0.png), [1](figures/geometry_sine_4_s1.png) | [0](figures/frequency_sine_4_s0.png), [1](figures/frequency_sine_4_s1.png) |
| Sine, $k=16$ | [Both seeds](figures/details_sine_16.png) | [0](figures/geometry_sine_16_s0.png), [1](figures/geometry_sine_16_s1.png) | [0](figures/frequency_sine_16_s0.png), [1](figures/frequency_sine_16_s1.png) |
| Mixed | [Both seeds](figures/details_mixed.png) | [0](figures/geometry_mixed_s0.png), [1](figures/geometry_mixed_s1.png) | [0](figures/frequency_mixed_s0.png), [1](figures/frequency_mixed_s1.png) |
| Two equal sines | [Both seeds](figures/details_two_sine_equal.png) | [0](figures/geometry_two_sine_equal_s0.png), [1](figures/geometry_two_sine_equal_s1.png) | [0](figures/frequency_two_sine_equal_s0.png), [1](figures/frequency_two_sine_equal_s1.png) |
| Three equal sines | [Both seeds](figures/details_three_sine.png) | [0](figures/geometry_three_sine_s0.png), [1](figures/geometry_three_sine_s1.png) | [0](figures/frequency_three_sine_s0.png), [1](figures/frequency_three_sine_s1.png) |
| Five equal sines | [Both seeds](figures/details_five_sine.png) | [0](figures/geometry_five_sine_s0.png), [1](figures/geometry_five_sine_s1.png) | [0](figures/frequency_five_sine_s0.png), [1](figures/frequency_five_sine_s1.png) |
| Five decaying sines | [Both seeds](figures/details_five_sine_decay.png) | [0](figures/geometry_five_sine_decay_s0.png), [1](figures/geometry_five_sine_decay_s1.png) | [0](figures/frequency_five_sine_decay_s0.png), [1](figures/frequency_five_sine_decay_s1.png) |
| Five phased sines | [Both seeds](figures/details_five_sine_phase.png) | [0](figures/geometry_five_sine_phase_s0.png), [1](figures/geometry_five_sine_phase_s1.png) | [0](figures/frequency_five_sine_phase_s0.png), [1](figures/frequency_five_sine_phase_s1.png) |
| Quadratic | [Both seeds](figures/details_quadratic.png) | [0](figures/geometry_quadratic_s0.png), [1](figures/geometry_quadratic_s1.png) | [0](figures/residual_quadratic_s0.png), [1](figures/residual_quadratic_s1.png) |
| Runge | [Both seeds](figures/details_runge.png) | [0](figures/geometry_runge_s0.png), [1](figures/geometry_runge_s1.png) | [0](figures/residual_runge_s0.png), [1](figures/residual_runge_s1.png) |
| Local Runge | [Both seeds](figures/details_runge_local.png) | [0](figures/geometry_runge_local_s0.png), [1](figures/geometry_runge_local_s1.png) | [0](figures/residual_runge_local_s0.png), [1](figures/residual_runge_local_s1.png) |
| Chirp | [Both seeds](figures/details_chirp.png) | [0](figures/geometry_chirp_s0.png), [1](figures/geometry_chirp_s1.png) | [0](figures/residual_chirp_s0.png), [1](figures/residual_chirp_s1.png) |
| Wavepacket | [Both seeds](figures/details_wavepacket.png) | [0](figures/geometry_wavepacket_s0.png), [1](figures/geometry_wavepacket_s1.png) | [0](figures/residual_wavepacket_s0.png), [1](figures/residual_wavepacket_s1.png) |
| Tanh step | [Both seeds](figures/details_tanh_step.png) | [0](figures/geometry_tanh_step_s0.png), [1](figures/geometry_tanh_step_s1.png) | [0](figures/residual_tanh_step_s0.png), [1](figures/residual_tanh_step_s1.png) |
| Cusp | [Both seeds](figures/details_cusp.png) | [0](figures/geometry_cusp_s0.png), [1](figures/geometry_cusp_s1.png) | [0](figures/residual_cusp_s0.png), [1](figures/residual_cusp_s1.png) |

## Reproduction and evidence provenance

The predeclared [execution plan](../function_sweep_100k/README.md#execution-plan-cosine-readout-schedules)
fixes 64 new trajectories and 4,800,000 new case updates, including retained
smoke updates, with at most two H100 workers. Completed controls are preserved.
The new namespace is `cosine-readout-100k-v1` on the existing Modal volume
`precision-mlps-lr-sweep-20k`.

The [execution audit](execution_audit.json) verifies 64 finite FP64 H100
endpoints, the complete matrix, source hashes and checkpoint lineage. The
[production app](https://modal.com/apps/kinematic-pretrain/main/ap-GVoJccFEEt2u9B9iZZUvJN)
performed 4,799,200 updates in addition to 800 retained smoke updates. The
sum of per-case production worker times is 4,940 seconds, of which 632
seconds were recorded as training compute; checkpointing and transfer costs
dominated. These sums are not elapsed time or a billing estimate.

The [analysis verification](analysis/verification.json) records 2,688
checkpoint dictionaries and 8,064 cutoff-specific refits: 992 new dictionaries
(2,976 new refits), 1,344 reused control dictionaries, and 352 explicitly
shared late-prefix dictionaries. All requested diagnostics are complete.
The [figure audit](figure_audit.json) records hashes and visual inspection of
all 83 figures. Numerical summaries are retained in
[summary.json](analysis/summary.json), [terminal geometry](analysis/terminal_geometry.csv)
and [motion intervals](analysis/motion_intervals.csv), in addition to the full
checkpoint and endpoint records. The [report audit](report_audit.json) checks
the manually authored numerical tables against those records and verifies
local links, table structure, figure numbering and evidence hashes.

The [runner](../../../../experiments/expD06_fixed_center_scales/cosine_readout_100k.py)
reuses the original physical Adam step. It records actual per-update readout
rates, losses and motion; monitors every 200 updates; retains full state every
1k; and publishes the volume every 5k and at terminal ages. First nonfinite
ages are recorded and subsequent metrics masked. The late importer selects
the C case by exact configuration and loads `step_050000.pkl`, not its latest
100k state.

The [analysis](../../../../experiments/expD06_fixed_center_scales/cosine_readout_100k_analysis.py)
checks raw-state identity and cached-control provenance before reusing any
control or prefix diagnostics. Its reference audit reproduced a historical
chirp C checkpoint's executed MSE and all three refits exactly. The
[plotter](../../../../experiments/expD06_fixed_center_scales/cosine_readout_100k_plots.py)
reads only saved evidence. Reports are authored directly in Markdown.

Original launch sequence, from the repository root, with the benchmark before
production. Do not rerun the short benchmark against already completed 100k
trajectories. Run the GPU audit after production to preserve the worker limit:

```sh
OPENBLAS_NUM_THREADS=2 .venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.cosine_readout_100k_modal --phase benchmark
OPENBLAS_NUM_THREADS=2 .venv/bin/modal run --detach -m experiments.expD06_fixed_center_scales.cosine_readout_100k_modal --phase run
OPENBLAS_NUM_THREADS=2 .venv/bin/modal run -m experiments.expD06_fixed_center_scales.cosine_readout_100k_gpu_audit
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.cosine_readout_100k_analysis --workers 2
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expD06_fixed_center_scales.cosine_readout_100k_plots
```

Download the raw run directories from the Modal volume into
`cosine_readout_100k/cosine-readout-100k-v1/` before local analysis. The
historical `function_sweep_100k` states and analysis caches must remain beside
this study for provenance checks and explicit reuse.

Implementation verification covers monotone schedules and exact endpoints,
bitwise reproduction of the old kernel under constant rates at matching batch
shape, current-moment
invariance under a readout-rate change at fixed state, uninterrupted versus
resumed scans across 50k, disk resumes, exact initialization and late imports,
paired scores, and fixed error-band matching. The GPU smoke used early chirp
seed 0 through 400 and late chirp seed 0 from 50k through 50,400, preserving
both for the final sweep. Its saved rates, FP64 state, loss reconstruction and
50k branch identity passed the [benchmark audit](benchmark_audit.json).
The [import audit](import_preflight.json) checks all 32 sources; the
[analysis reference audit](analysis_reference_audit.json) records the cached
refit reproduction.

The independent [H100 arithmetic audit](gpu_kernel_audit.json) uses the saved
chirp C state at 50k. Eight constant-rate updates match the original kernel
bitwise, and a scheduled 4+4-update resume matches an uninterrupted 8-update
scan bitwise, including traces and rates. Historical controls can have a
different case-batch shape. In this audit, original one-case and two-case
execution differ by at most $5.42\times10^{-20}$ over eight updates;
long-horizon bitwise equivalence across batch shapes is not claimed. The
saved C/late branch state and history themselves match exactly. These short
arithmetic probes do not alter study trajectories or extend their horizons.

The [test audit](test_audit.json) records **185 focused passes, 5 skips** and
**749 full-suite passes, 17 failures, 9 skips**. All 17 failure IDs match the
completed control study's baseline; none is new. They concern unrelated
construction accuracy, missing optional data/packages and cross-experiment
import collisions. The full-suite baseline is therefore not clean, while
the focused experiment checks pass.
