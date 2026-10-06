# Two-seed replication with learnable centers

The [100k continuation and multisine report](../phase_space_100k/README.md)
extends the eight matched Figure 10 trajectories and adds paired three- and
five-sine targets. It follows individual seeds through executed/refit space
and records scale populations, frequency contributions, and late changes in
spatial coverage.

**The fixed-center rate effects persist for GD, while Adam's preferences change
when centers move.** With learnable centers, stronger uniform slope scaling
helps GD in all 108 individual-seed comparisons, and further readout slowing
hurts in all 108. Adam can instead benefit from slower readouts, and aggressive
center motion can make the stronger slope factor harmful. Center freedom
usually improves matched GD runs; Adam's gains depend strongly on the target
and rates, with substantial degradation on the mixed-frequency target at the
middle center rate.

The [Adam center-rate and bandwidth reanalysis](adam_center_analysis/README.md)
selects the best tested center rate for each prescription. After this
selection, slower readouts help sine and Runge but consistently hurt the mixed
target. It also connects early slope growth to Adam's initial moment history
and uses crossed-dictionary refits to separate center placement from slope
changes at the saved endpoints. The initial-momentum finding is a confound for
scale acquisition: favorable early slopes do not establish that learning can
adapt its scale to later residual demands. The reanalysis also records a case
where the stronger slope factor's error advantage disappears by 20,000 updates.

All 1,134 new trajectories completed 20,000 updates without numerical failure.
Together with the 162 reused fixed-center outcomes, the analysis covers 1,296
outcomes with paired seeds 0 and 1. These are prescribed-rate, finite-horizon
replication results. Two seeds do not establish population-level robustness or
optimal rates, and the best two-seed mean remains $5.879\times10^{-9}$ MSE,
corresponding to $7.668\times10^{-5}$ RMS error.

**Table 1. Notation and measurements.**

| Symbol or term | Meaning |
|---|---|
| $W,N,h$ | Total neurons including halos, core intervals, and reference spacing $h=2/N$ |
| $c_j,b,\gamma_j,x_j$ | Physical neuron readout, output bias, signed slope, and center |
| $\alpha_j$ | Fixed construction reference allowance attached to the original neuron identity |
| $A_j,B,C$ | Readout, slope, and center learning-rate factors; figure labels `frozen`, `h`, `sqrt_h`, `one` denote $C=0,h,\sqrt h,1$ |
| Final-window MSE | Arithmetic mean of post-update training MSEs at updates 18,001–20,000 |
| Two-seed mean | Arithmetic mean of the two final-window MSEs; the descriptive ranking criterion |
| Center displacement / $h$ | Movement relative to the initial center, measured in initial grid spacings |
| Reference refit | Detached readout solve using the learned centers and slopes and the same reference metric in every arm |
| Readout gap $G$ | Actual endpoint midpoint MSE divided by refit midpoint MSE, both at the same final geometry |
| $E(t),E_{\rm refit}(t)$ | Executed and detached-refit midpoint MSE at the saved checkpoint $t$ |
| Centered contribution $w_j$ | RMS of neuron $j$'s executed output after removing its spatial mean; a magnitude diagnostic, not a unique importance measure |
| Mode contribution $a_{jk}$ | Signed projection of neuron $j$'s executed output onto a specified normalized sine or cosine mode $k$ |
| Slope epsilon fraction | Fraction of slopes with Adam's bias-corrected second-moment square root at or below $10^{-8}$; averaged over the last 2,000 updates |

## Controlled comparison

The matrix uses total widths $W=256,512,1024$, respectively $N=225,467,961$
and $h=2/N$; the same continuously normalized unit-RMS sine, mixed-frequency,
and Runge targets; GD and Adam; and seeds 0 and 1. Every configuration is
trained for 20,000 simultaneous full-batch FP64 updates on half-MSE at
$16N+1$ uniform samples on $[-1,1]$, including endpoints.

The targets are

$$
f_{\rm sine}(u)=\sqrt2\sin(2\pi u),\qquad
f_{\rm mixed}(u)=\frac{\sin(2\pi u)+0.1\sin(20\pi u)}{\sqrt{0.505}},\qquad
f_{\rm Runge}(u)=\frac{1}{(1+25u^2)\sqrt{1/52+\arctan(5)/10}}.
$$

**Table 2. Campaign accounting. Each condition retains all nine readout/slope
prescriptions, three widths, three targets, and both optimizers.**

| Block | Seeds | Center factor $C$ | Outcomes | New runs |
|---|---|---|---:|---:|
| Original fixed-center baseline | 0 | 0 | 162 | 0 |
| Fixed-center replication | 1 | 0 | 162 | 162 |
| Learnable centers | 0, 1 | $h,\sqrt h,1$ | 972 | 972 |
| Total | | | 1,296 | 1,134 |

The model is parameterized directly as

$$
q(u)=b+\sum_j c_j\tanh\!\bigl(\gamma_j(u-x_j)\bigr).
$$

The trainable variables are physical $b,c_j,\gamma_j,x_j$. Hidden affine
offsets are implicitly $-\gamma_jx_j$; they are not independently trained.
All centers start at the construction locations with no jitter. In moving
arms every center, including halos, may cross other centers and leave the
domain. There is no projection, clipping, sorting during training, or movement
penalty. Reference $h$, allowances, and initial core/halo labels stay fixed.

For each width/seed, all target, optimizer, and rate conditions share identical
initial readouts and slopes. With independent standard normals $z_j,\xi_j$
from that seed and $s_W=\sqrt{2/(W+1)}$,

$$
c_{j,0}=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j),\qquad
\gamma_{j,0}=\frac53s_W|z_j|,\qquad b_0=0.
$$

Every new trajectory starts from this initialization. The original fixed-center
seed-0 outcomes are reused with their original provenance, not used as warm
starts for moving centers.

**Table 3. The nine readout/slope prescriptions. Row numbers identify these
same settings throughout the report.**

| Row | Readout factor $A_j$ | Slope factor $B$ |
|---:|---|---|
| 1 | $1$ | $1$ |
| 2 | $\sqrt h$ | $h^{-1}$ |
| 3 | $h$ | $h^{-1}$ |
| 4 | $\sqrt h$ | $h^{-2}$ |
| 5 | $h$ | $h^{-2}$ |
| 6 | $\sqrt{\alpha_j}$ | $h^{-1}$ |
| 7 | $\alpha_j$ | $h^{-1}$ |
| 8 | $\sqrt{\alpha_j}$ | $h^{-2}$ |
| 9 | $\alpha_j$ | $h^{-2}$ |

Scalar anchors are $\eta_0=0.01$ for GD and
$0.001$ for Adam. Uniform arms use $\eta_c=\eta_\gamma=\eta_0$; reference
arms $A_j=\alpha_j^p$ use $\eta_c=\eta_0(h/\alpha_{\rm ordinary})^p$,
matching ordinary-neuron readout rates to their uniform counterparts. The
bias also uses the ordinary-neuron readout rate.

Centers have an independent constant update factor:

$$
\Delta x_j=-\eta_0 C v_j^x,\qquad C\in\{0,h,\sqrt h,1\}.
$$

Here $v^x$ is the physical gradient for GD or Adam's normalized moment
direction. Adam accumulates ordinary physical gradients for all groups with
$(\beta_1,\beta_2)=(0.9,0.999)$ and $\epsilon=10^{-8}$; factors act after
normalization. There is no rate schedule. For example, at $W=512$, the GD
center rates are $4.28266\times10^{-5}$, $6.54420\times10^{-4}$, and $0.01$;
Adam uses one tenth of each. These factors control steps, not a bound on total
center displacement.

The physical center gradient is

$$
\frac{\partial L}{\partial x_j}
=-c_j\gamma_j\frac1M\sum_a
[q(u_a)-f(u_a)]\operatorname{sech}^2\!\bigl(\gamma_j(u_a-x_j)\bigr).
$$

Thus actual center motion depends on the evolving model and residual as well
as its rate. A prescribed factor $C=h$ does not imply displacement of one
grid spacing over the complete trajectory.

Training samples define the objective and the final-window ranking. A separate
32,768-point midpoint grid evaluates actual endpoints and detached readout
refits. Neither midpoint results nor refits select checkpoints. Reference
refits use the saved learned centers and slopes with the unchanged construction
metric and relative SVD cutoffs $10^{-10}$, $10^{-12}$, and $10^{-14}$.
The primary refit cutoff is $10^{-12}$. No refit enters training. Rankings are
descriptive selections on these two seeds, with no independent selection or
final-estimation seed split.

## Fixed-center replication

Increasing uniform slope scaling from $h^{-1}$ to $h^{-2}$ improves
final-window MSE in **36 of 36** individual-seed GD comparisons and **31 of
36** Adam comparisons. These comparisons hold the readout factor fixed at
either $\sqrt h$ or $h$ and span all nine target/width combinations and both
seeds. For GD, all 18 setting pairs improve on both seeds; for Adam, 15 do.

Decreasing uniform readout scaling from $\sqrt h$ to $h$ worsens **35 of 36**
comparisons for each optimizer. The seed-1 exceptions are both on Runge at
$W=1024$: GD with $B=h^{-1}$ has an MSE ratio of 0.929, and Adam with
$B=h^{-2}$ has a ratio of 0.957. The corresponding seed-0 ratios are 1.119
and 1.194. Thus the original direction is strongly repeated, while the claim
that every comparison worsens does not survive the second seed.

<figure>
  <img src="center-wiggle-20k-v1/figures/gd_frozen_convergence.png" alt="Fixed-center GD MSE histories with the mean and range over seeds 0 and 1" style="max-width: 100%;">
  <figcaption><strong>Figure 1.</strong> Fixed-center GD training MSE in non-overlapping 1,000-update windows. Lines show arithmetic means across two seeds; shaded bands span their two values and are not confidence intervals. Initialization sensitivity is substantial in several narrow-width settings. Vertical scales differ by panel.</figcaption>
</figure>

## Which rate effects survive center learning?

The controlled uniform comparisons change one rate at a time: rows 2 to 4
and 3 to 5 increase $B$ from $h^{-1}$ to $h^{-2}$; rows 2 to 3 and 4 to 5
decrease $A$ from $\sqrt h$ to $h$. Each family contains 18 paired settings
(two contrasts, three targets, three widths), hence 36 individual-seed
comparisons per center factor. The reference comparison substitutes allowance
weighting at matched ordinary-neuron rates: rows 2 to 6, 3 to 7, 4 to 8,
and 5 to 9. It contains 36 paired settings per center factor.

**Table 4. Persistence across both seeds. Each cell lists settings that
improve on both seeds / worsen on both / have opposing seed directions.
The first two result columns each sum to 18; the reference column sums to 36.**

| Optimizer | Center factor $C$ | Stronger uniform slope rate | Slower uniform readout rate | Matched reference weighting |
|---|---|---:|---:|---:|
| GD | 0 | 18 / 0 / 0 | 0 / 17 / 1 | 20 / 11 / 5 |
| GD | $h$ | 18 / 0 / 0 | 0 / 18 / 0 | 22 / 8 / 6 |
| GD | $\sqrt h$ | 18 / 0 / 0 | 0 / 18 / 0 | 22 / 7 / 7 |
| GD | 1 | 18 / 0 / 0 | 0 / 18 / 0 | 26 / 4 / 6 |
| Adam | 0 | 15 / 2 / 1 | 0 / 17 / 1 | 8 / 16 / 12 |
| Adam | $h$ | 17 / 1 / 0 | 4 / 13 / 1 | 9 / 19 / 8 |
| Adam | $\sqrt h$ | 12 / 4 / 2 | 9 / 7 / 2 | 3 / 25 / 8 |
| Adam | 1 | 4 / 13 / 1 | 7 / 10 / 1 | 3 / 19 / 14 |

GD preserves both uniform effects at every moving-center rate tested. Adam
does not: at $C=1$, stronger slope scaling worsens 27 of 36 individual-seed
comparisons, whereas it improves 31 of 36 with frozen centers. At
$C=\sqrt h$, slowing uniform readouts improves 20 of 36 comparisons, versus
only 1 of 36 with frozen centers. The tested timescales therefore interact
with center learning in Adam.

Reference weighting also has no universal advantage. At $C=1$ it improves
26 of 36 GD settings on both seeds, but at $C=\sqrt h$ it worsens 25 of
36 Adam settings on both seeds. Because ordinary-neuron and bias rates are
matched, this comparison concerns rates attached to the original corrected
halo neurons. Their labels remain fixed even after centers cross.

### Adam's readout preference can reverse

A matched example makes the interaction concrete. For sine at $W=256$,
compare rows 4 and 5: the slope factor remains $h^{-2}$ and the ordinary
readout factor decreases from $\sqrt h$ to $h$. With frozen centers, this
change worsens MSE by factors of 1,772 and 3,440 on seeds 0 and 1. With
$C=\sqrt h$, the same change produces MSE ratios of 0.0797 and 0.0568,
improving both seeds. The two-seed row-5 MSE is $1.346\times10^{-8}$,
with individual values $1.605\times10^{-8}$ and $1.087\times10^{-8}$.

This is a post-hoc illustrative comparison within the complete matrix. It
shows that the fixed-center penalty from slowing readouts is not a universal
rule once Adam also moves centers. It does not identify an optimal rate, and
the mechanism cannot be inferred from the loss curve alone. Here the RMS
center displacements are 14.37 and 13.27 reference spacings, respectively.

<figure>
  <img src="center-wiggle-20k-v1/figures/adam_sqrt_h_convergence.png" alt="Adam convergence for center factor square root of h across all targets and widths" style="max-width: 100%;">
  <figcaption><strong>Figure 2.</strong> Adam with center factor √h. Each line is the mean of two seeds' 1,000-update window MSEs, with their range shaded. The slower-readout, stronger-slope prescription (row 5, purple) reaches the lowest final-window mean for sine and Runge at every width. The mixed target retains much larger error. These curves summarize the full horizon; the ranking uses updates 18,001–20,000.</figcaption>
</figure>

## Accuracy depends on the target and center rate

The heatmaps compare each prescription with its own frozen-center control,
using ratios of two-seed means. GD has broad gains, especially on Runge.
Adam has both large gains and large losses: strong slope scaling combined
with larger center rates is particularly unfavorable on the mixed target.

<figure>
  <img src="center-wiggle-20k-v1/figures/gd_center_effect.png" alt="GD moving-to-frozen MSE ratios for all nine prescriptions, targets, widths, and three center rates" style="max-width: 100%;">
  <figcaption><strong>Figure 3.</strong> GD ratios of moving-center to frozen-center two-seed mean final-window MSE. Blue indicates lower error; red indicates higher error. Rows follow Table 3. Each center arm is compared with the same prescription and initialization seeds. Colors saturate at ratios 10⁻³ and 10³; exact values remain in the numerical artifacts.</figcaption>
</figure>

<figure>
  <img src="center-wiggle-20k-v1/figures/adam_center_effect.png" alt="Adam moving-to-frozen MSE ratios showing target-dependent gains and degradation" style="max-width: 100%;">
  <figcaption><strong>Figure 4.</strong> The same paired comparison for Adam. Moving centers greatly improves several previously poor prescriptions, while rows 4 and 8 lose accuracy on the mixed target at center factors √h and 1. These are prescription-matched ratios, not ratios to the best frozen prescription.</figcaption>
</figure>

**Table 5. Lowest two-seed mean final-window MSE among the nine prescriptions
within each condition. Parentheses give the selected row from Table 3.
This is descriptive selection on the same two seeds; individual seed scores
are retained beside every mean in [the complete table](center-wiggle-20k-v1/two_seed_summary.csv).**

| Optimizer | Target | $W$ | Frozen | $C=h$ | $C=\sqrt h$ | $C=1$ |
|---|---|---:|---:|---:|---:|---:|
| GD | Sine | 256 | $1.05\times10^{-1}$ (9) | $8.55\times10^{-4}$ (8) | $1.05\times10^{-3}$ (8) | $1.04\times10^{-3}$ (9) |
| GD | Sine | 512 | $8.12\times10^{-4}$ (4) | $4.19\times10^{-4}$ (8) | $2.13\times10^{-4}$ (8) | $6.11\times10^{-5}$ (4) |
| GD | Sine | 1024 | $2.72\times10^{-5}$ (4) | $2.73\times10^{-5}$ (4) | $2.66\times10^{-5}$ (4) | $1.86\times10^{-5}$ (8) |
| GD | Mixed | 256 | $1.07\times10^{-1}$ (9) | $1.01\times10^{-2}$ (8) | $1.13\times10^{-2}$ (8) | $9.73\times10^{-3}$ (8) |
| GD | Mixed | 512 | $8.60\times10^{-3}$ (4) | $7.53\times10^{-3}$ (8) | $5.88\times10^{-3}$ (4) | $5.69\times10^{-3}$ (8) |
| GD | Mixed | 1024 | $7.85\times10^{-3}$ (4) | $7.85\times10^{-3}$ (4) | $7.70\times10^{-3}$ (4) | $6.69\times10^{-3}$ (9) |
| GD | Runge | 256 | $2.87\times10^{-2}$ (8) | $5.79\times10^{-3}$ (8) | $1.56\times10^{-4}$ (8) | $1.48\times10^{-5}$ (8) |
| GD | Runge | 512 | $9.19\times10^{-3}$ (8) | $8.52\times10^{-3}$ (8) | $1.91\times10^{-4}$ (8) | $5.60\times10^{-6}$ (8) |
| GD | Runge | 1024 | $3.12\times10^{-3}$ (8) | $2.86\times10^{-3}$ (8) | $5.83\times10^{-4}$ (8) | $4.91\times10^{-6}$ (4) |
| Adam | Sine | 256 | $2.47\times10^{-7}$ (4) | $1.79\times10^{-7}$ (4) | $1.35\times10^{-8}$ (5) | $3.37\times10^{-7}$ (4) |
| Adam | Sine | 512 | $3.85\times10^{-7}$ (4) | $3.59\times10^{-7}$ (4) | $1.49\times10^{-8}$ (5) | $9.77\times10^{-8}$ (3) |
| Adam | Sine | 1024 | $1.14\times10^{-6}$ (4) | $4.43\times10^{-7}$ (5) | $3.81\times10^{-7}$ (5) | $4.65\times10^{-8}$ (3) |
| Adam | Mixed | 256 | $1.09\times10^{-6}$ (8) | $1.94\times10^{-6}$ (8) | $1.48\times10^{-4}$ (4) | $2.04\times10^{-6}$ (2) |
| Adam | Mixed | 512 | $4.67\times10^{-7}$ (4) | $4.38\times10^{-7}$ (4) | $7.05\times10^{-5}$ (4) | $1.26\times10^{-6}$ (2) |
| Adam | Mixed | 1024 | $1.18\times10^{-6}$ (4) | $9.95\times10^{-7}$ (4) | $1.48\times10^{-5}$ (2) | $9.48\times10^{-7}$ (2) |
| Adam | Runge | 256 | $1.95\times10^{-7}$ (4) | $1.09\times10^{-8}$ (5) | $5.88\times10^{-9}$ (5) | $1.99\times10^{-8}$ (5) |
| Adam | Runge | 512 | $4.34\times10^{-7}$ (4) | $4.24\times10^{-8}$ (9) | $2.81\times10^{-8}$ (5) | $4.87\times10^{-8}$ (5) |
| Adam | Runge | 1024 | $7.12\times10^{-7}$ (2) | $3.01\times10^{-7}$ (9) | $2.88\times10^{-7}$ (5) | $5.23\times10^{-8}$ (3) |

For Adam, $C=\sqrt h$ improves the best mean on sine and Runge at all three
widths, but worsens it on the mixed target by factors of 136, 151, and 12.6
at widths 256, 512, and 1024. Thus the gains are not persistent across target
functions under a single center prescription. Nor does larger width uniformly
improve accuracy at these prescribed rates and this update budget.

The lowest mean is Adam on Runge at $W=256$, row 5, $C=\sqrt h$:
$5.879\times10^{-9}$ MSE, from seed scores $2.989\times10^{-9}$ and
$8.770\times10^{-9}$. The square root of that mean is
$7.668\times10^{-5}$, so this finite-horizon result still leaves a substantial
gap to function approximation near arithmetic precision.

## How much center movement occurred?

The median RMS displacement increases with the prescribed center rate, but
the displacement distribution is broad. Even the $C=h$ Adam arm has a median
movement of 1.81 reference spacings. The larger factors often rearrange the
dictionary substantially: every Adam trajectory with $C=\sqrt h$ or $1$
has at least one adjacent inversion in the original neuron ordering.

**Table 6. Center-motion comparisons. Each row contains 81 prescription/target/width
settings, each paired across two seeds. Direction counts compare each moving
run with its own frozen control. Displacement summaries use all 162 individual
trajectories, measured in reference spacings.**

| Optimizer | $C$ | Both improve | Both worsen | Opposing directions | Median RMS shift / $h$ | Maximum RMS shift / $h$ |
|---|---|---:|---:|---:|---:|---:|
| GD | $h$ | 68 | 2 | 11 | 0.430 | 2.24 |
| GD | $\sqrt h$ | 75 | 2 | 4 | 3.70 | 9.78 |
| GD | 1 | 76 | 2 | 3 | 11.98 | 35.80 |
| Adam | $h$ | 63 | 3 | 15 | 1.81 | 9.28 |
| Adam | $\sqrt h$ | 60 | 12 | 9 | 11.51 | 63.44 |
| Adam | 1 | 49 | 28 | 4 | 37.85 | 207.63 |

These counts give equal weight to every prescription, including poorly
performing frozen settings. They therefore complement the best-score table;
they do not measure improvement over the best frozen prescription. A center
rate that helps many weak baselines can still worsen the best achievable
score within the tested nine rows.

<figure>
  <img src="center-wiggle-20k-v1/figures/motion_vs_accuracy.png" alt="Individual paired error ratios versus RMS center displacement in initial grid spacings" style="max-width: 100%;">
  <figcaption><strong>Figure 5.</strong> Each point is one moving-center trajectory paired with its frozen seed and prescription. Points below the horizontal line improve final-window MSE. Larger center displacement accompanies both improvements and degradation in Adam. The axes differ between optimizers; the plot does not identify center displacement itself as the causal variable.</figcaption>
</figure>

## The learned dictionary can also deteriorate

The mixed-frequency target supplies a counterexample to interpreting center
freedom as an automatic improvement. For Adam at $W=256$, row 4 and
$C=\sqrt h$, the final-window MSEs are $2.433\times10^{-5}$ and
$2.717\times10^{-4}$. The corresponding frozen-center values are
$1.070\times10^{-6}$ and $1.363\times10^{-6}$. A detached readout solve
on each final learned dictionary leaves nearly the same midpoint error as
the trained endpoint.

**Table 7. Endpoint comparison for the selected Adam mixed-target example, $W=256$,
row 4. All columns are midpoint MSEs; refits use relative cutoff $10^{-12}$.**

| Seed | Frozen endpoint | Frozen refit | $C=\sqrt h$ endpoint | $C=\sqrt h$ refit |
|---:|---:|---:|---:|---:|
| 0 | $6.867\times10^{-7}$ | $1.376\times10^{-7}$ | $2.479\times10^{-5}$ | $2.400\times10^{-5}$ |
| 1 | $6.657\times10^{-7}$ | $2.465\times10^{-7}$ | $2.743\times10^{-4}$ | $2.715\times10^{-4}$ |

Across all three refit cutoffs, moving-center midpoint MSE stays within
$[2.394,2.402]\times10^{-5}$ on seed 0 and
$[2.714,2.716]\times10^{-4}$ on seed 1. The readout coefficient norms,
however, grow from about $7.47\times10^3$ to $4.93\times10^8$ on seed 0
and $4.54\times10^3$ to $2.11\times10^9$ on seed 1 as the cutoff decreases.
These solves diagnose the achieved dictionary at finite precision; they are
not a stable-coefficient or arbitrary-precision capacity certificate.

For this example, the evidence points to a poorer final dictionary under
the chosen center rate, beyond an underfit readout or an isolated error
spike. The moving-center model class still contains the fixed-center models.
The observation concerns the trajectory selected by this optimizer and rate,
not an intrinsic loss of approximation capacity from adding trainable centers.

Across the campaign, many trained endpoints remain far above the detached
refit error, particularly under GD. Thus freeing centers has not removed the
gap between the acquired features and what the optimizer executes with them.
The refit is a separate linear solve with potentially large coefficients and
cutoff sensitivity; it supplies diagnostic evidence, not another trained
outcome or a guarantee that longer optimization will attain that error.

<figure>
  <img src="center-wiggle-20k-v1/figures/executed_vs_refit.png" alt="Actual endpoint midpoint MSE against detached refit midpoint MSE for every outcome" style="max-width: 100%;">
  <figcaption><strong>Figure 6.</strong> Each point shows the saved endpoint and a detached reference-metric readout refit on its actual learned slopes and centers. The cutoff is 10⁻¹². Very small refit errors can coexist with much larger executed errors; axes and ranges differ between optimizers. Refit predictions never enter training or checkpoint selection.</figcaption>
</figure>

## Proximity to the readout refit

The separation visible in Figure 6 is associated with learned steepness and
the slope optimizer's normalization regime. Quantify proximity using

$$
G=\frac{E_{\rm endpoint}}{E_{\rm refit}},\qquad
F_{\rm removable}=1-\frac1G.
$$

Both errors use the final parameters at update 20,000 and the same midpoint
grid. Thus $G=1$ means the computed refit does not improve error; $G=100$
means it removes 99% of the actual endpoint MSE. This concerns the numerical
readout solve at the current geometry, not a universal Adam accuracy floor or
an exact capacity certificate.

For a descriptive comparison, call $G\le1.1$ close and $G\ge100$ a large gap.
These thresholds were chosen after the runs, not as training or success
criteria. Of 648 Adam endpoints, 75 are close, 301 have a large gap, and 272
lie between those thresholds.

**Table 8. Saved diagnostics for the two Adam endpoint groups. Entries other
than counts are medians over individual runs. Relative steepness is first
summarized by a neuronwise median within each run.**

| Diagnostic | Within 10% of refit, $G\le1.1$ | At least 100-fold gap, $G\ge100$ |
|---|---:|---:|
| Number of runs | 75 | 301 |
| Median $\lvert h\gamma\rvert$ | 1.405 | 0.01690 |
| Retained numerical rank / $(W+1)$ | 0.856 | 0.228 |
| Slope epsilon fraction | 96.7% | 19.5% |
| RMS center displacement / $h$ | 15.85 | 3.30 |

The retained rank counts directions above the relative $10^{-12}$ cutoff in
the reference-scaled readout matrix; it is not a condition number. Broad,
overlapping features often leave a much larger gap between the trained
readout and the refit. The learned median steepness and slope epsilon fraction
each correlate negatively with $\log_{10}G$ within all nine target/width
groups, and separately on both seeds. The within-group Spearman correlations
range from $-0.75$ to $-0.29$ for steepness and $-0.82$ to $-0.45$ for epsilon
fraction. Center displacement alone is less informative: its pooled
correlation is $-0.16$, versus $-0.56$ for steepness. These are descriptive
associations among related runs, not independent statistical replications or
causal effects.

<figure>
  <img src="adam_center_analysis/refit_gap/gap_vs_steepness.png" alt="Endpoint to refit MSE ratio versus learned relative steepness for all Adam runs, separated by target and colored by slope-rate factor" style="max-width: 100%;">
  <figcaption><strong>Figure 7.</strong> Each point is one of the 648 Adam outcomes, with all widths, seeds, center rates, and readout prescriptions included. Both axes are logarithmic and shared across panels. Large vertical values mean substantial improvement remains available from the numerical readout refit. The dotted line marks a ratio of 1.1 and the dashed line 100. The mixed target includes broad-feature runs already close to a poor refit error, so steepness alone does not determine proximity.</figcaption>
</figure>

The close group has two distinct parts. Fifty-eight runs use the $h^{-2}$
slope factor. The remaining 17 use the raw prescription, all on the mixed
target: their median relative steepness is below 0.003, yet their refit MSE
remains between 0.00933 and 0.00965. Almost exhausting the readout improvement
can therefore occur with very broad features as well as steep ones. The close
group contains 66 mixed-target and nine sine outcomes, and no Runge outcomes
under this strict threshold. No single preferred bandwidth follows from this
classification.

The optimizer diagnostic also needs qualification. A large epsilon fraction
means $\sqrt{\widehat v^\gamma}\le\epsilon$ for many coordinates; it does not
imply zero slope motion. The median per-update RMS change in $h\gamma$ over
the last 2,000 updates is $4.88\times10^{-5}$ in the close group and
$1.56\times10^{-5}$ in the large-gap group. Large slope factors can amplify
small normalized directions. Readout epsilon fractions are zero throughout
these final windows, so readout epsilon dominance does not explain the
large-gap group. The data do not establish whether conditioning, constant-rate
fluctuations, or another optimization effect accounts for its residual gap.

A comparison holding the target, width, readout factor, center factor, and
seeds fixed illustrates why proximity and approximation quality must both be
reported.

**Table 9. Adam on the mixed target at $W=512$, $A=\sqrt h$, and $C=1$.
Errors average the two seed endpoints; the gap is their ratio of means, and
steepness averages the two seed medians. Only the slope-rate factor changes.**

| Slope factor $B$ | Median $\lvert h\gamma\rvert$ | Actual endpoint MSE | Refit MSE | Ratio of mean errors |
|---|---:|---:|---:|---:|
| $h^{-1}$ | 0.04327 | $1.286\times10^{-6}$ | $4.343\times10^{-10}$ | 2,961 |
| $h^{-2}$ | 1.40359 | $9.856\times10^{-4}$ | $9.855\times10^{-4}$ | 1.00002 |

The stronger-factor run nearly attains its computed refit error on each seed,
but that error is much worse. The weaker-factor features support a much more
accurate refit, while training leaves a large readout gap on each seed. This
distinguishes two problems worth investigating: improving the current feature
set when its readout is nearly exhausted, and realizing the approximation
already available within a feature set. It does not show how those features
were acquired or establish a globally optimal nonlinear model.

All 75 close outcomes remain within 10% at all three refit cutoffs. Of the
301 large-gap outcomes, 273 retain at least a 100-fold gap at all three.
Relaxing the close threshold to a factor of two includes 176 runs, whose
median relative steepness is still 1.406. This supports the qualitative
separation while retaining the limitations of finite-precision refitting.

This added analysis reads saved summaries, traces, and refits only. The
[per-run diagnostics](adam_center_analysis/refit_gap/records.csv),
[group counts and associations](adam_center_analysis/refit_gap/summary.json),
and [input hashes and checks](adam_center_analysis/refit_gap/provenance.json)
retain the evidence. All 648 traces are complete and finite; re-extracted
final-window scores and primary-cutoff refit ratios agree with the original
artifacts. The code compiles, and Figure 7 was visually inspected, including
the full range of all plotted points. Reproduce the extraction and figure with
[adam_refit_gap_analysis.py](../../../../experiments/expD06_fixed_center_scales/adam_refit_gap_analysis.py),
recorded through commit `60469dab`:

```bash
.venv/bin/python -m experiments.expD06_fixed_center_scales.adam_refit_gap_analysis
```

## Late evolution with the $h^{-2}$ slope factor

The Runge example is still adapting its slopes usefully at 20,000 updates.
A nearly constant median steepness hides substantial changes in individual
neurons. Saved-checkpoint refits also improve, so the falling executed loss
cannot be attributed solely to the readout approaching a fixed approximation
floor. This analysis uses existing traces and checkpoints; it does not extend
training beyond 20,000 updates.

Across all four $h^{-2}$ prescriptions, three widths, three targets, and four
center factors, there are 144 settings with two seeds each. Comparing updates
18,001–20,000 against 16,001–18,000, both seeds improve in 109 settings, both
worsen in nine, and the seeds disagree in 26. By target, the counts improving
on both seeds are 31/48 for Runge, 44/48 for mixed, and 34/48 for sine.
These counts use any strict decrease, including very small decreases; they
do not establish a meaningful future convergence rate.

**Table 10. Late trends for Adam `h_inv_h2` at $W=512$: readout factor $h$
and slope factor $h^{-2}$. Steepness entries average the two seed medians.
The final error averages both seeds and updates 18,001–20,000. The improvement
factor divides the two-seed mean error over 16,001–18,000 by that final error,
so values above one indicate improvement.**

| Target | Center factor | Median $\lvert h\gamma\rvert$ at 10k | At 20k | Final-window MSE | Late improvement factor |
|---|---|---:|---:|---:|---:|
| Runge | Frozen | 1.398 | 1.137 | $2.885\times10^{-6}$ | 1.89 |
| Runge | $h$ | 1.402 | 1.393 | $4.319\times10^{-8}$ | 2.09 |
| Runge | $\sqrt h$ | 1.402 | 1.403 | $2.815\times10^{-8}$ | 2.68 |
| Runge | $1$ | 1.403 | 1.403 | $4.874\times10^{-8}$ | 1.93 |
| Mixed | Frozen | 2.159 | 2.523 | $2.839\times10^{-4}$ | 2.47 |
| Mixed | $h$ | 1.712 | 1.695 | $1.053\times10^{-5}$ | 3.01 |
| Mixed | $\sqrt h$ | 1.421 | 1.438 | $1.154\times10^{-3}$ | 1.05 |
| Mixed | $1$ | 1.403 | 1.402 | $2.173\times10^{-3}$ | 1.02 |

For Runge with center factor $\sqrt h$, the final-window error is about
90-fold smaller than the corresponding 8,001–10,000 average. Between the
10k and 20k checkpoints, 190 and 180 of the 512 neurons broaden by more
than 1% on seeds 0 and 1; another 200 and 192 sharpen by more than 1%.
Thus 76.2% and 72.7% of the neurons change slope magnitude appreciably even
though the median barely moves. The RMS net change in $h\gamma$ is 0.182
and 0.234. Those net changes are 79% and 73% of the accumulated RMS path,
respectively, which indicates substantial displacement rather than only
back-and-forth motion.

Motion also persists in the final 2,000 updates: the mean per-update RMS
change in $h\gamma$ is $1.87\times10^{-5}$ and $2.25\times10^{-5}$ on the two
seeds. The corresponding values over 8,001–10,000 are
$2.14\times10^{-5}$ and $2.59\times10^{-5}$. Slope motion has slowed modestly,
not collapsed, despite the final slope epsilon fractions reaching 87.5% and
84.9%. The high physical slope rate still amplifies small normalized updates.

<figure>
  <img src="adam_center_analysis/late_slopes/late_motion.png" alt="Late training loss and neuronwise slope changes for the Runge and mixed targets at width 512 with readout factor h, slope factor inverse h squared, and center factor square root h" style="max-width: 100%;">
  <figcaption><strong>Figure 8.</strong> Both columns use Adam <code>h_inv_h2</code>, W=512, and center factor √h. The upper panels show 500-update mean training MSE, with different vertical ranges for the two targets. Each point in a lower panel is one neuron on one seed, compared between 10k and 20k. Points below the diagonal broaden; points above it sharpen. All points are shown. A stable median can coexist with large and oppositely directed changes among individual neurons.</figcaption>
</figure>

To distinguish useful feature changes from readout catch-up, refit all four
combinations of the saved 10k and 20k slopes and centers. The readout is solved
anew for each combination on the original training grid and evaluated on the
same 32,768 midpoints as the endpoint analysis. These are diagnostic feature
sets, not training runs in which one parameter group was frozen.

**Table 11. Readout-refit midpoint MSE for the four saved-geometry combinations,
averaged over the two seeds. All cases have $W=512$, prescription `h_inv_h2`,
center factor $\sqrt h$, and relative SVD cutoff $10^{-12}$.**

| Slopes from | Centers from | Runge refit MSE | Mixed refit MSE |
|---|---|---:|---:|
| 10k | 10k | $3.924\times10^{-7}$ | $1.11920\times10^{-3}$ |
| 10k | 20k | $1.168\times10^{-7}$ | $1.07477\times10^{-3}$ |
| 20k | 10k | $1.753\times10^{-7}$ | $1.11743\times10^{-3}$ |
| 20k | 20k | $1.170\times10^{-8}$ | $1.06995\times10^{-3}$ |

For Runge, the jointly evolved feature set supports a 33.5-fold better refit.
Holding the final centers fixed, replacing the 10k slopes with the 20k slopes
improves the refit by 9.98-fold. Holding the final slopes fixed, the late center
changes improve it by 15.0-fold. Both groups therefore contribute to the
better final feature set. Across cutoffs $10^{-10}$, $10^{-12}$, and
$10^{-14}$, the joint improvement ranges from 30.1-fold to 37.5-fold, while
the slope comparison at final centers remains between 9.96-fold and
10.14-fold. Some refits have large coefficient norms, so these remain numerical
approximation diagnostics rather than exact attainable-error certificates.

The same conclusion about usefulness does not transfer to mixed with center
factor $\sqrt h$. Its slopes also move, but the joint refit improves by only
4.4%, and replacing the old slopes at the final centers improves it by only
0.45%. The median steepness increases from 1.421 to 1.438. This comparison
shows why movement alone is insufficient evidence of useful scale acquisition.
It does not indict this slope prescription for the mixed target at every
center rate: with center factor $h$, its final-window error is much lower
and still decreases threefold between the last two windows in Table 10.

Readout optimality itself does not imply slope stationarity. For feature
matrix $\Phi$, residual $r=\Phi c-y$, and slope Jacobian $J_\gamma$, exact
readout stationarity gives $\Phi^T r=0$; it does not require
$J_\gamma^T r=0$. The residual left outside the readout span can still couple
to changes in the feature geometry.

At the saved Runge 20k endpoints, project the current training residual onto
the complement of the readout singular vectors retained at cutoff
$10^{-12}$. This component contains 61.1% and 65.5% of the squared residual
on the two seeds. Reconstructing the next Adam slope update from the saved
moments and fresh endpoint gradient gives a descent direction for both the
full residual and this perpendicular contribution. The cosines between the
negative perpendicular slope gradient and the next update are 0.419 and
0.508. Thus a residual-driven geometry direction remains available at 20k;
the readout's proximity to its refit has not made the slopes stationary.
This decomposition uses the executed readout coefficients. It is not the
gradient of the loss after exactly minimizing over the readout, nor a
guarantee that a finite joint update or a long continuation will improve.

The measured Runge trends support expecting further progress from a
continuation, but two seeds and a 20k horizon do not give a probability of
reaching any specified precision or identify the eventual floor. In
particular, the observed useful trajectory does not involve a global return
to $\lvert h\gamma\rvert\approx0.25$. Some neurons broaden, others sharpen,
and centers move. The construction scale is a useful reference, not a
demonstrated necessary destination for this learned feature set.

The [288 per-run trajectories](adam_center_analysis/late_slopes/motion.csv),
[neuronwise changes](adam_center_analysis/late_slopes/neurons.csv),
[48 refit records and endpoint gradient diagnostics](adam_center_analysis/late_slopes/focal_refits.json),
and [verification results](adam_center_analysis/late_slopes/verification.json)
retain the evidence. Checks confirm complete finite states and traces,
net movement bounded by accumulated path, agreement with saved final scores
and steepness summaries, reconstructed gradients and losses, central
finite-difference slope derivatives, and reproduction of all original focal
endpoint refits at all three cutoffs. Figure 8 was visually inspected.
The analysis code and evidence are recorded in commit `94f94a3f`; reproduce
them with
[adam_late_slope_analysis.py](../../../../experiments/expD06_fixed_center_scales/adam_late_slope_analysis.py):

```bash
OPENBLAS_NUM_THREADS=2 JAX_PLATFORMS=cpu .venv/bin/python -m experiments.expD06_fixed_center_scales.adam_late_slope_analysis
```

## Geometry distributions and learning speed

Useful late motion does not establish that the model can readily escape an
inherited scale regime. The earlier
[one-gradient impulse diagnostic](adam_center_analysis/initial_moment_diagnostic.json)
predicts $\lvert h\gamma\rvert\approx1.402$ for the $W=512$, $h^{-2}$ arm.
For both Runge and mixed with $A=h$ and $C=\sqrt h$, the actual median is
already approximately 1.402 by update 200 on both seeds. Subsequent useful
adaptation can coexist with this strong startup imprint. The saved runs
neither establish a preferred universal steepness nor exclude confinement to
an unfavorable region of parameter space.

The following post-hoc comparison holds $W=512$, $A=h$, $C=\sqrt h$, target,
and seed fixed while comparing $B=h^{-1}$ (`h_inv_h`) against $B=h^{-2}$
(`h_inv_h2`). It follows the same Runge example and adds the mixed target,
using both seeds and checkpoints at 1k, 5k, 10k, and 20k. It is not a new
training experiment or a claim about every center rate.

For neuron feature $\phi_j(u)=\tanh(\gamma_j(u-x_j))$, define

$$
w_j=\left\langle\left[c_j\bigl(\phi_j-\langle\phi_j\rangle\bigr)\right]^2
\right\rangle^{1/2},
$$

where brackets denote the mean over the 32,768 evaluation midpoints. This
distinguishes a nearly constant or tiny contribution from one that varies
appreciably on the domain. It does not account for cancellation between
neurons and is not an ablation-based importance score.

<figure>
  <img src="adam_center_analysis/geometry_trajectories/center_slope_distributions.png" alt="Learned center versus relative slope magnitude for both seeds of matched weak and strong slope-rate Adam runs on Runge and mixed" style="max-width: 100%;">
  <figcaption><strong>Figure 9.</strong> Actual joint center–slope distributions at 20k for W=512, readout factor h, and center factor √h. Each point is one neuron; circles and triangles distinguish seeds. Colors show the centered contribution divided by its sum within that run, with values below 10⁻⁸ sharing the lowest color. All points are retained. Vertical axes are logarithmic above 0.001 and linear below, with different panel ranges. Dotted vertical lines mark the domain boundaries. The weaker slope-rate mixed runs develop broad and sharp populations; the stronger-rate runs retain a prominent population near their initial impulse scale.</figcaption>
</figure>

The [distribution histories](adam_center_analysis/geometry_trajectories/scale_distributions_over_time.png)
show neuron-count and contribution-weighted cumulative distributions at all
four checkpoints, giving equal total weight to each seed. On mixed with
$B=h^{-1}$, the 20k neuron-count medians are 0.0522 and 0.0227, while the
$w_j$-weighted medians are 0.505 and 0.523. A single unweighted median therefore
describes the scale of many neurons without describing where most individual
output variation resides. An RMS slope would also collapse these populations
and give disproportionate influence to extreme slopes. RMS displacement
remains a useful movement budget, but neither statistic establishes useful
scale acquisition. Overall prediction RMS remains an accuracy measure; it
needs mode-resolved errors to expose which target components remain unfitted.

Reference $h$ is fixed, but every $\gamma_j$ is learnable and
$h\gamma_j$ is unconstrained. Moving centers also change local spacing:
for mixed with $B=h^{-2}$, the largest adjacent-center gaps at 20k are about
$29.6h$ on both seeds, while median gaps are about $0.52h$. Thus even a fixed
median $\lvert h\gamma\rvert$ would not imply fixed local overlap. The joint
distribution and neighbor spacings must accompany the reference-normalized
slopes; the physical transition width is of order $1/\lvert\gamma_j\rvert$.

Neither proximity to the executed/refit diagonal nor distance above it ranks
learning speed. Define $G(t)=E(t)/E_{\rm refit}(t)$. For positive errors on
the same evaluation grid,

$$
\log_{10}E(t)=\log_{10}E_{\rm refit}(t)+\log_{10}G(t).
$$

The decrease per update in $\log_{10}E$ consequently splits into the decrease
in computed refit error and the decrease in the log gap. This is a diagnostic
identity, not a causal separation of geometry and readout updates. A small gap
can accompany a steadily improving feature set or a plateau at a poor one.
A large gap can accompany useful available approximation or readout directions
that are difficult to realize. Closing the gap is not sufficient: it can also
happen when the computed refit error becomes worse.

**Table 12. Executed learning speed over 10k–20k for the matched W=512 Adam
runs with $A=h$ and $C=\sqrt h$. The reduction factor compares two-seed mean
training MSE over 8,001–10,000 against 18,001–20,000. It is a finite-interval
comparison, not a fitted asymptotic convergence rate.**

| Target | Slope factor | Error reduction factor | Final-window MSE |
|---|---|---:|---:|
| Runge | $h^{-1}$ | 3.62 | $1.651\times10^{-7}$ |
| Runge | $h^{-2}$ | 89.8 | $2.815\times10^{-8}$ |
| Mixed | $h^{-1}$ | 7.97 | $4.184\times10^{-4}$ |
| Mixed | $h^{-2}$ | 1.97 | $1.154\times10^{-3}$ |

<figure>
  <img src="adam_center_analysis/geometry_trajectories/executed_refit_trajectories.png" alt="Executed and refit MSE histories and trajectories in the executed versus refit plane for matched Runge and mixed Adam runs" style="max-width: 100%;">
  <figcaption><strong>Figure 10.</strong> Same matched runs as Table 12. Upper panels show midpoint errors at saved checkpoints, with two-seed arithmetic means and bands spanning the individual seeds. Solid lines are executed errors; dashed lines are detached refits at cutoff 10⁻¹². Lower panels trace the two-seed means through the executed/refit plane; labels give update counts in thousands, and the dotted line denotes equality. These are checkpoint errors, not the smoothed training-window scores in Table 12. The near-diagonal strong-slope Runge trajectory continues improving; the corresponding mixed trajectory approaches a much poorer floor.</figcaption>
</figure>

For Runge, the stronger-rate arm is worse at 10k but learns faster over the
second half and finishes better by the window criterion. The weaker-rate arm
has a much better numerical refit throughout, which its executed readout does
not realize. Its checkpoint errors fluctuate enough that the 10k-to-20k
endpoint comparison worsens even while the window means improve. Sparse
endpoint differences alone are therefore an unreliable speed estimate here.

For mixed, the weaker-rate arm overtakes the stronger arm while retaining a
larger readout gap. Its mean primary-cutoff refit error worsens from
$4.43\times10^{-8}$ at 10k to $2.80\times10^{-5}$ at 20k as executed error
falls. The mean refit deterioration appears at all three cutoffs, but its
factor ranges from about 11 to 18,600; one seed reverses direction at the
other cutoffs, and large refit coefficients make the diagnostic sensitive.
This is evidence that a shrinking numerical refit gap need not represent
better geometry, not an exact capacity-loss certificate. These matched cases
support no universal preference for either side of the gap comparison.

For a multiple-sine target, scale populations alone cannot identify frequency
specialization. A tanh is not a single Fourier mode; centers set its spatial
placement and readout coefficients combine its broad frequency contributions.
A shared slope population can carry several target frequencies. Five
frequencies therefore need not yield five slope clusters, and five clusters
would not by themselves prove useful specialization.

For a specified normalized sine or cosine $\psi_k$, the actual signed
contribution is

$$
a_{jk}=c_j\langle\phi_j,\psi_k\rangle.
$$

Summing $a_{jk}$ over neurons recovers that mode of the network output, up to
the output-bias contribution. Tracking the residual's sine and cosine
coefficients measures both amplitude and phase errors. Summing contributions
by slope population links the parameter distribution to its function without
equating slope and frequency. The remaining error outside the target modes
must also be retained, since fitting their coefficients need not eliminate
spurious oscillations.

<figure>
  <img src="adam_center_analysis/geometry_trajectories/frequency_contributions.png" alt="Signed cumulative contributions of neurons ordered by relative slope to the low and high sine modes of the mixed target" style="max-width: 100%;">
  <figcaption><strong>Figure 11.</strong> Executed mixed-target readouts at 20k for the matched W=512 runs. Each curve sums a target sine mode's signed neuron contributions in increasing order of relative slope and divides by that target coefficient. The low and high modes are sin(2πu) and sin(20πu); line styles distinguish seeds. Values may decrease or become negative because contributions cancel. One means the correct sine coefficient, not zero total prediction error. In the weaker-rate arm, the sharper population supplies most of the net contribution to both frequencies despite the visible broad population in Figure 9.</figcaption>
</figure>

The evidence supports measuring joint center–slope distributions, movement of
individual neurons between scales, signed mode contributions, and executed
and refitted residual errors per target mode over time. A five-sine study
would test whether learning reallocates useful scales as residual demands
change; a fixed number of slope clusters should not be its success criterion.
The present data show adaptation within an inherited geometry and
target-dependent learning speeds, but do not establish unrestricted ability
to acquire new scales after those initial dynamics.

The [checkpoint records](adam_center_analysis/geometry_trajectories/checkpoints.json),
[two-seed summaries](adam_center_analysis/geometry_trajectories/summary.json),
[neuron arrays](adam_center_analysis/geometry_trajectories/neurons.npz), and
[verification record](adam_center_analysis/geometry_trajectories/verification.json)
contain 32 saved states and 96 numerical refits. Checkpoint losses and all
original endpoint refits are reproduced; the four sine/cosine vectors are
orthonormal on the midpoint grid, and summed neuron contributions reproduce
the output projections. All figures were visually inspected. No training
or five-sine objective was added. The analysis code and evidence are in
commit `16d22a90`; reproduce them using
[adam_geometry_trajectories.py](../../../../experiments/expD06_fixed_center_scales/adam_geometry_trajectories.py):

```bash
OPENBLAS_NUM_THREADS=2 JAX_PLATFORMS=cpu .venv/bin/python -m experiments.expD06_fixed_center_scales.adam_geometry_trajectories
```

## Scope and reproducibility

The campaign tests the persistence of constant physical-rate prescriptions
under a second initialization and direct center learning. It does not test
the proposed readout-dependent evolving preconditioners or their before-Adam
and after-Adam placements. Fixed uniform factors remain ordinary physical
group learning rates; this experiment neither establishes an inverse-Hessian
interpretation nor identifies a universal width-transfer law. Reference
allowances define the common initialization and the nonuniform rate arms,
without constraining learned parameters to the construction. Because all arms
share the scale-aware initialization, this campaign does not isolate its
benefit against an unscaled initialization.

Numerical checks cover the analytic and finite-difference center derivative,
independent GD and Adam updates including moments, zero-center-rate agreement
with frozen training, paired initialization, batch equivalence, persisted
resumption, failure bookkeeping, and refits using learned rather than initial
centers. The full relevant test suite passed **138 tests, with 5 skipped**;
the [validation log](pytest.log) records that run.

The [execution audit](execution_audit.json) checked all 1,296 outcomes,
including the 162 reused ones. It confirmed the manifest, numerical source
hashes, exact paired initial arrays, physical rate vectors, zero initial
moments, FP64 states and traces, contiguous 20,000-update histories, cumulative
movement, checkpoint/export agreement, and final-window scores. No trajectory
failed. The largest difference between NumPy re-evaluation and recorded JAX
endpoint training MSE was $3.331\times10^{-16}$.

The ratio of midpoint endpoint MSE to training-grid endpoint MSE ranges from
0.8403 to 1.000278. This denser shifted evaluation does not expose a large
training-grid blind spot at the saved endpoints. It is a sampling check, not
a complete refinement study or an arbitrary-precision error certificate.

Training used at most two NVIDIA H100 80GB HBM3 workers, Python 3.12.10,
JAX/JAXlib 0.11.1, NumPy 2.5.1, SciPy 1.18.0, and Optax 0.2.8. All recorded
training environments agree. Timed training chunks, including compilation,
sum to 2,437.72 seconds across the 1,134 new trajectories batched nine at a
time. This 40.63-worker-minute sum excludes worker startup, checkpoint
serialization, volume commits, downloads, and local analysis; it is not
elapsed campaign time or billed GPU time. The six 400-update benchmark groups
were continued in place and count within the declared 20,000-update horizon.

The [fixed-center replication](https://modal.com/apps/kinematic-pretrain/main/ap-6yJco2dFPb7USVbA1gbh9o)
and [moving-center campaign](https://modal.com/apps/kinematic-pretrain/main/ap-bQAsIeNwLRuNBU1WSmLBRf)
both completed on Modal. Full checkpoints and traces remain in volume
`precision-mlps-lr-sweep-20k`, prefix `center-wiggle-20k-v1`, and in the local
download beneath this report. The original `xavier-20k-v1` baseline remains
unchanged.

New numerical training code is recorded in commit `a0797646`; the Modal entry
point in `211ce064`; and the complete analysis in `37abb730`. The audit records
the combined numerical source hashes for original and new runs. The
[local analysis environment](analysis_environment.json) records package
versions and the analysis revision. Figures and primary CSV tables are
computed by
[center_sweep_analysis.py](../../../../experiments/expD06_fixed_center_scales/center_sweep_analysis.py);
this interpretation was authored directly after inspecting the results.

The compact evidence is available as the
[1,296-case manifest](manifest.csv),
[all outcomes](center-wiggle-20k-v1/summary.csv),
[two-seed scores](center-wiggle-20k-v1/two_seed_summary.csv),
[individual moving/frozen pairs](center-wiggle-20k-v1/paired_centers.csv),
[prescription effects](center-wiggle-20k-v1/prescription_effects.csv), and
[comparison counts and selected scores](center-wiggle-20k-v1/comparison_audit.json).
Per-group `analysis.json` files retain all three refit cutoffs, ranks, and
coefficient norms; [the mixed-target example](center-wiggle-20k-v1/W256_mixed_adam_s0_centers_sqrt_h/analysis.json)
is one such source record. Completed group records are in
[fixed.json](fixed.json) and [centers.json](centers.json).

Detailed settings and commands are in the
[campaign protocol](../../../../experiments/expD06_fixed_center_scales/CENTER_SWEEP.md).
The [original single-seed report](../lr_sweep_20k/README.md) retains the
baseline interpretation and provenance.
