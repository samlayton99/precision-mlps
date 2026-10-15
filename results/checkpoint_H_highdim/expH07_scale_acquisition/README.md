# Scale acquisition with unknown relevant directions

Learning feature scale helps at the tested 100k-update budget when a shallow
network must also discover relevant input directions. Both learned-slope
settings beat frozen slopes in all sixteen transfer seed comparisons of late
checkpoint errors. This is not a comparison of converged solutions: training
and validation histories show useful late improvement in some runs, persistent fluctuations in others,
and continued training improvement with worsening generalization at high
frequency. Near equality between executed and separately refitted test errors
does not distinguish those outcomes.

The first-gradient Adam drift explanation that matched the earlier $1/h^2$
experiment does not predict these slope trajectories. There is useful geometry
adaptation after startup: two examples improve refitted test error 5.52× and
6.48× from 50k to 100k. However, the faster slope rate often establishes typical
scales within 100–1,000 updates and refines them afterward; slow useful scale
growth is not established uniformly. Its extra speed beats equal rates in only
7/16 transfer execution comparisons and loses all six highest-frequency refit
comparisons. The scope is a scalar-output, width-512 network in 16 input
dimensions with two paired problem realizations. Sparse validation sampling,
constant-rate oscillations and unstable refit extrapolation limit interpretation.

**Table 1. Terms used in this experiment. Frequencies are angular frequencies,
in radians per unit of projected input.**

| Term or symbol | Meaning |
|---|---|
| $r$ | Number of orthogonal input directions on which the target depends; 1, 2 or 4 |
| $\kappa$ | Frequency multiplier; the three frequencies along each relevant direction are $\kappa,2\kappa,4\kappa$ |
| $v_k$ | A relevant target direction, hidden from learned-direction training |
| $u_j$ | A unit input direction of neuron $j$ |
| $\gamma_j,t_j,c_j,b$ | Signed slope, projected center, readout coefficient and output bias |
| $\eta_c,\eta_\gamma$ | Constant physical readout/bias and slope learning rates, applied after Adam normalization |
| Oracle directions | Neurons start on the known target directions and retain those directions; other allowed parameters train |
| $s_j$ | Projected-data scale $\lvert\gamma_j\rvert\operatorname{std}_{\rm train}(u_j^\top x)$ |
| Activity | $\lvert c_j\rvert$ times the test-sample standard deviation of neuron $j$'s feature |
| $E(t)$ | Test MSE of the parameters actually reached at update $t$ |
| $R_\tau(t)$ | Test MSE after fitting a detached linear readout to training samples, with relative SVD cutoff $\tau$ |
| $E_{\rm train},R_{{\rm train},\tau}$ | Executed and detached-refit MSE on the training samples at the same saved state |
| Late executed MSE | Mean of $E(t)$ at the ten checkpoints 98,200, 98,400, ..., 100,000 |
| Subspace mass | Activity-weighted mean of $\sum_{k=1}^r(u_j^\top v_k)^2$; lies between zero and one |
| Fixed terminal activity, $w_j^*$ | Neuron $j$'s activity at 100k, reused to weight that same neuron's earlier slopes and changes |
| Initial-gradient impulse | Algebraic Adam response to the actual initial slope gradient, followed by zero supplied gradients; not a trained counterfactual model |

## Question and controls

The motivating hypothesis is that adjustable feature scale remains useful when
the model also has to find relevant directions. A large early slope displacement
alone would not establish that claim. We look for approximation improvements,
changes in the train-fitted feature dictionary's test performance, and movement
that continues beyond startup. No quantitative success threshold was prescribed.

The frozen-slope control retains the same initial slopes while readouts,
centers and, in the learned-direction arm, directions train. The equal-rate
control trains slopes at the same rate as readouts. The selected-rate control
uses the rate pair chosen in the discovery study. These controls match the
readout, center and direction rates; they are not independently tuned methods.
Changing the slope rate also changes all subsequent gradients, so this compares
whole training trajectories rather than isolating a late intervention.

The oracle arm removes direction discovery by supplying the true directions.
Its scalar initial parameters match those of the learned-direction arm, but
its initial function differs. The oracle is a diagnostic for the difficulty of
direction discovery, not a matched initial function or a guaranteed optimum.
No gradient-sign modification, readout feedback, learning-rate schedule, or
one-dimensional spacing parameter is used.

## Model and evidence roles

For $x\sim\mathcal N(0,I_{16})$, train

$$
\widehat f(x)=b+\sum_{j=1}^{512}c_j\tanh[\gamma_j(u_j^\top x-t_j)],
\qquad \|u_j\|_2=1.
$$

The targets are

$$
f_{r,\kappa}(x)=\frac{1}{\sqrt r}\sum_{k=1}^r g_\kappa(v_k^\top x),
\qquad
g_\kappa(z)=\frac{\sin(\kappa z)+\sin(2\kappa z)+\sin(4\kappa z)}{Z_\kappa}.
$$

The $v_k$ are columns of a random orthonormal frame. The analytic Gaussian
normalizer $Z_\kappa$ gives each profile and target unit population RMS and zero
mean; its exact formula is in the [protocol](../../../experiments/expH07_scale_acquisition/PROTOCOL.md).
The nine combinations of $r\in\{1,2,4\}$ and $\kappa\in\{0.5,1,2\}$ vary
target-relevant dimension separately from frequency demand. Inputs remain
full-dimensional, so this is not a test of learning a data manifold's dimension.

**Table 2. Data roles and experiment budget, fixed before execution. Samples
and scalar initial parameters are paired across treatments within each seed.**

| Evidence | Size | Use |
|---|---:|---|
| Training | 16,384 samples per seed | Full-batch parameter updates and detached readout fits |
| Validation | 16,384 samples per seed | Choose one rate pair on $(r,\kappa)=(2,1)$ |
| Test | 65,536 samples per seed | Final evaluation after all declared training and selection finish |
| Discovery | 60 trajectories | Three readout rates × five slope rates × two direction conditions × two seeds |
| Transfer | 96 trajectories | Other eight targets × three slope treatments × two direction conditions × two seeds |

Each seed defines the inputs, target frame and initialization through separate
random streams. The same two seeds are reused in transfer: this tests transfer
across target configurations, not a new-seed confirmation phase. The test set
has a separate stream and is not used in selection. There is no learned input
preprocessing.

Initialize $c_j\sim\mathcal N(0,1/512)$, $\gamma_j\sim\mathcal N(0,0.1^2)$
and $b=0$. Centers are permuted standard-normal quantiles. Learned directions
are independent normalized Gaussian vectors; the oracle distributes neurons
equally over the target directions. All moments start at zero. Every comparison
starts fresh, apart from the benchmark's exact continuation within its own
unchanged method.

All trajectories use 100,000 full-batch FP64 Adam updates on half-MSE, with
$\beta_1=0.9$, $\beta_2=0.999$, and $\epsilon=10^{-8}$; all reported errors are
MSE. Center and learned-direction rates are fixed at $10^{-3}$. Direction
gradients are projected onto the unit sphere's tangent space; coordinatewise
Adam moments are formed, its normalized update is projected again, and the
updated vector is normalized. Moments remain in ambient coordinates. Slopes
and centers are physical parameters, rather than an unconstrained affine
weight/bias parameterization.

The 100k stopping time is a common budget, not a convergence criterion. The
[training-horizon analysis](#training-horizon-and-validation-curves) below
examines the full recorded histories before interpreting the endpoint ranking.
Its additional window summaries and impulse comparison are post-hoc diagnostics;
they do not change selection, reset moments or extend a training trajectory.

Discovery crosses $\eta_c\in\{10^{-4},10^{-3},10^{-2}\}$ with
$\eta_\gamma\in\{0,10^{-4},10^{-3},10^{-2},10^{-1}\}$. Selection uses only
learned-direction runs with nonzero slope rate: average the ten late validation
checkpoint errors within each seed, then minimize their mean log across seeds.
Both runs must be finite and complete; exact ties favor smaller readout and
then slope rates. Transfer fixes the chosen readout rate and compares frozen,
equal and selected slope rates without retuning on its eight targets.

## Discovery selected a tenfold slope/readout rate ratio

All 60 discovery trajectories reached 100k without a nonfinite failure. At
each of the three readout rates, the best two-seed validation score among the
tested slope rates occurs at $\eta_\gamma=10\eta_c$. The overall selection is
$\eta_c=10^{-2}$, $\eta_\gamma=10^{-1}$, with geometric-mean validation MSE
$5.90\times10^{-4}$. This is a grid result on one target, not a continuous
optimum or a general scaling law. Both rates are at the upper edge of their
respective grids, and the protocol does not expand the search.

**Table 3. Selected and competitive discovery cells on $(r,\kappa)=(2,1)$,
with learned directions. Entries are the ten-checkpoint late validation MSE;
the geometric mean across seeds determines selection. The matched equal-rate
cell has about three times the geometric-mean error of the selected cell.**

| Readout rate | Slope rate | Seed 0 | Seed 1 | Geometric mean |
|---:|---:|---:|---:|---:|
| $10^{-4}$ | $10^{-3}$ | $8.29\times10^{-4}$ | $6.78\times10^{-4}$ | $7.50\times10^{-4}$ |
| $10^{-3}$ | $10^{-2}$ | $1.10\times10^{-3}$ | $5.90\times10^{-4}$ | $8.07\times10^{-4}$ |
| $10^{-2}$ | $10^{-2}$ | $2.43\times10^{-3}$ | $1.34\times10^{-3}$ | $1.81\times10^{-3}$ |
| **$10^{-2}$** | **$10^{-1}$** | **$2.90\times10^{-4}$** | **$1.20\times10^{-3}$** | **$5.90\times10^{-4}$** |

The smaller-rate tenfold pairs remain competitive, and seed 1 prefers either
of them to the selected pair. Selection therefore supplies a fixed comparison
for transfer rather than resolving rate sensitivity. Transfer uses
$\eta_c=10^{-2}$ and $\eta_\gamma\in\{0,10^{-2},10^{-1}\}$: 96 fresh
trajectories, giving 156 total. The complete [selection record](selection.json)
retains all twelve eligible nonzero-slope cells and their scores.

<figure>
  <img src="figures/discovery_rates.png" alt="Validation errors for all discovery rate pairs, shown separately for learned and oracle directions and both seeds" style="max-width: 100%;">
  <figcaption>Figure 1. Complete discovery grid for r = 2, κ = 1, width 512 and 100k updates. Each cell is the mean of ten late validation checkpoint MSEs; colors share a logarithmic scale. The outlined cell, readout rate 0.01 and slope rate 0.1, minimizes the geometric mean across the two learned-direction seeds. Oracle results do not enter selection. Smaller rates remain competitive, especially for seed 1.</figcaption>
</figure>

## Fixed rates transfer unevenly across frequency demand

At the fixed readout rate $10^{-2}$, learning slopes at either $10^{-2}$ or
$10^{-1}$ lowers late executed test MSE relative to frozen slopes in every
learned-direction target/seed pair. This includes all sixteen transfer pairs
and the two discovery-target pairs. The comparison is conditional on the
small initial slope scale and the other fixed rates; it does not establish
that a separately tuned frozen-slope method cannot perform well.

The additional tenfold increase in slope rate has a narrower benefit. It wins
both seeds at $(r,\kappa)=(1,0.5),(2,0.5),(4,1)$, splits the seeds at
$(1,1)$, and loses both seeds at $(4,0.5)$ and every $\kappa=2$ target.
That is 7 of 16 transfer comparisons. The two wins on the discovery target
are reported separately because that target determined the rates.

**Table 4. Learned-direction late executed test MSE at readout rate $10^{-2}$.
Each error column is the geometric mean of the two seeds' ten-checkpoint
means; the last column shows the individual paired ratios, equal divided by
selected. A ratio above one favors the selected slope rate. The target has
unit population mean-square magnitude. The discovery row is not transfer
evidence.**

| Target $(r,\kappa)$ | Frozen slopes | Equal rate $10^{-2}$ | Selected rate $10^{-1}$ | Equal / selected, seeds 0; 1 |
|---|---:|---:|---:|---:|
| $(1,0.5)$ | $1.94\times10^{-2}$ | $1.18\times10^{-4}$ | $6.06\times10^{-5}$ | 2.95; 1.28 |
| $(1,1)$ | $3.17\times10^{-1}$ | $9.88\times10^{-4}$ | $2.48\times10^{-3}$ | 1.55; 0.102 |
| $(1,2)$ | $7.39\times10^{-1}$ | $7.37\times10^{-3}$ | $5.23\times10^{-1}$ | 0.0254; 0.00781 |
| $(2,0.5)$ | $4.65\times10^{-2}$ | $1.90\times10^{-4}$ | $4.08\times10^{-5}$ | 7.71; 2.81 |
| $(2,1)$ — discovery | $3.47\times10^{-1}$ | $1.82\times10^{-3}$ | $4.54\times10^{-4}$ | 11.0; 1.46 |
| $(2,2)$ | $7.77\times10^{-1}$ | $2.31\times10^{-1}$ | $4.07\times10^{-1}$ | 0.729; 0.442 |
| $(4,0.5)$ | $4.65\times10^{-2}$ | $2.22\times10^{-4}$ | $1.38\times10^{-3}$ | 0.0358; 0.732 |
| $(4,1)$ | $3.61\times10^{-1}$ | $5.14\times10^{-3}$ | $1.69\times10^{-3}$ | 4.57; 2.01 |
| $(4,2)$ | $8.07\times10^{-1}$ | $4.19\times10^{-1}$ | $5.57\times10^{-1}$ | 0.757; 0.748 |

The terminal detached-refit comparison favors the selected rate in all ten
transfer pairs with $\kappa\leq1$, and loses all six with $\kappa=2$.
These ten/six rankings hold at all three SVD cutoffs. The difference from the
seven/nine executed ranking matters: a useful dictionary at 100k does not
guarantee consistently low executed error over the late checkpoints. For
example, at $(4,0.5)$, seed 0, the selected-rate run has late executed error
$6.05\times10^{-3}$, terminal executed error $5.61\times10^{-5}$, and
terminal refit error $4.72\times10^{-5}$. The equal-rate counterparts are
$2.16\times10^{-4}$, $2.08\times10^{-4}$ and $2.04\times10^{-4}$.
We retain the declared late-average ranking rather than replacing it with the
more favorable single endpoint.

<figure>
  <img src="figures/accuracy_across_targets.png" alt="Executed and detached-refit test errors across all nine targets, for both seeds and direction conditions" style="max-width: 100%;">
  <figcaption>Figure 2. Width-512 results after 100k updates, with readout rate 0.01 and slope rates 0, 0.01 and 0.1. Left: mean executed test MSE at ten late checkpoints. Right: test MSE after training-only readout refitting at the terminal checkpoint. Circles and triangles identify the two seeds; refit markers use cutoff 10⁻¹². Right-panel vertical ranges span SVD cutoffs 10⁻¹⁰, 10⁻¹² and 10⁻¹⁴; they are numerical sensitivity ranges, not confidence intervals. The selected rate loses all learned-direction comparisons at κ = 2. Large oracle-refit test errors require the Gaussian-tail qualification below and do not imply that those dictionaries cannot predict well.</figcaption>
</figure>

## Interpreting geometry and readout measurements

At each analysis checkpoint, a separate linear least-squares solve fits the
training target using the frozen learned features and a constant column. Direct
SVD uses relative singular-value cutoffs $10^{-10},10^{-12},10^{-14}$, with
$10^{-12}$ primary. The fitted coefficients are never copied into training.
The test errors $E(t)$ and $R_\tau(t)$ therefore compare the executed model and
the same dictionary with a training-fitted readout on the same unseen samples.
**$R_\tau(t)$ is not a lower bound on $E(t)$ on test data.** A lower training
residual can extrapolate worse, and retaining more singular directions can
increase test error. Rank and coefficient norms are retained to qualify these
comparisons.

Count-based scale quantiles describe the neurons themselves. Activity weighting
emphasizes features contributing to the current output, but can change solely
because readout coefficients change. It also does not subtract cancellation
between features, so it is not a unique attribution of prediction quality.
Per-direction squared alignment and the
joint scale/alignment distribution supplement the aggregate subspace mass;
high total mass alone does not prove coverage of all relevant directions.
Balanced per-direction mass can also come from directions that mix several
target directions; high single-direction alignment is a separate observation.
The isotropic reference $r/16$ describes an unweighted random direction, not an
exact baseline for activity-weighted initialized features.

For each target direction and frequency, project the executed prediction error
onto the constant, sine and cosine columns by QR. Report coefficient error
relative to the true sine coefficient and the residual MSE outside that basis.
On the fixed test sample, the projected and residual MSEs add to $E(t)$.
The sine/cosine columns are not orthogonal on Gaussian data, so individual
coefficient errors are not fractions of the total error energy.
These diagnostic target directions never enter learned-direction training.
Individual tanh slopes need not form three frequency layers or equal the target
frequencies: their combined readouts and centers determine the approximation.

Movement is measured both by the net RMS parameter change and by the sum of
per-update RMS changes over 0–100, 100–1k, 1k–20k, 20k–50k and 50k–100k.
A large path with little net change may represent oscillation. Neither metric
alone establishes useful movement; changes in executed and detached-refit
errors provide the approximation evidence.

## Continued useful movement on the discovery target

The selected-rate seed-0 dictionary continues to improve well after startup.
From 20k to 100k, its primary detached-refit test MSE falls from
$1.46\times10^{-3}$ to $1.58\times10^{-4}$, a factor of 9.23. The factor
is 9.23–9.25 across the three SVD cutoffs. Its activity-weighted median scale
changes only from 2.27 to 2.18, while activity-weighted subspace mass rises
from 0.881 to 0.985. Thus a nearly stationary typical scale can coexist with
substantial improvement of the feature dictionary.

To separate actual slope movement from changing readout weights, a post-hoc
diagnostic fixes each neuron's weight to its activity in the 100k model and
tracks the same neuron between two checkpoints. Define $\Delta_\gamma$ as
the weighted median of $\big||\gamma_j(100\mathrm{k})|-|\gamma_j(20\mathrm{k})|\big|$.
This measures net changes in physical slope magnitude; it does not count
back-and-forth motion or attribute prediction improvement to individual neurons.

**Table 5. Continued movement from 20k to 100k on $(r,\kappa)=(2,1)$, with
learned directions, width 512 and readout rate $10^{-2}$. $R$ is test MSE
after a training-only detached refit at cutoff $10^{-12}$. Scale and subspace
mass use each checkpoint's activity weights; $\Delta_\gamma$ holds the 100k
weights fixed. Both settings keep changing, with substantially different
improvement factors between seeds.**

| Slope rate | Seed | $R(20\mathrm{k})$ | $R(100\mathrm{k})$ | $\Delta_\gamma$ | Activity-weighted scale median, 20k → 100k | Subspace mass, 20k → 100k |
|---:|---:|---:|---:|---:|---:|---:|
| $10^{-2}$ | 0 | $3.00\times10^{-3}$ | $2.01\times10^{-3}$ | 0.151 | 0.975 → 0.991 | 0.781 → 0.806 |
| $10^{-2}$ | 1 | $8.99\times10^{-3}$ | $1.49\times10^{-3}$ | 0.280 | 0.770 → 0.902 | 0.773 → 0.836 |
| $10^{-1}$ | 0 | $1.46\times10^{-3}$ | $1.58\times10^{-4}$ | 0.325 | 2.27 → 2.18 | 0.881 → 0.985 |
| $10^{-1}$ | 1 | $1.65\times10^{-3}$ | $1.25\times10^{-3}$ | 0.659 | 1.94 → 2.47 | 0.860 → 0.974 |

Selected-rate seed 1 improves its refit error by only 1.32× over the same
interval; the equal-rate seed 1 improves by 6.03× but finishes with a slightly
higher refit error. More slope movement therefore does not give a uniform
prediction of learning speed. The [fixed-weight movement evidence](analysis/central_movement.json)
retains the full quantiles and other time intervals.

Phase plots use the earlier reports' convention: detached-refit MSE $R$ on
the horizontal axis and executed MSE $E$ on the vertical axis. Moving left
improves the specified readout-refit diagnostic; moving down improves the
executed predictor. The first version of this report reversed these axes;
the plots now restore the established convention and include arrows in time.

The successful seed-0 trajectory also stays close to the held-out $E=R$ line:
$E/R$ is about 1.10 at 20k and 1.05 at 100k. Moving along that line can accompany
useful geometry optimization. A single point near the line cannot establish
that geometry has stopped moving or that additional training is futile.

<figure>
  <img src="figures/phase_r2.png" alt="Executed versus detached-refit test-error trajectories for two relevant directions across three frequency demands" style="max-width: 100%;">
  <figcaption>Figure 3. Learned-direction trajectories for r = 2, with seeds in rows and κ in columns. Horizontal: test MSE after a training-only refit at cutoff 10⁻¹². Vertical: executed test MSE. Lines connect 14 saved analysis ages, arrows follow time, markers identify 1k, 20k, 50k and 100k, and the gray diagonal is E = R. In the central upper panel, the selected-rate trajectory continues toward lower errors after 20k while remaining near the diagonal. The highest-frequency trajectories can move back toward larger errors. Axis ranges vary across panels.</figcaption>
</figure>

<figure>
  <img src="figures/geometry_r2.png" alt="Count and activity-weighted scale distributions, target-subspace alignment, and residual error over training for r equals two" style="max-width: 100%;">
  <figcaption>Figure 4. Geometry histories for learned directions, r = 2, and the three frequency demands. Rows show count scale median, activity-weighted scale median, activity-weighted target-subspace mass, and executed test MSE outside the target sine/cosine basis. Shading spans each run's 10th–90th neuron quantiles, not uncertainty across seeds. Solid and dashed lines identify seeds 0 and 1. Time is linear through 100 and logarithmic afterward; the count-scale axis is linear below 10⁻⁶. For κ = 1, selected-rate alignment keeps improving while typical active scale changes modestly. At κ = 2, sharper scales coexist with larger residual errors.</figcaption>
</figure>

The count and activity summaries describe different populations. Many neurons
have near-zero slopes at some late checkpoints, while active features retain
order-one scales. Individual trajectories can leave and revisit the near-zero
region; this is not evidence of permanent neuron death. The
[signed slope histories](figures/signed_slope_histories.png) show all 512
identities at the fourteen analysis ages for the discovery target, with a
linear slope axis between $-1$ and $1$ and logarithmic tails. They also show
outliers that can dominate unweighted RMS movement.

On the central target, selected-rate terminal activity is concentrated near
the two relevant directions: squared-alignment masses are $(0.419,0.565)$
for seed 0 and $(0.428,0.546)$ for seed 1. The remaining masses are only
0.015 and 0.026. The joint distribution below distinguishes high alignment
with a single target direction from mere membership in their span. It shows
strongly aligned active features with several scales, not a demonstrated
one-to-one assignment of three slope clusters to the three sine frequencies.
The [allocation plot](figures/direction_allocation.png) gives the analogous
per-direction measurements for every target and both seeds.

<figure>
  <img src="figures/scale_alignment_r2.png" alt="Each neuron's scale and best absolute target-direction alignment at 100k for r equals two" style="max-width: 100%;">
  <figcaption>Figure 5. Terminal learned features for r = 2, with seeds in rows and κ in columns. Each point is one neuron; horizontal position is projected-data scale and vertical position is maximum absolute alignment with a target direction. Marker area increases with activity relative to that run's mean, capped at five times the mean. The scale axis is linear below 10⁻³ and logarithmic above it, preserving near-zero neurons. At κ = 1, much selected-rate activity lies in well-aligned order-one features. At κ = 2, very sharp, poorly aligned features also occur. Activity does not account for cancellation between neurons.</figcaption>
</figure>

## Larger late scales can accompany worse generalization

The clearest counterexample is $r=1,\kappa=2$, with frequencies 2, 4 and 8.
For seed 0 at the selected slope rate, executed test MSE rises from 0.260 at
1k to 0.511 at 20k and 0.553 at 100k. Training MSE at those same ages falls
from 0.173 to 0.0230 and 0.00969. Activity-weighted median scale rises from
1.59 to 7.31 and 18.96, while subspace mass falls from 0.411 to 0.288 and
0.285. The terminal refit test MSE is 0.553, almost identical to execution.
Seed 1 follows the same pattern: test MSE rises from 0.258 at 1k to 0.490
at 100k, while median active scale rises from 1.95 to 23.48.

Thus these trajectories are still optimizing the finite training problem and
changing scale substantially after startup. Their continued movement is not
useful for test accuracy. Being close to $E=R$ can describe either successful
continued adaptation, as above, or a poorly generalizing dictionary whose
training-fitted readout offers little improvement. The
[one-direction phase trajectories](figures/phase_r1.png) retain both cases.

At the equal slope rate, late test MSE on this target is 0.0141 and 0.00386,
versus 0.555 and 0.494 at the selected rate. The eight disjoint test-block
means range from 0.0128–0.0167 versus 0.540–0.565 for seed 0, and
0.00277–0.00552 versus 0.478–0.510 for seed 1. The gap is distributed
across the test set rather than being caused by one unusual test block.
These blocks assess sample heterogeneity conditional on a trained run;
they are not eight independent training seeds.

Supplying correct frozen directions changes this outcome substantially. The
selected-rate oracle has late executed MSE $2.88\times10^{-4}$ and
$5.65\times10^{-4}$ on the same target, with terminal active median scales
about 6.27 and 6.30. Across all three $\kappa=2$ targets, its late executed
MSE is below $0.004$ for both seeds. Suitable predictors therefore exist
within this width and parameterization. The oracle changes both initial
functions and the allowed trajectory, so this does not prove that increasing
the direction learning rate alone would fix the learned-direction failure.

<figure>
  <img src="figures/convergence_learned.png" alt="Dense training-error averages and saved test errors across all learned-direction target configurations" style="max-width: 100%;">
  <figcaption>Figure 6. Full learned-direction training histories at width 512 and fixed readout rate 0.01. Lines show trailing 2,000-update training-MSE means; open circles and triangles show test MSE at saved analysis ages for seeds 0 and 1. A full training window first exists at update 2,000. Time is linear through 100 and logarithmic afterward. The right column shows training improvement alongside worsening test error, especially at slope rate 0.1. Lower-frequency runs show repeated constant-rate fluctuations, so a single terminal point need not represent their late behavior.</figcaption>
</figure>

The [frequency-component diagnostics](figures/components_r1.png) further show
that the selected learned-direction run on $r=1,\kappa=2$ leaves a much
larger coefficient error at frequency 8 than the equal-rate run. Its terminal
error outside the entire target sine/cosine basis is also large: 0.440 and
0.387 for the two seeds, versus 0.0134 and 0.00367 at equal rates. Failure is
not described completely by missing the last sine component. Scale,
orientation, readout cancellation, and the finite training sample must be
considered jointly.

## Why scale and orientation can interact

The Gaussian input distribution provides an exact identity that helps frame
this interaction. For unit directions $u,v$, let $\rho=u^\top v$ and
$z=u^\top x$. Then $v^\top x$ conditioned on $z$ is distributed as
$\rho z+\sqrt{1-\rho^2}\,\xi$, with $\xi$ an independent standard Gaussian.
Consequently,

$$
\mathbb E[\sin(\omega v^\top x)\mid u^\top x=z]
=e^{-\omega^2(1-\rho^2)/2}\sin(\omega\rho z).
$$

Fine oscillations are strongly attenuated in a poorly aligned projection.
For example, at $|\rho|=0.9$, the amplitude factor is about 0.68 for frequency
2 but 0.0023 for frequency 8. Increasing a neuron's slope does not itself
remove that attenuation. This gives a reason to study scale and direction
learning together: a feature can become sharp before its direction gives it
access to the desired fine oscillation. The identity concerns conditional
target information under this Gaussian control; the experiment does not
isolate a unique optimizer mechanism for the observed rate dependence.

## Detached refit error is not always a geometry-quality ranking

Some oracle dictionaries have very small training refit errors and enormous
test refit errors despite good executed test predictions. A post-hoc audit
of $r=1,\kappa=2$ isolates an extrapolation problem. For seed 1, training
projections range from $-4.396$ to $4.245$, but one test projection reaches
$5.288$. At the selected rate and primary cutoff, that single point contributes
99.9972% of the refit squared error over 65,536 test samples. Both test points
outside the training projection range together contribute 99.9975%.

The learned feature matrix is ill-conditioned, and the training-only solve
uses very large coefficients to reduce its residual. In the example below,
relaxing the SVD cutoff decreases training error but increases test error.
The executed readout already demonstrates that the same dictionary admits a
good predictor. Therefore the large detached test error cannot be interpreted
as an approximation barrier of the dictionary or fixed by describing it only
as floating-point noise. This study does not tune refit regularization on test
data, trim the outlying samples, or replace the declared primary cutoff.

**Table 6. Terminal oracle readout sensitivity for $(r,\kappa)=(1,2)$,
seed 1, readout rate $10^{-2}$ and slope rate $10^{-1}$. The geometry is
identical in every row. Detached fits use training data only; coefficient
norms include the bias. Reducing the training residual worsens extrapolation.**

| Readout | Retained rank | Coefficient $\ell_2$ norm | Training MSE | Test MSE |
|---|---:|---:|---:|---:|
| Executed Adam endpoint | — | 4.60 | $5.07\times10^{-5}$ | $4.26\times10^{-4}$ |
| Refit, $\tau=10^{-10}$ | 126 | $5.28\times10^5$ | $1.04\times10^{-6}$ | 6.03 |
| Refit, $\tau=10^{-12}$ | 140 | $6.65\times10^6$ | $9.60\times10^{-9}$ | 62.4 |
| Refit, $\tau=10^{-14}$ | 151 | $2.54\times10^8$ | $1.94\times10^{-10}$ | 246 |

The same audit finds tail-dominated refit error in the equal-rate oracle and
both seed-0 oracles on this target. The
[audit evidence](analysis/refit_tail_audit.json) retains the projection ranges,
inside/outside errors, coefficient norms and source hashes. This explains
these four cases; it does not establish that every large oracle refit error
has exactly the same cause. The learned-direction transfer rankings reported
above are stable across the tested cutoffs, but should still be read as
performance of the specified train-fitted readout, not as a universal measure
of representation quality.

<figure>
  <img src="figures/refit_tail_audit.png" alt="Executed and detached-refit prediction errors along the true input direction, showing extrapolation outside the observed training range" style="max-width: 100%;">
  <figcaption>Figure 7. Post-hoc extrapolation audit for r = 1, κ = 2, oracle directions and 100k updates. Columns compare slope rates 0.01 and 0.1; rows show the two seeds. Black curves are absolute executed prediction errors and magenta curves use the detached training refit at cutoff 10⁻¹². The horizontal range spans observed test projections, in input standard deviations; gray shading marks the observed training projection range. Errors are plotted on a logarithmic axis, with display floor 10⁻¹⁴. The refit improves most interior predictions but can extrapolate extremely poorly outside the sampled training range, especially in seed 1.</figcaption>
</figure>

## Training horizon and validation curves

The earlier [100k phase-space study](../../checkpoint_D_optimizers/expD06_fixed_center_scales/phase_space_100k/README.md)
and [sixteen-function study](../../checkpoint_D_optimizers/expD06_fixed_center_scales/function_sweep_100k/README.md)
judged progress through time, including late dictionary improvements and dense
training windows. The same question matters here: an endpoint ranking alone
does not establish that the rates have had enough updates.

Figure 6 already showed training and sparse test evaluations. The additional
curves below include the validation histories recorded during training, with
each seed shown separately and a linear-time enlargement of 50k–100k. Training
lines average every update in the trailing 2k window; validation points are
individual evaluations at initialization, every 1k updates, and the extra late
scoring ages. Neither connecting the validation points nor smoothing training
reconstructs the missing validation values between checkpoints.

<figure>
  <img src="trajectory_diagnostics/loss_r2_learned.png" alt="Full and late training and validation histories for both seeds of all three two-direction targets" style="max-width: 100%;">
  <figcaption>Figure 8. Training and validation MSE for r = 2, learned directions, width 512 and readout rate 0.01. Columns vary κ; each seed has a full-history row and a 50k–100k row. Gray freezes slopes, blue uses slope rate 0.01 and orange uses 0.1. Solid lines average all training updates in a trailing 2k window; dashed lines and dots retain individual validation checkpoints. Full-history time is linear through 1k and logarithmic afterward; late rows use linear time. The central seed-0 run improves late, seed 1 has a large late validation spike, and the highest-frequency runs reduce training error while validation error remains much larger. Vertical ranges vary by panel.</figcaption>
</figure>

For an exact late comparison, Table 7 averages training over updates
40,001–50,000 and 90,001–100,000. Validation averages ten regular checkpoints
41k–50k and 91k–100k, excluding the extra final-window samples to keep the
sampling density equal. Refit ratios use the single saved states at the stated
ages. These measurements have different temporal resolutions and are not
interchangeable estimates of one loss curve.

**Table 7. Late progress in three diagnostic target families, with learned
directions and readout rate 0.01. Entries give seeds 0; 1. Every factor is earlier
error divided by later error, so values above one indicate improvement. Training
and validation compare the 10k windows ending at 50k and 100k; refits use cutoff
$10^{-12}$. The examples span useful late learning, fluctuations and worsening
generalization; they were chosen after inspecting the results.**

| Target $(r,\kappa)$ | Slope rate | Training-window factor | Validation-window factor | $R(50k)/R(100k)$ | $R(90k)/R(100k)$ |
|---|---:|---:|---:|---:|---:|
| $(2,1)$ | 0.01 | 2.22; 2.46 | 1.02; 1.96 | 0.995; 2.04 | 0.987; 1.11 |
| $(2,1)$ | 0.1 | 2.23; 1.63 | 3.92; 0.159 | 5.52; 1.50 | 1.06; 0.944 |
| $(4,1)$ | 0.01 | 1.43; 3.02 | 1.15; 2.33 | 1.32; 1.97 | 1.04; 1.07 |
| $(4,1)$ | 0.1 | 2.51; 1.46 | 6.42; 2.52 | 6.48; 1.66 | 1.29; 1.02 |
| $(1,2)$ | 0.01 | 11.1; 1.38 | 4.82; 1.22 | 1.33; 1.25 | 0.990; 1.10 |
| $(1,2)$ | 0.1 | 1.35; 1.41 | 0.979; 0.965 | 0.977; 0.970 | 1.001; 0.996 |

At $(4,1)$, selected-rate seed 0 improves both training and validation windows,
and its detached-refit test MSE falls another 22.4% from 90k to 100k. Its 50k–100k
refit improvement is 6.48×, and seed 1 improves 1.66×. These factors are nearly
unchanged across all three SVD cutoffs. This is useful late dictionary adaptation
in addition to the central seed-0 example, rather than evidence that 100k has
exhausted the trajectory. At $(2,1)$, equal-rate seed 1 also improves its refit
2.04× after 50k. The phenomenon is not exclusive to the selected slope rate.

The selected central seed-1 run gives a different warning. Its validation
median drops from $2.25\times10^{-3}$ to $1.26\times10^{-3}$ between those
windows, while the mean rises from $2.52\times10^{-3}$ to $1.59\times10^{-2}$
because the later ten samples include a spike to 0.147. The median describes
typical sampled behavior but does not erase that failure. Neither a single
endpoint nor a smooth lower envelope represents this constant-rate run.

For $(1,2)$ at the faster slope rate, the training window continues to improve
but validation and refit test errors worsen from 50k to 100k in both seeds.
That history does not support expecting more updates alone to repair the
generalization failure. Conversely, a temporarily flat refit curve cannot prove
that a later improvement is impossible. The available evidence supports a
run-specific horizon assessment, not a common claim of convergence or of an
inevitable future catch-up.

The late test score is a mean of ten checkpoint errors, not a test evaluation
at every update in the final 2k window. A post-hoc
[training-trace audit](analysis/sampling_audit.json) compares the same ten ages
against the mean of all 2,000 recorded training errors. On the selected
discovery cell, the dense means are 2.83 and 2.87 times the sampled means.
For $(4,0.5)$, seed 1, selected rates give a dense training mean of
$3.16\times10^{-3}$ versus a sampled mean of $2.79\times10^{-4}$, an
11.3-fold difference. Sparse samples can also overstate a window's error.
The constant-rate traces contain substantial fluctuations, and the sampling
rule does not resolve their temporal average reliably in every run.

Selection and final scoring retain the predeclared rule. No rate is reselected
after this audit. The dense training curves and terminal errors qualify the
reported checkpoint means; they do not supply a missing dense test history.
Consequently, the 7/16 executed win count describes that scoring rule, not
every possible stopping time. Test-block errors address variation across
samples, not this temporal sampling limitation.

## Initial Adam drift versus continued useful adaptation

The [earlier center-rate report](../../checkpoint_D_optimizers/expD06_fixed_center_scales/center_wiggle_20k/adam_center_analysis/README.md#adams-initial-momentum-predicts-the-early-steepness)
identified a specific confound in the $1/h^2$ setting. After the first update,
slope gradients collapsed, and Adam's decaying initial moments accurately
predicted the early slope displacement. To test that same explanation here,
start with the actual initial slope vector and its actual gradient $g_1$.
Supply $g_1$ once and zero gradients thereafter. Componentwise,

$$
m_n=(1-\beta_1)\beta_1^{n-1}g_1,\qquad
v_n=(1-\beta_2)\beta_2^{n-1}g_1^2,
$$

$$
\gamma_n^{\rm impulse}=\gamma_0-
\eta_\gamma\sum_{q=1}^n
\frac{m_q/(1-\beta_1^q)}{\sqrt{v_q/(1-\beta_2^q)}+\epsilon}.
$$

This is an algebraic optimizer reference, not a restarted model or a claim
about how gradients would evolve under an intervention. It retains the actual
$\epsilon=10^{-8}$ and bias corrections. When epsilon is negligible, the total
displacement is approximately $-6.0055079\eta_\gamma\operatorname{sign}(g_1)$.
The reference's first update matches all saved trajectories to maximum absolute
error $5.6\times10^{-17}$.

Across the 36 learned-direction runs at readout rate 0.01 and slope rates
0.01/0.1, the slope-gradient RMS after the first update is 0.904–16.3 times its
initial value. There is no analogue of the old immediate gradient collapse.
By update 100, the slope-vector discrepancy from the impulse reference is
0.69–2.47 times the actual net displacement from initialization. Only
0.043–1.10% of total slope path occurs in the first 100 updates, and 76.3–90.8%
occurs after 20k. Here path means the sum of per-update RMS displacements;
repeated oscillations and inactive outliers can make it large, so these path
fractions establish ongoing movement, not useful learning by themselves.

The plots retain all 512 neuron identities at 104 saved ages: 0, 1, 10, 100,
and every 1k through 100k. To avoid confusing a change in readout weights with
a change in slopes, each run's weighted curves reuse the same terminal weights
at every age:

$$
w_j^*=|c_j(100k)|\operatorname{std}_{\rm test}
\big(\tanh[\gamma_j(100k)(u_j(100k)^\top x-t_j(100k))]\big).
$$

This is a retrospective view of features active at the endpoint, not their
activity at the earlier time, and
it does not account for cancellation. Unweighted individual curves remain
visible. Since population projected-input variance is one, $|\gamma_j|$ is
also the population projected scale; Figure 4 instead uses empirical training
standard deviations and time-varying activity weights.

<figure>
  <img src="trajectory_diagnostics/slope_impulse_r2.png" alt="Individual slope magnitudes and fixed-activity distributions compared with the initial-gradient-only Adam prediction for two-direction targets" style="max-width: 100%;">
  <figcaption>Figure 9. Actual and initial-gradient-only slope histories for r = 2, learned directions and readout rate 0.01. Columns vary κ; rows alternate slope rates 0.01 and 0.1 within each seed. Gray curves preserve all 512 identities. Blue/orange curves and bands show actual medians and 10th–90th percentiles under fixed terminal-activity weights; magenta dashed curves and bands use the same weights for the algebraic impulse reference. Time is linear through 100 and logarithmic afterward; magnitude is linear below 0.01 and logarithmic above it. All panels share magnitude limits and retain outliers. At κ = 0.5 the faster rate establishes its typical scale early; at κ = 1 substantial later dictionary improvement occurs with only modest changes in the median. The impulse prediction does not reproduce either complete trajectory.</figcaption>
</figure>

Rejecting the initial-gradient explanation does not make every acquired scale
useful, or make acquisition uniformly slow. At $(2,0.5)$ with slope rate 0.1,
the fixed-weight median magnitude is already 1.63/1.81 at update 100, versus
1.63/1.79 at 100k for seeds 0/1. At $(2,1)$, seed 0 reaches 2.57 by 1k and
ends at 2.17. Its useful late evolution is refinement of a joint slope,
center and direction configuration, rather than continued growth of a typical
scale. The equal rate generally reaches order-one scales later, but the
comparison does not identify a universally preferable acquisition timescale.

To measure actual late changes without matching quantiles across different
neurons, compute $\big||\gamma_j(100k)|-|\gamma_j(50k)|\big|$ for each identity
and then take its fixed-weight median. Center displacements use the same
identities and weights. Direction change is the acute line angle
$\arccos|u_j(50k)^\top u_j(100k)|$ in radians. These net changes complement
the accumulated path; both increases and decreases in magnitude can be useful.

**Table 8. Identity-preserving geometry changes from 50k to 100k, learned
directions and readout rate 0.01. Entries give seeds 0; 1. Each movement column
is a median under fixed terminal activity, not a difference of two medians.
Slopes are inverse projected-input units, centers are projected-input units,
and angles are radians. Refit factors use the primary cutoff. Large slope
movement occurs in both useful and poorly generalizing trajectories.**

| Target $(r,\kappa)$ | Slope rate | Median absolute magnitude change | Median center displacement | Median direction angle | $R(50k)/R(100k)$ |
|---|---:|---:|---:|---:|---:|
| $(2,1)$ | 0.01 | 0.0826; 0.118 | 0.0404; 0.0217 | 0.0127; 0.117 | 0.995; 2.04 |
| $(2,1)$ | 0.1 | 0.206; 0.485 | 0.0230; 0.0217 | 0.0114; 0.0130 | 5.52; 1.50 |
| $(4,1)$ | 0.1 | 0.109; 0.0877 | 0.00832; 0.0208 | 0.0464; 0.0249 | 6.48; 1.66 |
| $(1,2)$ | 0.1 | 0.962; 1.82 | 0.00229; 0.00199 | 0.0157; 0.0150 | 0.977; 0.970 |

For $(1,2)$, the selected-rate terminal fixed-weight median magnitudes are
18.8 and 23.4, whereas the impulse predicts only 0.586 and 0.624. Much of
that scale is acquired after 20k, while held-out errors worsen. This is a
counterexample to equating gradual scale growth with useful scale acquisition.

<figure>
  <img src="trajectory_diagnostics/slope_impulse_r1.png" alt="One-direction slope histories showing late sharpening on the highest-frequency target despite worsening validation error" style="max-width: 100%;">
  <figcaption>Figure 10. The same slope and impulse comparison for r = 1, with both seeds and slope rates 0.01/0.1. Weights, bands and axis transforms match Figure 9. In the right column, the faster-rate active median keeps growing after startup and greatly exceeds the initial-gradient prediction. Training and validation histories for these same runs show that this late sharpening improves the training fit while worsening held-out error. Thus continued movement alone does not demonstrate useful acquisition.</figcaption>
</figure>

The favorable cases meet the earlier $1/h$, readout-$\sqrt h$ study's qualitative
test of dictionary improvement well after startup. They do not establish that
late slope changes alone caused the improvement: slopes, centers and directions
evolve together. The detached evaluation removes the executed readout-fitting
gap at each state, but does not isolate which geometry parameter caused its
dictionary to improve. Early Adam dynamics can still influence the subsequent
parameter trajectory even though decaying initial moments do not predict the
observed slopes.

## Reading the near-diagonal phase trajectories

All phase panels use the earlier reports' convention: detached-refit test MSE
$R$ on the horizontal axis and executed test MSE $E$ on the vertical axis.
Arrows indicate increasing training time. Being near $E=R$ says that the
specified training-only readout fit gives similar test error at that geometry.
It says neither that geometry gradients vanish nor that training is complete.
The selected central seed-0 trajectory moves toward smaller errors along this
line; the selected $(1,2)$ trajectories move toward larger errors along it.

The closeness is not solely an artifact of showing the largest readout rate.
Across all 24 nonzero-slope learned-direction discovery cells, terminal test
$E/R$ lies between 0.958 and 1.187. However, the corresponding training
$E_{\rm train}/R_{{\rm train},10^{-12}}$ ranges from 1.014 to 2.545. On the
central equal-rate seeds, the test ratios are 0.997 and 1.187 while the training
ratios are 1.505 and 2.099. The refit therefore reduces training error without
producing the same proportional improvement on held-out samples. Test equality
is a weaker statement than readout optimality on the training objective.

<figure>
  <img src="trajectory_diagnostics/readout_tightness.png" alt="Training and test executed-to-refit error ratios for every discovery learning-rate pair and both seeds" style="max-width: 100%;">
  <figcaption>Figure 11. Terminal executed/refit MSE ratios for the complete learned-direction discovery grid at r = 2, κ = 1 and width 512. Columns separate seeds; rows separate training and test evaluation. Each panel's rows vary readout rate and columns vary slope rate. Numbers are ratios; color encodes their base-10 logarithm with white at equality. Every detached readout is fitted only on training samples at SVD cutoff 10⁻¹². Most test ratios are near one, including cells whose training residual improves appreciably under refitting. Ratios below one mean that execution generalizes better than that fitted readout.</figcaption>
</figure>

This differs materially from a near-exact one-dimensional interpolation
experiment. The current run learns directions from a finite Gaussian sample,
and a training residual can be small while held-out error remains much larger.
The older function study also used a different domain, initialization and
reference-metric refit; this study uses the raw-feature SVD specified above.
Its readout/slope physical rates were about $6.54\times10^{-5}/0.2335$ for
readout $\sqrt h$ and slope $1/h$, whereas the selected rates here are
$0.01/0.1$. Those numbers describe different parameter scales and cannot be
transplanted as an equivalent ratio. We can establish the near-diagonal
behavior within this experiment, but cannot assign the cross-study difference
to the learning-rate ratio alone.

**Table 9. Complete training/validation and slope views supporting the horizon
and mechanism checks. Each loss figure retains both seeds, all saved validation
points and dense trailing-2k training means. Transfer-comparison figures also
enlarge 50k–100k. Discovery figures retain every rate cell, including slow cells;
slope figures preserve every neuron identity under the Figure 9 convention.**

| Evidence | Learned directions | Oracle directions |
|---|---|---|
| $r=1$, all three $\kappa$ | [Training and validation](trajectory_diagnostics/loss_r1_learned.png) | [Training and validation](trajectory_diagnostics/loss_r1_oracle.png) |
| $r=2$, all three $\kappa$ | [Training and validation](trajectory_diagnostics/loss_r2_learned.png) | [Training and validation](trajectory_diagnostics/loss_r2_oracle.png) |
| $r=4$, all three $\kappa$ | [Training and validation](trajectory_diagnostics/loss_r4_learned.png) | [Training and validation](trajectory_diagnostics/loss_r4_oracle.png) |
| Full discovery grid | [Seed 0](trajectory_diagnostics/discovery_loss_learned_s0.png), [seed 1](trajectory_diagnostics/discovery_loss_learned_s1.png) | [Seed 0](trajectory_diagnostics/discovery_loss_oracle_s0.png), [seed 1](trajectory_diagnostics/discovery_loss_oracle_s1.png) |
| Individual slopes and initial-gradient prediction | [$r=1$](trajectory_diagnostics/slope_impulse_r1.png), [$r=2$](trajectory_diagnostics/slope_impulse_r2.png), [$r=4$](trajectory_diagnostics/slope_impulse_r4.png) | — |

## Scope of the conclusion

The experiment supports making scale learnable under unknown relevant
directions and supplies several cases of useful geometry adaptation after
50k. It does not reproduce the old initial-gradient-only drift mechanism,
but it also does not establish uniformly slow, useful scale acquisition.
Increasing slope speed can improve a dictionary, create unstable execution,
or fit the finite training sample with poorly generalizing sharp features.
A continuation would need to retain both late-improving and worsening cases
to assess the horizon honestly. A separate rate study could distinguish the
relative speeds of scale and direction learning. Neither follow-up was run
for this diagnostic revision.

The limits are substantive. Only one width, one small-slope initialization,
one sample size, and fixed center/direction rates were tested. Changing slope
rate changes its speed relative to both readout and direction updates, so
this study does not identify which ratio controls the failures. Both selected
rates sit on grid boundaries. Only two seeds were used, with the same sample
and frame streams reused across target configurations; the sixteen transfer
pairs are not sixteen independent problem realizations. The target is an
additive scalar function of a few orthogonal directions under Gaussian inputs.
No claim about unknown data-manifold dimension, nonadditive targets, depth,
vector outputs or dimension-independent scaling follows from these results.

## Verification and reproducibility

The [protocol](../../../experiments/expH07_scale_acquisition/PROTOCOL.md) contains
the exact commands, random-stream identifiers, checkpoint ages and selection
rule. [Training code](../../../experiments/expH07_scale_acquisition/run.py)
binds checkpoints to numerical source hashes; [analysis code](../../../experiments/expH07_scale_acquisition/analysis.py)
checks saved state, sample pairing, target reconstruction and detached-state
nonmutation. Raw checkpoints and per-update traces are stored under
`scale-direction-100k-v1` in this directory and on the Modal volume
`precision-mlps-lr-sweep-20k`; they are excluded from Git.

The final [analysis verification](analysis/verification.json) records 156
finite completed trajectories, 15.6 million retained parameter updates,
2,184 checkpoint dictionaries and 6,552 detached fits. Checks verify paired
scalar initial arrays, paired learned directions, split hashes, frozen
coordinates, unit direction norms and retained benchmark prefixes. All 44 raw
groups were copied locally. The analysis completed in about 40.5 minutes;
its [log](analysis.log.gz) records completion and counts. Maximum training
concurrency was two H100 workers.

The retained [H100 benchmark audit](benchmark_audit.json) found bitwise equality
for one-step disk continuation in both direction arms. The largest batched versus
single-case one-step difference was $2.5\times10^{-18}$. The benchmark's first
5,000 updates are retained, with [hashes](benchmark_retention.json) for the
initial state, 5k state and trace prefix. They are not additional trajectories.

Thirteen focused tests cover normalization, gradients, tangent finite
differences, frozen parameters, unit norms, paired initialization, independent
splits, exact continuation, failure isolation, matrix counts, selection and
detached refits. The repository fast suite finished with 777 passes, 17 failures,
9 skips and 4 deselections. All 17 failure IDs also occurred in the baseline,
which had 764 passes; there were no new failures. The [test audit](test_audit.json)
and compressed [baseline](baseline_pytest.log.gz) and [final verification](verification_pytest.log.gz)
logs retain the exact evidence. These are implementation checks, separate from
the empirical hypothesis test.

Training used JAX/JAXlib 0.11.1, NumPy 2.5.1 and SciPy 1.18.0 on H100 80GB
GPUs with FP64 enabled. The [training environment](training_environment.json)
and [analysis environment](analysis_environment.json) record package versions
and the local linear-algebra backend. Local detached analysis uses two worker
processes with BLAS thread limits set to two.

The [endpoint records](analysis/endpoints.json) retain each seed's late errors,
test-block means and movement intervals; [CSV](analysis/endpoints.csv) provides
a compact numerical index. The [checkpoint records](analysis/checkpoints.json)
retain executed/refit errors, ranks, coefficient norms, scale distributions,
alignments and component errors. The [paired comparisons](analysis/comparisons.json)
contain the exact ratios behind the transfer statements. The
[figure manifest](figure_manifest.json) binds the main plots to their analysis
inputs and plotting source. The post-hoc tail figure has its own audit record.

The additional [trajectory audit](../../../experiments/expH07_scale_acquisition/trajectory_diagnostics.py)
reads saved states and traces without updating a model. Its
[records](trajectory_diagnostics/records.json) retain window means and medians,
identity-preserving changes, path fractions, initial-gradient comparisons and
late refit factors for all 156 trajectories. The
[verification record](trajectory_diagnostics/verification.json) binds the
inputs to hashes and checks nonmutation of 4,576 saved group states, all traces
and all validation files. Zero-gradient and zero-rate impulse controls passed;
a unit gradient reproduces the epsilon-adjusted total displacement 6.00550774.
The thirteen focused experiment tests also passed after adding these diagnostics.
No numerical training source changed. The new
[plotting code](../../../experiments/expH07_scale_acquisition/trajectory_plots.py)
and [manifest](trajectory_diagnostics/figure_manifest.json) reproduce the fourteen
additional figures; their intermediate curve archive is excluded from Git.
With the local raw states and original analysis present, run:

```sh
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expH07_scale_acquisition.trajectory_diagnostics
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.expH07_scale_acquisition.trajectory_plots
```

**Table 10. Supporting figures for checking the main interpretation. All use
width 512, readout rate 0.01, slopes frozen or trained at 0.01/0.1, and both
seeds. These views retain targets and controls beyond the examples embedded
above; their metric definitions are the same.**

| Diagnostic | Figures | Reading qualification |
|---|---|---|
| Learned executed/refit trajectories | [$r=1$](figures/phase_r1.png), [$r=4$](figures/phase_r4.png) | Four age markers identify direction through the phase plane; a near-diagonal trajectory can improve or deteriorate |
| Oracle executed/refit trajectories | [$r=1$](figures/phase_r1_oracle.png), [$r=2$](figures/phase_r2_oracle.png), [$r=4$](figures/phase_r4_oracle.png) | Training-fitted readouts can extrapolate poorly; test refit error is not a floor |
| Oracle convergence | [Training and test](figures/convergence_oracle.png) | Lines average 2k training updates; markers are individual test checkpoints |
| Scale and alignment histories | [$r=1$](figures/geometry_r1.png), [$r=4$](figures/geometry_r4.png) | Count and activity-weighted distributions differ; bands describe neurons, not seed uncertainty |
| Terminal scale/alignment distribution | [$r=1$](figures/scale_alignment_r1.png), [$r=4$](figures/scale_alignment_r4.png) | All neurons retained; scales below $10^{-3}$ use a linear axis; point size is capped activity |
| Target-frequency coefficient errors | [$r=1$](figures/components_r1.png), [$r=2$](figures/components_r2.png), [$r=4$](figures/components_r4.png) | Terminal executed prediction; RMS sine/cosine coefficient error across relevant directions, divided by the true sine coefficient; not an error-energy decomposition |
| Direction allocation | [All targets](figures/direction_allocation.png) | Activity-weighted squared alignment with each target direction and its complement; blank columns are absent target directions |
| Individual signed slopes | [Discovery target](figures/signed_slope_histories.png) | All 512 neuron identities, equal and selected rates, fourteen analysis ages; sparse lines do not resolve intervening oscillations |
