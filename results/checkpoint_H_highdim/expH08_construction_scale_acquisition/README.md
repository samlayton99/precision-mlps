# Construction-informed scale acquisition with learned directions

Using the QUILL initialization and explicit construction spacing $h$, the
$1/h$ slope rate with $\sqrt h$ readout rate improves late test accuracy over
equal scalar rates in all 18 width-512 learned-direction comparisons, with an
8.62-fold median improvement. Scale acquisition extends beyond startup, and
geometry continues improving on training samples late. Held-out progress often
plateaus, however, and transferring the complete prescription to width 1024
worsens all twelve focused learned-direction comparisons. Readout $h$ helps
the lowest-frequency one- and two-direction targets; local-spacing rates have
mixed effects. These results support construction-informed rate separation in
this controlled model, with unresolved generalization and width-transfer limits.

All 200 trajectories completed 100,000 updates without numerical failure. The
study uses two seeds, scalar-output tanh networks and 16-dimensional Gaussian
inputs, plus an original one-dimensional reproduction. Final test evaluation
began only after the entire matrix finished. Unlike H07, both initialization and
relative scalar rates use a declared construction grid or neuron-specific
spacing.

**Table 1. Symbols and diagnostics used throughout this report.**

| Symbol or term | Meaning |
|---|---|
| $x$, $\widetilde x$ | Raw Gaussian input in $\mathbb R^{16}$ and normalized input $x/4$ |
| $W$, $r$, $\kappa$ | Network width, true target dimension, and target frequency multiplier |
| $u_j$, $t_j$, $\gamma_j$, $c_j$ | Unit direction, projected center, signed slope, and readout coefficient of neuron $j$ |
| $\bar h$, $h_j$ | Nominal uniform construction spacing and fixed initial neuron-specific spacing |
| $\alpha_j$ | Construction readout allowance; used to scale initialization, not to constrain training |
| $\lambda_j=|\gamma_j|h_j$ | Dimensionless slope relative to the initial construction spacing |
| Executed error $E$ | MSE of the parameters actually reached by training |
| Detached-refit error $R$ | MSE after fitting only a separate readout to the training samples at a saved geometry |
| Readout gap | $E_{\mathrm{train}}/R_{\mathrm{train}}$ at a specified SVD cutoff |
| Activity | $|c_j|$ times the empirical standard deviation of a neuron's feature on the evaluation inputs |
| Fixed activity weights | Terminal activity weights reused at every age, so changing weights cannot mimic a changing slope distribution |
| Initial impulse | Algebraic Adam trajectory driven by the actual first gradient and zero subsequent gradients |

## Question and comparisons

The central question is whether the slope prescription $1/h$ gives neurons room
to acquire useful scales while discovering directions. Larger slopes alone do not
answer it. A decreasing train-fitted error along a changing geometry is direct
evidence of a more useful feature span on those samples. Executed accuracy,
conditioning and coefficient norms matter too: a refit requiring enormous
coefficients can describe a readout that training has difficulty reaching.
A large movement followed by a stationary geometry would support a different
interpretation from continuing acquisition.

The main comparison holds initialization, samples, centers, direction updates,
base rate and optimizer fixed within each seed. Four slope/readout prescriptions
separate frozen slopes, equally paced scalar blocks, and the two previously
studied construction prescriptions. Oracle directions identify how much of the
remaining difficulty involves direction discovery. Width and nonuniform-spacing
checks probe whether the result depends on a particular reference spacing.

This is a fresh-trajectory study. No trained state changes treatment, no detached
refit is installed in a model, and no optimizer moments are reset. H07 remains a
generic rate experiment; changing its initialization and coordinate convention
would change the scientific comparison. Its results are not a matched baseline
for the new construction-informed initialization.

## Model, initialization and physical rates

Inputs follow $x\sim\mathcal N(0,I_{16})$. Training uses

$$
\widehat f(x)=b+\sum_{j=1}^{W}c_j
\tanh[\gamma_j(u_j^\top\widetilde x-t_j)],
\qquad \widetilde x=x/4,\qquad \|u_j\|_2=1.
$$

The construction band $[-1,1]$ therefore covers raw projections $[-4,4]$.
Every Gaussian sample is retained, including tails. Raw slopes, centers and
spacings are respectively $\gamma_j/4$, $4t_j$ and $4h_j$; their dimensionless
product is unchanged. Adam moments and epsilon are defined in the normalized
coordinates. A coordinate conversion of the model is not a claim that Adam
with a fixed epsilon is invariant under that conversion.

Initialize four bundles of neurons, independently of the target dimension.
Each bundle starts with a common random direction and the D06 center grid with
its corrected halo. Width 512 has four 128-neuron bundles, each with 105 core
intervals and 11 halo neurons on each side. Width 1024 has four 256-neuron bundles,
225 core intervals and 15 halo neurons on each side. After initialization, every
neuron has an independent learnable direction, center and signed slope. The
bundle label is subsequently only a diagnostic.

Using D06 allowances computed within each bundle and the total-width Xavier
factor $s_W=\sqrt{2/(W+1)}$, initialize

$$
c_{j,0}=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j),\qquad
\gamma_{j,0}=\frac53s_W|z_j|,\qquad b_0=0,
$$

where $\xi_j,z_j$ are independent standard-normal draws. Slopes start small;
$\gamma h=0.25$ is not an initialization or optimization target. That reference
value enters only the allowance construction. Slopes can cross zero during
training, and neither coefficients nor centers are clipped.

All runs use full-batch FP64 Adam with constant base rate $\eta_0=10^{-3}$,
$\beta_1=0.9$, $\beta_2=0.999$ and $\epsilon=10^{-8}$. Multiply the normalized
Adam updates by the following factors. Gradients are those of one-half training
MSE; reported errors are MSE. Geometry uses the ordinary chain rule.
Direction updates use a tangent gradient,
coordinatewise ambient moments, projection of the update onto the tangent plane,
and normalization back to a unit vector.

**Table 2. Multipliers on the base rate; $H_j=\bar h$ or the fixed local $h_j$.**

| Treatment | Readout $c_j$ | Slope $\gamma_j$ | Center $t_j$ | Direction $u_j$ |
|---|---:|---:|---:|---:|
| Frozen slopes | $\sqrt{H_j}$ | $0$ | $\sqrt{H_j}$ | $1$ |
| Equal rates | $\sqrt{H_j}$ | $\sqrt{H_j}$ | $\sqrt{H_j}$ | $1$ |
| Readout $\sqrt h$, slope $1/h$ | $\sqrt{H_j}$ | $1/H_j$ | $\sqrt{H_j}$ | $1$ |
| Readout $h$, slope $1/h$ | $H_j$ | $1/H_j$ | $\sqrt{H_j}$ | $1$ |

Oracle directions have rate zero. The bias follows the nominal readout rate,
including in local-spacing runs. Frozen slopes receive no moment input. Equal
rates refers to the scalar blocks; its direction rate is the same as the other
learned-direction treatments.

**Table 3. Actual constant rates in normalized training coordinates. These are
post-Adam multipliers, not raw gradient step sizes.**

| Width | $\bar h$ | Readout $\sqrt h$ / center rate | Readout $h$ rate | Slope $1/h$ rate |
|---:|---:|---:|---:|---:|
| 512 | $2/105$ | $1.38013\times10^{-4}$ | $1.90476\times10^{-5}$ | $0.0525$ |
| 1024 | $2/225$ | $9.42809\times10^{-5}$ | $8.88889\times10^{-6}$ | $0.1125$ |

This spacing is a declared construction reference. It is not an estimate of
unknown intrinsic dimension or a moving nearest-neighbor distance after
directions separate. The slope multiplier has the useful interpretation that
multiplying its update by its reference spacing cancels the explicit $1/h$.
The actual Adam update still depends on gradients and moment history.

The nonuniform comparison initializes each bundle from the smooth density
$q(t)\propto\exp[-\tfrac12(0.75(t-1))^2]$ on $[-1,1]$, keeping the same halo
count. Local spacing is the mean of adjacent initial gaps, with one-sided
outer differences; it ranges from approximately $0.01379$ to $0.04150$.
Use $\alpha_j^{\mathrm{local}}=\alpha_j^{\mathrm{uniform}}h_j/\bar h$ for both
arms. This is an exploratory allowance extension, not a proved nonuniform
construction bound. Global and local rates share the exact same nonuniform
initialization. Comparing either arm to the uniform-grid runs also changes
initialization and is consequently not an isolated rate comparison.
The local-rate treatment changes the readout, slope and center factors together;
the bias and direction rates remain matched.

## Targets and budget

The nine Gaussian targets are

$$
f_{r,\kappa}(x)=\frac1{\sqrt r}\sum_{k=1}^{r}g_\kappa(v_k^\top x),
\qquad
g_\kappa(z)=\frac1{Z_\kappa}
\sum_{\omega\in\{\kappa,2\kappa,4\kappa\}}\sin(\omega z),
$$

with $r\in\{1,2,4\}$ and $\kappa\in\{0.5,1,2\}$. The $v_k$ are orthonormal;
$Z_\kappa$ gives unit Gaussian population RMS. Known target directions enter
target generation, oracle controls and diagnostics, but never the learned
initialization or update rule. Oracle bundles are distributed evenly over the
true directions. Scalar initial arrays match across learned and oracle arms;
their initial functions differ because their directions differ.

**Table 4. Fixed experimental matrix; every trajectory uses 100,000 updates.**

| Stage | Cases | Trajectories |
|---|---|---:|
| One-dimensional reproduction | Width 512, mixed and five-sine, two construction rates, two seeds | 8 |
| Main | Width 512, nine Gaussian targets, four rates, learned/oracle directions, two seeds | 144 |
| Width check | Width 1024, $(r,\kappa)=(1,2),(2,1),(4,1)$, two construction rates, learned/oracle, two seeds | 24 |
| Local-spacing check | Same three targets, width 512, two construction rates, global/local spacing rates, learned directions, two seeds | 24 |

Gaussian training and validation each use 16,384 samples. The final test uses
65,536 fresh samples per seed, shared across treatments and targets. Validation
monitors the trajectories but selects neither rates nor checkpoints. Both seeds
are reported separately; reusing them across targets does not create independent
new-seed replications. The main executed-error summary averages the ten saved
test checkpoints from 98,200 through 100,000. These are temporally correlated
observations, not ten independent trials.

The reproduction uses a single original D06 bundle with 467 core intervals,
$h=2/467$, raw input scale one and frozen direction $e_1$. It retains the original
readout/slopes seed generator and 7,473 endpoint training samples. Its 32,768
evaluation midpoints diagnose sampling on the same one-dimensional function;
they are not independent Gaussian generalization samples. The exact reduction
is checked against the original D06 update before production.
Here mixed is $[\sin(2\pi x)+0.1\sin(20\pi x)]/\sqrt{0.505}$, and five-sine is
$\sum_{k\in\{1,2,4,8,16\}}\sin(2\pi kx)/\sqrt{2.5}$ on $[-1,1]$.

## Reading geometry and readout together

At each saved geometry, fit a separate readout using only the training feature
matrix, including the bias column. Gaussian primary refits use the unscaled
matrix and relative SVD cutoff $10^{-12}$. Report cutoff sensitivity at
$10^{-10}$ and $10^{-14}$ and a secondary construction-scaled fit at 100k.
Reproduction retains the historical construction-scaled refit metric. Refits
never affect training.

The phase plots place **detached-refit test MSE horizontally and executed test
MSE vertically**. Moving left improves the evaluated train-fitted geometry;
moving down improves the executed model. The equality line compares two
predictors. Test refit error is not a lower bound: truncated fitting, coefficient
size and extrapolation outside the training projections can make the refit
generalize worse. The training readout gap and SVD diagnostics are therefore
necessary companions to this phase plot.

Joint histories align training/validation error, $|\gamma|h_j$ distributions,
direction discovery, executed/refit test errors and training readout gap on the
same update axes. Full-history views resolve startup; separate linear 50k–100k
views expose late changes. Full histories show raw training samples every 200
updates and at dense early ages; the late views use exact trailing 2k means.
The late slope panel shows the weighted distribution of each neuron's change
in $|\gamma|h_j$ since 50k, and the late direction panel shows alignment changes
since 50k. Thus a nearly flat overall slope median cannot hide changes among
individual neurons. The phase plots also include a construction-only
20k–100k view. Slopes, centers and allowance-normalized readouts are retained per
neuron instead of being replaced by a single RMS summary.
Activity weights describe feature amplitude, not causal importance or an error
decomposition; correlated features can cancel each other.
Each treatment has its own terminal weights, so weighted curves can differ at
initialization even when the underlying paired parameter arrays are identical.

Direction diagnostics distinguish alignment with the full true subspace from
alignment with the nearest individual target direction. A neuron can enter the
correct subspace while mixing several target directions. Gaussian inputs make
the distinction especially relevant for high frequencies. Let
$\rho=u_j^\top v_k$, $q_j(z)=\tanh[\gamma_j(z/4-t_j)]$, and
$\phi_j(x)=q_j(u_j^\top x)$. Conditioning on $Z=u_j^\top x$ gives

$$
\mathbb E[\phi_j(x)\sin(\omega v_k^\top x)]
=e^{-\omega^2(1-\rho^2)/2}
\mathbb E_{Z\sim\mathcal N(0,1)}[q_j(Z)\sin(\omega\rho Z)].
$$

Changing the slope changes the last expectation, while the preceding factor
depends on direction mismatch. This is an individual-feature correlation
identity, not an error bound for the whole network; readouts can combine and
cancel features. It motivates reading scale and direction together.

Sine/cosine component
errors are resolved by direction and frequency using their joint evaluation
basis; the basis-remainder error captures residual structure outside it.
The coefficient errors do not add to MSE because the sine columns are correlated
under Gaussian sampling.
Dotted frequency references in slope scatter plots use raw angular units, but
do not identify a tanh slope with a sine frequency or establish frequency layers
by themselves.

The initial-impulse curve preserves the actual first slope gradient and computes
Adam's subsequent algebraic decay with every later gradient set to zero. It is
a diagnostic, not a trained-state intervention. A departure from that curve
rules out this particular first-impulse explanation; it does not establish that
all later motion is useful. For that conclusion, inspect refit improvement,
direction structure, component errors, and late net versus cumulative motion
together. No predetermined value of $\gamma h$ is required.

## Main result: the spacing-based slope rate helps, with a target-dependent readout rate

With learned directions at width 512, readout $\sqrt h$ and slope $1/h$ give
lower late executed test MSE than the equal-rate control in all 18 target–seed
comparisons. The control/treatment ratio ranges from 1.18 to 22.0, with median
8.62. Readout $h$ and slope $1/h$ improve on that control in 17 of 18 cases,
with median improvement 3.02. Both construction prescriptions improve on frozen
slopes in every case. These comparisons hold initialization, samples, center
and direction rates fixed; they demonstrate a benefit of the prescribed block
rates at this horizon within the construction-informed initialization.

The readout preference is structured. Readout $h$ gives lower executed and
refitted test error for $r=1,2$ at $\kappa=0.5$, in both seeds. Readout
$\sqrt h$ gives lower values on the other seven targets, again in both seeds,
although some differences are small. The refit comparison follows the executed
comparison in all 18 cases, so the observed preference is not explained solely
by a readout lag on equally useful features.

**Table 5. Width-512 learned-direction test results. Each cell lists seed 0,
then seed 1. Executed error averages the ten final saved checkpoints; refit
error uses the 100k geometry. Ratios above one favor readout $\sqrt h$. Both
construction prescriptions use slope $1/h$ and center $\sqrt h$ rates.**

| $r$ | $\kappa$ | Executed MSE, readout $\sqrt h$ | Executed $h/\sqrt h$ ratio | Refit $h/\sqrt h$ ratio |
|---:|---:|---:|---:|---:|
| 1 | 0.5 | $3.56\times10^{-5}$, $1.05\times10^{-4}$ | 0.711, 0.620 | 0.716, 0.620 |
| 1 | 1 | $8.70\times10^{-4}$, $1.19\times10^{-3}$ | 1.405, 1.079 | 1.404, 1.079 |
| 1 | 2 | $1.07\times10^{-2}$, $1.05\times10^{-2}$ | 2.724, 1.992 | 2.666, 1.950 |
| 2 | 0.5 | $3.77\times10^{-5}$, $5.79\times10^{-5}$ | 0.842, 0.645 | 0.844, 0.662 |
| 2 | 1 | $1.06\times10^{-3}$, $1.18\times10^{-3}$ | 1.178, 1.018 | 1.159, 1.015 |
| 2 | 2 | $1.16\times10^{-2}$, $1.17\times10^{-2}$ | 4.507, 5.956 | 4.470, 5.748 |
| 4 | 0.5 | $3.68\times10^{-5}$, $3.87\times10^{-5}$ | 1.007, 1.145 | 1.057, 1.262 |
| 4 | 1 | $1.20\times10^{-3}$, $1.14\times10^{-3}$ | 6.896, 2.298 | 6.507, 2.182 |
| 4 | 2 | $2.43\times10^{-2}$, $2.26\times10^{-1}$ | 6.692, 1.104 | 6.793, 1.105 |

For these 36 construction runs with learned directions, the final test refit
errors vary by at most 0.151% across the three prescribed SVD cutoffs. Switching
to the construction-scaled metric at the primary cutoff changes them by at most
0.031%. The comparisons in Table 5 are therefore insensitive to these particular
refit choices. This numerical robustness does not remove finite-sample or
two-seed uncertainty. In particular, the hardest target has substantial seed
variation and does not reach high held-out precision.

<figure>
  <img src="figures/accuracy_main.png" alt="Late executed test MSE across all nine Gaussian targets at width 512, comparing four rate treatments and learned versus oracle directions with both seeds separate" style="max-width: 100%;">
  <figcaption>Figure 1. Width-512 late executed test MSE, averaged over ten final checkpoints. Columns give the true target dimension and rows give the seed; each panel has its own labeled vertical scale. Solid curves learn directions and dashed curves use fixed oracle directions. The 1/h slope prescriptions improve over equal and frozen slopes in almost every comparison, while the readout-rate preference depends on the target. Oracle directions improve the executed errors in every construction-rate comparison.</figcaption>
</figure>

Oracle directions lower the executed error in all 36 matched construction-rate
comparisons. The median learned/oracle error ratio is 29.6 for readout
$\sqrt h$ and 27.3 for readout $h$. This identifies a substantial remaining
gap involving direction information and the resulting optimization path; the
oracle arm also changes initialization and constrains subsequent direction
movement, so it does not isolate a single source of that gap.

Late optimization continues on the training samples. Both construction
prescriptions lower training refit error from 50k to 100k on all 18 learned-
direction cases. Held-out improvement is much weaker, especially for readout
$\sqrt h$.

**Table 6. Late progress for the 18 width-512 learned-direction target–seed
cases per prescription. Ratios below one indicate improvement. Medians are
descriptive across the fixed matrix, not independent-seed estimates. Loss-window
ratios compare means over 90k–100k against 80k–90k.**

| Readout rate | Median training-refit ratio, 100k/50k | Median test-refit ratio, 100k/50k | Cases with lower test refit | Median training-window ratio | Median validation-window ratio |
|---|---:|---:|---:|---:|---:|
| $\sqrt h$ | 0.411 | 0.997 | 9/18 | 0.947 | 0.998 |
| $h$ | 0.470 | 0.928 | 12/18 | 0.921 | 0.983 |

## A test-error plateau can coexist with useful training geometry changes

The low-frequency one-direction target, $r=1,\kappa=0.5$, illustrates why the
test equality line does not establish that geometry or readout optimization has
finished. At 100k, all four construction runs have executed/refit **test** ratios
between 1.002 and 1.043. Their corresponding **training** ratios range from
1.87 to 163.5 at the primary cutoff. A small visible test gap can conceal a much
larger training readout gap when errors on unseen inputs dominate.

From 50k to 100k, the training refit MSE falls by factors of 1.96 and 2.33 for
readout $\sqrt h$ in seeds 0 and 1, and by 2.29 and 2.50 for readout $h$.
The feature span therefore continues improving on the training samples. Over
the same interval, test refit MSE rises about 1% in seed 0 and falls about 10%
in seed 1, for either readout rate. This is continuing training improvement,
with much weaker and seed-dependent improvement on fresh inputs.

Individual neurons continue changing even though the median scale barely
moves late. The fixed-activity RMS change in $|\gamma|h$ from 50k to 100k is
0.0128–0.0134 for readout $\sqrt h$ and 0.0154–0.0163 for readout $h$ across
the two seeds. The corresponding direction-angle changes are 0.081–0.090 and
0.100–0.106 radians. These changes coexist with declining training refit error;
the experiment does not separately attribute that improvement to slopes,
directions or centers.

<figure>
  <img src="figures/main_W512_r1_k0p5_learned_history.png" alt="Training and validation, construction-relative slopes, direction alignment, executed and refitted test error, and training readout gap for the low-frequency one-direction target, with both seeds and separate late views" style="max-width: 100%;">
  <figcaption>Figure 2. Width 512, learned directions, r = 1 and κ = 0.5. Each seed has a full history and a 50k–100k view. Orange and blue use slope rate 1/h with readout √h and h respectively. Training error continues decreasing late while held-out errors change much less. Late scale bands show changes among individual neurons that a nearly stationary median would hide. The bottom row shows that closeness of executed and refitted test errors does not imply a small training readout gap.</figcaption>
</figure>

Rare Gaussian projections matter in this example. Only four of 65,536 test
points lie beyond the observed training range along the true target direction,
but they account for 47–66% of final refit test error across these four models.
The worst single point contributes 18–25%. Consequently, test errors differ
appreciably between seeds and from validation despite the large sample counts.
This tail diagnostic concerns the true target projections; it does not classify
the entire 16-dimensional training support.

The two readout rates also reach differently conditioned feature spans here.
At cutoff $10^{-12}$, the final refitted readout norms for $\sqrt h$ are
$3.32\times10^4$ and $2.70\times10^4$, versus 7.18 and 495 for $h$.
Changing the cutoff to $10^{-10}$ or $10^{-14}$ substantially changes the
$\sqrt h$ coefficient norms while leaving its test errors almost unchanged.
The three cutoffs produce identical retained ranks and fits for $h$ in this
example. A favorable test refit alone therefore does not describe the size or
conditioning of the readout needed to attain it.

## Scale and direction must be read together

Acquisition extends well beyond the first 100 updates. For $r=1,\kappa=2$,
the fixed-terminal-activity median $|\gamma|h$ under readout $\sqrt h$ is
0.0109 and 0.00949 at update 100 in seeds 0 and 1. It reaches 0.220 and 0.185
at 1k, then 0.911 and 0.796 at 20k, and finishes at 0.821 and 0.835.
The same terminal weights are used at every age. These histories are far from
the initial-impulse trajectory, and do not target a universal value such as 0.25.

Readout $h$ produces still larger scales on this target. Its fixed-weight
medians are 2.07 and 1.46 at 20k, declining to 1.17 and 1.02 at 100k as
bandwidths broaden. From 50k to 100k, its test refit error improves by about
16% and 25% in the two seeds. Nevertheless, its final refit errors,
0.0287 and 0.0205, remain above the $\sqrt h$ values of 0.0108 and 0.0105.
Continued movement and faster relative late improvement do not establish a
better endpoint or predict that it will catch up.

The $\sqrt h$ training refit error improves by factors of 2.83 and 2.88 over
that same interval, while its test refit error increases by about 0.6% and 2.2%.
Thus the interpretation depends on the error being improved. This is evidence
of continuing training geometry optimization, with a held-out plateau at the
observed sample size and horizon.

<figure>
  <img src="figures/main_W512_r1_k2_learned_history.png" alt="Coupled full and late histories for the highest-frequency one-direction Gaussian target, showing extended scale acquisition, later bandwidth broadening and different training versus test progress" style="max-width: 100%;">
  <figcaption>Figure 3. Width 512, learned directions, r = 1 and κ = 2. Both seeds acquire substantial scale after update 100. Readout h reaches larger scales and subsequently broadens bandwidths while improving its refitted test error. Readout √h reaches lower errors earlier; its late training improvement is accompanied by little change in test accuracy. Scale bands and per-neuron changes are needed alongside their medians.</figcaption>
</figure>

The continuing late updates cannot be explained solely by a residual startup
first moment: Adam's factor $\beta_1=0.9$ exponentially removes that contribution.
Its ongoing moments still shape the optimization path. Likewise, a departure
from the initial-impulse curve does not by itself identify useful movement.
The joint changes in train/test refit error, scale distributions, direction
alignment and component errors determine what the observed motion accomplishes.

For $r=4,\kappa=1$, individual-neuron distributions make the distinction
particularly visible. At 100k, readout $h$ has count medians of $|\gamma|h$
equal to 6.51 and 3.30, but activity-weighted medians of only 0.457 and 0.401.
For readout $\sqrt h$, the corresponding count medians are 0.393 and 0.134,
and activity medians 0.315 and 0.288. Numerous large-slope neurons have little
activity or poor alignment, so an unweighted scale summary would emphasize a
different population from the one carrying most output amplitude.

<figure>
  <img src="figures/main_W512_r4_k1_learned_geometry.png" alt="Individual signed slope histories, activity-weighted slope bands, direction alignment against raw slopes, center distributions, and normalized readout distributions for a four-direction target" style="max-width: 100%;">
  <figcaption>Figure 4. Width 512, learned directions, r = 4 and κ = 1. Columns compare the two readout rates within each seed. Gray traces retain every signed slope; colored bands use fixed final activity and the black dotted curve is the count median of absolute slope. Terminal scatter sizes represent activity. Alignment colors identify the nearest true direction, while center-plot colors show readout sign. Readout h has many very large slopes with low activity or poor alignment. The readout CDF uses a linear neighborhood of zero and logarithmic scaling beyond |c|/α = 0.001; no coefficients are discarded.</figcaption>
</figure>

Readout $\sqrt h$ has higher final activity-weighted nearest-direction alignment
on this target: 0.885 and 0.889, compared with 0.812 and 0.870 for $h$.
Its relative coefficient errors for the highest frequency, $\omega=4$, range
from 0.0023 to 0.0044 across all four directions and both seeds; the $h$ errors
range from 0.0171 to 0.0605. Thus the difference includes better recovery of
target components, rather than being described adequately by larger slopes.
These coefficient errors are joint-basis diagnostics and are not additive
fractions of total MSE. The scatter plots do not establish three distinct
frequency layers; that would require assigning component contributions to
neurons, beyond comparing a slope with a frequency reference.

<figure>
  <img src="figures/main_W512_r4_k1_learned_modes.png" alt="Relative sine and cosine coefficient errors for each of three frequencies along each of four target directions, separated by seed and readout rate" style="max-width: 100%;">
  <figcaption>Figure 5. Component recovery for the same four-direction target. Colors denote angular frequency and line styles denote the target direction; each panel names its readout rate and seed. The highest-frequency components improve more slowly with readout h and retain larger errors at 100k. These curves evaluate the executed models, not detached refits.</figcaption>
</figure>

Both prescriptions stay close to the test equality line during the late phase
on this target. Readout $h$ nevertheless moves substantially farther from 20k
to 100k, while remaining at a higher error than $\sqrt h$. Position relative
to the line does not decide which trajectory learns faster or finishes better.
One must also read the absolute errors, elapsed updates and training diagnostics.

<figure>
  <img src="figures/main_W512_r4_k1_learned_phase_late.png" alt="Executed test MSE vertically versus train-fitted readout test MSE horizontally from 20k to 100k for both seeds of the four-direction target" style="max-width: 100%;">
  <figcaption>Figure 6. Width 512, r = 4 and κ = 1, with learned directions. Arrows follow training from 20k to 100k. Equal distances represent equal numbers of decades on both axes. The h readout continues progressing along the equality line, but the √h readout already occupies a lower-error region. Proximity to the line alone identifies neither convergence nor a preferred trajectory.</figcaption>
</figure>

## Oracle refits expose a sampling and conditioning limitation

The numerical robustness reported for the learned-direction construction runs
does not extend to all oracle refits. For example, at $r=2,\kappa=2$, seed 1,
readout $h$, the executed 100k test MSE is $1.57\times10^{-4}$. The primary
detached readout has training MSE $1.15\times10^{-7}$ but test MSE
$5.21\times10^5$, with coefficient norm $9.49\times10^6$.
Across cutoffs $10^{-10},10^{-12},10^{-14}$, its test MSE is approximately
$1.79\times10^3$, $5.21\times10^5$ and $6.13\times10^7$.
The prescribed construction-scaled fit is also unstable here. These results
are retained as diagnostics; no cutoff was selected using test performance.

A [post-hoc projection probe](analysis/oracle_refit_probe.json) reconstructs
the same test MSE independently in chunks. It finds 98.37% of the refit error
at points whose maximum absolute true projection is between 3 and 4. The worst
point lies *inside* both observed projection ranges, but its first projection
is 0.0871 away from the nearest training projection. Its target is about
$-1.04$, the executed prediction is $-1.58$, and the refit predicts approximately
$-83{,}334$. Sparse gaps within the observed range matter as well as points
beyond its extrema. The simple outside-range diagnostic alone misses most of
this example's instability.

The same geometry supports the executed model's much smaller test error.
Consequently, the large refit test error describes the readout chosen by this
ill-conditioned training fit, not a lower bound on what that geometry can
represent. Oracle phase paths that move far to the right must be read with
their coefficient norms, cutoff sensitivity and sampling diagnostics. A
regularized or coefficient-budgeted refit would be a separate diagnostic
study, with its selection rule fixed before another final evaluation.

## Width transfer and local spacing

The width transfer is a negative result for this unchanged prescription at
100k. All 12 learned-direction comparisons have higher executed and refitted
test error at width 1024. The executed-error ratios range from 1.26 to 17.5.
The refit ratios are similar, so slower readout fitting alone does not explain
the regression: the wider runs reach feature spans with worse evaluated
train-fitted predictors as well. Oracle executed errors improve in eight of
twelve comparisons and worsen in four. The large learned-direction regression
is therefore not a uniform consequence of adding neurons.

**Table 7. Width-1024/width-512 test-error ratios on the three focused targets;
each cell lists seeds 0 and 1. Values above one mean that the wider prescription
is worse. Executed values use the late checkpoint mean and refits use 100k.
Oracle refit ratios are omitted here because of the instability discussed above.**

| $(r,\kappa)$ | Readout | Learned executed ratio | Learned refit ratio | Oracle executed ratio |
|---|---|---:|---:|---:|
| $(1,2)$ | $\sqrt h$ | 1.362, 1.256 | 1.358, 1.251 | 0.860, 1.142 |
| $(1,2)$ | $h$ | 4.907, 9.626 | 4.996, 9.809 | 0.795, 1.382 |
| $(2,1)$ | $\sqrt h$ | 1.488, 1.375 | 1.483, 1.369 | 0.566, 0.276 |
| $(2,1)$ | $h$ | 16.495, 17.500 | 16.875, 17.654 | 1.414, 0.575 |
| $(4,1)$ | $\sqrt h$ | 9.864, 7.825 | 9.867, 7.811 | 1.370, 0.888 |
| $(4,1)$ | $h$ | 4.331, 11.786 | 4.602, 12.463 | 0.960, 0.627 |

<figure>
  <img src="figures/width_W1024_r2_k1_learned_history.png" alt="Training, validation, scale, direction and refit histories at width 1024 for the two-direction medium-frequency target" style="max-width: 100%;">
  <figcaption>Figure 7. Width 1024, learned directions, r = 2 and κ = 1. The paired width-512 comparison is quantified in Table 7 and its curves are linked in the target index. Both readout prescriptions finish worse at the larger width, especially readout h. The coupled histories expose the geometry and readout progress behind this failure of unchanged width transfer.</figcaption>
</figure>

Width changes the grid, allowance, initialization and physical block rates
together. These observations do not isolate which of those changes causes the
regression or establish that a wider network cannot perform better. They do
rule out treating the present prescription as already validated across widths.

On the matched nonuniform initialization, local $h_j$ rates improve executed
and refitted test errors for readout $h$ on $(r,\kappa)=(1,2)$ and $(4,1)$ in
both seeds. They worsen both metrics on $(2,1)$, and worsen all six comparisons
with readout $\sqrt h$. There is consequently no uniform benefit from this
local-spacing extension. Its meaning is nevertheless precise: both arms start
from identical nonuniform parameters, and only the declared scalar rate factors
change.

**Table 8. Local/global rate ratios on the same nonuniform width-512
initialization, with learned directions. Each cell lists seeds 0 and 1. Values
below one favor local rates; executed values use the late checkpoint mean and
refits use the 100k geometry.**

| $(r,\kappa)$ | Readout | Executed local/global ratio | Refit local/global ratio |
|---|---|---:|---:|
| $(1,2)$ | $\sqrt h$ | 1.011, 1.085 | 1.011, 1.085 |
| $(1,2)$ | $h$ | 0.728, 0.602 | 0.731, 0.628 |
| $(2,1)$ | $\sqrt h$ | 1.227, 1.282 | 1.230, 1.289 |
| $(2,1)$ | $h$ | 1.801, 1.242 | 1.737, 1.246 |
| $(4,1)$ | $\sqrt h$ | 1.121, 1.062 | 1.115, 1.060 |
| $(4,1)$ | $h$ | 0.919, 0.793 | 0.928, 0.800 |

<figure>
  <img src="figures/local_W512_r1_k2_learned_phase_late.png" alt="Late executed versus refitted test-error paths for matched global and local spacing rates on a nonuniform initialization, with both readout prescriptions and seeds" style="max-width: 100%;">
  <figcaption>Figure 8. Nonuniform width-512 initialization, learned directions, r = 1 and κ = 2. Local rates lower the late executed and refitted errors for readout h in both seeds. The two √h trajectories lie close together and local rates finish slightly worse. This comparison changes the readout, slope and center factors together; it does not isolate a single block's local scaling.</figcaption>
</figure>

## One-dimensional reproduction

The original one-dimensional parameterization and update are recovered exactly
by the implementation checks. Its 100k trajectories also retain a substantial
distinction between executed and detached-refit accuracy. On mixed, readout
$\sqrt h$ reaches a feature span with a much lower refit error than readout $h$,
while their executed late-window errors remain comparable. On five-sine,
$\sqrt h$ gives lower executed and refitted errors in both seeds. The $h$ run
for seed 0 is still improving sharply late: its refit error falls by about
239-fold from 50k to 100k, yet its final executed error remains higher.

**Table 9. One-dimensional midpoint-grid MSE. Executed values average the ten
final saved checkpoints; refits use the 100k geometry, the original construction
metric and cutoff $10^{-12}$. Very small refit values describe a detached
readout, not the accuracy achieved by Adam.**

| Target | Seed | Executed, readout $\sqrt h$ | Executed, readout $h$ | Refit, readout $\sqrt h$ | Refit, readout $h$ |
|---|---:|---:|---:|---:|---:|
| Mixed | 0 | $1.30\times10^{-7}$ | $1.65\times10^{-7}$ | $5.32\times10^{-13}$ | $5.44\times10^{-8}$ |
| Mixed | 1 | $2.66\times10^{-7}$ | $2.04\times10^{-7}$ | $7.68\times10^{-15}$ | $1.23\times10^{-10}$ |
| Five-sine | 0 | $1.03\times10^{-6}$ | $2.35\times10^{-5}$ | $3.90\times10^{-7}$ | $1.58\times10^{-5}$ |
| Five-sine | 1 | $3.46\times10^{-6}$ | $5.84\times10^{-3}$ | $5.43\times10^{-7}$ | $4.98\times10^{-3}$ |

These midpoint measurements sample the same bounded one-dimensional function.
They do not carry the Gaussian extrapolation errors seen above. Targets,
sampling and construction formations also differ, so the contrast is not an
isolated estimate of the effect of ambient dimension.

## Verification and reproducibility

The [completed audit](analysis/verification.json) records 200 finite trajectories
and 3,200 saved-geometry evaluations. Paired initializations, actual rate vectors,
split identities, unchanged training states and retained benchmark prefixes all
pass. The implementation passes the one-dimensional update reduction, gradient and
tangent finite-difference checks, matched initialization/rate checks, frozen
coordinate checks and exact resume checks. On the declared H100 benchmarks,
single versus batched updates differed by at most $2.22\times10^{-16}$;
disk resume was bitwise identical. Benchmark states continue only their own
trajectories, and their original 1k checkpoints and trace prefixes are retained.

The repository fast suite has 783 passes, 17 failures, nine skips and four
deselections after the training implementation. All 17 failing test identifiers
also failed in the baseline suite, which had 777 passes. Three additional
detached-analysis checks passed separately. The final focused suite, including
all nine new training, runner and analysis checks, passed. Plot layouts were smoke-tested with
explicitly labeled disposable fixtures; those fixtures are not experimental
evidence. Final figures use the completed campaign records, with the plotting
source and input hashes recorded in the figure manifest.

The [fixed protocol](../../../experiments/expH08_construction_scale_acquisition/PROTOCOL.md)
contains the exact commands. The manifest, benchmark audits, per-run source
hashes, physical rate vectors, reference arrays, full checkpoints and numerical
analysis records preserve provenance. Training uses at most two Modal H100
workers and the separate `construction-scale-direction-100k-v1` volume namespace.
No test data enters the benchmarks. Large raw checkpoints remain outside Git.
All 7,598 downloaded files were checked against SHA-256 hashes computed on the
remote volume. Ten incomplete local copies from an interrupted transfer were
replaced before accepting the evidence. Analysis cache fingerprints include
every snapshot, and the same input hashes are checked again after analysis.

The principal numerical artifacts are the [manifest](manifest.json),
[executed endpoints](analysis/endpoints.csv),
[checkpoint and refit records](analysis/checkpoints.json),
[paired comparisons and motion summaries](analysis/report_evidence.json),
[figure manifest](figure_manifest.json), [analysis environment](analysis_environment.json),
[transfer integrity audit](transfer_integrity.json) and
[baseline test comparison](test_audit.json). The
[numerical summary script](../../../experiments/expH08_construction_scale_acquisition/report_evidence.py)
produces evidence records only; this report was authored directly in Markdown.

The [prior H07 report](../expH07_scale_acquisition/README.md) and
[original construction note](../../../docs/fixed_center_physical_training.md)
provide context; neither replaces the definitions and controls above.

## Scope of the conclusions

Every treatment uses the construction-informed initialization. The controlled
comparisons isolate the declared relative rates within that initialization;
they do not isolate initialization itself against a matched Xavier control.
The oracle comparison changes initial directions and freezes them at the true
directions. Its gap includes this prior information and the restriction on
subsequent direction movement, rather than measuring direction-learning time
alone.

The width comparison transfers the entire prescription: formation, allowance,
initialization and physical rates all change with width. It does not isolate
width at fixed physical rates. The nonuniform comparison tests one modest
spacing variation and keeps its reference spacings fixed; it neither discovers
intrinsic dimension nor establishes how to define a moving high-dimensional
mesh. Four initial projection bundles are a controlled bridge from the
one-dimensional construction.

These are scalar-output, single-hidden-layer tanh models on isotropic Gaussian
inputs in 16 dimensions, with at most four relevant directions and two reused
problem seeds. Results do not establish transfer to deep networks, many-output
MLPs or non-Gaussian data. A fixed 100k budget establishes neither convergence
nor what an extension would achieve. The late-window and per-neuron diagnostics
show the observed direction of progress without treating it as a forecast.

The experimental matrix, rates, stopping budget and evaluation roles were fixed
before production. Late-panel presentation and additional interval summaries
were developed while inspecting training and validation evidence. Final test
results select no model or checkpoint; any future choice motivated by them
would require fresh evaluation for a new generalization claim.

## Target-by-target figures

Each figure keeps both seeds separate. Curves combine training, validation,
scale, direction and readout diagnostics; phase plots use refit error on the
horizontal axis. Neuron plots retain individual slopes and terminal geometry.
All figures below use the completed campaign and retain both seeds separately.

**Table 10. Width-512 Gaussian targets. The curves include all four treatments;
the neuron and component plots compare the two construction prescriptions.**

| Target | Learned directions | Oracle directions |
|---|---|---|
| $r=1$, $\kappa=0.5$ | [Curves](figures/main_W512_r1_k0p5_learned_history.png) · [Phase](figures/main_W512_r1_k0p5_learned_phase.png) · [Late phase](figures/main_W512_r1_k0p5_learned_phase_late.png) · [Neurons](figures/main_W512_r1_k0p5_learned_geometry.png) · [Components](figures/main_W512_r1_k0p5_learned_modes.png) | [Curves](figures/main_W512_r1_k0p5_oracle_history.png) · [Phase](figures/main_W512_r1_k0p5_oracle_phase.png) |
| $r=1$, $\kappa=1$ | [Curves](figures/main_W512_r1_k1_learned_history.png) · [Phase](figures/main_W512_r1_k1_learned_phase.png) · [Late phase](figures/main_W512_r1_k1_learned_phase_late.png) · [Neurons](figures/main_W512_r1_k1_learned_geometry.png) · [Components](figures/main_W512_r1_k1_learned_modes.png) | [Curves](figures/main_W512_r1_k1_oracle_history.png) · [Phase](figures/main_W512_r1_k1_oracle_phase.png) |
| $r=1$, $\kappa=2$ | [Curves](figures/main_W512_r1_k2_learned_history.png) · [Phase](figures/main_W512_r1_k2_learned_phase.png) · [Late phase](figures/main_W512_r1_k2_learned_phase_late.png) · [Neurons](figures/main_W512_r1_k2_learned_geometry.png) · [Components](figures/main_W512_r1_k2_learned_modes.png) | [Curves](figures/main_W512_r1_k2_oracle_history.png) · [Phase](figures/main_W512_r1_k2_oracle_phase.png) |
| $r=2$, $\kappa=0.5$ | [Curves](figures/main_W512_r2_k0p5_learned_history.png) · [Phase](figures/main_W512_r2_k0p5_learned_phase.png) · [Late phase](figures/main_W512_r2_k0p5_learned_phase_late.png) · [Neurons](figures/main_W512_r2_k0p5_learned_geometry.png) · [Components](figures/main_W512_r2_k0p5_learned_modes.png) | [Curves](figures/main_W512_r2_k0p5_oracle_history.png) · [Phase](figures/main_W512_r2_k0p5_oracle_phase.png) |
| $r=2$, $\kappa=1$ | [Curves](figures/main_W512_r2_k1_learned_history.png) · [Phase](figures/main_W512_r2_k1_learned_phase.png) · [Late phase](figures/main_W512_r2_k1_learned_phase_late.png) · [Neurons](figures/main_W512_r2_k1_learned_geometry.png) · [Components](figures/main_W512_r2_k1_learned_modes.png) | [Curves](figures/main_W512_r2_k1_oracle_history.png) · [Phase](figures/main_W512_r2_k1_oracle_phase.png) |
| $r=2$, $\kappa=2$ | [Curves](figures/main_W512_r2_k2_learned_history.png) · [Phase](figures/main_W512_r2_k2_learned_phase.png) · [Late phase](figures/main_W512_r2_k2_learned_phase_late.png) · [Neurons](figures/main_W512_r2_k2_learned_geometry.png) · [Components](figures/main_W512_r2_k2_learned_modes.png) | [Curves](figures/main_W512_r2_k2_oracle_history.png) · [Phase](figures/main_W512_r2_k2_oracle_phase.png) |
| $r=4$, $\kappa=0.5$ | [Curves](figures/main_W512_r4_k0p5_learned_history.png) · [Phase](figures/main_W512_r4_k0p5_learned_phase.png) · [Late phase](figures/main_W512_r4_k0p5_learned_phase_late.png) · [Neurons](figures/main_W512_r4_k0p5_learned_geometry.png) · [Components](figures/main_W512_r4_k0p5_learned_modes.png) | [Curves](figures/main_W512_r4_k0p5_oracle_history.png) · [Phase](figures/main_W512_r4_k0p5_oracle_phase.png) |
| $r=4$, $\kappa=1$ | [Curves](figures/main_W512_r4_k1_learned_history.png) · [Phase](figures/main_W512_r4_k1_learned_phase.png) · [Late phase](figures/main_W512_r4_k1_learned_phase_late.png) · [Neurons](figures/main_W512_r4_k1_learned_geometry.png) · [Components](figures/main_W512_r4_k1_learned_modes.png) | [Curves](figures/main_W512_r4_k1_oracle_history.png) · [Phase](figures/main_W512_r4_k1_oracle_phase.png) |
| $r=4$, $\kappa=2$ | [Curves](figures/main_W512_r4_k2_learned_history.png) · [Phase](figures/main_W512_r4_k2_learned_phase.png) · [Late phase](figures/main_W512_r4_k2_learned_phase_late.png) · [Neurons](figures/main_W512_r4_k2_learned_geometry.png) · [Components](figures/main_W512_r4_k2_learned_modes.png) | [Curves](figures/main_W512_r4_k2_oracle_history.png) · [Phase](figures/main_W512_r4_k2_oracle_phase.png) |

**Table 11. Width-1024 transfer checks, with the prescribed spacing and rates
recomputed for the wider formation.**

| Target | Learned directions | Oracle directions |
|---|---|---|
| $r=1$, $\kappa=2$ | [Curves](figures/width_W1024_r1_k2_learned_history.png) · [Phase](figures/width_W1024_r1_k2_learned_phase.png) · [Neurons](figures/width_W1024_r1_k2_learned_geometry.png) · [Components](figures/width_W1024_r1_k2_learned_modes.png) | [Curves](figures/width_W1024_r1_k2_oracle_history.png) · [Phase](figures/width_W1024_r1_k2_oracle_phase.png) |
| $r=2$, $\kappa=1$ | [Curves](figures/width_W1024_r2_k1_learned_history.png) · [Phase](figures/width_W1024_r2_k1_learned_phase.png) · [Neurons](figures/width_W1024_r2_k1_learned_geometry.png) · [Components](figures/width_W1024_r2_k1_learned_modes.png) | [Curves](figures/width_W1024_r2_k1_oracle_history.png) · [Phase](figures/width_W1024_r2_k1_oracle_phase.png) |
| $r=4$, $\kappa=1$ | [Curves](figures/width_W1024_r4_k1_learned_history.png) · [Phase](figures/width_W1024_r4_k1_learned_phase.png) · [Neurons](figures/width_W1024_r4_k1_learned_geometry.png) · [Components](figures/width_W1024_r4_k1_learned_modes.png) | [Curves](figures/width_W1024_r4_k1_oracle_history.png) · [Phase](figures/width_W1024_r4_k1_oracle_phase.png) |

**Table 12. Matched global/local rates on the same nonuniform initialization;
all directions are learned. Each neuron plot compares the two spacing policies.**

| Target | Coupled trajectories | Neurons and components |
|---|---|---|
| $r=1$, $\kappa=2$ | [Curves](figures/local_W512_r1_k2_learned_history.png) · [Phase](figures/local_W512_r1_k2_learned_phase.png) | [Readout √h neurons](figures/local_W512_r1_k2_learned_sqrt_h_inv_h_geometry.png) · [Readout h neurons](figures/local_W512_r1_k2_learned_h_inv_h_geometry.png) · [Readout √h components](figures/local_W512_r1_k2_learned_sqrt_h_inv_h_modes.png) · [Readout h components](figures/local_W512_r1_k2_learned_h_inv_h_modes.png) |
| $r=2$, $\kappa=1$ | [Curves](figures/local_W512_r2_k1_learned_history.png) · [Phase](figures/local_W512_r2_k1_learned_phase.png) | [Readout √h neurons](figures/local_W512_r2_k1_learned_sqrt_h_inv_h_geometry.png) · [Readout h neurons](figures/local_W512_r2_k1_learned_h_inv_h_geometry.png) · [Readout √h components](figures/local_W512_r2_k1_learned_sqrt_h_inv_h_modes.png) · [Readout h components](figures/local_W512_r2_k1_learned_h_inv_h_modes.png) |
| $r=4$, $\kappa=1$ | [Curves](figures/local_W512_r4_k1_learned_history.png) · [Phase](figures/local_W512_r4_k1_learned_phase.png) | [Readout √h neurons](figures/local_W512_r4_k1_learned_sqrt_h_inv_h_geometry.png) · [Readout h neurons](figures/local_W512_r4_k1_learned_h_inv_h_geometry.png) · [Readout √h components](figures/local_W512_r4_k1_learned_sqrt_h_inv_h_modes.png) · [Readout h components](figures/local_W512_r4_k1_learned_h_inv_h_modes.png) |

**Table 13. One-dimensional reproduction; evaluation uses the dense midpoint
grid described above.**

| Target | Diagnostics |
|---|---|
| Mixed | [Curves](figures/reproduction_W512_mixed_oracle_history.png) · [Phase](figures/reproduction_W512_mixed_oracle_phase.png) · [Neurons](figures/reproduction_W512_mixed_oracle_geometry.png) · [Components](figures/reproduction_W512_mixed_oracle_modes.png) |
| Five-sine | [Curves](figures/reproduction_W512_five_sine_oracle_history.png) · [Phase](figures/reproduction_W512_five_sine_oracle_phase.png) · [Neurons](figures/reproduction_W512_five_sine_oracle_geometry.png) · [Components](figures/reproduction_W512_five_sine_oracle_modes.png) |
