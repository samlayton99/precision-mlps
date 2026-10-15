# Fixed-center training through learning-rate preconditioning

**Question.** Which relative learning rates let readouts and slopes develop a useful approximation together? Ordinary construction coefficients scale like $h$, whereas the construction's fixed relative bandwidth requires physical slopes of order $1/h$. We therefore study learning-rate multipliers on the physical parameters, applied directly to GD gradients or after Adam's moment normalization. Existing experiments support separating these rates and include successful uniform-$h$ prescriptions. They do not determine the best rate ratio, whether Adam benefits from the squared multipliers used by GD, or whether readout-dependent rates improve on tuned constant rates.

**Objective clarification — October 5, 2026.** The goal is to make useful scale
acquisition and subsequent adaptation accessible to learning. A large initial
Adam displacement that happens to reach a favorable bandwidth does not
establish this. The construction informs the parameter scales and candidate
preconditioners; it does not prescribe the optimal learned bandwidth for every
target or dimension. Neither a particular $\lambda$, such as $0.25$, nor
rapid growth of $|\lambda|$ is a success criterion. The
[Adam trajectory reanalysis](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/center_wiggle_20k/adam_center_analysis/README.md)
identifies an initial-momentum confound and a case where a stronger slope
factor's error advantage disappears by 20,000 updates. Its finite-horizon
rate rankings remain observations, not a demonstration of responsive scale
learning.

**Status — October 2, 2026.** This is the revised technical specification. Width $W$ is general; **512 is the first total width to test**, including halos. The primary comparison now varies explicit learning-rate preconditioners, including readout factors $\sqrt\alpha$ versus $\alpha$ and slope factors $1/h$ versus $1/h^2$ under Adam. The revised study has not been implemented or launched. Historical experiments below retain their original initialization, bias, and epsilon conventions.

**Execution update — October 3, 2026.** A bounded first comparison is complete:
162 runs at total widths 256, 512, and 1024, three normalized targets, GD and
post-normalization Adam, nine fixed prescriptions, seed 0, and 20,000 updates
per run. It uses construction-scaled Gaussian Xavier readouts and small
physical Xavier slopes. The broader rate grid and evolving-rate study below
remain proposals; the executed scope is specified in the
[sweep protocol](../experiments/expD06_fixed_center_scales/LR_SWEEP.md).
See the [results report](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/lr_sweep_20k/README.md)
for the measured comparisons and limitations.

**Center-learning replication — October 3, 2026.** The follow-up campaign is
also complete: it retains the 162 original outcomes, adds fixed-center seed 1,
and trains physical centers directly with factors $h$, $\sqrt h$, and $1$
on both seeds. All 1,134 new runs reached 20,000 updates without numerical
failure. GD's uniform slope/readout effects persist across moving-center
rates, while Adam's preferences change with center rate and target. The
[paired-center report](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/center_wiggle_20k/README.md)
records the 1,296 outcomes and their limits. The evolving-rate hypothesis
below remains untested by this campaign.

**Readout-dependent execution — October 7, 2026.** A bounded follow-up now
compares ordinary, hard-sign pre-Adam, soft-sign pre/post-Adam and fixed
initial-gain pre/post-Adam slope rules. All 180 trajectories start from paired
scale-aware initialization with zero moments and reach 100k at width 512.
Physical centers remain learnable, following the intervening center and
function studies; only the slope gradient/update rule changes. The six-cell
rate ablation selects base $10^{-3}$ and readout $\sqrt h$ for every rule,
slope $1/h$ for the pre rules, and $1/\sqrt h$ for the post rules. There are
real changes in later acquisition and fitting speed, but no uniform accuracy
winner across the five targets and two seeds. The fixed-initial-gain pre
control is competitive and is equivalent to changing the physical slope
epsilon, so evolving allocation is not established as the sole mechanism.
See the [execution protocol](../experiments/expD06_fixed_center_scales/READOUT_GRADIENT_STUDY.md)
and [completed report](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/readout_gradient_100k/README.md)
for the exact rules, equal-rate ablations, fixed-setting transfer, full
trajectories and numerical qualifications. This implements a bounded
moving-center Adam comparison, not every proposed grid or width law below.

**Unchanged-rule continuation — October 7, 2026.** Sixteen selected trajectories
now continue from their own 100k states to 300k, preserving parameters,
moments, rates and data. Hard-sign pre-Adam has lower final-window MSE than
ordinary Adam in all four five-sine / phase-shifted-five-sine seed pairs,
by factors of 1.25–2.34, and primary detached refits improve by 2.95–8.93×
relative to ordinary. Both seed-1 rankings reverse, while ordinary closes
large seed-0 gaps. Useful continued dictionary adaptation does not require
a large rise in median slope. The fixed-initial-gain control remains
competitive, and one hard-sign versus ordinary refit ranking reverses at
cutoff $10^{-14}$. See the [300k continuation report](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/readout_gradient_300k/README.md)
for all sixteen outcomes, trajectory and distribution plots, cutoff
sensitivity and verification. None reaches a complete 2k window below
$10^{-8}$ at these constant rates.

**Unknown-direction control — October 14, 2026.** The scale/direction study
is complete: 156 width-512 trajectories in 16 input dimensions, two paired
seeds and 100k updates each. Both learned-slope settings beat frozen slopes
on all sixteen learned-direction transfer pairs, but the selected tenfold
slope/readout rate ratio improves late executed test MSE in only seven.
Useful dictionary adaptation can continue after 20k without increasing the
typical scale. Conversely, at the highest frequency demand, continued slope
growth can improve training error while worsening test error. Correct frozen
directions provide a control with much better execution on those targets.
The [completed report](../results/checkpoint_H_highdim/expH07_scale_acquisition/README.md)
and [protocol](../experiments/expH07_scale_acquisition/PROTOCOL.md) retain the
rate matrix, paired trajectories, scale/alignment distributions, checkpoint
sampling limitation and Gaussian-tail failures of detached readout refits.
This is a scalar additive-target control, not a test of deep or vector-output
networks, and it uses no transplanted one-dimensional spacing parameter.

**Notation.** Training parameters and gradients are physical throughout. Bandwidth is a diagnostic, not a separately trained variable.

| Symbol | Meaning |
|---|---|
| $c_j,b$; $\mathbf c=(b,c_1,\ldots,c_W)$ | Neuron readouts and output bias |
| $t_j,\gamma_j$ | Fixed center and trainable signed slope |
| $W,N,h$ | Total neurons, core intervals, and spacing $h=2/N$ |
| $\lambda_j=h\gamma_j$ | Signed relative bandwidth |
| $\alpha_j$ | Fixed reference readout allowance, including the specified halo corrections |
| $A_j,B$ | Fixed readout and slope learning-rate multipliers |
| $\eta_c,\eta_\gamma$ | Scalar rate coefficients multiplying $A_j$ and $B$ |
| $v^c_j,v^\gamma_j,v^b$ | Proposed optimizer directions: physical gradients for GD; normalized moments for Adam |
| $P_{j,n}$ | Additional readout-dependent slope multiplier at update $n$; one in the fixed-rate study |
| $r_c,r_\gamma$ | Exponents used to transfer physical readout and slope rates across widths |
| $\overline{\lvert c\rvert}$ | Mean absolute physical neuron readout; includes halos, excludes bias |
| $\tau,p$ | Soft-sign floor relative to $\alpha_j$, and exponent in the optional inverse-readout family |

## 1. Why relative rates are the object of study

Use the fixed-center network

$$
q(x)=b+\sum_{j=1}^{W}c_j\tanh\!\bigl(\gamma_j(x-t_j)\bigr),
\qquad
L=\frac1{2M}\sum_{a=1}^{M}r_a^2,
\qquad r_a=q(x_a)-f(x_a).
$$

All centers, including halo centers, remain fixed. If hidden biases are stored, enforce $-\gamma_jt_j$ as slopes change. Train only $\mathbf c$ and the individual signed $\gamma_j$.

The construction supplies a reason to investigate unequal rates: ordinary readouts have reference magnitude $O(h)$, while fixed bandwidth requires $\gamma=O(1/h)$. Those parameter magnitudes do not themselves determine optimal learning rates. The gradients, correlations between features, residual evolution, and Adam moments also matter. In particular, faster readout fitting may deplete the residual that drives slope motion before useful slopes develop. This is a motivation for a two-rate study, not a conclusion already established by the earlier error curves.

**Fixed-rate hypothesis.** A suitable readout/slope rate ratio improves executed accuracy and feature acquisition from the same physical start. We test both the multipliers induced by the successful historical prescriptions and stronger or weaker relative rates. For Adam, $\alpha_j$ after normalization is a legitimate alternative to $\sqrt{\alpha_j}$; the coordinate interpretation imposes no restriction on this choice.

**Evolving-rate hypothesis.** After tuning constant rates, using the current readout magnitudes to adjust slope rates may improve acquisition further. A shared multiplier changes overall slope responsiveness; local multipliers also redistribute it across neurons. Neither rule creates a useful residual signal, guarantees increasing slopes, or guarantees a better trained function.

Both hypotheses concern useful responsiveness to the current approximation
problem. Separate displacement inherited from the initial dynamics from
continued geometry learning: later error reduction alone may come from
readouts or centers adapting around slopes established at startup. For the
readout-dependent comparison, every method must train independently from the
same initialization: modifying an existing trained state leaves the earlier
trajectory and moment history confounded. Compare each method's own evolving
executed/refit path and early versus later motion. Varying target scale demands
and starting slopes in fresh runs can further test access to different useful
scales. A moment reset at a later checkpoint does not undo the initial slope
displacement. The October 7 study measures later joint geometry changes; it
does not separately identify the causal slope and center contributions.
Useful adaptation can require either sharper or broader features.

## 2. The optimizer is followed by an explicit diagonal multiplier

First compute the physical gradients $g^c=\nabla_cL$, $g^\gamma=\nabla_\gamma L$, and $g^b=\partial_bL$. For GD, set $v=g$. For Adam, for each physical parameter use

$$
m_n=\beta_1m_{n-1}+(1-\beta_1)g_n,\qquad
v^{(2)}_n=\beta_2v^{(2)}_{n-1}+(1-\beta_2)g_n^2,
\qquad
v_n=\frac{m_n/(1-\beta_1^n)}{\sqrt{v^{(2)}_n/(1-\beta_2^n)}+\epsilon}.
$$

Here $v^{(2)}$ is the second-moment accumulator and $v$ is the proposed update direction. These are the recurrences in [Kingma and Ba, Algorithm 1](https://arxiv.org/pdf/1412.6980). The primary experiment feeds **ordinary physical gradients** into both moments, then applies

$$
\boxed{
\Delta c_{j,n}=-\eta_c A_j v^c_{j,n},\qquad
\Delta\gamma_{j,n}=-\eta_\gamma B P_{j,n}v^\gamma_{j,n}.}
$$

The effective learning-rate factors are $\eta_cA_j$ and $\eta_\gamma BP_{j,n}$. Their ratio is

$$
\frac{\eta_\gamma BP_{j,n}}{\eta_cA_j}
=\frac{\eta_\gamma}{\eta_c}\frac{B}{A_j}P_{j,n}.
$$

This is a ratio of multipliers, not a prediction of displacement norms: the two optimizer directions also differ. In GD the diagonal matrix preconditions the gradient. In Adam it further scales Adam's already normalized, momentum-dependent direction. Neither construction is asserted to approximate the inverse Hessian.

### Fixed multipliers to compare

**Learning-rate factors applied after the chosen optimizer. Every row is meaningful for both GD and Adam; $P=1$ in this comparison.**

| Readout factor $A_j$ | Slope factor $B$ | Question |
|---|---|---|
| $\sqrt{\alpha_j}$ or $\sqrt h$ | $h^{-1}$ | Historical Adam-sized factors |
| $\alpha_j$ or $h$ | $h^{-1}$ | Does a smaller ordinary-readout factor help Adam while retaining the same slope factor? |
| $\sqrt{\alpha_j}$ or $\sqrt h$ | $h^{-2}$ | Does a larger slope factor help without changing the readout factor? |
| $\alpha_j$ or $h$ | $h^{-2}$ | Do the factors effective in historical GD also help Adam? |
| $1$ | $1$ | Ordinary physical optimization with separately tuned group rates |

Squaring the reference readout scale $s=\sqrt{\alpha_j}$ gives exactly $A_j=\alpha_j$; the uniform version is $A_j=h$. Squaring the historical slope scale $s=1/h$ gives $B=1/h^2$. The two powers must be varied independently: changing both at once cannot identify whether readout moderation, slope acceleration, or their combination mattered. Ordinary $\alpha_j<1$ at the planned widths, so squaring its square root reduces that multiplier; do not assume the same ordering for every corrected halo.

### Bias and epsilon are controlled separately

Use the ordinary-neuron readout rate for the output bias:

$$
\Delta b=-\eta_c A_{\rm ordinary}v^b.
$$

Thus the bias has the same physical rate whenever ordinary-neuron rates are matched, regardless of halo weights. This follows the focused uniform-$h$ comparison's bias-rate principle. The historical full-coordinate prescription instead scaled bias by its separate allowance; its results below retain that qualification. Bias initialization remains zero, and $\alpha_b$ defines the common detached diagnostic metric in Appendix A rather than a primary bias LR factor.

For the primary Adam comparison, keep **physical epsilon $10^{-8}$ in every parameter and arm**. Varying a learning-rate factor must not silently change the moment input or epsilon. Historical reparameterized Adam used transformed physical epsilons, described with its results below. Their exact equivalence is a separate algebra check, not the primary epsilon policy here. Record epsilon-dominated fractions; a separate epsilon sensitivity comparison can determine whether an apparent rate benefit depends on this threshold.

### What is, and is not, a different method

At one width, $h$ is a constant. Uniform readout and slope powers can be absorbed into the two scalar physical learning rates, including the matched bias rate. A fully tuned ordinary two-rate Adam can therefore reproduce any fixed uniform-$h$ choice. Calling the factors a preconditioner does not make that family more expressive.

The reference allowances are nonuniform because of the corrected halos. Changing $\sqrt{\alpha_j}$ to $\alpha_j$ changes halo-to-core rate ratios as well as the common magnitude. A single readout learning rate cannot absorb this change. After ordinary-neuron rate matching, the relative factors are respectively $\sqrt{\alpha_j/\alpha_{\rm ordinary}}$ and $\alpha_j/\alpha_{\rm ordinary}$. This identifies the concrete extra hypothesis in the reference-weight comparison.

Across widths, a power of $h$ specifies how to transfer rates without retuning. That is where a uniform exponent becomes a testable scaling prescription. At the first width, label conclusions as rate-search results; do not claim to have identified a width law.

## 3. Search the rate ratio and overall speed separately

Set $P=1$ first. For each fixed prescription, search both $\eta_c$ and $\eta_\gamma/\eta_c$: a favorable ratio can still be too slow or unstable at the wrong overall magnitude. Do not fix the readout rate while sweeping only geometry.

This first experiment applies the fixed positive diagonal factors **after Adam**. A separate before-Adam sweep is unnecessary for this LR question: constant input factors cancel except for their epsilon effect, as derived in Section 4. Check that identity numerically and monitor epsilon dominance rather than counting algebraically equivalent fixed-gradient scalings as new methods. The later readout-dependent experiment compares both placements.

**Proposed first grid in the stated multiplier units.** Use the historical scalar rates as starting anchors, $\eta_0=10^{-2}$ for GD and $10^{-3}$ for Adam, and consider

$$
\frac{\eta_c}{\eta_0}\in\{1/3,1,3\},
\qquad
\frac{\eta_\gamma}{\eta_c}\in\{10^{-2},10^{-1},1,10,10^2\}.
$$

Each prescription then supplies its explicit $A_j,B$ factors. This explores three overall magnitudes and five readout/slope balances around each anchor. The old runs motivate a starting range, not stable settings or an optimum at the new width and epsilon convention. Expand a boundary in factors of ten when necessary, with the same rule and update budget for compared methods. A short stability screen can exclude nonfinite candidates; it must not select winners solely for early readout fitting.

Convert every proposed cell to its complete physical rate vector, including bias, before launching. Reuse exact duplicates. Give the uniform ordinary two-rate control the union of the physical rate pairs represented by the uniform recipes; those are the same runs with different labels, not competing algorithms. Re-express the same ordinary-neuron physical rates under the nonuniform recipes to isolate halo allocation, using identical slope rates and epsilon. This matched comparison complements independent equal-effort tuning. If the full candidate set exceeds the eventual budget, narrow it explicitly before launching and retain balanced coverage; there is no authorized GPU launch or measured cost in this note.

Compare the independent readout and slope changes before interpreting the joint squared prescription. Report both the physical rate pairs and the factors used to obtain them. Increasing $B$ by $1/h$ is equivalent to increasing $\eta_\gamma$ by that amount at the first width; it is not evidence of a distinct fixed-width mechanism.

### Width transfer should start at the same physical rates

To test exponents without conflating them with a better starting rate at $W_*=512$, select a physical rate pair there, then anchor all candidate transfer laws to it. For uniform readout factors,

$$
\eta_{c,{\rm phys}}(W)
=\eta_{c,{\rm phys}}(W_*)
\left(\frac{h(W)}{h(W_*)}\right)^{r_c},
\qquad r_c\in\{0,1/2,1\},
$$

$$
\eta_{\gamma,{\rm phys}}(W)
=\eta_{\gamma,{\rm phys}}(W_*)
\left(\frac{h(W_*)}{h(W)}\right)^{r_\gamma},
\qquad r_\gamma\in\{0,1,2\}.
$$

Here $r_c,r_\gamma$ are transfer exponents; they are not the inverse-readout exponent $p$. Vary one transfer exponent at a time before their joint comparison. The $r_c=r_\gamma=0$ choice retains physical rates. At $W_*$ these laws coincide exactly, so they require only one underlying run. For reference-weight transfer, use $\alpha_{\rm ordinary}(W)$ in place of $h(W)$ for the ordinary readout law and apply the chosen halo-to-core power at each width. New widths have different neurons; do not invent a neuronwise correspondence between them.

Transferred rates are frozen before evaluating $W=256$ and $1024$. Width-specific retuning is a separate comparison. The slope initialization also changes with width under the common formula in Section 6, so transfer results concern this full protocol, not a theorem about exponents alone.

## 4. Readout-dependent preconditioning is the next question

The physical slope gradient factors exactly as

$$
\partial_{\gamma_j}L=c_jS_j,\qquad
S_j=\frac1M\sum_a r_a(x_a-t_j)
\operatorname{sech}^2\!\bigl(\gamma_j(x_a-t_j)\bigr).
$$

Compute $S_j$ directly rather than dividing a gradient by $c_j$. This definition is physical: the derivative with respect to $\lambda_j$ would instead be $c_jS_j/h$. No additional $1/h$ belongs in the implemented physical gradient.

For post-optimizer rules, use the current pre-update readouts to choose $P_{j,n}$. Define $\overline{|c|}=W^{-1}\sum_j|c_j|$ over all neurons, including halos and excluding bias. Fix $\tau=0.1$ initially.

**Additional slope LR multipliers. The last column describes their action on the current GD gradient; Adam uses the same multipliers on its proposed update.**

| Rule | $P_j$ | GD coefficient $P_jc_j$ |
|---|---|---|
| Constant rates | $1$ | $c_j$ |
| Shared mean | $1/\overline{\lvert c\rvert}$ | $c_j/\overline{\lvert c\rvert}$ |
| Soft-sign factor | $1/\sqrt{c_j^2+\tau^2\alpha_j^2}$ | $c_j/\sqrt{c_j^2+\tau^2\alpha_j^2}$ |
| Envelope soft-sign factor | $\alpha_j/\sqrt{c_j^2+\tau^2\alpha_j^2}$ | $\alpha_jc_j/\sqrt{c_j^2+\tau^2\alpha_j^2}$ |

Shared-mean scaling after either optimizer preserves the current slope update direction and changes its magnitude. It is an evolving group learning rate. Local soft-sign factors alter the relative updates of neurons. Under GD they approximately replace sufficiently large nonzero $c_j$ by its sign. Under Adam they multiply a direction already formed from moments: calling this a replacement of the current gradient by a sign would be incorrect.

At $|c_j|\ll\tau\alpha_j$, the soft-sign GD coefficient is approximately $c_j/(\tau\alpha_j)$ and still vanishes at zero. Its post-Adam multiplier remains finite, but momentum can move a neuron with a currently zero readout. If every readout is zero, define the shared-mean multiplier as zero for that update and record the event. Otherwise use the actual mean without a gain cap. Retain the same physical initialization and the same reference floor across the fixed-rate comparisons; replacing $\tau\alpha_j$ by $\tau h$ is a separate intervention. Check sensitivity at $\tau=0.03$ and $0.3$ before claiming a floor-insensitive advantage.

The earlier inverse-readout exponent family remains

$$
P_j^{(p)}=
\left(\frac{\alpha_j}{\sqrt{c_j^2+\tau^2\alpha_j^2}}\right)^p,
\qquad 0\le p\le2.
$$

This $p$ changes an **evolving** inverse-readout rule; it is distinct from squaring a **fixed** learning-rate factor. At the envelope initialization $|c_j|=\alpha_j$, it equals $(1+\tau^2)^{-p/2}$, nearly one. In contrast, the unweighted soft-sign factor is $1/(\alpha_j\sqrt{1+\tau^2})$, and the shared-mean factor is $1/\operatorname{mean}(\alpha_j)$. Varying $p$ alone therefore does not initially remove the small physical readout scale.

### Separate time dependence from a larger constant rate

After selecting the fixed-rate baseline, tune shared-mean and local rules independently with equal search effort. Include the constant control $P_j\equiv P_{j,0}$: for shared mean it is already covered by ordinary slope LR tuning; for local rules it holds their initial allocation fixed. This distinguishes the benefit of a large initial multiplier from the benefit of following evolving coefficients.

Under comparable ordinary $c_j,\alpha_j=O(h)$, the unweighted soft-sign factor is $O(1/h)$. Shared mean has that order only if the whole-neuron mean is $O(h)$; the corrected halos can change it. Envelope-weighted factors are $O(1)$ in this regime. Thus an evolving rule may add another width-dependent gain to the fixed prescription. Measure $\overline{|c|}/h$ and core/halo contributions, and test any compensating rate law separately rather than silently cancelling the gain.

For GD, positive multipliers give a non-ascending slope direction to first order:

$$
\sum_j\partial_{\gamma_j}L\,\Delta\gamma_j
=-\eta_\gamma B\sum_jP_j(c_jS_j)^2\le0.
$$

This does not guarantee a safe finite step or increasing $|\gamma|$. Momentum-dependent Adam directions have no corresponding general sign guarantee. More motion is useful only when it improves executed accuracy or the acquired dictionary.

### Compare both placements when the multiplier evolves

Write $\mathcal A_\epsilon[g]_n$ for Adam's normalized moment ratio computed from the supplied gradient history. With zero initial moments, a fixed positive coordinatewise multiplier obeys

$$
\mathcal A_\epsilon[P g]_n=\mathcal A_{\epsilon/P}[g]_n.
$$

It cancels exactly at zero epsilon wherever the ratio is defined. At nonzero epsilon, supplying $P\epsilon$ to the scaled-input optimizer reproduces ordinary Adam with epsilon $\epsilon$. Keeping numerical epsilon unchanged instead tests a different threshold; its effect can matter for small gradients. This is why the fixed-factor study does not require another pre-Adam training sweep.

For an evolving shared-mean or soft-sign multiplier, compare

$$
\Delta\gamma_{j,n}^{\rm pre}
=-\eta_\gamma B\,\mathcal A_\epsilon[P_jg^\gamma_j]_n,
\qquad
\Delta\gamma_{j,n}^{\rm post}
=-\eta_\gamma B P_{j,n}\,\mathcal A_\epsilon[g^\gamma_j]_n.
$$

The pre-moment arm feeds each gradient into the moments with that update's $P_{j,n}$; the post-moment arm accumulates ordinary gradients and scales the proposed update by the current $P_{j,n}$. Both retain the same fixed $A_j,B$, initialization, floor, and numerical optimizer epsilon. Each has its own trajectory and moment history: post-scaling also changes later moments indirectly through changed parameters. Give both placements equal-effort rate tuning and compare them with tuned constant rates. Differences can reflect moment history and epsilon effects, not just greater motion.

An exact gradient-side hard sign is well defined with $\operatorname{sign}(0)=0$, whereas a post-update $1/|c_j|$ is singular. For a paired hard-sign-like comparison, use $1/\max(|c_j|,\tau\alpha_j)$ on both sides and label it a clipped inverse. Keep exact gradient-side hard sign separate.

Norm-matching a sign-modified direction restores the original common update magnitude under GD and answers a different question about allocation. It remains an optional diagnostic, not a primary amplitude intervention; matching input norms also does not match Adam update norms.

## 5. Existing evidence and what it actually tested

### Construction-scaled training improved the original baseline

The original from-scratch comparison used the unit-RMS sine target and identical reference-envelope physical starts within each paired seed. It had $N=512$ intervals, **$W=559$ total neurons**, and $h=1/256$. The following table translates its coordinate prescriptions into physical update factors; it does not relabel them as the new controlled-epsilon experiment.

**Executed training MSE averaged over updates 300k–320k. The scalar rate was shared between parameter groups within each historical prescription. Bias factors were $1$ for physical runs, $\alpha_b$ for scaled GD, and $\sqrt{\alpha_b}$ for scaled Adam.**

| Optimizer | Neuron/slope factors | Scalar rate | Seed 0 | Seed 1 |
|---|---|---:|---:|---:|
| GD | $1,1$ | $0.01$ | $1.2341\times10^{-1}$ | $6.5900\times10^{-2}$ |
| GD | $\alpha_j,h^{-2}$ | $0.01$ | $2.1371\times10^{-5}$ | $6.4456\times10^{-6}$ |
| Adam | $1,1$ | $0.001$ | $9.7046\times10^{-4}$ | $1.7018\times10^{-4}$ |
| Adam | $\sqrt{\alpha_j},h^{-1}$ | $0.001$ | $4.4962\times10^{-6}$ | $1.2274\times10^{-6}$ |

Scaled Adam's physical epsilons were $10^{-8}/\sqrt{\alpha_j}$ for readouts, including bias with its allowance, and $h10^{-8}$ for slopes. Physical-coordinate Adam used $10^{-8}$. These are matched numerical-rate observations on one target and two seeds, not equally extensive searches over effective rates. They support investigating LR preconditioning; they do not establish that the displayed GD factors are optimal or that Adam should inherit them. The [evidence report](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/scale_learning_consolidation.md) and [figure provenance](drafts/latex/fixed_center_note_assets/fixed_center_history_provenance.json) identify the runs and aggregation.

### Uniform-$h$ scaling was a successful alternative

The [focused campaign](../experiments/expD06_fixed_center_scales/focused.py) compared Adam with readout factors $\sqrt h$ and $\sqrt{\alpha_j}$, both with slope factor $h^{-1}$. It crossed four physical initializations, three rate pairs, and seeds 2–3: 48 primary runs, plus 16 physical-epsilon controls and 24 raw-coordinate controls. All 88 traces were verified through 320k updates. These were from-scratch runs on the same sine at $N=512$, $W=559$, with 8,193 training samples.

The four starts were Gaussian physical readouts; Gaussian coefficients mapped by $\sqrt h$; Gaussian coefficients mapped by the reference square roots; and signed reference-envelope readouts. Each matched pair received exactly the same physical start within its family and seed. A uniform-$h$ **training factor** did not mean initializing all $|c_j|$ at $h$.

The comparison matched ordinary-neuron physical Adam rates. Bias used that same ordinary readout rate in both arms, with physical epsilon $10^{-8}$. Primary runs also matched ordinary readout epsilon, equal to $10^{-8}/\sqrt h$; corrected-halo epsilons could differ. Both used slope epsilon $h10^{-8}$. Thus their difference included halo rate allocation and halo epsilon, not an ordinary-neuron rate mismatch. This bias policy differs from the preceding table.

**All six primary reference-envelope pairs. Values are executed training MSE over the final 20k window. Rates below are physical update prefactors on ordinary readouts and slopes, not coordinate rates.**

| Ordinary readout rate | Slope rate | Seed | Uniform-$h$ | Reference allowances |
|---:|---:|---:|---:|---:|
| $6.25\times10^{-6}$ | $0.256$ | 2 | $2.2953\times10^{-5}$ | $7.8042\times10^{-5}$ |
| $6.25\times10^{-6}$ | $0.256$ | 3 | $7.9704\times10^{-5}$ | $1.8455\times10^{-4}$ |
| $6.25\times10^{-5}$ | $0.256$ | 2 | $5.2412\times10^{-7}$ | $5.3664\times10^{-7}$ |
| $6.25\times10^{-5}$ | $0.256$ | 3 | $4.2753\times10^{-6}$ | $3.1818\times10^{-6}$ |
| $6.25\times10^{-5}$ | $2.56$ | 2 | $3.8456\times10^{-7}$ | $4.8019\times10^{-7}$ |
| $6.25\times10^{-5}$ | $2.56$ | 3 | $3.8429\times10^{-7}$ | $4.7154\times10^{-7}$ |

Uniform-$h$ had lower window MSE in 18 of 24 primary pairs across the four initializations, including five of these six envelope pairs. It also had lower MSE in all eight paired controls that set every physical epsilon to $10^{-8}$. These observations cover one width and target at three rate pairs. They support retaining the simpler uniform prescription without establishing a universal winner after independent tuning.

The [compact evidence record](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/fixed_center_note_evidence/uniform_h_comparison.json) retains all 32 map pairs, original rate labels, matching checks, source hash, and field conversions. Its `window_rms_320000` is the square root of mean MSE over the complete window; the table squares it. It does not use endpoint validation error or the square of mean per-update RMS. The physical rate conversion here is $\eta_{c,{\rm phys}}=\eta_a\sqrt h$ and $\eta_{\gamma,{\rm phys}}=\eta_\lambda/h$. These experiments did not test the proposed evolving LR rules.

### An earlier Adam comparison already used $\alpha_j$ factors

The separate [parameter-scale study](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/parameter_scale_results.md) compared Adam readout factors $\sqrt{\alpha_j}$ and $\alpha_j$, both with slope factor $h^{-1}$ and matched physical epsilons. It used the same physical start within each pair, but that start came from Gaussian coefficients multiplied by $\sqrt{\alpha_j}$, not the signed-envelope initialization specified here. Its resolutions $N=512,1024$ corresponded to total widths 559 and 1089, with seeds 0–1; the larger width is verified from the saved readout count, correcting the source report's 1091 label.

After 2.3 million updates, $\alpha_j$ scaling had lower median per-update MSE in all four Adam pairs, but final-20k mean MSE worsened at width 559 and improved at width 1089 because of intermittent excursions. The selected shared scalar rates were $0.001$ for square-root scaling and $0.003$ for allowance scaling, so their slope rates also differed by three. Bias factors changed from $\sqrt{\alpha_b}$ to $\alpha_b$ as well. The study therefore supplies mixed evidence for a related intervention, not a clean answer about the neuron readout factor under independently tuned group rates and common bias control. The proposed comparison isolates those choices and scores the complete mean-error window.

## 6. Common protocol and measurements

**Geometry.** Set total power-of-two width first and solve $W=N+1+2\lceil\sqrt N\rceil$. At $W=512$, $(N,R)=(467,22)$ and $h=2/467$: 468 core neurons plus 44 halos. At widths 256 and 1024, use $(225,15)$ and $(961,31)$. Start with $f(x)=\sqrt2\sin(2\pi x)$ and $M=16N+1$ endpoint-inclusive uniform training samples. A separate 32,768-point midpoint grid measures between-sample error. This is a resolved single-target optimization study, not evidence for an entire function class.

**Identical physical initialization.** Using NumPy's `default_rng(seed)`, draw a $(2,W)$ standard-normal array with rows $z,\xi$, and set

$$
\widetilde\gamma_j=\frac53\sqrt{\frac2{W+1}}z_j,\qquad
\gamma_{j,0}=|\widetilde\gamma_j|,\qquad
c_{j,0}=\alpha_j\operatorname{sign}(\xi_j)\operatorname{sign}(z_j),\qquad b_0=0.
$$

Resample exact zero random draws. Initial slope-sign folding preserves the signed-draw function by tanh's odd symmetry. Subsequently slopes can cross zero; use no repeated sign folding, projection, or positivity constraint. Every paired method receives the same physical arrays and zero moments. Changing $A_j$ to $h$ does not change initialization to $c_j=\pm h$. No primary run begins at a trained continuation checkpoint.

At $W=512$, the reference initialization has core readout RMS $0.0095984$, combined halo RMS $0.339410$, and whole-neuron RMS $0.0999207$. The [geometry record](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/geometry.csv) gives the corresponding centers and allowances. Report core, uncorrected halo, corrected halo, and bias separately when their scales matter.

**Optimizer and horizon.** Full-batch FP64 and simultaneous updates on the half-MSE above. GD has no momentum. Adam uses $(\beta_1,\beta_2)=(0.9,0.999)$, bias correction, and the common physical epsilon from Section 2. Use constant rate coefficients for 320,000 updates; an evolving $P$ is part of its declared rule. Use no weight decay, clipping, moment resets, schedules, or live least-squares readout replacement.

**Selection.** Use seeds 0–1 to select rates by arithmetic mean post-update training MSE over updates 300,001–320,000 and both seeds. Retain complete trajectories and failed candidates with failure ages. A nonfinite trajectory is ineligible; a boundary minimum requires either a disclosed limited search or balanced expansion. Do not select using an early loss dip, best checkpoint, readout refit, or midpoint-grid error. Fix settings for confirmation seeds 2–4. These seeds assess initialization variability on the same target, not target generalization. The extra sample grid evaluates between-sample accuracy without selecting the winner.

**Measurements.** Plot executed MSE versus updates using fixed 1,000-update arithmetic means; retain per-update scalar MSE for the exact final-window score. Retain 200-update summaries of other diagnostics and sparse parameter/moment checkpoints at initialization, 1k, 10k, and every 20k. Record physical rates, $P$, mean absolute readout, $|c_j|/\alpha_j$, readout and slope RMS, $|\lambda_j|$ distributions, and sign crossings. Measure actual RMS steps in $c_j/\alpha_j$ and $\lambda_j$, accumulated path $\sum_n\|\Delta\lambda_n\|_2/\sqrt W$, and net displacement. Accumulate path every update; sparse checkpoints cannot reconstruct it. For Adam, record input-gradient norms, proposed-direction norms, applied-step norms, and the fraction with $\sqrt{\widehat v^{(2)}}\le\epsilon$ in each parameter group.

**Useful features.** On detached checkpoints, form $\Phi_{a0}=1$ and $\Phi_{aj}=\tanh(\gamma_j(x_a-t_j))$. Refit the readout through the same reference matrix $\Phi D_{\rm ref}/\sqrt M$ in every arm, with relative singular-value cutoff $10^{-12}$ and sensitivity checks at $10^{-10},10^{-14}$. Report sample and midpoint-grid errors, retained rank, and coefficient norms. These are numerically retained approximation diagnostics; refits never enter training. Keeping the diagnostic metric fixed avoids confounding acquired geometry with each method's LR choice.

When refit errors are similarly small, use the target-weighted spectrum of $K=(\Phi D_{\rm ref})(\Phi D_{\rm ref})^\top/M$ for a common frozen-readout GD diagnostic at $\eta=1/(2\mu_{\max})$. This compares accessibility under one fixed metric. It does not forecast joint optimization or Adam. An additional forecast using each method's actual readout LR weights is a separate question.

**Interpretation.** Lower executed error supports an optimization benefit in this setting. Better refit quality or frozen-readout accessibility additionally supports useful feature acquisition. More slope motion without these improvements does not. If independently tuned constant rates match evolving rules, the data support rate selection rather than an additional adaptive mechanism. A uniform power's success at one width supports a rate choice; matched-start transfer across widths tests its scaling law.

## Appendix A. Reference geometry and allowances

Let $R=\lceil\sqrt N\rceil$, $h=2/N$, and $t_k=-1+kh$ for $k=-R,\ldots,N+R$. Fix $\lambda_{\rm ref}=\delta_{\rm ref}=1/4$. The pole distance $d_{\rm pole}=\pi h/(2\lambda_{\rm ref})$ must be below $\delta_{\rm ref}$. Start every neuron allowance at

$$
\alpha_{\rm ordinary}=\frac{h}{2(\delta_{\rm ref}-d_{\rm pole})}.
$$

For boundary corrections, set $m=\lfloor(R+1)/2\rfloor$ and

$$
\zeta=e^{-2\lambda_{\rm ref}},\qquad B_0=1,\qquad
B_k=\prod_{\ell=1}^{k}(1-\zeta^\ell),\qquad
C_{\rm ref}=\frac{\pi}{2\lambda_{\rm ref}}+\frac{4\log2}{\pi},
$$

$$
L_{i,m}=\frac{\zeta^{[i(i+1)-1]/2}}{B_{i-1}B_{m-i}}
\prod_{\substack{1\le j\le m\\j\ne i}}(1+\zeta^{j-1/2}).
$$

For $i=1,\ldots,m$, add $hC_{\rm ref}L_{i,m}/(2\delta_{\rm ref})$ at slots $k=-R+i-1$ and $k=N+R-i+1$. These are corrected halos. Set $\alpha_b=1+\sum_j\alpha_j$ and $D_{\rm ref}=\operatorname{diag}(\sqrt{\alpha_b},\sqrt{\alpha_1},\ldots,\sqrt{\alpha_W})$ for the common detached diagnostic.

Allowances are fixed reference scales, not constraints on learned coefficients and not recomputed from evolving slopes. The unit-RMS sine need not have unit bound on this complex reference neighborhood; these allowances are a training prescription, not a theorem bounding its learned readouts. The formulas agree with [the geometry implementation](../experiments/expD06_fixed_center_scales/core.py).

## Appendix B. Relation to reparameterization

For a fixed positive diagonal coordinate scale $\theta=su$, GD in $u$ gives the physical update $-\eta s^2\nabla_\theta L$. Ordinary Adam in $u$ gives

$$
\Delta\theta
=-\eta s\frac{\widehat m_\theta}{\sqrt{\widehat v^{(2)}_\theta}+\epsilon_u/s},
$$

where physical-gradient moments are evaluated along that same trajectory. The chain rule gives $g_u=sg_\theta$, hence $m_u=sm_\theta$ and $v^{(2)}_u=s^2v^{(2)}_\theta$, proving the identity. It assumes zero or consistently transformed moments and no clipping or weight decay. It is not an invariance under arbitrary rotations.

Thus $c_j=\sqrt{\alpha_j}a_j$, $\gamma_j=\lambda_j/h$ historically induced $\alpha_j,h^{-2}$ under GD and $\sqrt{\alpha_j},h^{-1}$ under Adam, with the stated epsilon conversion. There is no requirement that our explicit Adam LR factors equal the latter pair. Choosing $\alpha_j,h^{-2}$ after Adam is permitted; with suitably matched epsilon it can also be represented by a different diagonal coordinate map. That identity does not establish its training performance.

The revised primary experiment keeps physical epsilon fixed across LR choices, so it is intentionally not an exact reproduction of every historical coordinate optimizer. A readout-dependent multiplier is also not generally a changing coordinate system: differentiating a map $\gamma=s(c)u$ adds $u s'(c)\partial_\gamma L$ to the readout gradient. Our explicit preconditioner leaves readout gradients ordinary.

## Appendix C. Verification and implementation boundary

The [LR formulation checks](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/fixed_center_note_evidence/lr_preconditioning_checks.json) verify the physical gradient by finite differences, equality of uniform-factor and direct two-rate updates including bias, matching of every transfer law at $W=512$, and the six historical physical-rate conversions. They also verify the qualitative summary of the earlier Adam $\alpha$ comparison against its compact source data. At the first width, the largest halo-to-core readout-rate ratio is about 10.87 with $\sqrt\alpha$ and 118.23 with $\alpha$ after matching ordinary-neuron rates. This is a computed property of the fixed factors, not a measured training response.

The existing [FP64 algebra checks](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/fixed_center_note_evidence/adam_scaling_identities.json) confirm fixed-scale GD/Adam coordinate identities and 80-step coupled-quadratic agreement below $10^{-15}$ at matched epsilon. They also check changing gradient scales and the extra chain-rule term. These are formula checks, not a verified implementation of the revised network study.

Before launching, verify the physical updates directly: gradients against differentiation and finite differences; fixed centers and paired initial outputs; $\Delta c=-\eta_cAv^c$, $\Delta\gamma=-\eta_\gamma BPv^\gamma$ including halos, signs, zero readouts, bias, and nonzero epsilon; ordinary Adam moment inputs in every post-update arm; uniform-rate duplicates including bias; matched-start width laws; and the soft-sign/exponent limits. Verify that refits cannot change live parameters or optimizer state and that scoring uses the full declared window. Inspect representative sampling sensitivity before interpreting high-precision differences.

The earlier [physical runner](../experiments/expD06_fixed_center_scales/physical_study.py), [run matrix](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/run_matrix.csv), and [validation record](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/validation_suite.json) implement a superseded ordinary/sign proposal. They are not the code, absolute-rate matrix, or measured execution budget for this specification. This rewrite does not launch training or retrofit those artifacts.

Reference definitions come from [the original scale note](correcting_scales.md). Historical sign formulas are recorded in Git commit `a55118512aee863f64fa28a9b15f6b023814205a`, file `experiments/expD06_fixed_center_scales/sign_ablation.py`; its discarded continuation outcomes and norm-calibrated rates are not evidence for the present study. The next implementation should use this note's physical LR rules and record a costed, deduplicated matrix before execution.
