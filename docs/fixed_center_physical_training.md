# Fixed-center training: construction scales and readout-dependent slope updates

**Question.** Can we improve the trained function by supplying the readout and slope update scales suggested by the construction, then removing the remaining dependence of slope motion on small readout amplitudes? These are two different interventions. Construction scaling changes the relative responsiveness of parameter groups. Normalizing the readout factor in slope updates changes their amplitude and allocation across neurons. Existing fixed-center experiments support the first intervention; whether the second adds useful geometry acquisition beyond rate tuning remains open.

**Status — October 2, 2026.** This note derives the revised methods and the comparisons needed to interpret them. The model has general width $W$; **$W=512$ is the first experimental width**. The revised normalization study has not been run. The earlier physical-coordinate runner and its absolute-rate matrix do not implement this prescription; their verification does not establish that the revised methods are implemented correctly.

**Notation.** All coefficient normalizations below use physical neuron readouts, excluding the output bias.

| Symbol | Meaning |
|---|---|
| $c_j,b$; $\mathbf c=(b,c_1,\ldots,c_W)$ | Physical neuron readouts and output bias |
| $t_j,\gamma_j$ | Fixed center and trainable signed physical slope |
| $W,N,h$ | Total neurons, core intervals, and center spacing $h=2/N$ |
| $\lambda_j=h\gamma_j$ | Signed bandwidth, also the slope training coordinate |
| $\alpha_j$ | Fixed construction reference allowance; kept distinct from the choice of training metric |
| $d_j$ | Readout coordinate scale: $\sqrt{\alpha_j}$ for the reference metric or $\sqrt h$ for the uniform neuron metric |
| $D,\mathbf a=D^{-1}\mathbf c$ | Diagonal readout scale matrix and trained readout coordinates; both include bias |
| $\eta_a,\eta_\lambda$ | Learning rates in the trained coordinates |
| $r_a,S_j$ | Output residual at sample $a$ and slope-gradient signal after removing $c_j$ |
| $\overline{\lvert c\rvert}$ | Mean absolute physical readout over all $W$ neurons, including halos |
| $P_j$ | State-dependent multiplier on a slope gradient or proposed Adam update |
| $\tau,p$ | Soft-sign regularization relative to $\alpha_j$, and preconditioner exponent |

## 1. Two mechanisms to separate

Consider a fixed-center tanh network on $[-1,1]$,

$$
q(x)=b+\sum_{j=1}^{W}c_j\tanh\!\bigl(\gamma_j(x-t_j)\bigr),
\qquad
L=\frac1{2M}\sum_{a=1}^{M}r_a^2,
\qquad r_a=q(x_a)-f(x_a).
$$

All centers, including halo centers, remain fixed. If the implementation stores a hidden bias, it must enforce $-\gamma_jt_j$ as the slope changes. The only trainable quantities are the readouts, output bias, and individual signed slopes.

**Hypothesis 1: supplying parameter-group scales helps acquisition.** In the construction, ordinary readouts have scale $O(h)$ while fixed relative bandwidth requires physical slopes of scale $O(1/h)$. Learning both in raw coordinates with one numerical rate gives no corresponding adjustment in responsiveness. The construction motivates training $\mathbf a=D^{-1}\mathbf c$ and $\lambda=h\gamma$ instead. This supplies a fixed metric; it does not determine the optimal scalar rates. The relevant comparison is improved executed error and acquired geometry from an identical physical initialization.

**Hypothesis 2: removing readout-amplitude suppression improves useful acquisition.** The gradient in $\lambda_j$ still contains the physical coefficient $c_j$. A small coefficient can limit that neuron's slope response even after accounting for the spacing $h$. Dividing by a shared readout magnitude tests removal of a common amplitude while preserving relative gradient components. Soft or hard sign additionally changes the allocation of updates across neurons. These interventions must improve on a rate-tuned construction-scaled baseline to establish an additional optimization benefit.

Small coefficients are only one possible limitation. The residual-dependent signal can itself be small or favor decreasing a slope. Removing the coefficient amplitude neither creates a useful signal nor guarantees larger slopes, better features, or smaller finite-step loss.

### Existing evidence motivates the scaled baseline

The earlier from-scratch fixed-center comparison used the same unit-RMS sine target and reference-envelope initialization in each paired seed. It used $N=512$ intervals, hence **$W=559$ total neurons**, rather than the new total-width budget of 512.

**Training MSE averaged over the 300k–320k update window. Rates are shared between readout and slope within each method's own coordinates.**

| Optimizer and coordinates | Shared rate | Seed 0 | Seed 1 |
|---|---:|---:|---:|
| GD, physical $\mathbf c,\gamma$ | $0.01$ | $1.2341\times10^{-1}$ | $6.5900\times10^{-2}$ |
| GD, scaled $\mathbf a,\lambda$ | $0.01$ | $2.1371\times10^{-5}$ | $6.4456\times10^{-6}$ |
| Adam, physical $\mathbf c,\gamma$ | $0.001$ | $9.7046\times10^{-4}$ | $1.7018\times10^{-4}$ |
| Adam, scaled $\mathbf a,\lambda$ | $0.001$ | $4.4962\times10^{-6}$ | $1.2274\times10^{-6}$ |

These observations support using the scaled prescription as the next baseline. They are matched numerical-rate comparisons, not equally extensive best-rate searches, and cover one target and two seeds. They do not establish a benefit from any coefficient-normalization rule below. The [evidence report](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/scale_learning_consolidation.md) and [figure provenance](drafts/latex/fixed_center_note_assets/fixed_center_history_provenance.json) identify the runs and aggregation. Reproducing their exact width or curves is not a prerequisite for the new comparison.

### The uniform-$h$ metric has already been tested

The reference allowances are one way to supply the scale, not the only one. The simpler neuron map is

$$
c_j=\sqrt h\,a_j,\qquad \gamma_j=\lambda_j/h.
$$

This sets the neuron metric coefficient to $h$, independently of location, including halos. It does **not** require initializing $|c_j|=h$: the training metric and the physical initialization are separate choices. In the proposed comparison, retain the same reference-envelope physical start in both maps. Likewise, retain the same soft-sign floor $\tau\alpha_j$ while comparing metrics; replacing that floor by $\tau h$ is another intervention.

The earlier [focused campaign](../experiments/expD06_fixed_center_scales/focused.py) crossed the uniform and reference maps with four physical readout initializations, three rate pairs, and seeds 2–3: 48 primary Adam runs. It also included 16 physical-epsilon controls and 24 raw-coordinate controls. All 88 scalar traces were verified through 320k updates. These are from-scratch fixed-center runs on the unit-RMS sine at $N=512$, $W=559$, using 8,193 training samples.

The four starts were Gaussian physical readouts; Gaussian $a$ mapped by $\sqrt h$; Gaussian $a$ mapped by $D_{\rm ref}$; and signed reference-envelope readouts. Each map pair received the same physical start within a family and seed. The rates were matched in **ordinary-neuron physical Adam units**: if the uniform map used $\eta_a$, the reference map used $\eta_a\sqrt{h/\alpha_{\rm ordinary}}$, leaving $\eta_\lambda$ unchanged. Both maps used the same separately controlled physical bias rate $\eta_a\sqrt h$ and physical bias epsilon $10^{-8}$. Primary runs also matched ordinary physical readout epsilon; corrected-halo step factors and epsilons could differ. This bias policy differs from the preceding shared-rate comparison, so its absolute errors should not be pooled with that table as a single controlled ranking.

**Executed Adam MSE over the final 20k training window. All six primary pairs with reference-envelope initialization are shown; rates are labeled in uniform-map coordinates.**

| $(\eta_a,\eta_\lambda)$ | Seed | Uniform-$h$ metric | Reference metric |
|---|---:|---:|---:|
| $(10^{-4},10^{-3})$ | 2 | $2.2953\times10^{-5}$ | $7.8042\times10^{-5}$ |
| $(10^{-4},10^{-3})$ | 3 | $7.9704\times10^{-5}$ | $1.8455\times10^{-4}$ |
| $(10^{-3},10^{-3})$ | 2 | $5.2412\times10^{-7}$ | $5.3664\times10^{-7}$ |
| $(10^{-3},10^{-3})$ | 3 | $4.2753\times10^{-6}$ | $3.1818\times10^{-6}$ |
| $(10^{-3},10^{-2})$ | 2 | $3.8456\times10^{-7}$ | $4.8019\times10^{-7}$ |
| $(10^{-3},10^{-2})$ | 3 | $3.8429\times10^{-7}$ | $4.7154\times10^{-7}$ |

Uniform-$h$ has lower window MSE in 18 of the 24 primary pairs across all four initializations, including five of these six envelope pairs. It also has lower MSE in all eight paired physical-epsilon controls at the largest tested slope rate. The latter set every physical parameter epsilon to $10^{-8}$, including slopes, and should remain a separate comparison. These are descriptive results at three tested rate pairs on one width and target, not evidence that uniform-$h$ always wins. They show that the detailed envelope is not necessary for useful scale-aware training and motivate retaining the uniform metric as a serious baseline.

The [compact evidence record](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/fixed_center_note_evidence/uniform_h_comparison.json) retains all 32 map pairs, exact case keys, matching checks, source hash, and field conversions. The source `window_rms_320000` is the square root of mean MSE over the complete window; the table squares it. It does not use endpoint validation error or the square of mean per-update RMS. These experiments test fixed metrics, not the adaptive coefficient-normalization rules below.

## 2. From physical parameters to actual updates

Set

$$
\mathbf c=D\mathbf a,\qquad D=\operatorname{diag}(d_b,d_1,\ldots,d_W),
\qquad
\boldsymbol\gamma=\boldsymbol\lambda/h.
$$

The reference choice uses $d_j=\sqrt{\alpha_j}$ and the uniform choice uses $d_j=\sqrt h$ on all neurons. For the revised comparison, keep $d_b=\sqrt{\alpha_b}$ in both maps and the same bias learning-rate convention; do not copy a historical bias override into only one arm. The positive $\alpha_j$ are fixed reference allowances evaluated at $\lambda_{\rm ref}=1/4$. They supply the reference metric and physical initialization, but are neither constraints on learned coefficients nor target-specific coefficient values. Keep the maps' absolute scales: normalizing $D$ to unit mean changes the prescription. The geometry and allowance formulas are in Appendix A.

### GD: coordinate scales enter twice

The chain rule gives

$$
\nabla_{\mathbf a}L=D\nabla_{\mathbf c}L,
\qquad
\nabla_{\lambda}L=h^{-1}\nabla_{\gamma}L.
$$

Updating the trained coordinates and converting back therefore gives

$$
\boxed{
\Delta\mathbf c=-\eta_aD^2\nabla_{\mathbf c}L,
\qquad
\Delta\boldsymbol\gamma=-\eta_\lambda h^{-2}\nabla_{\gamma}L.}
$$

One factor comes from differentiating through the coordinate map; the second comes from converting the update back to physical parameters. For the reference map, $\sqrt{\alpha_j}$ and $1/h$ are coordinate scales, whereas the physical GD gradient multipliers are $\alpha_j$ and $1/h^2$. Backpropagating through $\mathbf c=D\mathbf a$ and $\gamma=\lambda/h$ already supplies both factors; multiplying the resulting updates again would double-apply the scaling.

For ordinary coefficients in the reference map, $\alpha_j=O(h)$; the uniform map sets $d_j^2=h$ exactly. Their physical neuron readout GD rates are therefore $O(\eta_a h)$, while the slope rate is $\eta_\lambda/h^2$. This is an update identity, not a prediction that either parameter moves by that amount: its gradient also matters.

### Adam: normalization removes one fixed scale, with an epsilon correction

For a gradient input $g_n$, define Adam's bias-corrected moments by

$$
m_n=\beta_1m_{n-1}+(1-\beta_1)g_n,\qquad
v_n=\beta_2v_{n-1}+(1-\beta_2)g_n^2,
\qquad
\widehat m_n=\frac{m_n}{1-\beta_1^n},\quad
\widehat v_n=\frac{v_n}{1-\beta_2^n}.
$$

For a fixed positive coordinate scale $s$, a gradient history multiplied by $s$ has moments multiplied by $s$ and $s^2$. Converting the Adam update to the physical parameter yields

$$
s\left[-\eta\frac{s\widehat m}{s\sqrt{\widehat v}+\epsilon}\right]
=-\eta s\frac{\widehat m}{\sqrt{\widehat v}+\epsilon/s}.
$$

In particular, using moments of physical gradients **along the same trajectory**,

$$
\boxed{
\Delta c_j=-\eta_a d_j
\frac{\widehat m_j^c}{\sqrt{\widehat v_j^c}+\epsilon_a/d_j},
\qquad
\Delta\gamma_j=-\frac{\eta_\lambda}{h}
\frac{\widehat m_j^\gamma}{\sqrt{\widehat v_j^\gamma}+h\epsilon_\lambda}.}
$$

The readout formula includes bias. These are exact coordinate-conversion identities for ordinary Adam; they do not identify the moments of a separately trained physical-coordinate run. For ordinary neurons the physical update prefactors are $O(\eta_a\sqrt h)$ and $\eta_\lambda/h$. Prefactors multiply normalized moments, not raw gradients. This explains why the same informal “readout $h$, slope $1/h$” rule cannot be applied identically to GD and Adam.

### Reparameterization, input scaling, and update scaling

A reparameterization is not merely a gradient multiplier before Adam: it also converts the computed update back to the physical parameter. For a physical scalar $\theta$, write $g=\partial_\theta L$ and let $\mathcal A_\epsilon[g]_n=\widehat m_n[g]/(\sqrt{\widehat v_n[g]}+\epsilon)$ denote the standard Adam moment ratio. The recurrence is the one in [Kingma and Ba, Algorithm 1](https://arxiv.org/pdf/1412.6980). The following identities are obtained directly from that recurrence. They apply coordinatewise to a fixed positive diagonal map, without weight decay or clipping, and with zero or consistently transformed initial moments.

**Three operations using a fixed $s>0$. Each row gives the induced physical update; epsilon is the value supplied to the optimizer in that row.**

| Operation | GD | Adam |
|---|---|---|
| Reparameterize $\theta=su$ and train $u$ | $-\eta s^2g$ | $-\eta s\mathcal A_{\epsilon/s}[g]$ |
| Train $\theta$, multiply its gradient by $s$ before the optimizer | $-\eta s g$ | $-\eta\mathcal A_{\epsilon/s}[g]$ |
| Train $\theta$, multiply the optimizer's proposed update by $s$ | $-\eta s g$ | $-\eta s\mathcal A_\epsilon[g]$ |

**Fixed diagonal equivalence.** Adam in $\theta=su$ with native rate $\eta$ and epsilon $\epsilon_u$ is exactly equivalent in real arithmetic to Adam on the physical gradients with physical rate $\eta s$ and physical epsilon $\epsilon_u/s$. The proof is that $g_u=sg$, $m_u=sm_\theta$, and $v_u=s^2v_\theta$ at every shared physical state. Substitution gives the first row; induction gives equal physical iterates. Nonzero saved moments must obey the same transformations. GD instead requires the physical multiplier $s^2$. This equivalence does not extend to arbitrary rotations or neighbor-difference coordinate maps, because Adam's second moment is elementwise.

Thus fixed diagonal reparameterization and correctly matched post-Adam learning rates are two implementations of the same prescription. They do not need a performance sweep against each other; a numerical equivalence check suffices. Using the same numerical epsilon in both implementations would change the prescription. Multiplying only the gradient before Adam is genuinely different: at zero epsilon, its fixed positive multiplier cancels wherever the moment ratio is defined. At nonzero epsilon it changes the threshold, rather than supplying the missing physical step factor $s$.

For our uniform map, $s_c=\sqrt h$ and $s_\gamma=1/h$. An equivalent physical-parameter Adam implementation therefore uses readout factors $\eta_a\sqrt h$, slope factor $\eta_\lambda/h$, and physical epsilons $\epsilon_a/\sqrt h$ and $h\epsilon_\lambda$. If the intended **physical Adam readout factor** is instead $\eta_a h$, choose post-update factor $h$, equivalently the different map $c=h u$ with a matched epsilon. Setting the metric coefficient to $h$ in $c=\sqrt h\,a$ does not produce that factor. Which magnitude performs better is an experimental question, distinct from where an algebraically equivalent fixed scale is implemented.

## 3. What coefficient normalization changes

Writing the argument of each feature in grid-relative units gives the exact factorization

$$
\boxed{\partial_{\lambda_j}L=c_jS_j},\qquad
S_j=\frac1M\sum_a r_a\frac{x_a-t_j}{h}
\operatorname{sech}^2\!\left(\lambda_j\frac{x_a-t_j}{h}\right).
$$

Compute $S_j$ directly, rather than dividing a computed gradient by $c_j$. This remains well defined at a zero readout. In physical coordinates, $\partial_{\gamma_j}L=h c_jS_j$.

Let $\psi_j(c)$ replace $c_j$ in the slope optimizer input, so the modified input is $\psi_j(c)S_j$. This changes the update rule, not the forward model or loss; do not differentiate through the normalization. The readout gradient remains ordinary. Use

$$
\overline{|c|}=\frac1W\sum_{j=1}^{W}|c_j|,
\qquad \tau=0.1.
$$

The mean includes all neurons, including halos, and excludes bias. It is the mean of physical $|c_j|$, not the mean of $|c_j|/\alpha_j$. The latter would be one at the prescribed initialization and would retain its common small physical amplitude.

**Slope-input rules and their different hypotheses. The third column holds $S_j$ fixed and examines comparable ordinary coefficients $c_j=O(h)$, $\alpha_j=O(h)$; it is not a scaling law for the entire evolving gradient.**

| Rule | Replacement coefficient $\psi_j(c)$ | Amplitude and interpretation |
|---|---|---|
| Ordinary | $c_j$ | Retains $O(h)$ coefficient amplitude |
| Shared mean | $c_j/\overline{\lvert c\rvert}$ | Removes a common amplitude; preserves every relative input component when the mean is positive |
| Soft sign | $c_j/\sqrt{c_j^2+\tau^2\alpha_j^2}$ | Order-one coefficient for $\lvert c_j\rvert$ comparable to $\alpha_j$; reduces local amplitude differences |
| Hard sign | $\operatorname{sign}(c_j)$ | Removes every nonzero coefficient magnitude |
| Envelope soft sign | $\alpha_j c_j/\sqrt{c_j^2+\tau^2\alpha_j^2}$ | Retains the reference amplitude and redistributes relative to it |
| Envelope hard sign | $\alpha_j\operatorname{sign}(c_j)$ | Retains the reference amplitude without dependence on nonzero $\lvert c_j\rvert$ |

Shared-mean normalization is exactly a state-dependent scalar slope rate for GD: it does not rotate the current gradient. A larger constant slope rate can imitate it while the mean stays nearly constant, but cannot generally reproduce its evolution. Its benefit must therefore be compared with separately tuned ordinary rates. Individual normalization changes both overall amplitude and relative neuron weighting; comparing it with the shared mean helps separate those effects.

Soft sign approaches hard sign when $|c_j|\gg\tau\alpha_j$. Near zero,

$$
\frac{c_j}{\sqrt{c_j^2+\tau^2\alpha_j^2}}
\sim\frac{c_j}{\tau\alpha_j}.
$$

It still vanishes at zero. The floor prevents a singular inverse amplitude; it does not remove suppression arbitrarily close to zero. Hard sign uses $\operatorname{sign}(0)=0$ and is discontinuous when the coefficient changes sign. The choice $\tau=0.1$ is a reference regularization, not an optimum implied by the construction. A dependence on the floor is checked with $\tau=0.03$ and $0.3$ before interpreting a soft-sign advantage as insensitive to regularization.

If every readout is exactly zero, define the shared-mean slope input and corresponding post-moment update as zero for that update, and record the event. Otherwise use the actual positive mean without a gain cap. The readout update can make the next mean nonzero. Computing $c_j/\overline{|c|}$ directly avoids forming an unnecessary large intermediate inverse in the gradient-side rule.

### How the earlier exponent family fits

The envelope-relative family is

$$
P_j^{(p)}=
\left(\frac{\alpha_j}{\sqrt{c_j^2+\tau^2\alpha_j^2}}\right)^p,
\qquad \psi_j=P_j^{(p)}c_j,\qquad 0\le p\le2.
$$

Exponent $p=0$ gives ordinary training, $p=1$ gives envelope soft sign, and $p=2$ gives stronger inverse-amplitude weighting. Away from the floor,

$$
\psi_j\approx\alpha_j^p\operatorname{sign}(c_j)|c_j|^{1-p};
\qquad |c_j|\ll\tau\alpha_j\ \Longrightarrow\ \psi_j\sim\tau^{-p}c_j.
$$

All these rules retain the common physical amplitude if $c$ and $\alpha$ are scaled together. In particular, $p=1$ is **envelope soft sign**, not unweighted soft sign. The $p=2$ rule is an exploratory weighting, not an inverse-Hessian derivation for the coupled network. The slope Hessian includes feature correlations and residual-dependent terms, so cancelling a local power of $c_j$ is not generally a Newton step.

At the prescribed initialization, $|c_j|=\alpha_j$, so the distinction is concrete:

$$
P_j^{(p)}=(1+\tau^2)^{-p/2},\qquad
P_j^{\rm soft}=\frac1{\alpha_j\sqrt{1+\tau^2}},\qquad
P_j^{\rm mean}=\frac1{W^{-1}\sum_{k=1}^{W}\alpha_k}.
$$

With $\tau=0.1$, envelope soft sign initially multiplies the gradient by approximately $0.995$; unweighted soft sign multiplies it by approximately $0.995/\alpha_j$. Shared-mean normalization supplies one common gain while retaining the larger halo contributions. Thus varying the envelope-relative exponent alone does not test removal of the small physical readout scale at initialization.

### Why these can help, and why they need not

For GD, the rules have $c_j\psi_j(c)\ge0$. Their slope direction is therefore non-ascending to first order at the current state:

$$
\sum_j\partial_{\lambda_j}L\,\Delta\lambda_j
=-\eta_\lambda\sum_j c_j\psi_j(c)S_j^2\le0.
$$

This says nothing about the size of a safe finite step or whether $|\lambda_j|$ increases. The actual slope Jacobian still contains $c_j$; normalizing an optimizer input does not change the network's instantaneous output sensitivity. The experiment asks whether changed motion develops a more useful dictionary before readout adaptation changes the driving residual.

**Optional norm-matched diagnostic.** For $u_j=\operatorname{sign}(c_j)S_j$, compare $u\,\|cS\|_2/\|u\|_2$ with $cS$, setting the expression to zero when $\|u\|_2=0$. At one state and the same GD rate, this matches gradient norm while changing allocation. It restores the original common suppression and is therefore a diagnostic of direction, not a primary method for removing that suppression. Equal input norms also do not imply equal Adam update norms.

## 4. Adam requires two distinct placements

For nonzero $c_j$, write $P_j=\psi_j/c_j$. Soft sign has $P_j=(c_j^2+\tau^2\alpha_j^2)^{-1/2}$, shared mean has $P_j=1/\overline{|c|}$, and envelope soft sign multiplies the soft inverse by $\alpha_j$. These definitions have the stated extensions at zero. Let $g_{j,n}=c_{j,n}S_{j,n}$ be the ordinary $\lambda$ gradient before update $n$.

**Before moments:** feed $\widetilde g_{j,n}=P_{j,n}g_{j,n}$ into both Adam moments, and apply

$$
\Delta\lambda_{j,n}
=-\eta_\lambda\frac{\widehat m_j[\widetilde g]_n}
{\sqrt{\widehat v_j[\widetilde g]_n}+\epsilon_\lambda}.
$$

**After moments:** accumulate ordinary-gradient moments along this branch's own trajectory, then apply

$$
\Delta\lambda_{j,n}
=-\eta_\lambda P_{j,n}
\frac{\widehat m_j[g]_n}{\sqrt{\widehat v_j[g]_n}+\epsilon_\lambda}.
$$

Use current pre-update coefficients to evaluate $P$. Both branches optimize $\mathbf a,\lambda$, start with zero moments, and keep ordinary readout Adam. Convert their slope updates by $\Delta\gamma=\Delta\lambda/h$; do not apply another coordinate multiplier. Here brackets indicate the gradient history used in the moments, not a common saved history shared by different trained branches.

If $P_j$ were a fixed positive number through time, gradient-side scaling would cancel exactly at zero epsilon wherever the Adam ratio is defined. At nonzero epsilon it changes the effective threshold to $\epsilon_\lambda/P_j$. A time-varying $P_{j,n}$ cannot be pulled through the moments. Thus gradient-side normalization tests altered moment history and epsilon effects as well as evolving coefficients; update-side normalization directly changes applied motion. Even for shared-mean normalization, preservation of relative **input** components before Adam does not imply preservation of the processed update direction. Applying the shared scalar after moments does preserve that instantaneous direction.

**Hard-sign comparison at zeros.** Exact hard sign is well defined as a gradient-side input, but its post-moment inverse $1/|c_j|$ is singular. For a paired placement comparison, use the explicitly regularized inverse

$$
P_j=\frac1{\max(|c_j|,\tau\alpha_j)}
\quad\text{or}\quad
P_j=\frac{\alpha_j}{\max(|c_j|,\tau\alpha_j)}
$$

on both sides of the moments, labeling these **clipped inverse** and **envelope clipped inverse**. Their gradient-side coefficient is linear inside the floor and equals the corresponding sign coefficient outside it. Keep exact gradient-side hard sign as a distinct limiting control. At a zero current coefficient, a post-moment rule may move a slope because its moment remembers earlier gradients; the current exact hard-sign input is zero. These are different operations and must not share a misleading method label.

### What the distinction predicts before running anything

At Adam's first update from zero moments, a positive multiplier before the moments gives

$$
\Delta\lambda_{j,1}
=-\eta_\lambda\frac{P_{j,1}g_{j,1}}{|P_{j,1}g_{j,1}|+\epsilon_\lambda}.
$$

When epsilon is negligible, this is $-\eta_\lambda\operatorname{sign}(g_{j,1})$, independently of the positive multiplier. Adam already removes that initial input amplitude. Applying $P_{j,1}$ after the moments does multiply the step by $P_{j,1}$. Later, before-moment normalization can still change the trajectory through evolving gains, epsilon, and the history stored in both moments. This predicts which operation directly amplifies motion; it does not predict which achieves lower error.

A readout-dependent $P_j$ cannot simply be called a fixed reparameterization. Even a local map $\gamma_j=s_j(c_j)u_j$ changes the readout gradient by the chain rule:

$$
\left.\partial_{c_j}L\right|_u
=\left.\partial_{c_j}L\right|_\gamma
+u_j s_j'(c_j)\,\partial_{\gamma_j}L.
$$

For a scale depending on the population mean, analogous terms also couple different neurons. Updating a coordinate map over time additionally requires consistent parameter and moment transport. Those operations are not our proposed intervention, which deliberately leaves the readout gradient ordinary. Implement adaptive normalization explicitly in the update rule, with its before/after-moment placement declared.

### Recommended implementation and comparison

For the **fixed construction scales**, use physical parameters and explicit post-optimizer multipliers as the clearest implementation for this study: $d_j^2,h^{-2}$ for GD and $d_j,h^{-1}$ for Adam, with the derived physical epsilons. A reparameterized implementation is equally valid and should serve as an equivalence check. Keeping the physical parameters visible makes the intended readout/slope rates easier to inspect; it is not an additional algorithmic advantage. The training-coordinate formulas in this note remain the mathematical specification.

For **additional readout-dependent amplification**, prioritize shared-mean scaling after Adam as the direct test of whether greater geometry responsiveness helps, and retain the same rule before the moments as the companion experiment. Shared-mean scaling after moments preserves the current Adam slope direction while changing its size; local soft-sign factors can then test reallocation across neurons. Both placements remain primary comparisons. Inverse-readout multiplication after Adam may over-amplify already normalized steps when coefficients are small, so it needs its own dimensionless rate search and the stated regularization. A negative result is informative rather than a reason to silently cap the gain or change initialization.

Retain **both uniform-$h$ and reference metrics**. The uniform metric is the simpler starting comparator and has substantial existing support; the current data do not establish a universal winner after independent tuning. In particular, equivalent implementations of a fixed metric should not be counted as separate experimental methods, whereas changing $d_j$ from $\sqrt h$ to $h$, changing the coefficient-normalization rule, or moving that state-dependent rule across Adam's moments changes the method.

## 5. Learning-rate comparisons in the prescribed units

The primary search variables are the trained-coordinate rates $\eta_a$ and $\eta_\lambda$. Use numerical multipliers of these rates, with the fixed $D$ and $h$ factors already present, rather than a rectangle of unrelated physical $c$ and $\gamma$ rates. Ordinary construction-scaled training receives an independent search over both rates; normalization does not receive a better-tuned readout by default.

**Physical update factors implied by the prescription. $P_j$ may vary with neuron and time.**

| Method | Readout factor | Slope factor |
|---|---|---|
| GD | $\eta_a d_j^2$ times $\partial_{c_j}L$ | $\eta_\lambda h^{-2}P_j$ times $\partial_{\gamma_j}L$ |
| Ordinary Adam | $\eta_a d_j$ times the physical normalized moment | $\eta_\lambda/h$ times the physical normalized moment |
| Adam, normalization before moments | Same readout rule | $\eta_\lambda/h$ times a moment ratio built from modified inputs |
| Adam, normalization after moments | Same readout rule | $\eta_\lambda P_j/h$ times the ordinary physical normalized moment |

Here $d_j^2=\alpha_j$ for the reference metric and $d_j^2=h$ for the uniform neuron metric. The Adam physical epsilon terms are those derived in Section 2. In the before-moments row, the equivalent physical slope input is $P_j\partial_{\gamma_j}L$; its moments follow that modified history. There is no general extra $P_j$ outside this moment ratio. Exact hard-sign GD uses $\psi S$ directly rather than evaluating a singular $P$ at zero.

### Extra width dependence from normalization

For ordinary slots with $c_j$ comparable to $\alpha_j=O(h)$, soft and nonzero hard sign have $P_j=O(1/h)$. Shared-mean normalization has this behavior only when the **whole-neuron** mean is also of order $h$. Envelope-weighted rules and fixed exponents in the envelope-relative family instead have $P_j=O(1)$ in this regime. These statements concern explicit coefficient factors; $S_j$, residuals, and Adam histories can all change with width.

Consequently, at fixed native $\eta_\lambda$, amplitude removal can add another $1/h$ to the slope update of GD or update-side Adam. Gradient-side Adam can cancel a constant part of this gain. It would be incorrect to give every placement the same asserted width law.

The first width comparison transfers fixed native rates from $W_*=512$. For amplitude-removing GD and update-side Adam, a separate comparison uses

$$
\eta_\lambda(W)=\eta_\lambda(W_*)\frac{h(W)}{h(W_*)}.
$$

This offsets the additional explicit $1/h$ relative to the reference width under the stated coefficient scaling. It does not match instantaneous update norms or remove the intervention's strength at $W_*$. Label it separately from fixed-rate transfer. Do not apply it automatically to gradient-side Adam. Record $\overline{|c|}/h$ and core/halo contributions before attributing any shared-mean transfer behavior to this scaling argument.

The initialization also supplies $a_{j,0}=O(\sqrt h)$ on ordinary slots. A later readout-rate comparison may therefore test $\eta_a(W)=\eta_a(W_*)\sqrt{h(W)/h(W_*)}$ for Adam, whose normalized update need not shrink with $a_{j,0}$. Keep this separate from the slope-rate comparison: applying both at once would obscure which adjustment mattered. Neither law is a convergence theorem or a substitute for checking actual steps.

### Rate selection and evidence roles

Use two views of the comparison. Matched native rate pairs show what a rule changes at the same nominal rates; equal-effort independent tuning tests whether it adds benefit beyond adjusting ordinary rates. Tuning may select different numerical rates for different rules because their inputs differ in amplitude. Each rule and Adam placement must receive the same number of candidate pairs and full-horizon updates. Reuse identical configurations such as $p=0$ and the ordinary baseline rather than count them as different methods.

The next execution plan will specify and cost the numerical multiplier grid after the revised updates have been implemented and their initial physical steps inspected. There is no approved absolute-rate matrix in this note. Initial stability checks can bracket a search, but a small first step is not evidence of good long-horizon acquisition. Avoid calibrating the main rules by forcing their slope norms to agree: that would remove part of the effect under study.

For the initial sine study, use constant rates for 320,000 updates, with seeds 0–1 for rate selection. Rank complete trajectories by the arithmetic mean post-update training MSE over updates 300,001–320,000 and both seeds. Do not use a best checkpoint, a readout refit, or an early loss reduction to select the winner. A nonfinite trajectory makes that candidate ineligible; retain its failure and age. If minima lie on the explored boundary, report the limited search rather than claim an optimum. Freeze the chosen settings for independent initialization seeds 2–4. The initial matrix and any refinement must give methods equal search effort.

Training samples determine gradients and this optimization-based selection. A separate 32,768-point midpoint grid measures between-sample error without selecting rates or checkpoints. Confirmation seeds assess initialization sensitivity on the same target, not held-out target generalization. Width-transfer results retain selected multipliers; any width-specific retuning is a separate comparison.

## 6. From-scratch protocol and useful acquisition

**Geometry and data.** Choose the total power-of-two width first, including halos; solve $W=N+1+2\lceil\sqrt N\rceil$ for the core interval count. At $W=512$, $N=467$, $R=22$, and $h=2/467$: 468 core neurons plus 44 halo neurons. Subsequent comparisons at $W=256$ and $1024$ use $(N,R)=(225,15)$ and $(961,31)$. The construction and model remain width-general. Start with $f(x)=\sqrt2\sin(2\pi x)$, whose continuum RMS is one, and $M=16N+1$ endpoint-inclusive uniform training samples. This target isolates a resolved optimization problem; it does not represent an entire function class.

**Identical physical initialization.** With NumPy's `default_rng(seed)`, draw a $(2,W)$ standard-normal array whose rows are $z,\xi$, and set

$$
\widetilde\gamma_j=\frac53\sqrt{\frac2{W+1}}z_j,
\qquad
\gamma_{j,0}=|\widetilde\gamma_j|,
\qquad
c_{j,0}=\alpha_j\operatorname{sign}(\xi_j)\operatorname{sign}(z_j),
\qquad b_0=0.
$$

Then convert $\mathbf a_0=D^{-1}\mathbf c_0$ and $\lambda_0=h\gamma_0$. Do not draw new values in trained coordinates. Initial slope-sign folding preserves the function by tanh's odd symmetry; during training there is no positivity constraint, clipping of parameters, or repeated sign folding. Exact zero random draws are resampled. All paired methods at the same width and seed receive the same arrays and zero optimizer moments. No primary intervention begins from another method's trained checkpoint. Across widths the formula for physical slope initialization changes with $W$; a shared seed does not make networks at different widths identical.

The reference allowances give an initial core readout RMS of $0.0095984$ at $W=512$, but corrected halo readouts are larger: combined halo RMS is $0.339410$ and whole-neuron RMS is $0.0999207$. These are properties of the prescribed initialization, not new training results. The current [geometry record](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/geometry.csv) lists the same centers and neuron allowances; the bias allowance is specified in Appendix A. Report core, uncorrected halo, corrected halo, and bias separately where their scales matter.

**Optimizer contract.** Full-batch FP64, half-MSE, simultaneous readout and slope updates. GD has no momentum. Adam uses $(\beta_1,\beta_2)=(0.9,0.999)$, bias correction, and $\epsilon_a=\epsilon_\lambda=10^{-8}$ outside the square root in trained coordinates. Use no weight decay, schedules, gradient clipping, moment resets, or live least-squares readout replacement. These choices isolate the two update mechanisms; they are not assertions that constant rates are optimal for final precision.

### Measurements that distinguish motion from improvement

The primary evidence is executed output error versus updates, with the same final-window score for all methods and all confirmation seeds shown. Plot fixed 1,000-update arithmetic means of training MSE, retain the raw scalar history, and show midpoint-grid checkpoint errors separately. Evaluate checkpoints at initialization, 1k, 10k, and every 20k updates. A checkpoint dip and a sustained error reduction answer different questions.

Record $\overline{|c|}$, $|c_j|/\alpha_j$, readout RMS, physical slope RMS, and $|\lambda_j|$ distributions by core/halo group. Also record RMS applied updates in $\lambda$ and $c_j/\alpha_j$, readout sign crossings, accumulated bandwidth path $\sum_{k=1}^n\|\Delta\lambda_k\|_2/\sqrt W$, and net displacement $\|\lambda_n-\lambda_0\|_2/\sqrt W$. Accumulate path from every applied update; sparse snapshots cannot reconstruct it. Store 200-update scalar summaries and the stated sparse checkpoints, without per-update parameter arrays. For Adam, compare groupwise norms of the input gradient, proposed moment-normalized direction, and applied update, and record the fraction with $\sqrt{\widehat v}\le\epsilon$ in that branch's trained-coordinate moments. These distinguish stronger input signals from realized motion.

At selected checkpoints, freeze the learned dictionary on a detached copy. Let $\Phi$ contain its sampled features: $\Phi_{a0}=1$ for bias and $\Phi_{aj}=\tanh(\gamma_j(x_a-t_j))$ for neuron $j$. Fit the readout using the common reference matrix $\Phi D_{\rm ref}/\sqrt M$ with relative singular-value cutoff $10^{-12}$; inspect sensitivity at $10^{-10}$ and $10^{-14}$. Keep this diagnostic metric identical across training maps, since coordinate-dependent truncation would confound the geometry comparison. Report trained and midpoint-grid refit errors, retained rank, and coefficient norms. This measures the approximation quality retained by a fixed numerical solve. It is not exact best approximation over arbitrarily ill-conditioned directions, and its coefficients never enter the live optimizer.

When refit errors are already equally small, compare readout accessibility using the spectrum and target projections of $K=(\Phi D_{\rm ref})(\Phi D_{\rm ref})^\top/M$, whose largest eigenvalue is $\mu_{\max}$. A zero-readout GD forecast with $\eta=1/(2\mu_{\max})$ compares dictionaries at a common stable step-size convention and common reference metric. A forecast in each training map's own metric can be reported separately as optimizer-specific accessibility. Check sensitivity of near-zero modes and label these **frozen-readout diagnostics**, not predictions of joint GD or Adam. They distinguish the existence of a good readout fit from the speed of learning one.

**What the outcomes establish.**

| Observation after equal-effort tuning and seed confirmation | Interpretation |
|---|---|
| Lower executed error and better refit or frozen-readout accessibility | Supports useful acquisition beyond ordinary scaled training in the tested setting |
| Lower executed error without improved dictionary diagnostics | Shows a training benefit, but does not establish better geometry |
| More slope motion or larger bandwidth without accuracy/accessibility gains | Does not support the useful-acquisition hypothesis |
| Shared mean matches local normalization | A changing global slope rate may explain the benefit; local reallocation is not established as necessary |
| Tuned ordinary gradients match the interventions | No additional benefit demonstrated beyond rate tuning within this search and horizon |
| Before- and after-moment Adam differ | Placement matters; inspect moments, epsilon, and actual motion before assigning a coefficient-suppression mechanism |

## Appendix A. Reference geometry and readout scales

With $R=\lceil\sqrt N\rceil$, centers are $t_k=-1+kh$, $k=-R,\ldots,N+R$, and $h=2/N$. Core indices are $0,\ldots,N$. Use fixed reference bandwidth $\lambda_{\rm ref}=1/4$ and reference analytic radius $\delta_{\rm ref}=1/4$. The pole distance $d_{\rm pole}=\pi h/(2\lambda_{\rm ref})$ must be less than $\delta_{\rm ref}$. Start every neuron allowance at

$$
\alpha_{\rm ordinary}=\frac{h}{2(\delta_{\rm ref}-d_{\rm pole})}.
$$

For the boundary correction, define $m=\lfloor(R+1)/2\rfloor$ and

$$
\zeta=e^{-2\lambda_{\rm ref}},\qquad B_0=1,\quad
B_k=\prod_{\ell=1}^{k}(1-\zeta^\ell),\qquad
C_{\rm ref}=\frac{\pi}{2\lambda_{\rm ref}}+\frac{4\log2}{\pi},
$$

$$
L_{i,m}=\frac{\zeta^{[i(i+1)-1]/2}}{B_{i-1}B_{m-i}}
\prod_{\substack{1\le j\le m\\j\ne i}}(1+\zeta^{j-1/2}).
$$

For $i=1,\ldots,m$, add $hC_{\rm ref}L_{i,m}/(2\delta_{\rm ref})$ to the allowances at slots $k=-R+i-1$ and $k=N+R-i+1$. These are the corrected halos. Set $\alpha_b=1+\sum_j\alpha_j$, and let $D_{\rm ref}$ contain $\sqrt{\alpha_b}$ followed by every $\sqrt{\alpha_j}$.

These fixed allowances are inherited from the reference design, not recomputed from the target or from evolving slopes. In particular, the unit-RMS sine need not have unit bound on the reference complex neighborhood; the allowances are a training prescription rather than a theorem that bounds this target's learned coefficients. The exact formulas agree with [the geometry implementation](../experiments/expD06_fixed_center_scales/core.py).

## Appendix B. Verification and implementation boundary

The [FP64 formula checks](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/fixed_center_note_evidence/adam_scaling_identities.json) confirm the fixed-scale GD and Adam identities on gradient histories and 80-step coupled-quadratic trajectories, with maximum physical-iterate discrepancies below $10^{-15}$ at matched epsilon. They also check the extra chain-rule term for a readout-dependent map and demonstrate the effects of unmatched epsilon and time-varying input scaling. These are algebra checks, not implementation verification or evidence of improved network training.

The following checks are needed when implementing the revised study:

1. Verify $\mathbf c=D\mathbf a$, $\gamma=\lambda/h$, fixed centers, and identical initial predictions across all paired methods. Check the total width before forming halos.
2. Verify $\partial_\lambda L=cS$ against differentiation and finite differences, and verify the induced physical GD and Adam identities, including bias, halos, signed slopes, and nonzero epsilon. Multi-step checks must include the moments, both fixed metric choices, and the equivalence between reparameterization and explicit physical updates at matched epsilon. A gradient-only multiplier should reproduce neither the GD $s^2$ factor nor Adam's extra physical $s$ factor.
3. Check shared-mean preservation of input direction, the soft-sign limits, the exponent-family equivalences, and zero-readout definitions. Under a common scaling of $c$ and $\alpha$, amplitude-removing rules should have degree zero and envelope-weighted rules degree one while $S$ is held fixed.
4. Check Adam's constant-positive-input-rescaling cancellation at zero epsilon and its failure for changing rescalings. Verify that post-moment normalization actually multiplies the proposed update and leaves that branch's moment input ordinary. The paired clipped-inverse placements must use the same floor.
5. Verify that detached refits cannot change live parameters or moments, that each run begins at update zero, and that selection uses complete scalar histories. Confirm between-sample error and inspect sampling sensitivity on representative cases before interpreting high-precision differences.

The existing [physical runner](../experiments/expD06_fixed_center_scales/physical_study.py), [run matrix](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/run_matrix.csv), and [validation record](../results/checkpoint_D_optimizers/expD06_fixed_center_scales/physical_study/validation_suite.json) concern the superseded uniform physical-coordinate ordinary/sign proposal. They are historical preparation artifacts, **not the implementation or launch configuration for this note**. Its absolute-rate grid, run counts, and cost scenarios are superseded. This rewrite does not retrofit that runner or launch paid training.

The mathematical definitions use the construction prescription in [the original scale note](correcting_scales.md) and the soft/sign formulas recorded in Git commit `a55118512aee863f64fa28a9b15f6b023814205a`, file `experiments/expD06_fixed_center_scales/sign_ablation.py`. Those formulas identify methods only; the discarded campaign's outcomes, continuation states, and norm-calibrated rates are not evidence for this new study. Shared-mean normalization and the paired Adam placements are proposed comparisons here. Exact launch settings, numerical search multipliers, and a measured execution budget belong to the subsequent implementation plan.
