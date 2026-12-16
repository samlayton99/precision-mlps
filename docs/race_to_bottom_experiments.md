# Ordinary-GD readout–scale competition
## Coding-agent handoff: motivation, current proof, and two discriminating experiments

**Project:** Continuous MLPs / `samlayton99/precision-mlps`  
**Prepared:** 19 September 2026  
**Primary deliverable:** reproducible experiments and an evidence-based verdict about the proposed dynamics, not a new optimizer.

## 0. Start here: the scope must not change

We want to explain **why ordinary jointly trained tanh MLPs fail to acquire useful slopes in a substantial fraction of their neurons**. The hypothesis is a race: readout adaptation changes the residual before the hidden layer accumulates enough signed upward scale movement. The remaining error may still be large, but its residual moments couple weakly to the current slope tangents.

The primary runs are full-batch, simultaneous, first-order GD in raw `(a,b,c,d)` coordinates. Train both slopes and hidden biases. Vary only the readout learning rate within each paired comparison. Do **not** introduce readout least-squares solves, VarPro, Adam, Gauss–Newton, line searches, momentum, whitening, clipping, regularization, residual normalization during training, freezing schedules, or fixed centers. Those would test different dynamics. Periodic-refit results motivated the hypothesis, but refitting is not the intervention studied here.

**Primary outcome:** signed change in the mean/median and distribution of `gamma_j = abs(a_j)`, and the fraction crossing prespecified thresholds. Total geometry path length and the maximum slope are not evidence of population-scale acquisition. They can be secondary diagnostics only. Actual held-out approximation error remains necessary to interpret whether any scale change is useful.

There are exactly two main tests:

- **A — Readout-rate sweep:** does an initialization-only moment model predict the effect of changing the readout-to-geometry rate ratio on residual depletion and signed scale allocation?
- **B — Matched coarse moments:** do targets with identical coarse moments have the same early reference dynamics, with later differences appearing at the nonlinear orders predicted by their remaining moments?

The configuration gives a small pilot and explicit expansion stages. Passing implementation checks means the experiment is valid; it does not mean the hypothesis is true.

## 1. The proof target and what we already have

The paper separates two questions. A preceding approximation/conditioning result explains the cost of keeping slopes small. The present theorem should concern **dynamics only**: given initialization, samples, target values, and learning rates, bound the population that reaches a scale threshold within a finite budget. No analytic extension of the target is needed for the empirical dynamics tested here.

For width `W`, define

$$
\gamma_j(n)=|a_j(n)|,\qquad
P_\Gamma(n)=\frac1W\#\{j:|a_j(n)|\ge\Gamma\}.
$$

For a fixed reference spacing `h_ref`, use `lambda_j = h_ref * gamma_j`. This is a reporting convention tied to the construction, not the evolving random-center spacing or the sample spacing. We want to predict or bound a first hitting time for `P_Gamma >= alpha`, with `alpha = 0.1` or `0.5`; individual exceptional neurons are allowed.

**Established algebra:** the affine reference has an exact seven-scalar closure; finite-step GD has an exact matrix recurrence; polynomial-reference gradients depend only on finitely many sample/target moments; the raw slope gradient has a rigorous pointwise residual-moment remainder bound; a reference error bound converts into a population-count bound.

**Not yet established:** a uniform, high-probability, long-time theorem for raw-Xavier tanh training that explains the rate effect. The experiments must determine whether a low-order reference predicts the relevant signed dynamics across rate ratios and seeds. A successful fit of loss alone is not sufficient.

The project draft motivates studying a distribution of `lambda` and much larger learned readouts, rather than one sharp neuron [1]. Earlier discussion reported a degree-7 initialization-only pilot and separate fixed-center tracking calculations. Their archives are not included in this handoff. Recover and verify them if available; otherwise regenerate the reference checks below. Do not treat earlier reported percentages as mandatory test outputs or as a proof of the new rate sweep.

## 2. Lock the ordinary-GD protocol before running anything

### 2.1 Verified repository entry points

At handoff preparation, the live repository contains:

- `experiments/expD28_loss_gradient_decomposition/run.py` — blob `858a1a81294736ac11bec711185119bca066f8ef`.
- `experiments/expD28_loss_gradient_decomposition/config.yaml` — blob `be4796e5c76648181b784fb358b4eec7a1ce88e4`.
- `experiments/expD24_gd_residual_spectrum/four_way_comparison.py` — blob `c66f610c1413699cd50a5272afe5b14a6e771d92`.
- `experiments/expD24_gd_residual_spectrum/first_steps_refit.py` — blob `1b6728f3faf518be4b29911b0efb04b39edeb64d`.

The D28 trainer uses a standard raw tanh network, half-MSE, fp64, and ordinary simultaneous SGD updates with no in-training solver [2]. Its configuration specifies resolution 128, halo 24, seed 0, 2,000 steps, rate 0.002, 1,024 fitting samples, and 8,192 evaluation samples [3]. The D24 helpers define the midpoint grid, target values, and initialization chain [4]. These are **source-derived starting settings**, not newly measured results.

Before editing, record the actual repository commit, working-tree state, and file hashes. Inspect local experiment conventions and choose an unused directory such as `experiments/expD_readout_race_moments/`; this is a proposed name, not an existing module. Do not change older experiments. If the source changed, record the difference instead of silently replacing its behavior.

Use D28's `initial_state('xavier', cfg)` and its existing target helper, following their imports. Confirm the returned width, the exact hidden-bias distribution, the output-bias initialization, gain, fan convention, readout normalization, RNG streams, and dtype. Save the initial arrays once and reuse exact copies across every rate and reference. Do not silently substitute zero biases, zero readout, `torch.nn.Linear` defaults, or a different Xavier convention. The theorem is meant for an explicitly specified initialization distribution. A later He arm requires its own gain/fan analysis and is not part of this first study.

### 2.2 Mathematical model and update ordering

$$
f(x;w)=d+\sum_{j=1}^{W}c_j\tanh(a_jx+b_j),\qquad
L=\frac1{2m}\sum_{i=1}^m(f(x_i)-y_i)^2.
$$

Set `q=(a,b)`, `v=(c,d)` and `kappa=eta_readout/eta_geometry`. All rates are physical raw-coordinate rates. Compute all four gradient blocks at the old state, then update simultaneously:

$$
a_{n+1}=a_n-\eta g_{a,n},\quad b_{n+1}=b_n-\eta g_{b,n},
\quad c_{n+1}=c_n-\kappa\eta g_{c,n},\quad d_{n+1}=d_n-\kappa\eta g_{d,n}.
$$

The output bias belongs to the readout-rate group. Log its contribution separately: an effect confined to mean/bias correction is narrower evidence than suppression of useful hidden-slope learning. Larger `kappa` means **faster readout**, not faster geometry. Geometry time is `tau_n = n * eta`; readout time is `kappa * tau_n`. Compare primary curves at the same geometry time and also at matched coarse-error levels. Do not rescale the geometry rate to compensate for the larger readout rate.

For raw sample error `e=f-y`, use the analytic gradients

$$
\begin{aligned}
g_{a,j}&=c_j\langle e\,x\,\operatorname{sech}^2(a_jx+b_j)\rangle_m,\qquad
g_{b,j}&=c_j\langle e\,\operatorname{sech}^2(a_jx+b_j)\rangle_m,\\
g_{c,j}&=\langle e\,\tanh(a_jx+b_j)\rangle_m,\quad g_d=\langle e\rangle_m.
\end{aligned}
$$

Check these against autodiff. Preserve parameter indices; no sorting or canonicalizing the live model.

### 2.3 Data and reporting scales

The primary grid is `x_i = -1 + 2*(i+0.5)/m`, `m=1024`, on the core interval only. The evaluation grid has 8,192 independent midpoints. No derivative labels, ghost extrapolation, or target values outside the core are needed. The primary model width is `W=128+2*24+1=177`, inherited from the reference budget; random neurons are not placed at the halo grid. Set `h_ref=2/128` to retain that budget convention. **Do not use `2/m` as h_ref.** Report raw gamma so comparisons remain transparent.

Experiment A preserves the existing target values and amplitude conventions. Store `mean(y^2)`; do not normalize each rate arm separately. Experiment B constructs unit-RMS targets explicitly. Readout normalization is whatever the chosen initializer specifies; it is not an ongoing constraint or a weight penalty.

## 3. Current proof model: coarse fitting has coupled, closed dynamics

Let `sigma = sqrt(mean(x^2))`. Symmetric midpoints give `mean(x)=0`; assert this numerically. Define target moments

$$
\beta_0=\langle y,1\rangle_m,\qquad \beta_1=\langle y,x/\sigma\rangle_m.
$$

For the affine-activation reference

$$
f_{\rm aff}(x)=d+c^Tb+(c^Ta)x,
$$

define its coarse residual coordinates

$$
m_0=d+c^Tb-\beta_0,\qquad m_1=\sigma c^Ta-\beta_1.
$$

In geometry-time units its exact gradient flow is

$$
a'=-\sigma c m_1,\quad b'=-cm_0,\quad
c'=-\kappa(\sigma a m_1+b m_0),\quad d'=-\kappa m_0.
$$

The residual moments satisfy

$$
\binom{m_0}{m_1}'=-(K_q+\kappa K_v)\binom{m_0}{m_1},
$$

$$
K_q=\|c\|^2\begin{pmatrix}1&0\\0&\sigma^2\end{pmatrix},\qquad
K_v=\begin{pmatrix}1+\|b\|^2&\sigma a^Tb\\\sigma a^Tb&\sigma^2\|a\|^2\end{pmatrix}.
$$

This retains the changing readout and geometry. `K_q` and `kappa*K_v` show how each block removes the same coarse residual. The signs of `c_j*m_1` determine whether individual slopes grow or shrink. Faster readout can suppress either upward or downward early motion; universal monotone scale ordering is **not** assumed.

### 3.1 Exact closure for the actual discrete reference

For neuron columns `z_j=(a_j,b_j,c_j)^T`, put `G=sum_j z_j z_j^T`. Define

$$
B(m)=\begin{pmatrix}
0&0&-\sigma m_1\\
0&0&-m_0\\
-\kappa\sigma m_1&-\kappa m_0&0
\end{pmatrix}.
$$

Then the continuous closure is `G'=BG+GB^T` together with `d'=-kappa*m0`. It has six Gram entries plus the scalar output bias.

For simultaneous GD with geometry step `eta`, use the **exact discrete closure**

$$
T_n=I+\eta B(m_n),\quad
G_{n+1}=T_nG_nT_n^T,\quad d_{n+1}=d_n-\eta\kappa m_{0,n}.
$$

Reconstruct individual parameters by `U_0=I`, `U_{n+1}=T_n U_n`, `z_{j,n}=U_n z_{j,0}`. The seven scalars close the coarse dynamics; the extra 3-by-3 reconstruction map recovers signs, quantiles, and all neuron parameters. Do not approximate the exact recurrence by `G+eta*(BG+GB^T)`; that omits the quadratic term.

**Proof:** all neuron vectors have the same old-state linear update; multiply each outer product and sum. The moments depend only on `G_bc`, `G_ac`, and `d`. Verify the recurrence against an explicit affine network at every tested rate before analyzing tanh.

The continuous invariant `c_j^2-kappa*(a_j^2+b_j^2)` is exact for the affine flow, not for finite-step GD. For a GD step its change is exactly

$$
\eta^2\left[\kappa^2(\sigma a_jm_1+b_jm_0)^2-
\kappa c_j^2(\sigma^2m_1^2+m_0^2)\right].
$$

### 3.2 A rate-dependent theorem in a restricted coarse model

For the bias-free model `f=(c^Ta)x`, fitting coarse slope `beta_*`, suppose `a0^Tc0=0`, `A0=||a0||^2>0`, and `C0=||c0||^2>0`. Continuous affine flow preserves `||c||^2-kappa||a||^2` and `||a||^2||c||^2-(a^Tc)^2`. At the fitted limit,

$$
\|a_\infty\|^2-A_0=
\frac{2\beta_*^2}{\sqrt{(\kappa A_0+C_0)^2+4\kappa\beta_*^2}+(\kappa A_0+C_0)}.
$$

This explicitly decreases with the readout rate. It motivates the rate sweep, but is **not** a theorem about arbitrary random initial correlations, trained biases, or the full tanh network. The broader affine closure, rather than this restricted formula, must predict the real paired initial states. Deep-linear dynamics [5] provide background for this balance-law structure.

## 4. Beyond the affine phase: an initialization-only reference hierarchy

The affine model may explain the opening phase yet fail once its leading residual moments have been fitted. Use independent reference models with activation degrees `p in {1,3,5,7}`:

$$
T_1(z)=z,\quad T_3(z)=z-z^3/3,\quad
T_5(z)=T_3(z)+2z^5/15,\quad T_7(z)=T_5(z)-17z^7/315.
$$

Each reference starts from the same initial arrays, uses the same simultaneous GD rule and rate ratio, and evolves **its own** parameters and residual moments. It must never consume the trained tanh model's current readout, residual, moments, or fitted coefficients. Pointwise substitution of the observed state is a separate diagnostic, not a predictive reference.

For `T_p(z)=sum_l t_l z^l`, the prediction is `f_p(x)=sum_{k=0}^p F_k(w)x^k`, with

$$
F_k=d\,1_{k=0}+\sum_jc_j\sum_{\ell=k}^{p}t_\ell{\ell\choose k}a_j^k b_j^{\ell-k}.
$$

Precompute

$$
Q_{k\ell}=\langle x^{k+\ell},1\rangle_m,\quad b_k^{(y)}=\langle y,x^k\rangle_m,\quad s_y=\langle y,y\rangle_m.
$$

Then

$$
L_p=\tfrac12(F^TQF-2F^Tb^{(y)}+s_y),\qquad
\nabla_wL_p=(D_wF)^T(QF-b^{(y)}).
$$

The bundled kernel implements this pullback. Validate against direct sample-space polynomial forward/backward passes. Computing the reference loss from moments can incur cancellation near a very good fit; log a direct-sample check at checkpoints instead of silently clipping a negative moment loss. Only the affine reference closes on seven scalars; higher-order references retain the full parameter state.

### 4.1 The current pointwise slope bound

For actual raw preactivations, write `s(z)=sech^2(z)`, `R=sqrt(mean(e^2))`, and

$$
M_k=\langle e,x^k\rangle_m/R.
$$

For `p>=1`, define

$$
(\mathcal G_p)_j=c_j\sum_{k=0}^{p-1}\frac{s^{(k)}(b_j)}{k!}a_j^kM_{k+1}.
$$

For any `0<rho<pi/2`, our pointwise lemma is

$$
\left\|\frac{\nabla_aL}{R}-\mathcal G_p\right\|\le\Delta_p,
\qquad
\Delta_p=\frac{\sec^2\rho}{\rho^p}
\sqrt{\langle |x|^{2p+2},1\rangle_m}\;
\left(\sum_jc_j^2a_j^{2p}\right)^{1/2}.
$$

**Proof sketch:** on the complex strip `|Im z|<=rho`, `|sech^2(z)|<=sec^2(rho)`. Cauchy's estimate bounds the `p`th derivative uniformly at real expansion centers. Taylor's remainder, then Cauchy–Schwarz over samples, gives the displayed result. Minimizing this envelope in `rho` gives `2*rho*tan(rho)=p`.

It yields two-sided pointwise bounds on `xi_a=||grad_a L||/R`. Retaining residual moments explains how the loss can remain substantial while direct low-order scale forcing disappears and higher moments enter through powers of small slopes. But inserting current measured moments into this lemma is **not** a trajectory proof. The independent reference hierarchy is how we test a route toward that proof.

Use moment orders 2,4,6,8 as optional checkpoint diagnostics. Do not confuse this `p` with the polynomial activation degree: degree-7 forward expansion and eight retained slope moments are different truncations.

### 4.2 What a trajectory proof would add

With the rate matrix `M_kappa=diag(I_(2W),kappa I_(W+1))`, the raw flow is `w'=-M_kappa grad L(w)`. A reference `wbar` has defect `d=wbar'+M_kappa grad L(wbar)`. The least-squares Hessian splits into `J^TJ` plus residual-weighted second derivatives. A sharp comparison bound keeps the first term's dissipative sign, rather than bounding every Hessian eigenvalue as an instability. This is a proposed route to controlling the reference error; no interval-certified raw-GD bound is supplied in this experiment.

If such a bound supplies `||a-abar||_2 <= E_a`, then for any margin `s>0`,

$$
P_\Gamma\le\bar P_{\Gamma-s}+\frac{E_a^2}{Ws^2},\qquad
\left|W^{-1}\sum_j|a_j|-W^{-1}\sum_j|\bar a_j|\right|\le E_a/\sqrt W.
$$

These are deterministic consequences and preserve net scale prediction. An observed reference error is a validation metric, not a proved radius `E_a`. Keep those labels separate.

## 5. Experiment A — Paired ordinary-GD rate sweep

### Pilot and expansion

Pilot: width 177, seeds `[0]`, targets `[sine, runge]`, ratios `[0.25,1,4]`, 2,000 updates, geometry rate 0.002. Use original target helpers without changing their scaling. Run actual tanh plus independently initialized degrees 1,3,5,7. This is six tanh runs and 24 reference runs, not a search for best optimizer settings.

After tests and stability checks pass, expand to seeds `[0,1,2,3,4]` with the same targets/rates. Add mixed sine or Gaussian envelope only when a difference across parity/target structure would resolve a specific ambiguity. Width extension is a later stage: `(N,H,W)=(64,12,89),(128,24,177),(256,48,353)`, with `h_ref=2/N`. For that stage, use `m=2048` consistently across all widths, and regenerate all corresponding references.

### The comparison that matters

For each paired seed and target, predict before comparison:

- the signed trajectory `mean(abs(a_n))-mean(abs(a_0))`, median, quantiles and threshold fractions;
- the coarse residual vector and its decay time;
- readout norms, six Gram entries, and signed block/scale forces;
- when the affine predictor stops being adequate and which nonlinear order recovers predictive accuracy.

Then compare the **rate contrasts** in actual and predicted dynamics, e.g.

$$
C_\gamma(\kappa,n)=\Delta\bar\gamma_{\rm tanh}(\kappa,n)-\Delta\bar\gamma_{\rm tanh}(1,n),
$$

against the same contrast from each reference. Plot all paired seeds; do not report only the best rate.

Expected supporting evidence is an intervention effect whose sign, magnitude and timing are predicted by the coupled moment dynamics, with coarse signal depletion preceding a loss of sustained upward scale force. A universal ordering “faster readout always means smaller slopes” is **not** guaranteed. Faster readout may remove an initially slope-shrinking force. Such an outcome can support the signed reduced dynamics while refuting an oversimplified monotonic claim.

### Matched phases, without cherry-picking

Define the actual coarse residual from the current tanh prediction, not from affine formulas evaluated at the tanh parameters:

$$
m_0^{\rm obs}=\langle e,1\rangle_m,\qquad m_1^{\rm obs}=\langle e,x/\sigma\rangle_m.
$$

Record first crossings of `||m_obs(n)|| <= zeta*||m_obs(0)||` for `zeta in {0.1,0.01}`, plus whether the crossing persists for 20 updates. Do not assume that the coarse norm decreases monotonically. If a run never crosses, record “not reached”; do not replace the event by its final point. Report initial coarse norms to expose near-degenerate cases. Compare scales at both common geometry times and these matched coarse-error levels.

### Stability control

No in-run LR adaptation is allowed in the primary comparison. If a ratio is unstable, retain and label the failed run. Halve the geometry step for **all ratios in that paired bundle**, halve their readout steps proportionally, and double the update count to preserve geometry time. This produces a separately labeled refinement, not a replacement tuned only for the failing arm. Do the same refinement on at least one decisive stable bundle to check that the effect is not merely a finite-step instability. Primary conclusions should not rely on divergent runs.

The affine ODE is explanatory. Quantitative discrete predictions must use the exact discrete closure or polynomial GD with the same steps—not an unmatched ODE trajectory.

## 6. Experiment B — Same coarse target, different unresolved structure

This test holds the driving coarse moments fixed and varies only the remaining target structure. Use the same width, paired initial arrays, fitting samples, rates and step budget as Experiment A.

### Construct targets exactly in the empirical metric

Build empirical orthonormal polynomials `phi_0,...,phi_9` on the training grid. QR of a Legendre Vandermonde matrix divided by `sqrt(m)` is preferable to raw monomial normal equations. Orient columns so `phi_0=1`, `phi_1=x/sigma`. Save the polynomial coefficient map and reuse it to evaluate the same functions on the held-out grid; do not redo QR on evaluation points.

Define

$$
y_A=0.3\phi_0+0.4\phi_1+\sqrt{0.75}\,\phi_3,\qquad
y_B=0.3\phi_0+0.4\phi_1+\sqrt{0.75}\,\phi_9.
$$

Then both have empirical RMS one, identical offset/trend target coefficients `(0.3,0.4)`, and identical non-affine energy `0.75`. Assert these identities numerically before training. Do not independently rescale them after construction. Both are well-defined polynomials on the interval; no target derivative data or analytic-extension estimate is needed. Their **initial full tanh losses need not be exactly equal**, because the shared random initial prediction can correlate differently with the two tails. Their initial coarse residuals are equal; log both full losses and do not change the shared initialization to force equality.

The two affine reference trajectories must agree to numerical roundoff when initialized identically. The degree-3 reference can distinguish the two targets because their third moments differ. The actual tanh trajectories need not remain identical for any positive duration: the nonlinear difference exists from the first update, but should enter at the predicted small order when the expansion applies.

**Optional sharper check:** replace the tails by `phi_5` and `phi_9`. Now the degree-3 references also see identical target moments and must coincide; degree 5 can first distinguish them. This is a stronger exact test of the hierarchy, not a claim that the true tanh trajectories first diverge at a sharply defined time.

Pilot seed 0 first. If valid, repeat seeds 0–4 and the same three ratios. Report pairwise differences in signed scale statistics, coarse moments and gradient vectors alongside the predicted differences. A matched-target test that changes total norm, coarse coefficients, initialization or output-bias rate is invalid.

## 7. Measurements: prioritize signed, coherent scale progress

### 7.1 Every-update scalar trace

For state `n` (before update `n -> n+1`), record:

- `step`, `tau`, `kappa`, half-MSE, RMS error, relative train error, readout norm `||c||_1, ||c||_2`, output bias, and max absolute preactivation.
- `mean_gamma`, `median_gamma`, quantiles 0.1/0.25/0.75/0.9, and signed changes relative to that run's shared initial state; also `mean_lambda=h_ref*mean_gamma`.
- Fractions at raw thresholds `{1,4,16}` and lambda thresholds `{0.05,0.1,0.25}`. These are predeclared diagnostics, not universal necessary localization values. Track first crossings of population fractions `{0.1,0.5}` and right-censor runs that do not cross. If all high-threshold counts are zero, the quantile/mean curves still carry information; do not conclude the causal hypothesis solely from zero counts.
- Raw and normalized residual moments through order 10, plus `m0_obs,m1_obs`, total residual norm and coarse projected residual norm. If `R=0`, normalized diagnostics are undefined; record null with the reason.
- `mu_v=(||grad_c L||^2+|grad_d L|^2)/R^2`, separately the hidden-readout-only part, `xi_a=||grad_a L||/R`, `xi_q=||grad_(a,b)L||/R`, and signed slope-force mean `-sign(a)^T grad_a L/W`.

These use **unmodified loss gradients**, not Adam moments, clipped gradients or LS refits. Squared sensitivity describes an instantaneous gradient-flow correction rate; it is not an exact finite-step loss drop.

### 7.2 Exact signed split and sign crossings

On each current tanh state, form `e_C=m0_obs + m1_obs*x/sigma` and `e_R=e-e_C`. Contract each against the actual slope tangents to obtain `g_a,C` and `g_a,R`; verify `g_a=g_a,C+g_a,R`. Define signed forces

$$
S_C=-\operatorname{sign}(a)^Tg_{a,C}/W,\qquad
S_R=-\operatorname{sign}(a)^Tg_{a,R}/W.
$$

For finite GD, compute the **actual** mean-scale increment

$$
\Delta\bar\gamma_n=W^{-1}\sum_j(|a_j-\eta g_{a,j}|-|a_j|).
$$

Log `crossing_remainder = Delta_mean_gamma - eta*(S_C+S_R)` and the number of sign crossings. This gives an exact accounting identity. The residual decomposition is linear; the absolute-value increment is not. Do not pretend separately applied block increments add exactly across sign crossings. Never replace signed contributions by their norms in the primary causal plots.

The affine projector here is fixed by the input grid. It is not an easy spectral projector of `AA^T`, and we do not assume it commutes with the readout operator.

### 7.3 Snapshot diagnostics that test the proof directly

At `n=0,...,20`, every 20 steps thereafter, and all coarse-event snapshots, save full raw states and all gradient blocks for each tanh/reference run. Preserve initial arrays separately with a hash. At those checkpoints:

1. Compare independently predicted parameter changes, residual moments, raw slope-gradient vectors, signed forces and scale quantiles. Also evaluate tanh gradients at the reference state as a separately labeled vector-field/trajectory-error diagnostic.
2. Compute the pointwise slope-moment intervals for orders 2,4,6,8 using the **observed** state; label these “state-conditioned.” Compare against independent reference predictions, which use no observed moments.
3. Log the six Gram entries and affine `K_q,K_v` evaluated on each reference's own state. On the real trajectory these matrices are local affine proxies, not exact flow laws.
4. To measure the actual local effect of each parameter block on coarse residuals, let `Q_C` have normalized columns `1/sqrt(m), x/(sigma*sqrt(m))`, `r=e/sqrt(m)`, `A=[tanh,1]/sqrt(m)`, and `J_q=partial_q r`. Compute

$$
V_v=-\kappa Q_C^TA(A^Tr),\qquad V_q=-Q_C^TJ_q(J_q^Tr).
$$

Their sum is the exact instantaneous gradient-flow derivative of `(m0_obs,m1_obs)` in geometry time. Efficient Jacobian-vector products suffice; do not form an `m x m` kernel. For discrete GD log the difference between `(m_{n+1}-m_n)/eta` and `V_v+V_q`, and test its reduction under step refinement. Coarse-energy terms `-m^T V_v` and `-m^T V_q` can have either sign because of residual coupling; do not force them into positive percentages.

A large readout effect on moments alone is not enough. It must coincide with a correctly predicted reduction in sustained upward scale motion, or with a predicted contraction/oscillation pattern that explains the net scale deficit.

## 8. Prediction accuracy and numerical validity

Report both absolute error and relative error. Guard denominators near zero; do not create huge meaningless relative percentages or hide the sign of a tiny change.

For example,

$$
E_{\rm grad,p}=\frac{\|g_{a,p}-g_{a,\tanh}\|}{\max(\|g_{a,\tanh}\|,\epsilon_g)},\qquad
E_{\Delta\gamma,p}=\frac{|\Delta\bar\gamma_p-\Delta\bar\gamma_{\tanh}|}{\max(|\Delta\bar\gamma_{\tanh}|,\epsilon_\gamma)}.
$$

Set and report floors relative to the initial diagnostic scale, e.g. `eps_g=1e-12*max(1,||g_a,0||)` and `eps_gamma=1e-12*max(1,mean_gamma0)`. Mark denominator-floor-active points. Plot full gradient-vector errors and signed force errors, not only cosines or norm ratios. Record rate-contrast errors as well as within-run errors.

A useful initial validation target is that at least one of degrees 5 or 7 predicts post-transient gradient vectors and signed mean-scale changes to a few percent on the selected finite horizon. This is a diagnostic criterion, **not an asserted outcome or pass condition for the scientific hypothesis**. Keep failing degrees and identify their first breakdown. Do not choose a separate degree or fitting correction for every rate to manufacture agreement.

Taylor polynomials are references, not globally bounded activations. Log max `|a_j x_i+b_j|`, and fractions above 0.5, 1 and `pi/2`, for actual and reference runs. Beyond the Maclaurin convergence radius, a series argument is not justified. If a reference diverges, report the valid prefix and continue valid tanh runs; do not clamp preactivations or reinitialize the reference. Degree agreement alone is not a rigorous error bound.

Check step stability with

$$
D_n=\frac{L_n-L_{n+1}}{\eta(\|g_q\|^2+\kappa\|g_v\|^2)}.
$$

Log loss increases and nonfinite states. This ratio is diagnostic; skip it when the denominator is below its reported numerical floor. Refine paired steps before attributing a large-rate failure to the continuous-time mechanism. Float64 solver agreement is not interval-certified tightness. Distinguish a pointwise analytic interval, a numerical reference discrepancy, and a proved trajectory envelope.

## 9. Work order, interfaces, and deliverables

### Work order

1. **Protocol audit:** inspect the files in Section 2; record commit, initializer conventions, sample/target normalization and coordinate ordering. Recover the earlier pilot archive only if it is actually available. Its absence must not block implementing the self-contained reference here.
2. **Unit tests:** run the bundled mathematical-kernel tests; independently check repository/autodiff gradients, exact discrete affine closure, midpoint moments, and matched-target identities.
3. **Baseline validation:** reproduce `kappa=1`, seed 0 using unchanged D28 target/initialization helpers. Confirm your fork's tanh trajectory matches the unchanged baseline at archived states when available. No numerical result is accepted solely because it resembles an earlier chat table.
4. **Pilot A and B:** run the small staged suites and inspect numerical validity, signed contrasts and reference degree convergence.
5. **Paired seeds:** expand to five seeds after implementation/stability checks. Hypothesis-disconfirming but numerically valid pilots are still worth replicating; do not abandon or tune them until they conform.
6. **Conditional extensions:** add width, halved-step or stronger matched-moment tests only to resolve an identified uncertainty. Longer horizons should be a separately labeled continuation, not a claim that a 2,000-step result proves indefinite trapping.

### Requested modules and interface

Implement under an unused experiment directory, reusing repository utilities where they preserve the locked protocol:

- `run.py`: actual GD and independent references, deterministic snapshots, resume support.
- `references.py`: affine closure and moment-gradient hierarchy; the supplied `reference_kernels.py` is a verified starting point.
- `targets.py`: empirical polynomial target construction and held-out evaluation using the same saved coefficients.
- `analyze.py`: moment/rate decomposition, population-scale summaries, prediction errors, and validity intervals.
- `plot.py`: small fixed set of plots with no dependence on hidden mutable training state.
- `config.yaml`, `test_*.py`, `README.md`, and `REPORT.md`.

Provide flags equivalent to `--stage {validate,pilot,replicate,width}`, `--experiment {A,B,all}`, and `--resume`. These are requested interfaces to implement, not existing repository commands. The handoff YAML records protocol values; it is not automatically understood by D28.

### Output schema

Every run has an immutable `run_id` and `manifest.json`: repository commit and diff/hash, data/initial-array hashes, width and reference-grid budget, target construction coefficients and norm, initializer distribution/gain/fan/bias/RNG details, coordinate ordering, precision/library/backend versions, model kind and degree, both rates, ratio, geometry-time horizon, thresholds, snapshot schedule, and stop reason.

Store `initial_state.npz`, per-step `trace.csv` or Parquet, snapshot `states.npz` and `gradients.npz`, held-out errors, `reference_metrics.csv`, `rate_contrasts.csv`, and matched-target checks. A fresh process must regenerate every reported plot from saved files without retraining. Do not write large arrays into Markdown tables or commit bulky data unless consistent with repository practice; keep paths and retrieval instructions in the report.

### Minimal result panels

- **Rate dependence of scale acquisition:** signed mean change, median/quantiles and threshold fractions, actual versus independently predicted, on a common geometry-time axis.
- **Signal evolution:** coarse moments, normalized slope sensitivity and signed coarse/remainder scale-force contributions; include loss so substantial remaining error is visible.
- **Mechanistic contrasts:** readout versus geometry contributions to coarse-moment evolution, compared across rates and at matched coarse-error events.
- **Reference validity and matched targets:** degree-wise errors, preactivation range and step-refinement checks; matched-target trajectory differences with predicted differences.

Do not present only best final error or a single favorable seed. Report noncrossing scale events as censored. A near-zero high-threshold population across every arm does not distinguish the mechanism without informative lower-scale contrasts and predicted dynamics.

### The report must answer

Does changing only the readout rate alter the signed scale trajectory in a reproducible way? Does the moment model predict the direction and magnitude of that contrast without fitting the true trajectory? Does shared coarse signal depletion precede the low-signal phase? Which nonlinear order is needed after coarse fitting? Does the same account survive matched-coarse targets and step refinement? Where does it fail?

Possible outcomes include: support for a rate-dependent coarse-allocation mechanism; support only during the opening phase; a predictor that fits trajectories but misses intervention contrasts; a purely discrete-instability explanation; or clear falsification of the proposed low-order mechanism. None requires a successful high-precision escape regime, and none by itself proves a universal impossibility theorem.

## 10. Proof status and sources

| Item | Status |
|---|---|
| Affine equations, moment matrix and seven-state closure | Exact algebra for the affine model |
| Discrete `T G T^T` recurrence | Exact for simultaneous affine GD |
| Restricted bias-free rate-dependent slope allocation | Exact continuous-model calculation under its stated initial conditions |
| Polynomial-reference loss and gradient from target moments | Exact for each chosen polynomial activation |
| Raw tangent moment interval | Pointwise analytic inequality, not a dynamics forecast |
| Independent polynomial reference predicting actual tanh trajectories | Numerical hypothesis to test across rates/seeds |
| Raw-network finite-time population scale bound from initialization | Proof target; requires a justified reference error envelope |

**Sources and provenance.** The mathematical equations are calculations from our current proof discussion, assembled and algebra-checked for this handoff. The older QI files motivate the scale variable and representation/optimization distinction; their construction assumptions or provisional claims are not imported as optimization theorems.

[1] Continuous MLPs project, `TU012126.pdf`, Section 1: matched initialization, learned lambda distributions and reference scale `gamma ~ 1/h`; and `workshop_continuous.pdf`, Section 4.3: empirical mean-scale and readout-magnitude mismatch.

[2] `samlayton99/precision-mlps`, `experiments/expD28_loss_gradient_decomposition/run.py`, source blob listed in Section 2.1. Verified trainer uses half-MSE, raw parameters and no solver in training.

[3] Same experiment, `config.yaml`, source blob listed in Section 2.1. Source of the default resolution, halo, sample counts, rate and update budget.

[4] Same repository, `experiments/expD24_gd_residual_spectrum/four_way_comparison.py` and `first_steps_refit.py`. Source of the paired initialization chain and target/grid utilities. Do not inherit their optional refit branches into the new trainer.

[5] Saxe, McClelland and Ganguli, *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks*, arXiv:1312.6120 (2013/2014). Background for coupled linear-network dynamics; not a source for the new raw-tanh conclusions.

[6] Marion and Berthier, *Leveraging the two timescale regime to demonstrate convergence of neural networks*, arXiv:2304.09576 (NeurIPS 2023). Background for two-timescale reductions. Its positive theorem in its own model is not evidence that fast readout must help or hurt here.

No scientific rate-sweep or matched-target training runs were performed while preparing this handoff. The bundled mathematical kernels passed seven deterministic algebra/unit tests. The full repository runner, experiment plots and causal verdict are the coding agent's deliverables.
