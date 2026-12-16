# Fixed-center bandwidth learning

*Separating update scales, initialization, and the geometry–readout race*

**Revision 2 · 16 September 2026 · FP64 throughout · No experiment results reported**

**Question.** Does learning bandwidth in grid-relative units, together with a construction-matched readout metric, improve the *trained function* before readout adaptation removes useful bandwidth-driving residual? This tests the handoff's drift-budget and residual-depletion hypotheses (H-D/H-R), not a theorem that larger slopes are always better [1, §§3,5,7]. The design below is a proposed intervention, not a consequence of the SVD recovery theorem.

## 1. Fix the geometry that we are not studying

Use an ordinary one-hidden-layer tanh network, with an independent signed slope per neuron: 

$$
q(x)=b+\sum_{j=-R}^{N+R}w_j\tanh\!\bigl(\gamma_j(x-x_j)\bigr),\qquad
 h=\frac2N,\quad x_j=-1+jh,\quad R=\lceil\sqrt N\rceil,\quad W=N+2R+1.
$$

 Fix *all* centers, including the halo. Train only slopes and readout $\mathbf c=(b,\mathbf w)$. Enforce the hidden bias $\beta_j=-\gamma_jx_j$ on every forward pass; freezing $\beta_j$ while changing $\gamma_j$ would move the centers. Use $\lambda_j=h\gamma_j$ as the signed training coordinate and $h|\gamma_j|$ as the localization diagnostic. No log transform, positivity projection, center motion, or online refresh of $D$.

**Reference design for $D$.** Set $\lambda_{\rm ref}=\delta_{\rm ref}=\Delta_{\rm ref}=1/4$. Use $N=512$ for the pilot and $N\in\{512,1024\}$ for the width comparison. These satisfy the representation conditions at $\gamma_{\rm ref}=\lambda_{\rm ref}/h$. Compute $D$ *once from this reference design*, not from the small initial or changing learned slopes. The radius is a declared design choice, not inferred from observations. The analytic bounds do not certify arbitrary training trajectories.

**Exact readout scales [2, §1].** Let $m=\lfloor(R+1)/2\rfloor$, $d_{\rm pole}=\pi h/(2\lambda_{\rm ref})$, and 

$$
D_\lambda=\frac{\pi}{2\lambda}+\frac{4\log2}{\pi},\quad
 \zeta=e^{-2\lambda},\quad p_0=1,\quad p_k=\prod_{\ell=1}^{k}(1-\zeta^\ell),\qquad
 L_{i,m}=\frac{\zeta^{[i(i+1)-1]/2}}{p_{i-1}p_{m-i}}
 \prod_{\substack{1\le j\le m\\j\ne i}}(1+\zeta^{j-1/2}).
$$

 Evaluate these at $\lambda_{\rm ref}$. Start every output-weight envelope at $\alpha_j=h/[2(\delta_{\rm ref}-d_{\rm pole})]$. For $i=1,\ldots,m$, add $hD_{\lambda_{\rm ref}}L_{i,m}/(2\delta_{\rm ref})$ at the two slots $j=-R+i-1$ and $j=N+R-i+1$ (outermost to inward). Set 

$$
\alpha_{\rm b}=1+\sum_{\text{weight slots }j}\alpha_j,\qquad
 D=\operatorname{diag}(d_{\rm b},d_{-R},\ldots,d_{N+R}),\qquad d_j=\sqrt{\alpha_j},\qquad \mathbf c=D\mathbf a.
$$

 $D$ includes the output bias and every output weight; corrected halo slots have larger allowances. Store the scales, slot masks, and reference constants. Do not rescale $D$ to unit mean: its absolute scale is part of the learning-rate prescription. The SVD norm argument motivates this fixed metric; it does not make training weights obey their reference bounds.

**Data and objective.** Start with $f(x)=\sin(2\pi x)$; confirm on $x^2$ and then $\sin(2\pi x)+0.1\sin(20\pi x)$. Normalize each target to unit continuous RMS (known analytically). Use noiseless interior labels at $z_i=-1+ih/16$, $i=0,\ldots,16N$, and loss $\mathcal L=\frac1{2M}\sum_i(q(z_i)-f(z_i))^2$, $M=16N+1$. Use separate 32,768-point validation and 65,536-point test *midpoint* grids. Rerun representative cases with 32 rather than 16 subintervals per cell; these are empirical sampling choices, not the theorem's high-precision sampling certificate.

**Main comparison.** Run only **Raw versus Both** in the first sweep:

| Arm | Readout coordinate | Bandwidth coordinate |
|---|---|---|
| Raw | Train $\mathbf c=(b,\mathbf w)$ | Train $\boldsymbol\gamma$ |
| Both | Train $\mathbf a$; $\mathbf c=D\mathbf a$ | Train $\boldsymbol\lambda$; $\boldsymbol\gamma=\boldsymbol\lambda/h$ |

Cross these with GD/Adam and the two physical readout initializations on page 2: **eight configurations per target, width, and seed**, before rate trials. Raw and Both share the same initial physical network within each initialization. Defer readout-only and bandwidth-only scaling to small, representative follow-up ablations; neither is required for the first comparison.

## 2. Initialize physical parameters; tune readout and bandwidth rates

**Paired initialization.** Generate independent standard normal arrays $g_j,\xi_j$, shared by Raw and Both. Set the physical output bias $b_0=0$ (thus $a_{{\rm b},0}=0$). Before slope-sign canonicalization, use one of two physical readout laws: 

$$
\widetilde w_{j,0}=\begin{cases}
 \sqrt{2/(W+1)}\,\xi_j,&\text{Xavier readout (linear gain 1)},\\
 \sigma_{\rm r}d_j^2\,\operatorname{sgn}(\xi_j),&\text{reference-envelope readout, }\sigma_{\rm r}=1.
 \end{cases}
$$

 For *scale acquisition*, Xavier-initialize the *physical slope*, not $\lambda$: 

$$
\widetilde\gamma_{j,0}=\frac53\sqrt{\frac{2}{W+1}}\,g_j,\qquad
 \gamma_{j,0}=|\widetilde\gamma_{j,0}|,\qquad
 w_{j,0}=\operatorname{sgn}(\widetilde\gamma_{j,0})\widetilde w_{j,0},\qquad
 \lambda_{j,0}=h\gamma_{j,0},\quad a_{j,0}=w_{j,0}/d_j.
$$

 The gain $5/3$ is the prescribed tanh Xavier gain [3]. The sign change preserves the signed-draw function. Resample exact zero draws. Slopes start positive but can cross zero. **Do not initialize $\lambda$ independently or reinitialize $a$ after conversion.** For ordinary slots, Xavier physical readouts give $w_0=O(\sqrt h)$, $a_0=O(1)$; envelope readouts give $w_0=O(h)$, $a_0=O(\sqrt h)$. The latter is Xavier-like in width, not a separate call to Xavier on $a$: that would change the halo law from $d_j^2$ to $d_j$. Do not add it as a third initialization. Do not zero all weights or renormalize initial output variance; log that variance and ordinary/halo magnitudes. The two initialization families intentionally start at different functions; Raw/Both within either family must agree to FP64 tolerance.

**Optimizer contract.** Full-batch FP64; GD has no momentum. Adam uses $(\beta_1,\beta_2)=(0.9,0.999)$, bias correction, and $\epsilon_{\rm r}=\epsilon_{\rm g}=10^{-8}$ in *trained* coordinates [3]. No decay, clipping, AMP, residual normalization, or in-training LS. Use separate rates $\eta_{\rm r}$ and $\eta_{\rm g}$. In Both, the native GD steps are 

$$
\Delta\mathbf c=-\eta_{\rm r}D^2\nabla_{\mathbf c}\mathcal L,\qquad
 \Delta\boldsymbol\gamma=-\eta_{\rm g}h^{-2}\nabla_{\boldsymbol\gamma}\mathcal L.
$$

 For Adam, defining physical-gradient moments along the *same trajectory* gives 

$$
\Delta w_j=-\eta_{\rm r}d_j\frac{\widehat m_j^w}{\sqrt{\widehat v_j^w}+\epsilon_{\rm r}/d_j},\qquad
 \Delta\gamma_j=-\frac{\eta_{\rm g}}h\frac{\widehat m_j^\gamma}{\sqrt{\widehat v_j^\gamma}+h\epsilon_{\rm g}}.
$$

 These are update identities to unit-test, not convergence claims. **Do not apply the multipliers again**: backpropagation through the new coordinates already supplies them. On selected runs only, use $\epsilon_{a,j}=d_j\epsilon$, $\epsilon_\lambda=\epsilon/h$ to isolate epsilon effects at matched physical thresholds. Scaling raw gradients before Adam is not the same intervention.

**Learning-rate pilot (proposed revision).** At $N=512$ on sine, use two paired seeds and 2,000-step screens. Start from $\{10^{-4},10^{-3},10^{-2}\}^2$ separately for each optimizer and initialization. Treat this as a seed grid, *not a fixed search boundary*. Expand in factors of ten if all choices are unstable or barely move, or if the best result is at a boundary. First find a stable range; then vary the readout/bandwidth ratio within it. Carry a few promising settings to 20,000 steps so a short screen does not select solely for rapid early readout fitting. Select on *trained validation error*, never refitted or test error.

**Fair comparisons.** Report matched numerical-rate pairs *and* equal-budget, per-arm tuned results. Give Raw/Both the same expansion rule and trial/step budgets, but allow different ranges. Raw bandwidth rates must cover the corresponding effective scales: at $h=1/256$, Both with $\eta_{\rm g}=10^{-3}$ induces a raw rate $65.536$ for GD or $0.256$ for moment-dominated Adam (with the epsilon change above). These are algebraic equivalents, not stable defaults. A coordinatewise native-update implementation using the displayed multipliers and epsilons must reproduce Both; a two-block scalar-rate baseline need not reproduce nonuniform $D$.

**Width transfer, not hidden retuning.** Fix selected schedules across new seeds and widths and report their transfer; label any width-specific retuning separately with equal budgets. Keep constant rates in the first mechanism test. Only later test, for Adam with envelope initialization, $\eta_{\rm r}(N)=\eta_{\rm r}(512)\sqrt{h(N)/h(512)}$ at fixed $\eta_{\rm g}$, motivated by ordinary $a_0=O(\sqrt h)$. This is a hypothesis, not a default correction or a guarantee; keep epsilon settings fixed during the first rate search.

## 3. Measure the race without changing the live trajectory

**Execution.** After the pilot and implementation checks, run the eight primary configurations with five paired seeds and both widths on sine for 100,000 steps. Confirm on the other targets. Save steps $0,1,10,100$, roughly 40 log-spaced checkpoints, and the final state. Report trained held-out error versus steps and time, plus pilot cost, failures, and validation selection. Readout refits are diagnostics, not the primary score. As deferred controls, test single-block scaling only if needed to interpret a result; test $\gamma_0=\lambda_{\rm ref}/h$ separately for regime preservation; use $w_0=\sigma_{\rm r}h\,\operatorname{sgn}(\xi)$ only to check whether enlarged halo initialization dominates. Do not pool these controls with scale acquisition.

**Checkpoint readout refit.** On a detached copy, freeze current slopes and solve readout LS in FP64 with the same $D_{\rm ref}$, driver, and relative cutoff $10^{-12}$ in *every arm*. Use $AD_{\rm ref}/\sqrt M$ and include the bias. Record train/test residuals, exported readout norm, retained rank, and singular values. Repeat representative checkpoints at cutoffs $10^{-10}$ and $10^{-14}$. Call this *numerically retained geometry quality*, not exact best approximation in the full feature span. Never install the refit into the live run or reset its optimizer state. A refit changes both the residual and the readout-scaled slope Jacobian [1, §3.2].

**Signed bandwidth signal.** At the original, unrefitted checkpoint let $A$ now denote the bias-inclusive feature matrix divided by $\sqrt M$, and let $r=A\mathbf c-y/\sqrt M$. Form 

$$
(J_\lambda)_{ij}=\frac{w_j(z_i-x_j)}{h\sqrt M}\operatorname{sech}^2\!\bigl(\gamma_j(z_i-x_j)\bigr).
$$

 Let $P_\tau=U_\tau U_\tau^\top$ be the projector onto retained left singular vectors of $AD_{\rm ref}$. For a unit direction $v_j=\operatorname{sgn}(\gamma_j)/\sqrt W$ increasing slope magnitudes (renormalize over nonzero slopes), set $t=J_\lambda v$. Record 

$$
F_\parallel=-\langle P_\tau r,P_\tau t\rangle,\qquad
 F_\perp=-\langle(I-P_\tau)r,(I-P_\tau)t\rangle,\qquad
 -D\mathcal L[v]=F_\parallel+F_\perp.
$$

 Positive force favors that direction. This orthogonal split is exact for the selected projector, but $P_\tau$ is a cutoff-dependent proxy, not necessarily the exact full-span projector in [1]. Also log $\lVert r\rVert$, $\lVert t\rVert$, $\chi=\lVert (I-P_\tau)t\rVert/\lVert t\rVert$, and signed alignment $F_\perp/(\lVert (I-P_\tau)r\rVert\lVert (I-P_\tau)t\rVert)$; undefined ratios are NA. Repeat the probe separately on core and halo slots. For Adam, record actual update direction and moment/epsilon ratios: the current gradient split alone does not determine a momentum update.

**Required traces.** Track quantiles of $h|\gamma_j|$, sign crossings, $\lVert \mathbf c\rVert_1$, ordinary/halo $|w_j|/h$, and actual $\Delta\lambda$, $\Delta w/d_j$. Add step-scale summaries $\mathrm{RMS}_j(\Delta\lambda_j/\lambda_{\rm ref})$ and $\mathrm{RMS}_j(\Delta w_j/d_j^2)$, split by ordinary/corrected-halo slots; log bias updates separately. Do not normalize bandwidth motion only by tiny $\lambda_0$. Record bandwidth travel and refitted improvement before RMS residual reaches $0.1$ and $0.01$ of its initial value. Compare $A\Delta\mathbf c+J_\lambda\Delta\boldsymbol\lambda$ with measured prediction change to detect failure of the small-step interpretation. Save Adam moments, $\sqrt{\widehat v}/\epsilon$ in trained coordinates, and epsilon-dominated fractions. Any $|w_j|=O(h)$ trajectory premise must be checked [1, §5].

**Small causal branch.** On representative Raw/Both runs only, branch at step 100 and at first residual reduction to $0.01\lVert r_0\rVert$. Freeze all native readout coefficients, preserve the slope optimizer state, and continue 10,000 steps; compare with joint-training siblings over the same horizon. If the late trigger is never reached, report it as missing. This tests depletion more directly than an endpoint correlation. Earlier freezing supports the hypothesis only if it improves geometry quality and the preserved force has a useful sign [1, §7.1].

**Decision rule and deliverables.** Return three plot groups: (i) trained and checkpoint-refitted test error versus steps and width; (ii) localization, readout magnitude, and relative block movement versus residual reduction; (iii) signed forces, projected sensitivity, and Adam epsilon ratios. Lower trained error *and* lower refitted error support useful geometry learning. Lower trained error alone suggests readout improvement. Larger slopes without improved refitted error do not support the hypothesis. If a tuned raw control matches Both, report a successful scale-aware learning-rate prescription rather than a new algorithmic advantage. Weak raw/projected tangents after rescaling motivate the separate frequency/compensation tests in the handoff, not a claim that this intervention resolves them.

**Checks before the sweep.** Verify fixed centers by construction; matched step-zero predictions; finite-difference slope gradients; one-step GD/Adam identities on a toy array; no duplicate gradient scaling; and that checkpoint refits do not alter parameters, random state, or optimizer moments. Double training/evaluation resolution on representative cases. Save the configuration, native and trained parameters, $D$, masks, full optimizer state, and failures.

**Basis and references.** [1] *The $\gamma$-barrier: Residuals, projections, and bounds on scale drift*, rev. 2, 8 Sept. 2026, especially §§3,5,7 (supplied handoff). [2] *Binary64 construction of tanh approximants by scaled truncated SVD*, supplied proof draft, §1 (coordinate envelopes). [3] PyTorch official documentation, [`nn.init`](https://docs.pytorch.org/docs/stable/nn.init) and [`Adam`](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html), accessed 16 Sept. 2026. Numerical settings are proposed, not reported results. Revision 2 narrows the main matrix and expands initialization and rate-search instructions; it adds no new theoretical guarantee.
