# Frozen-gamma readout-access audit: coding-agent handoff

**Project:** Continuous MLPs / `samlayton99/precision-mlps`  
**Prepared:** 20 September 2026  
**Repository snapshot checked:** `d7d26e66d96141fca578cf22c77ce752c404a1f6` (`main`, after PR #2)  
**Status:** implementation specification and mathematical derivation; no new training results are asserted.  
**Scope:** fixed hidden features; ordinary GD and ordinary Adam; offline polynomial-tail, spectral, and one-step damped-GN diagnostics.

> **Scientific objective.** Measure how much additional trainable precision correcting the hidden slope scale provides, and test whether the necessary-target-tail/readout-access theorem quantifies the associated optimization cost. The objective is **not** to build another optimizer or explain the entire gap to a least-squares solution.

## 0. Decisions that must survive implementation

1. **Training:** plain full-batch GD and ordinary Adam. No Armijo line search, gradient fallback, momentum-GD arm, LSMR, quasi-Newton campaign, in-training coefficient solve, or geometry updates in the frozen experiment.
2. **Roles:** GD verifies the quantitative dynamics theorem. Adam tests whether the gamma-dependent effect persists empirically outside that theorem's dynamics. Never label a GD certificate an Adam lower bound.
3. **Main figure:** three panels: (a) prescribed versus learned slope scaling; (b) trained precision versus frozen gamma, including GD and Adam; (c) GD hitting times and theorem certificates. **No least-squares curve in panel (b).** Capacity checks belong in supporting tables/appendix figures.
4. **Readout coordinates matter:** compute every access and spectral quantity in the coordinates actually trained, including diagonal allowances, neighboring differences, bias, and the final anchor.
5. **Initialization is a separate factor:** zero readout first; then paired square-root-alpha Xavier and fresh alpha-Xavier. Encoding the same physical initialization into individual coordinates is not an alpha-Xavier initialization experiment.
6. **Damped GN:** fixed-damping, one-step probes from the same residual for each damping value. It is a curvature measurement, not a training arm or a finisher.
7. **No required conclusion:** a numerically vacuous certificate, target-dependent reversal, or lack of an Adam effect is a result to report. Do not alter targets, tolerances, cutoffs, or plots after seeing results without recording a new exploratory analysis.
8. **Distinguish executed from predicted:** astronomical spectral hitting times are extrapolations, not simulated runs. Finite-budget plateaus are not proofs of a nonzero asymptotic floor.
9. **Do not infer exact nonrepresentability from an SVD cutoff.** Do not fit the constants in the analytic envelope to the measured curves.
10. **Do not run the entire Cartesian product immediately.** Complete the inexpensive theory/precision screen and representative GD checks before commissioning the full training sweep.

This handoff supersedes earlier suggestions to show least-squares error in the main trained-precision panel or to reuse the branch's Armijo-wrapped frozen Adam solver. It does not supersede repository execution, resource, or archival requirements. Read `docs/REQUIREMENTS.md`, `docs/INDEX.md`, and the relevant experiment instructions before running jobs [R0]. The matrix factorizations below are **offline scientific diagnostics**, not claims about a scalable optimizer.

## Contents

1. Scientific argument and evidence boundary
2. Notation and normalization contract
3. Structural access theorem and full proof
4. Sharp gradient-flow theorem and full proof
5. Discrete GD certificates and full proofs
6. Capacity, coefficient budgets, and initialization
7. Damped-GN probe and full proof
8. Correct interpretation of gamma and width
9. Computing the measurements reliably
10. Readout maps and initialization ablations
11. Experimental stages and proposed default configuration
12. Training protocols
13. Figure specification
14. Numerical validity and uncertainty
15. Tests and acceptance criteria
16. Implementation layout, outputs, and execution order
17. References and provenance

---

## 1. Scientific argument and evidence boundary

The paper's argument is:

**Training exhibits the slope-scaling mismatch → the theorem identifies an additional optimization cost → a frozen-gamma intervention measures its significance → a target-tail certificate tests the explanation.**

Section 3 supplies the construction/reference regime, using the relative bandwidth

$$
\lambda=\gamma h,\qquad h=2/N.
$$

At resolved widths, the construction can have a broad low-error region as lambda decreases. This does **not** imply that gradient recovery is equally easy throughout that region. A target correction can be obtainable through a combination of features while producing only a small gradient in the specified readout coordinates.

The construction and the new theorem therefore answer different questions:

- **Unrestricted sampled capacity:** how accurately can a frozen dictionary fit the observations?
- **Coefficient-budget capacity:** how much coefficient norm is needed for that fit?
- **Optimization accessibility:** how much function correction is available per unit coefficient movement, and how long does GD need to acquire it?

Gamma can affect all three. The access bound is a restriction on target-relevant curvature; it is not a mechanism separate from the spectrum.

### 1.1 What is established versus what must be measured

The following are repository evidence, not results of the proposed audit:

| Source | Relevant existing evidence | Limitation for this task |
|---|---|---|
| `expC08_anchor_rule/expC08_results.md` [R2] | Resolved construction targets exhibit a broad low-error bandwidth region; the displayed mixture includes frequencies 2, 6, 10. | Does not establish comparable capacity down to gamma 1 at every width. Does not contain this ordinary-Adam frozen-gamma intervention. |
| `expD05_scale_init_story/expD05_results.md` [R3] | Width/initialization study records learned lambda distributions and improvements with reference-scale initialization. | Use width-resolved arrays and identify the actual trainer for panel (a); pooled statistics are not a scaling law. |
| `expD26_freeze_and_readout_spectrum/expD26_results.md` [R4] | Frozen GD modal predictions agree with representative executed trajectories; slope changes can produce large changes in target-dependent learning time. | Different halo/sample conventions from the manuscript bank; polynomial-tail certificates were not evaluated. |
| `expD06_fixed_center_scales/relative_rate_results.md` [R5] | Neighboring and readout scales materially affect frozen fitting. Neighboring helps some targets/optimizers and hurts others. | The frozen solver comparison there uses Armijo/fallback rules. Do not relabel it ordinary Adam or reuse its training wrapper. |
| `parameter_scale_results.md`, `core.py`, `difference_training.py` [R6–R8] | Physical coefficient maps, allowances, encode/decode rules, initialization distinctions. | Most original runs also train slopes. Freeze the geometry explicitly in the new code. |
| `docs/scale_mismatch_evidence_ledger.md` [R1] | Explicit evidence/limitation audit. | States that the bounded-slope polynomial-tail and budget bounds have not been sharply tested. |

Useful magnitude calibration, not a promised outcome: D26 reports mixed-sine **predicted** GD steps to 1% training relative error of roughly `1.67e11`, `1.92e6`, and `7.51e4` at lambda `0.1`, `0.25`, and `2`, respectively, for its fixed rate `0.002` and core resolution `N=128` [R4]. Its representative executed modal checks do not execute those huge horizons. Larger lambda in that sweep also changes attainable approximation.

Readout scaling and neighboring are controls for the gamma intervention. We are not trying to show that gamma explains every remaining slow spectral mode. A substantial gain in trained digits is significant even when the larger-gamma result is still far from least-squares accuracy.

---

## 2. Notation and normalization contract

Use these names consistently in code and reports. Do not overload a matrix `B` and the scalar bound `B_k` without disambiguating field names.

| Symbol | Meaning |
|---|---|
| `N` | Core grid resolution: number of cells in `[-1,1]` |
| `H` | Halo centers on each side; use `H` here to avoid conflict with the readout map |
| `W=N+2H+1` | Total number of hidden neurons, excluding output bias |
| `m` | Number of training observations |
| `z_i` | Observations in `[-1,1]` |
| `x_j` | Hidden centers, possibly outside `[-1,1]` |
| `gamma` | Common positive physical slope in the primary experiment |
| `Gamma=max_j abs(a_j)` | Actual uniform slope bound in the heterogeneous theorem |
| `c=(d,w_1,...,w_W)` | Physical readout, bias first |
| `theta` | Parameters actually trained |
| `R` | Fixed invertible map `c=R theta` |
| `A` | Raw physical-readout design matrix |
| `J=A R` | Design/Jacobian in the trained coordinates |
| `K=J J^T` | Function-space curvature operator; do not materialize for large `m` |
| `L=sigma_max(J)^2` | Largest readout curvature; distinguish from the loss |
| `P_k`, `Q_k=I-P_k` | Projection onto sampled degree-at-most-`k` polynomials and its complement |
| `E_k(f)` | Relative target polynomial approximation error |
| `mu_k`, `b_k`, `B_k` | Directional access, subspace access, analytic upper envelope |
| `epsilon` | Relative error tolerance, not machine epsilon or Adam epsilon |
| `epsilon_A` | Adam's additive denominator epsilon |
| `tau_rank` | Numerical SVD cutoff; never interpreted automatically as an exact rank |
| `zeta` | Damped-GN squared-penalty coefficient |

### 2.1 Model and loss

For arbitrary real slopes and hidden biases,

$$
\widehat f_c(z)=d+\sum_{j=1}^Ww_j\tanh(a_jz+b_j),\qquad |a_j|\le\Gamma.
$$

Define

$$
A_{i0}=m^{-1/2},\qquad
A_{ij}=m^{-1/2}\tanh(a_jz_i+b_j),\qquad
y_i=m^{-1/2}f(z_i).
$$

Train the frozen linear problem

$$
\ell(\theta)=\frac12\|J\theta-y\|_2^2,
\qquad J=AR,
\qquad r=J\theta-y.
$$

This is **half empirical MSE**. The normalized vector norm `||y||` is the sample RMS of the physical target. Relative error is `||r|| / ||y||`.

All theorem norms below are Euclidean or induced operator norms unless specified. Uniform sample weights are part of the primary experiment. A weighted objective requires square-root row weighting in the target, features, and polynomial matrix alike; do not change only one of them.

### 2.2 Polynomial space and four principal measurements

Let

$$
\mathcal P_k^X=
\left\{m^{-1/2}(p(z_1),\ldots,p(z_m))^\top:\deg p\le k\right\},
$$

and let `P_k` be its Euclidean orthogonal projector. Set

$$
t_k=Q_ky,\qquad
E_k(f)=\frac{\|t_k\|}{\|y\|},\qquad
q_k=\frac{t_k}{\|t_k\|}\quad(t_k\ne0).
$$

The principal quantities are

$$
\boxed{
\mu_k=\|J^\top q_k\|^2,
\qquad b_k=\|Q_kJ\|_2^2,
\qquad b_k\le B_k.
}
$$

`E_k` is target-only at a fixed grid. `mu_k` depends on target direction, geometry, and coordinate map. `b_k` depends on geometry/map/grid but not the target. `B_k` is computed analytically from slopes and the map.

If `Q_k y=0`, there is no target-tail witness at that cutoff: its time certificate is zero. Do not divide by its zero norm. If `Q_k=0`, all such witnesses are vacuous. For distinct points, restrict ordinary cutoffs to `k <= m-2`.

---

## 3. Theorem A: bounded slopes imply weak readout access

This section restates and proves the sharp pole-rate refinement developed in this discussion. It strengthens the original supplied note's interior-ellipse envelope [S1]. Do not attribute the new constants or the target-specific theorem in Section 4 to the older PDF.

For `gamma > 0`, define

$$
\rho_\gamma=\frac{\pi}{2\gamma}+\sqrt{1+\frac{\pi^2}{4\gamma^2}},
\qquad
\beta_\gamma=\log\rho_\gamma
=\operatorname{arsinh}\!\left(\frac{\pi}{2\gamma}\right),
$$

$$
U_k(\gamma)=
\frac{4\rho_\gamma^{-k}}{\rho_\gamma-1}
\left[
\frac{1}{\sqrt{\gamma^2+\pi^2/4}}
+\frac{1}{\pi(k+1)}
\right],
\qquad
e_k(\gamma)=\min\{\tanh\gamma,U_k(\gamma)\},
\qquad e_k(0)=0.
$$

**Theorem A.** For every integer `k >= 0`,

$$
\|Q_kA\|_2^2
\le \|Q_kA\|_F^2
\le \sum_{j=1}^W e_k(|a_j|)^2
\le W e_k(\Gamma)^2.
\tag{A1}
$$

Consequently, for every unit `q` in `range(Q_k)`,

$$
\|J^\top q\|^2
\le \|Q_kJ\|_2^2
\le \|R\|_2^2\sum_j e_k(|a_j|)^2
\le \|R\|_2^2W e_k(\Gamma)^2.
\tag{A2}
$$

The bias is not counted in `W` and contributes no polynomial-tail error. Arbitrary real biases, rank deficiency, and halo centers are permitted.

### 3.1 Full proof: feature approximation from the actual tanh poles

Let `t_l=pi(l+1/2)`. The classical product for `cosh` [S2], logarithmically differentiated away from its zeros, gives

$$
\tanh z=
\sum_{\ell=0}^{\infty}\frac{2z}{z^2+t_\ell^2}
=
\sum_{\ell=0}^{\infty}
\left[\frac1{z-it_\ell}+\frac1{z+it_\ell}\right].
\tag{A3}
$$

Conjugate pairs converge locally uniformly away from poles. It suffices to approximate `phi(x)=tanh(gamma x+b)` for `gamma>0`. Negative slopes reduce by oddness and zero slopes are constant. The poles in the `x` plane are

$$
z_\ell^\pm=\frac{-b\pm it_\ell}{\gamma},
\qquad
\phi(x)=-\frac1\gamma\sum_{\ell\ge0}
\left[\frac1{z_\ell^+-x}+\frac1{z_\ell^--x}\right].
\tag{A4}
$$

**Resolvent expansion.** For `z` outside `[-1,1]`, choose `s=sqrt(z^2-1)` such that `w=z+s` satisfies `|w|>1`. Since `z=(w+w^{-1})/2` and `s=(w-w^{-1})/2`, the geometric cosine series gives

$$
\frac1{z-x}=
\frac1s\left(1+2\sum_{n\ge1}w^{-n}T_n(x)\right).
\tag{A5}
$$

`T_n(cos theta)=cos(n theta)`, so `|T_n(x)|<=1` on the interval. Truncation after degree `k` therefore has uniform error at most

$$
\frac{2|w|^{-k}}{|s|(|w|-1)}.
\tag{A6}
$$

**Uniformity in the real bias.** Put `r=|w|=e^u`, `v=|Im z|`. Writing `w=e^{u+i theta}` gives

$$
v=|\sinh u\sin\theta|\le\sinh u,
\qquad
|s|^2=\sinh^2u+\frac{v^2}{\sinh^2u}.
$$

Hence

$$
|s|^2(r-1)^2
=(r-1)^2\sinh^2u
+v^2\left(\frac{2r}{r+1}\right)^2.
\tag{A7}
$$

Both terms on the right increase with `r>1`. The least permitted value is

$$
r(v)=v+\sqrt{1+v^2},
$$

where `|s|=sqrt(1+v^2)`. Since `r^{-k}` decreases, (A6) is bounded by

$$
\frac{2r(v)^{-k}}{\sqrt{1+v^2}\,[r(v)-1]}.
\tag{A8}
$$

This bound is independent of `Re z`, hence independent of `b`.

For the paired poles define

$$
v_\ell=t_\ell/\gamma,
\quad d_\ell=\sqrt{1+v_\ell^2},
\quad \rho_\ell=v_\ell+d_\ell.
$$

Adding the resolvent truncation bounds gives

$$
\inf_{\deg p\le k}\|\phi-p\|_\infty
\le S_k(\gamma):=
\frac4\gamma\sum_{\ell=0}^{\infty}
\frac{\rho_\ell^{-k}}{d_\ell(\rho_\ell-1)}.
\tag{A9}
$$

The summands are `O(l^{-k-2})`. To justify the infinite polynomial construction, form the paired partial sums and their degree-`k` truncations. The paired feature sums converge uniformly on the interval; the remainder sums converge absolutely in uniform norm. Therefore their polynomial parts converge uniformly. The space of degree-`k` polynomials is finite-dimensional and closed, so the limit remains a degree-`k` polynomial.

**Closed-form bound on the positive series.** The function

$$
g(v)=\frac{e^{-k\operatorname{arsinh}v}}
{\sqrt{1+v^2}\,[e^{\operatorname{arsinh}v}-1]}
$$

is decreasing for `v>0`. Its samples have spacing `pi/gamma` and begin at `v_0=pi/(2 gamma)`. A decreasing-sum comparison gives

$$
S_k(\gamma)\le\frac4\gamma g(v_0)
+\frac4\pi\int_{v_0}^{\infty}g(v)\,dv.
\tag{A10}
$$

Substitute `v=sinh u` and expand `1/(e^u-1)` as a positive geometric series:

$$
\int_{v_0}^{\infty}g(v)\,dv
=\int_{\log\rho_\gamma}^{\infty}\frac{e^{-ku}}{e^u-1}\,du
=\sum_{n=k+1}^{\infty}\frac{\rho_\gamma^{-n}}n
\le\frac{\rho_\gamma^{-k}}{(k+1)(\rho_\gamma-1)}.
\tag{A11}
$$

Equations (A10)–(A11) give `S_k(gamma)<=U_k(gamma)`.

A constant equal to the midpoint of the feature's endpoint values has uniform error

$$
\frac{\tanh(b+\gamma)-\tanh(b-\gamma)}2
=\frac{\sinh(2\gamma)}{\cosh(2b)+\cosh(2\gamma)}
\le\tanh\gamma.
$$

Taking the better approximant establishes the error envelope `e_k(gamma)`.

**Projection and aggregation.** Sample one such polynomial approximant per feature, with the same `1/sqrt(m)` normalization. Its vector lies in `range(P_k)`. Consequently

$$
\|Q_kA_{:j}\|\le e_k(|a_j|).
$$

The bias column vanishes under `Q_k`; summing hidden-column errors and using operator norm at most Frobenius norm proves the first two inequalities in (A1).

To verify monotonicity in gamma, set `rho=rho_gamma`. The first term in `U_k` equals

$$
\frac8\pi\frac{\rho+1}{\rho^2+1}\rho^{-k};
$$

this and the second term decrease with `rho>1`. Since `rho_gamma` decreases with gamma, `U_k` increases with gamma, as does `tanh gamma`. Thus `e_k` is nondecreasing. The slope-cap inequality follows. Finally `Q_kJ=Q_kAR` and submultiplicativity prove (A2). ∎

### 3.2 What is sharp, and what is not

For the centered feature `tanh(Gamma x)`, its positive even Chebyshev coefficients vanish. For odd `n`, the same pole expansion gives

$$
|c_n|=\frac4\Gamma\sum_{\ell\ge0}\frac{\rho_\ell^{-n}}{d_\ell}
\ge\frac4{\sqrt{\Gamma^2+\pi^2/4}}\rho_\Gamma^{-n}.
\tag{A12}
$$

There is no cancellation in this sum. Under the Chebyshev probability measure `dx/(pi sqrt(1-x^2))`, orthogonality implies that every degree-`k` polynomial has error at least `|c_n|/sqrt(2)`, where `n` is the first odd integer exceeding `k`, so `n<=k+2`. Together with (A9), this yields the exact asymptotic exponential rate `rho_Gamma^{-k}` at fixed Gamma.

Equal-weight Chebyshev midpoint grids approximate these fixed-degree projection errors as the number of samples increases. Hence a uniformly faster degree exponent is impossible over all allowed sample designs. This does **not** assert a nontrivial `k -> infinity` statement on one fixed finite grid, where eventually `Q_k=0`.

For width, repeat a feature whose projected column is a nonzero vector `z` in all `W` hidden slots. Then `||Q_kA||^2=W||z||^2`. Thus the raw factor `W` is unavoidable without additional dictionary assumptions.

The remaining uniform prefactor, the Frobenius aggregation, and the factor `||R||^2` can be conservative. Do not claim the final numerical bound is an exact convergence law.

### 3.3 Analytic bounds that respect the actual readout map

Always store the generic theorem envelope

$$
B_k^{\mathrm{cap}}=\|R\|^2W e_k(\Gamma)^2
$$

and, if slopes differ, the sharper version

$$
B_k^{\mathrm{hetero}}=\|R\|^2\sum_j e_k(|a_j|)^2.
$$

For a diagonal map `R=diag(s_0,...,s_W)`, use

$$
B_k^{\mathrm{diag}}=\sum_{j=1}^Ws_j^2e_k(|a_j|)^2.
\tag{A13}
$$

Proof: scale each projected hidden column before taking the Frobenius bound. The possibly large bias scale does not enter this tail bound.

More generally put `u=(0,e_k(|a_1|),...,e_k(|a_W|))`. The triangle inequality on each transformed column gives

$$
b_k\le B_k^{\mathrm{columns}}:=\big\||R|^\top u\big\|_2^2.
\tag{A14}
$$

The minimum of the valid generic and columnwise bounds remains valid. Save each separately so apparent tightening is traceable.

For the anchored neighboring map with hidden part `D_diff diag(s_1,...,s_W)`, (A14) becomes

$$
B_k^{\mathrm{neighbor}}=
\sum_{j=1}^{W-1}s_j^2\,[e_k(|a_j|)+e_k(|a_{j+1}|)]^2
+s_W^2e_k(|a_W|)^2.
\tag{A15}
$$

This is still a conservative analytic envelope; it does not assume beneficial cancellation between adjacent feature tails.

### 3.4 Optional tighter pole-series evaluation and safe logs

To tighten featurewise bounds, compute a finite sum of (A9) **plus** an upper bound on the omitted positive tail. If terms `l=0,...,M-1` are included, the omitted tail is bounded by

$$
\frac{16\gamma^{k+1}}{\pi^{k+2}}
\left[
(2M+1)^{-k-2}
+\frac{(2M+1)^{-k-1}}{2(k+1)}
\right].
\tag{A16}
$$

Proof: `d_l>=v_l`, `rho_l>=2v_l`, and `rho_l-1>=v_l` bound the `l`th summand by
`16 gamma^(k+1)/pi^(k+2) * (2l+1)^(-k-2)`. Bound the decreasing-series tail by its first term plus its integral.

Do not use a truncated positive sum by itself as an upper bound. The closed form `U_k` is the default; the series is an optional sharpening, not a separate fitted theorem.

Evaluate `log U_k` using `beta=asinh(pi/(2 gamma))`, `expm1(beta)`, and a stable log-sum of the two bracket terms. Keep `log B_k` in outputs when exponentiation underflows. A mathematically tiny positive bound must not become a numerical zero/infinite-time claim by underflow.

### 3.5 Connection to the abbreviated paper statement

The main-text denominator `C_Gamma W exp(-c_Gamma k)` can use the explicit valid choices

$$
c_\Gamma=2\beta_\Gamma,
\qquad
C_\Gamma=
\left\{
\frac4{\rho_\Gamma-1}
\left[\frac1{\sqrt{\Gamma^2+\pi^2/4}}+\frac1\pi\right]
\right\}^2.
$$

Indeed, replace `1/(pi(k+1))` by `1/pi` in the bound for `U_k`. For trained coordinates include the factor `||R||^2`. These constants need not be estimated from experimental curves. The audit should use the stronger degree-dependent envelope while also saving this abbreviated-envelope certificate for a direct comparison with the paper's displayed statement.

---

## 4. Theorem B: sharp necessary-tail/access gradient-flow bound

Let `r_0=J theta_0-y != 0`. For any nonzero polynomial tail, define

$$
\delta_k=\frac{\|Q_kr_0\|}{\|r_0\|},
\qquad q_k^{(0)}=\frac{Q_kr_0}{\|Q_kr_0\|},
\qquad \mu_k^{(0)}=\|J^\top q_k^{(0)}\|^2.
$$

For `0<epsilon<1`, let `T_epsilon` be the first time unit-rate Euclidean gradient flow

$$
\dot\theta=-J^\top(J\theta-y)
$$

achieves `||r(T)|| <= epsilon ||r_0||`. Set it to infinity if the tolerance is unattainable. Define

$$
C_\epsilon=\frac{\log(1/\epsilon)}{(1-\epsilon)^2}.
$$

**Theorem B.**

$$
\boxed{
T_\epsilon
\ge C_\epsilon\sup_k
\frac{[\delta_k-\epsilon]_+^2}{\mu_k^{(0)}}
\ge C_\epsilon\sup_k\frac{[\delta_k-\epsilon]_+^2}{b_k}
\ge C_\epsilon\sup_k\frac{[\delta_k-\epsilon]_+^2}{B_k}.
}
\tag{B1}
$$

For zero initialization, `delta_k=E_k(f)`, and the sign of the target tail does not affect `mu_k`.

Positive numerator divided by zero means infinity. A zero numerator contributes zero, including when its denominator is zero. The coefficient `C_epsilon` is the largest universal prefactor for the displayed directional ratio.

### 4.1 Full proof

**Necessary displacement.** Take any unit vector `q`, and put

$$
\delta=\frac{|\langle q,r_0\rangle|}{\|r_0\|},
\qquad\mu=\|J^\top q\|^2.
$$

At a time reaching tolerance, `J(theta_T-theta_0)=r_T-r_0`. Thus

$$
[\delta-\epsilon]_+\|r_0\|
\le |\langle q,J(\theta_T-\theta_0)\rangle|
\le\sqrt\mu\,\|\theta_T-\theta_0\|.
\tag{B2}
$$

If `mu=0` and the left side is positive, this component cannot be changed, so the tolerance cannot be reached.

**Sharp displacement estimate.** Let `K=J J^T`, take an orthonormal eigenbasis `u_i` including zero eigenvalues `nu_i`, and write `r_0=sum_i a_i u_i`. Solving the linear differential equation and integrating the parameter gradient give

$$
r(t)=e^{-tK}r_0,
\qquad
\|\theta(t)-\theta_0\|^2
=\sum_{\nu_i>0}a_i^2\frac{(1-e^{-t\nu_i})^2}{\nu_i}.
\tag{B3}
$$

For the second identity, the vectors `J^T u_i/sqrt(nu_i)` are orthonormal when `nu_i>0`; zero eigenvalues produce zero parameter motion.

At a finite first hitting time `T`, continuity gives `||r(T)||=epsilon||r_0||`. Put

$$
p_i=a_i^2/\|r_0\|^2,\quad z_i=e^{-2T\nu_i},
\quad \sum_i p_i=1,\quad \sum_i p_i z_i=\epsilon^2.
$$

Define

$$
F(z)=\frac{2(1-\sqrt z)^2}{-\log z},\quad 0<z<1,
\qquad F(0)=F(1)=0.
$$

Then

$$
\frac{\|\theta(T)-\theta_0\|^2}{T\|r_0\|^2}
=\sum_i p_iF(z_i).
\tag{B4}
$$

To verify concavity, set `s=-log(z)/2` and `h(s)=(1-e^{-s})^2/s`. Direct differentiation gives

$$
F''(z)=\frac{h''(s)+2h'(s)}{4z^2},
$$

$$
h''(s)+2h'(s)=
\frac{2e^{-2s}}{s^3}
(s+1-e^s)\big[(s-1)e^s+1\big]\le0.
\tag{B5}
$$

The first factor in parentheses is nonpositive. The second vanishes at zero and has derivative `s e^s>=0`, so it is nonnegative. Hence `F` is concave, including its continuous endpoint extension. Jensen in (B4) gives

$$
\|\theta(T)-\theta_0\|^2
\le T\|r_0\|^2F(\epsilon^2)
=T\|r_0\|^2\frac{(1-\epsilon)^2}{\log(1/\epsilon)}.
\tag{B6}
$$

Combine (B2) and (B6), choose `q=q_k^(0)`, and maximize over `k`. The remaining inequalities use `mu_k^(0)<=b_k<=B_k`. No claim that the evolving residual remains polynomial-orthogonal is required. ∎

### 4.2 Sharpness and the reader-facing statement

Use two samples `(-1,1)`, one hidden feature `tanh(gamma x)`, an output bias, raw coordinates, and

$$
r_0=q=\frac1{\sqrt2}(-1,1)^\top.
$$

Then `P_0q=0`, `Kq=mu q`, `mu=tanh(gamma)^2`, and

$$
T_\epsilon=\frac{\log(1/\epsilon)}\mu
=C_\epsilon\frac{(1-\epsilon)^2}\mu.
$$

Thus the universal prefactor in (B1) cannot be increased. This does not make the bound exact for broad spectral mixtures.

The main paper may drop `(1-epsilon)^(-2)>=1`, retaining `log(1/epsilon)`. All computations in this audit should retain the sharper prefactor and explicit envelope.

### 4.3 General initialization and target-relative tolerances

The formal theorem uses error relative to `||r_0||`. The training plots use error relative to `||y||`. For a fixed target-relative tolerance `epsilon_target`, compute

$$
\epsilon_{\mathrm{res}}
=\frac{\epsilon_{\mathrm{target}}\|y\|}{\|r_0\|}.
\tag{B7}
$$

If the initial error already meets the target tolerance, hitting time is zero. Otherwise `0<epsilon_res<1`, and use `epsilon_res`, `delta_k`, and `mu_k^(0)` in (B1). Save both tolerance normalizations.

The original target-tail quantities should still be logged as comparable structural measurements, but they are not automatically the numerator of a nonzero-start time certificate.

---

## 5. Theorem C: genuine discrete-GD certificates

**Do not plot gradient-flow time as GD iterations.** This section supplies both the exact recurrence and discrete lower bounds for the actual optimizer.

Use constant-step GD

$$
\theta_{n+1}=\theta_n-\eta J^\top(J\theta_n-y),
\qquad 0<\eta L_0<1,
\qquad L_0\ge\|J\|^2.
$$

The primary proposed rate is `eta=0.5/L`, so the strict restriction is satisfied. A numerical estimate of `L` is not an interval-certified upper bound; record this distinction when labeling certificates.

### 5.1 Exact spectral prediction

With the spectral notation of (B3),

$$
\boxed{
\|r_n\|^2=\sum_i a_i^2(1-\eta\nu_i)^{2n}.
}
\tag{C1}
$$

Zero modes contribute constant energy. For a thin SVD, add `||r_0-UU^T r_0||^2` explicitly. Never discard unresolved residual mass and call the remainder a full-target prediction.

**Proof.** Multiplying the coefficient update by `J` gives `r_{n+1}=(I-eta K)r_n`. Diagonalizing `K` proves (C1). ∎

Use `log1p(-eta*nu_i)` and exponentials/log-sum-exp for large horizons. Handle `n=0` separately. Predictions on a retained numerical SVD are labeled as predictions for that numerical model, not exact knowledge of the original real-valued dictionary.

### 5.2 Explicit general-residual certificate with the logarithmic tolerance factor

The following is an implementation-oriented corollary **derived in this handoff** from Theorem B. It avoids using an unsupported `flow time / eta` conversion.

Define

$$
\chi=\eta L_0\in(0,1),
\qquad
\kappa_\chi=\frac{-\log(1-\chi)}\chi.
$$

If GD reaches relative-to-initial-residual error `epsilon` at integer step `N_epsilon`, then

$$
\boxed{
N_\epsilon\ge
\left\lceil
\frac{C_\epsilon}{\eta\kappa_\chi}
\sup_k\frac{[\delta_k-\epsilon]_+^2}{\mu_k^{(0)}}
\right\rceil.
}
\tag{C2}
$$

Replace `mu_k^(0)` by `b_k` or `B_k` for the subspace/analytic certificates. Apply zero-numerator conventions before taking ceilings. When `chi=1/2`, `1/kappa_chi=1/(2 log 2)`, approximately `0.72135`.

**Full proof.** Define the positive-semidefinite effective generator

$$
K_\eta=-\log(I-\eta K),
$$

by spectral calculus. Its eigenvalues are `ell_i=-log(1-eta nu_i)>=0`, including zero when `nu_i=0`. The exact discrete residual is

$$
r_n=e^{-nK_\eta}r_0.
$$

Choose any matrix `J_eta` with `J_eta J_eta^T=K_eta`. Gradient flow for the auxiliary linear problem with design `J_eta`, zero coefficient start, and target `-r_0` has initial residual `r_0` and residual `e^{-tK_eta}r_0`. Its first real-valued hitting time cannot exceed the first integer hitting time of GD.

Theorem B, which was proved for an arbitrary real design, therefore yields

$$
N_\epsilon\ge C_\epsilon\sup_k
\frac{[\delta_k-\epsilon]_+^2}{q_k^{(0)\top}K_\eta q_k^{(0)}}.
\tag{C3}
$$

The function `[-log(1-x)]/x` is increasing on `[0,1)`: its positive power series is `sum_{j>=0} x^j/(j+1)`. Therefore, for `nu<=L_0`,

$$
-\log(1-\eta\nu)\le\eta\kappa_\chi\nu,
\qquad K_\eta\preceq\eta\kappa_\chi K.
$$

Consequently the denominator of (C3) is at most `eta kappa_chi mu_k^(0)`. Substitution and the integer nature of `N_epsilon` prove (C2). ∎

This proof does not claim that the artificial coefficient trajectory is the original GD trajectory; only their residuals coincide at integer times. The additional relaxation in (C2) need not be sharp for a broad spectrum. In the one-eigenvalue example with `L_0=nu`, it is exact up to the integer ceiling.

**Optional tighter spectral certificate.** Compute the denominator in (C3) directly from the SVD and save it under a distinct label. This uses more spectral information than the slope-only certificate. Do not present it as the uniform analytic theorem.

### 5.3 Direct finite-step displacement check

An independent derivation, useful as a test of (C2), is

$$
\|\theta_n-\theta_0\|^2
=\sum_{\nu_i>0}a_i^2
\frac{[1-(1-\eta\nu_i)^n]^2}{\nu_i}.
$$

Hence define

$$
G_n(\eta,L_0)=
\max_{0\le\nu\le L_0}
\frac{[1-(1-\eta\nu)^n]^2}{\nu},
\tag{C4}
$$

with value zero at `nu=0`. If tolerance is reached at step `n`, (B2) gives

$$
G_n(\eta,L_0)\ge
\sup_k\frac{[\delta_k-\epsilon]_+^2}{\mu_k^{(0)}}.
\tag{C5}
$$

Proof: sum the geometric coefficient updates in the right singular basis; bound each summand by `G_n`, then apply (B2). ∎

For a formal lower-bound calculation, the maximization must be upper-bounded reliably. A coarse grid underestimates the maximum and can create a false certificate. Use (C2) as the straightforward primary implementation; (C4)–(C5) are optional sharpening/validation.

### 5.4 Pure polynomial-tail probe: exact mean-access lower bound

For a normalized initial residual `q`, put `mu=q^T Kq`. Convexity of `(1-eta nu)^(2n)` on the stable interval gives

$$
\|r_n\|/\|r_0\|\ge(1-\eta\mu)^n.
$$

Thus

$$
N_\epsilon\ge
\left\lceil\frac{\log(1/\epsilon)}{-\log(1-\eta\mu)}\right\rceil,
\qquad 0<\eta\mu<1.
\tag{C6}
$$

For a unit polynomial-tail probe, `mu<=b_k<=B_k`; substitute an upper bound only when its product with eta is below one. This pure-probe statement is not a substitute for the general target-tail numerator. A tiny target tail must not be silently normalized to unit amplitude and interpreted as a full-target hitting-time bound.

---

## 6. Capacity, readout norms, and what initialization does

### 6.1 Exact sampled capacity versus optimization

Let `Pi` project onto `range(J)`. For every readout,

$$
\|J\theta-y\|^2
=\|(I-\Pi)y\|^2+\|J\theta-\Pi y\|^2.
\tag{D1}
$$

Proof: the two residual components are orthogonal. ∎

Moreover,

$$
J^\top(J\theta-y)=J^\top(J\theta-\Pi y).
\tag{D2}
$$

Thus exact projection of the target removes the irreducible component without changing the gradient sequence for prescribed GD or Adam schedules and identical initial optimizer states. With a truncated numerical projector, this identity is approximate; validate its discrepancy.

Capacity diagnostics are supporting controls. **Do not plot their least-squares floor on the main trained-precision panel, and do not normalize the headline gain by the total least-squares gap.**

### 6.2 Norm-budget consequence, including other norms

At zero initialization define

$$
\mathcal E_J(R_0)=\min_{\|\theta\|_2\le R_0}
\frac{\|J\theta-y\|}{\|y\|}.
$$

For `q_k=Q_ky/||Q_ky||`, Cauchy–Schwarz gives

$$
\boxed{
\mathcal E_J(R_0)\ge
\sup_k\left[E_k(f)-\frac{R_0\sqrt{\mu_k}}{\|y\|}\right]_+.
}
\tag{D3}
$$

Proof: `||Jtheta-y||>=|q_k^T(Jtheta-y)|>=||Q_ky||-||J^Tq_k|| ||theta||`, then normalize and maximize. ∎

Consequently a tolerance requires

$$
\|\theta\|_2\ge\|y\|\sup_k
\frac{[E_k(f)-\epsilon]_+}{\sqrt{\mu_k}}.
\tag{D4}
$$

For a physical coefficient budget use `A` and `c`, not `J` and `theta`. More generally a norm `||theta||<=R_0` uses its dual norm `||J^Tq||_*` in place of `sqrt(mu)`. In particular an individual coefficient cap is an `l_infinity` constraint and pairs with an `l_1` gradient norm. A maximum coefficient around 20 is **not** an `l_2` budget of 20.

Log native and physical `l_1`, `l_2`, and `l_infinity` norms; initially measure the budgets rather than impose an arbitrary cap. A large required norm can coexist with exact representability.

For selected cells, compute the actual `l_2` norm-budget curve via the SVD ridge path. For zero start, if `J=U diag(sigma) V^T`, the constrained minimizer is represented by

$$
\theta_\zeta=V\operatorname{diag}\!\left(\frac{\sigma_i}{\sigma_i^2+\zeta}\right)U^\top y,
$$

where the nonnegative multiplier is chosen so `||theta_zeta||=R_0` when the constraint is active. This follows from the Lagrange-multiplier normal equation. Use direct least squares for the inactive case and account for null residual energy.

### 6.3 Zero versus Xavier

Readout initialization changes `r_0`, not the frozen Hessian `J^T J`. Training from `theta_0` is equivalent, after shifting coefficients, to zero-initialized increment training against `y-Jtheta_0`. For constant-step GD the stability interval and per-mode factors do not depend on initialization; residual loadings and hitting times do.

Do not transfer this equivalence to the unchanged original target or claim Adam trajectories are initialization-independent. The primary zero start is chosen to identify the initial correction with the target and to match initial functions across gamma.

---

## 7. Proposition D: the one-step damped-GN accessibility probe

For a fixed residual `r` and penalty `zeta>0`, solve

$$
\Delta\theta_\zeta=
\arg\min_d\left\{\frac12\|r+Jd\|^2+\frac\zeta2\|d\|^2\right\}.
$$

Then

$$
\boxed{r_\zeta^+=\zeta(K+\zeta I)^{-1}r.}
\tag{E1}
$$

**Proof.** The positive-definite normal system gives `d=-(J^T J+zeta I)^{-1}J^T r`. In a singular basis, `Jd=-K(K+zeta I)^{-1}r`, proving the formula. ∎

For a unit probe `q`, define the remaining amplitude

$$
\mathcal R(q;\zeta)=\|\zeta(K+\zeta I)^{-1}q\|.
$$

With `mu=q^T Kq`,

$$
\boxed{
\mathcal R(q;\zeta)\ge\frac\zeta{\mu+\zeta}.
}
\tag{E2}
$$

If `q` belongs to the polynomial tail, the same inequality holds with `mu` replaced by `b_k` or `B_k`.

**Proof.** Write `q=sum beta_i u_i`, `sum beta_i^2=1`. Then

$$
\mathcal R(q;\zeta)^2
=\sum_i\beta_i^2\left(\frac\zeta{\nu_i+\zeta}\right)^2
\ge\left(\frac\zeta{\sum_i\beta_i^2\nu_i+\zeta}\right)^2
$$

by convexity of `x -> zeta^2/(x+zeta)^2`. Equality occurs on one eigenspace. ∎

At curvature `nu=zeta`, one step halves the mode amplitude. Therefore damping is a **soft curvature cutoff**, not a cutoff in polynomial degree or Fourier frequency. Halving a unit probe requires `zeta<=mu`, which is necessary but not sufficient.

Normalize relative damping by

$$
\varrho=\zeta/\|J\|^2,
\qquad\widehat\mu=\mu/\|J\|^2.
$$

Then `R(q;varrho L)>=varrho/(widehat_mu+varrho)`. If reusing an older repository axis `alpha=sqrt(zeta)/sigma_max`, note that **varrho=alpha^2**; label the convention explicitly.

As `zeta` tends to zero,

$$
\mathcal R(q;\zeta)\longrightarrow\|(I-\Pi)q\|.
$$

The limiting remainder is the probe's unrepresentable component. The approach to that limit diagnoses small positive curvatures. An isolated polynomial tail may be unrepresentable even when the full target is representable; always show full-target probes as well.

**Protocol:** one step from the same original residual for each damping, not sequential warm starts through the damping ladder. No adaptive GN policy or line search. In frozen linear coordinates Newton and GN have the same Hessian, and the exact undamped fitted step is the least-squares projection. This probe is not a new optimizer benchmark.

Use the SVD filter directly or an augmented QR solve of `[J; sqrt(zeta) I] d ≈ [-r;0]`; do not explicitly invert a rounded Gram matrix. Small-damping accuracy must be validated. All penalties are in the chosen coordinates; identity damping across different maps is not an identical physical regularizer.

---

## 8. Gamma/width interpretation without an unsupported necessity claim

At fixed `Gamma`, the squared-access envelope has the exponential factor

$$
e^{-2\beta_\Gamma k},\qquad
\beta_\Gamma=\operatorname{arsinh}(\pi/(2\Gamma)).
$$

At large Gamma, `beta_Gamma ~ pi/(2 Gamma)`. Therefore, when relevant corrections have `k=kappa W`, this exponential factor is `exp(-Theta(W))` for fixed Gamma and `exp(-Theta(1))` for `Gamma=gW`.

This is a statement about the exponent in an **upper bound on access**, not an automatic lower bound on actual access in the large-slope case. Do not infer efficient learning from an upper bound that ceases to be small.

The relevant degree comes from the target and the accuracy schedule. If on the grids under study

$$
D_k\asymp e^{-\beta_f k},\qquad \epsilon_W\asymp e^{-sW},
$$

then a cutoff just before the target tail becomes negligible satisfies `k_W=(s/beta_f)W+O(1)`. If `D_k>=d_-exp(-beta_f k)`, choose

$$
k_W=\left\lfloor\frac1{\beta_f}\log\frac{d_-}{2\epsilon_W}\right\rfloor,
$$

so `D_{k_W}>=2epsilon_W`. With raw coordinates and fixed Gamma, the ratio in the time bound grows as at least a constant times

$$
W^{-1}e^{2(\beta_\Gamma-\beta_f)k_W},
$$

when `beta_Gamma>beta_f`, with the tolerance factor retained. This follows by substituting the two bounds; it is not inferred from the denominator alone. Polynomially growing coordinate-map factors change polynomial prefactors, not this positive exponential rate.

Classical analytic approximation supplies geometric **upper** bounds, not a universal geometric lower tail or a theorem that polynomial degree is neural width [S4]. Fixed-frequency entire targets can converge faster; polynomial targets terminate. At fixed target/tolerance, the required degree need not grow with W. Measure `E_k` and the maximizing degree instead of forcing `k=W`.

For this coding task the finite-width question is primary: does gamma change access and trainable precision for corrections the target actually needs? The width-asymptotic corollary is a separate follow-up. Do not attempt to manufacture its premises from the plotted construction plateau.

---

## 9. Computing E_k, mu_k, b_k, and B_k

### 9.1 Conceptual algorithm

Construct sampled Chebyshev columns in increasing degree,

$$
V_{i\ell}=m^{-1/2}T_\ell(z_i),\qquad \ell=0,\ldots,K_{\max}.
$$

Compute **unpivoted** QR. The first `k+1` orthonormal columns span sampled degree-at-most-`k` polynomials. Chebyshev columns are a basis choice, not a change of sample weighting. Do not replace empirical projection by a Chebyshev-weighted integral or a DCT truncation.

If `U_k` denotes these first columns,

$$
t_k=y-U_k(U_k^\top y),\quad
Z_k=J-U_k(U_k^\top J),
$$

$$
E_k=\|t_k\|/\|y\|,\qquad
\mu_k=\|J^\top(t_k/\|t_k\|)\|^2,\qquad
b_k=\sigma_{\max}(Z_k)^2.
$$

`b_k` is the **largest**, not the smallest, singular value of the projected feature matrix. Never compute a condition number and substitute it for one of these quantities.

### 9.2 Preferred implementation: Householder-transformed tails

Subtraction of almost equal vectors is avoidable. Let `O` be the full orthogonal transformation defined implicitly by the Householder QR of `V`. Apply

$$
\widehat y=O^\top y,\qquad \widehat J=O^\top J.
$$

Retain **all m rows**, including the complementary rows beyond `K_max+1`. Do not use only an economical polynomial coefficient matrix and discard the remaining target energy.

With zero-based slices,

```python
v = y_hat[k + 1:]
F = J_hat[k + 1:, :]
E_k = norm(v) / norm(y)
mu_k = squared_norm(F.T @ v) / squared_norm(v)
b_k = largest_singular_value(F)**2
```

Proof: the trailing transformed rows are coordinates in the orthogonal complement of the first `k+1` sampled polynomial columns, and orthogonal transformations preserve vector and singular norms.

Use raw Householder reflectors and LAPACK `ORMQR`/equivalent to apply `O^T` without forming a dense `m x m` matrix [S5–S6]. For tiny unit tests, explicit full `O` is convenient and should agree. Confirm the installed library API; do not assume an economic-Q return includes the complement.

### 9.3 Efficient reuse

- QR depends only on observations and maximum degree: cache it per grid.
- Target transforms and `E_k` are independent of gamma/map: cache per target/grid.
- Transform the raw `A` once per gamma; obtain `J_hat=A_hat R` by the map.
- `b_k` is independent of target at a fixed dictionary/map; cache it.
- Evaluate `mu_k` and positive tail energies across many cutoffs with backward suffix accumulation in transformed coordinates. Sum the deep tail first; avoid obtaining tiny tails by subtracting a long leading partial sum from a large total.
- Compute `b_k` initially at every eighth degree and near maximizing certificate degrees, then refine where needed. A full SVD at every degree/target is unnecessary.
- Do not evaluate via `J_hat.T@J_hat - leading_part.T@leading_part` when the answer is tiny. That repeats the cancellation problem in Gram form.
- Apply the same transform to `r_0` for nonzero initialization. Store target-based and residual-based quantities separately.

### 9.4 Measured slack, not fitted constants

Record

$$
s_k=\|Q_kJ\|_F^2,
\qquad
\mu_k\le b_k\le s_k\le B_k
$$

when using one of the Frobenius-based analytic bounds above. For nonzero values,

$$
\frac{B_k}{\mu_k}
=\frac{B_k}{s_k}\frac{s_k}{b_k}\frac{b_k}{\mu_k}.
$$

The factors separate analytic feature-envelope slack, aggregation slack, and target-direction mismatch. This is the finite-dictionary tightness audit. The exponent's worst-case optimality does not make these factors one.

Also report

$$
\widehat\mu_k=\mu_k/\|J\|^2,
\qquad \widehat b_k=b_k/\|J\|^2,
\qquad \widehat B_k=B_k/\|J\|^2.
$$

These ratios remove uniform global readout scaling. They are not substitutes for raw quantities in unit-rate flow certificates.

### 9.5 Capacity and spectra

Use an SVD of `J`, not eigenvalues of an explicitly formed `J^T J`. Save singular values and target/initial-residual left-singular coefficients. Record projection residual norms with a stable residual/complement calculation; do not infer a tiny residual by subtracting nearly equal squared norms.

Refits must preserve every preprocessing choice in metadata (feature centering, column scaling, cutoff, bias recovery). Different coordinate cutoffs need not select the same numerical span. Exact invariance under invertible maps is a training-vector statement; numerical min-norm solutions and predictions outside the samples can differ.

Capacity eligibility for an optimization-only hitting-time comparison is checked on the **full target**, not solely on `Q_k y`.

---

## 10. Exact readout maps and initialization ablations

### 10.1 Reference allowances and indexing

Reuse the checked `core.geometry(N)` allowances, frozen at `lambda_ref=0.25`, and export the resulting arrays. It supplies a bias allowance `alpha_0` and one positive allowance per hidden neuron, including special corrected-halo slots [R7]. Do not substitute one uniform scalar for this map while keeping its label.

Within a width, allowances stay fixed as gamma varies. Recomputing them at each gamma would be a different compound intervention and must be labeled separately.

Let `D_diff` satisfy

$$
(D_{\rm diff}q)_1=q_1,\qquad
(D_{\rm diff}q)_j=q_j-q_{j-1}\ (j\ge2),
$$

and let `s_j=sum_{l=1}^j alpha_l` over hidden neurons only.

| Map ID | Hidden coefficients | Bias |
|---|---|---|
| `raw` | `w=theta_hidden` | `d=theta_0` |
| `collective` | `w=diag(sqrt(alpha)) theta_hidden` | `sqrt(alpha_0) theta_0` |
| `individual` | `w=diag(alpha) theta_hidden` | `alpha_0 theta_0` |
| `collective_neighbor` | `w=D_diff diag(sqrt(s)) theta_hidden` | `sqrt(alpha_0) theta_0` |
| `individual_neighbor` | `w=D_diff diag(s) theta_hidden` | `alpha_0 theta_0` |

These correspond to `scaled`, `parameter_scale`, `scaled_differences`, and `parameter_differences` in the branch, plus raw [R8]. Scale **before** differencing. Keep the final anchor; do not apply a second neuron allowance after decoding.

The basis identity is

$$
\sum_jw_j\phi_j
=\sum_{j<W}q_j(\phi_j-\phi_{j+1})+q_W\phi_W,
\qquad q_j=\sum_{\ell\le j}w_\ell.
$$

Use this identity to test indexing and evaluation. Matrix materialization for diagnostics is allowed; training may use exact structured encode/decode/pullback instead. The resulting gradient must match `J^T r`.

Secondary controls on selected cells: `uniform_sqrt_h` with unscaled bias, unscaled bias within each reference map, and ordinary rather than corrected-halo allowances. These are not all required in the initial full sweep.

### 10.2 Physical initializations

Primary: `c_0=0`, including bias.

Nonzero ablations use a paired standard Gaussian draw `xi` and `sigma_X=sqrt(2/(W+1))`:

| Init ID | Physical hidden coefficients |
|---|---|
| `sqrt_alpha_xavier` | `sqrt(alpha_j) * sigma_X * xi_j` |
| `alpha_xavier` | `alpha_j * sigma_X * xi_j` |
| `physical_xavier` (secondary) | `sigma_X * xi_j` |
| `signed_envelope` (reproduction only) | `alpha_j * sign(xi_j)` |

Bias is zero. For each draw, compute `theta_0=R^{-1}c_0` in every coordinate map. Do not draw fresh neighboring coordinates. Compare the same physical coefficients across gamma within a seed; log the resulting initial function norm because nonzero initial functions change with gamma. Zero initialization removes that confound.

The existing common initializer does **not** implement an independently sampled alpha-Xavier family [R7]. Existing individual-coordinate experiments often re-encode square-root-alpha physical initializations instead [R6]. Add the new family explicitly in the new experiment without silently changing legacy entry points.

The legacy initializer also absorbs random slope signs into physical readouts. Reproductions must retain those stored signs; the new positive-common-slope experiment should use the formulas above and identify the initialization as a new paired draw, not claim seedwise identity to a legacy trajectory.

### 10.3 Scalar rescaling sanity test

For `c=s theta`, `s>0`, plain GD in theta has physical effective rate `eta_c=s^2 eta_theta`.

For ordinary Adam with zero moment states, matched betas, no weight decay, and epsilon outside the square root, exact physical trajectory equivalence is obtained with

$$
\eta_\theta=\eta_c/s,\qquad
\epsilon_{A,\theta}=s\epsilon_{A,c},\qquad
\theta_0=c_0/s.
$$

Proof: native gradients, first moments, and second moments scale by `s`, `s`, and `s^2`; substitute into the Adam update. This is a test of implementation and units, not a claim of invariance under neighboring. A non-diagonal map changes coordinatewise Adam genuinely.

---

## 11. Experimental stages and proposed defaults

The following numerical choices are a **proposed execution plan**, not inherited experimental findings. Freeze the configuration before each campaign. Preserve all negative and unresolved outcomes.

### Stage 0 — Reproduction inventory and inexpensive tests

1. Record the checked source commit and local working diff. Inspect existing artifacts before creating a new experiment number.
2. Reproduce the geometry, scales, encode/decode, target formulas, and one small frozen-GD modal check from the existing code.
3. Run the unit tests in Section 15.
4. Produce a smoke-test report showing that diagnostics do not mutate training, ordinary Adam is actually used, and zero geometry movement is exact.
5. Reserve a new descriptive experiment directory; do not overwrite D06, D26, or the evidence ledger.

### Stage 1 — Offline theorem and feasibility screen

**Purpose:** identify numerically resolvable necessary tails and nonvacuous certificates before running long optimization.

Primary geometry:

- `N=512`, `h=2/N`.
- `H=ceil(sqrt(N))=23`.
- Centers `x_j=-1+jh`, `j=-H,...,N+H`.
- `W=N+2H+1=559` hidden neurons. Do not call this total width 512.
- Common physical slopes `gamma=[1,2,4,8,12,16,24,32,48,64,96]`.
- Hidden biases exactly `b_j=-gamma*x_j`.
- Uniform endpoint-inclusive training grid `m=16N+1`.
- Independent evaluation grid: 32,768 midpoints on `[-1,1]`.
- Separate tuning-validation grid: 4,096 points `-1+2(i+0.37)/4096`, `i=0,...,4095`. Log the grid; do not choose schedules on the final evaluation grid.
- Start with `K_max=min(256,m-2)`; expand to 512 only if the strongest useful certificate is boundary-limited and precision remains validated.

Primary target registry (explicit IDs prevent silent mixture substitutions):

| Target ID | Physical formula | Role |
|---|---|---|
| `sine_mix_2_6_10` | `sin(2*pi*x)+0.5*sin(6*pi*x)+0.25*sin(10*pi*x)` | Match the displayed construction-side mixture [R2]. |
| `exp_sin_3pi` | `exp(sin(3*pi*x))` | Match the second displayed construction target [R2]. |
| `runge_25` | `1/(1+25*x*x)` | Target with a meaningful high-degree tail. |
| `quadratic` | `sqrt(5)*x*x` | Negative control: target tail vanishes beyond degree 2. |
| `sine_2pi` | `sqrt(2)*sin(2*pi*x)` | Simple analytic target; no assumption that its certificate must be large. |

For a D06 reproduction use a distinct `mixed_D06` ID for `[sin(2*pi*x)+0.1*sin(20*pi*x)]/sqrt(0.505)`. For a D26 reproduction use a distinct `mixed_D26` ID with the `14*pi` third component. Never alias these as one target called `mixed`.

Do not silently renormalize target amplitudes. Relative errors normalize by the sampled target norm; Adam still sees the physical loss amplitude. Log train, validation, and evaluation target norms. A unit-RMS-target comparison, if later desired, is a named secondary intervention.

Compute target `E_k`, all-map access envelopes, measured directional access, selected subspace norms, spectra, residual loadings, and capacity diagnostics. Predeclare target-relative tolerances `[1e-2,1e-4,1e-6,1e-8,1e-10,1e-12]`; report which are numerically accessible and which certificates are useful. The main-figure tolerance can be selected by a declared pilot rule, but retain all pilot results and freeze the selection before the confirmation runs.

**Outputs:** offline scan, precision report, candidate gamma intervals where target accuracy is attainable, and a short recommendation for representative executed GD checks. No claim of significance from this screen alone.

### Stage 2 — Zero-start gamma intervention

**Purpose:** show whether increasing gamma buys trained digits under a fixed readout parameterization.

Run the same gamma bank with:

- GD, fixed `eta=0.5/L`; secondary constant-rate multiplier checks at `0.25/L` and `0.9/L` on representative cells.
- Ordinary Adam with the tuning policy in Section 12.
- The five readout maps, initially zero readout only.
- Budgets 10k, 50k, and 200k updates, with representative longer continuations.

Prioritize a diagnostic gamma subset `[1,4,16,64]` if the initial full-bank estimate exceeds the approved compute budget. Expand only after verifying data and memory costs. Zero-start frozen problems are deterministic conditional on arithmetic; do not invent seed confidence intervals for them. Repeated hardware/kernel runs are numerical reproducibility checks, not target/initialization replication.

All primary training runs are on the original full target, not projected targets or synthetic unit tails. Offline projected-target and correction-task experiments receive distinct IDs.

**Main metric:** independent-grid relative error after fixed updates. Report paired digit gain at each map and budget. No least-squares line in the main significance plot.

### Stage 3 — Initialization and coordinate robustness

**Purpose:** test whether the effect survives realistic initialization and known readout-coordinate issues.

Add `sqrt_alpha_xavier` and fresh `alpha_xavier` with paired seeds `[0,1,2,3,4]` on the declared representative gamma/target cells, then expand if results require it. Encode the same physical draw into all maps. Recompute residual-based time certificates for every nonzero start.

Use selected controls for bias and halo allowances and the uniform `sqrt(h)` readout map. Do not infer an effect of gamma from simultaneously changing initialization, the map, and its LR tuning.

### Stage 4 — Quantitative GD certificate verification

**Purpose:** measure how much actual learning time the theorem certifies.

For each declared target-relative tolerance, save:

- true executed GD first hitting step, or an interval if evaluated sparsely;
- exact-model spectral hitting-time prediction and its retained-spectrum/precision status;
- analytic-envelope lower bound from (C2);
- subspace-access lower bound using `b_k`;
- measured-direction lower bound using `mu_k^(0)`;
- optional effective-generator certificate (C3), clearly labeled as more spectrum-dependent;
- maximizing `k`, necessary tail, denominator, LR, and tolerance normalization.

Search monotone spectral curves by bracketing plus integer bisection; cap extrapolation and store `log10(predicted_steps)` rather than overflow. Separately store exact integer counts when representable. A run that never reaches tolerance by budget gives only `N_hit > budget`, not `N_hit=infinity`.

Use the same target and one declared map for the banner's panel (c), preferably the corresponding GD line in panel (b). Restrict optimization-only claims to configurations where the full target is attainable at that tolerance within the validated diagnostic. Do not silently remove infeasible cases from tables; mark them explicitly.

Also test common pure polynomial probes at degrees `[16,32,64,128]`, using cutoff `k=degree-1`. These verify structural degree access and (C6) independently of target amplitude. They are a supporting mechanism test, not the full-target significance result.

### Stage 5 — One-step damping audit

**Purpose:** determine the curvature scale needed to recover the same correction at different gamma.

Use unit target tails at selected resolved cutoffs, the full normalized target, and one shared saved residual selected by a prespecified checkpoint rule. Keep the physical correction identical across gamma. The tail and full-target tasks must be distinguished because their span overlap can differ.

Start with `varrho=10^0,10^-1,...,10^-24`, `zeta=varrho*L`. Extend only as numerical accuracy permits. Compute one step independently at each value. Save remaining norm, squared energy, span-overlap estimate, native and physical displacement norms, and the measured/analytic lower curves from (E2).

Do not run these steps inside GD/Adam training or use the damped solution as an initializer.

### Stage 6 — Width and evidence linkage

**Purpose:** connect the observed finite-width gamma effect to refinement.

Repeat representative frozen comparisons at core `N=[128,256,512,1024]`, with the same declared halo rule and observation density. Compare fixed physical gamma `[1,4]` with `gamma=0.25/h`. Report actual `W`, not `N`, on a width axis.

Use two separate accuracy policies:

1. Fixed target-relative tolerances.
2. The measured construction/reference accuracy schedule before its recovery floor becomes dominant.

Record the empirical maximizing degree `k_*`; do not force a linear fit or assume `k_*=W`. Tail decay faster than geometric or a fixed tolerance can make the degree grow differently.

Panel (a) is a separate end-to-end observation. Reuse validated width-resolved D05 or manuscript training evidence where available. If insufficient, run a clearly specified plain baseline width sweep; do not pass those moving-geometry trajectories off as frozen-theorem tests. Label the actual optimizer and initialization used in this panel.

---

## 12. Training and tuning protocols

### 12.1 GD

Use the actual gradient `J.T @ (J@theta-y)` or an autodiff implementation proven equivalent. Freeze every hidden parameter; a frozen computation graph is preferable to a trainable geometry with rate zero. Check geometry hashes before and after every run.

Use constant rates for the theorem-facing primary runs. Gradient norm is allowed to be tiny; do not inject a floor, clip it, solve the readout, or terminate solely because a conventional relative loss-change tolerance fired.

The stable forward prediction and the numerical matrix used for spectral auditing must be distinguished. Record both the nominal real-valued feature definition and the actual FP64 implementation. Finite-precision discrepancies are reported, not “corrected” by training on an SVD-whitened matrix.

### 12.2 Ordinary Adam

Use standard Adam [S3], `beta1=0.9`, `beta2=0.999`, bias correction, zero moment states, `eps_root=0`, no weight decay, no AMSGrad unless explicitly added as another optimizer. No line search, gradient fallback, loss-dependent step acceptance, or projection onto a coefficient ball.

Proposed equal-budget pilot per cell:

- initial native LR in `[1e-4,1e-3,1e-2]`;
- native additive epsilon in `[1e-8,1e-12]`;
- one common 50k-update schedule, constant through 40% and cosine decay to `1e-3` of initial LR by 50k;
- select by the median validation relative error over a declared terminal checkpoint window, not the best single transient;
- extend the selected recipe with the terminal LR to 200k;
- if it plateaus, a separate continuation/schedule experiment is allowed and labeled as such;
- any expanded search must use the same rule and budget for the compared gamma cells.

These are proposed search defaults, not claimed optimal rates. If all candidates fail or the optimum lies at a search boundary, report that and expand symmetrically before treating a cell as well tuned. Store every trial, including divergent and stagnant ones. Keep a matched common-recipe view as well as the equally tuned envelope.

Native epsilon is the scalar actually used in the primary ordinary-Adam arm. A vector epsilon to preserve a diagonal physical-coordinate convention is a separately labeled control, not silently combined with the main ordinary-Adam comparison. Neighboring has no scalar exact invariance mapping.

### 12.3 Error, stopping, and logging

At every update, inexpensive train scalars should include half-MSE, relative error, native gradient norm, native and physical step norms, and zero-motion/nonfinite flags. Use chunked device execution; avoid a host synchronization per measurement. Save physical/native parameters at selected early/log-spaced checkpoints and late dense windows.

Validation/evaluation should occur at the declared checkpoints, not be required every update. Test/evaluation values must not drive hyperparameter selection. Preserve final and validation-selected checkpoints separately.

For GD, compute exact first train-tolerance crossings in chunk logic when practical; otherwise report the interval between checks. For Adam, distinguish first passage from sustained attainment, e.g. all checks in a stated subsequent window meeting tolerance. The headline remains fixed-budget accuracy, so a transient Adam crossing is not presented as stable precision.

A NaN/Inf run is a failure with its first failing step recorded. Stopping or quarantining a nonfinite run is allowed for resource safety; resetting moments, reducing the rate adaptively, or restoring the best state changes the algorithm and must not happen silently.

---

## 13. Plot specification

### 13.1 Main three-panel banner

**Panel (a): “Slope-scaling mismatch.”**

- x: actual total hidden width `W`.
- y: clearly labeled physical slope statistic, preferably median absolute slope with neuron quantiles and seed-level variation kept distinct.
- show the construction reference `gamma_ref=0.25/h` (or the actual manuscript prescription if different).
- show the selected standard end-to-end training family with its true algorithm label.
- preserve the maximum slope in data even if a median is displayed: the theorem uses a cap, not a median.
- do not pool targets/seeds into a fake single neuron distribution without describing the aggregation.

**Panel (b): “Trainable precision versus slope.”**

- x: common frozen physical gamma; mark the reference scale.
- y: independent-grid relative `l_2` error at a declared update budget.
- primary curves: ordinary GD and ordinary Adam for one declared main map; show neighboring as a clearly encoded paired control if four curves remain readable, otherwise use the companion figure.
- show seed variation only for stochastic initialization families. Zero-start curves can show checkpoint-window variation, but label it as temporal/numerical variation rather than a confidence interval.
- **Do not plot least-squares error, do not force the axis to machine epsilon, and do not define success as closing the entire least-squares gap.**
- headline effect: additional digits obtained from changing gamma within the same map, initialization family, target, and budget.

**Panel (c): “GD refinement cost and certificates.”**

- x: same gamma bank as panel (b), ideally same target and map.
- y: GD updates to one prespecified train-relative tolerance.
- show measured hitting times (or censored markers), slope-only analytic certificate, and measured-direction certificate.
- keep exact spectral extrapolations visually distinct from executed measurements; they may be an appendix-only line if the panel gets crowded.
- label the LR rule and selected tolerance. Use the discrete formula, not a flow-time relabeling.
- do not omit analytically weak or numerically unresolved points without a legend/status note.
- use common gamma ticks in (b)/(c); if a subrange is shown, disclose the full sweep in the supplement.

**Caption logic:** (a) training occupies the mismatched scale regime; (b) correcting gamma yields additional trained precision; (c) necessary-tail/access certificates establish how much of the observed GD cost is unavoidable in that metric. Numerical refits supporting attainability appear separately.

### 13.2 Supporting plots

1. **Access versus polynomial degree:** `E_k`, `mu_k`, `b_k`, and analytic `B_k` on clearly separated but aligned axes; measured `mu,b,B` share squared-access units. Do not put target amplitude and squared access on an unlabeled common axis.
2. **Tightness audit:** `B_k/s_k`, `s_k/b_k`, and `b_k/mu_k` where resolved.
3. **Certificate versus cutoff:** numerator, denominator, time certificate, and maximizing `k`; include the requested tolerance line against `E_k`.
4. **Predicted versus executed GD curves:** train relative error at the actual constant rate, including the retained/null residual component and precision notes.
5. **Damping recovery:** remaining fraction versus relative damping for common probes; measured and analytic lower curves; mark unresolved damping values.
6. **Capacity/norm controls:** refit error, cutoff sensitivity, required/observed coefficient norms, and selected norm-budget curves. This is where least squares belongs.
7. **Readout-map and initialization ablations:** per-family trained-error curves and paired gains; no silent best-map selection after seeing results.
8. **Width follow-up:** gamma-fixed versus lambda-fixed trained accuracy and certificates, plus observed `k_*` versus width.

Main figures must be exported as vector PDF/SVG and readable PNG, with a script recreating them solely from saved artifacts. No hand-positioned synthetic curves mixed into measured plots. Any placeholder is marked “schematic; numerical results pending.” This handoff does not request creation of a new schematic.

---

## 14. Numerical validity and uncertainty

### 14.1 Three levels of claim

Every quantitative certificate gets one of these labels:

- `analytic_exact`: symbolic theorem/formula in exact arithmetic, not an evaluated experimental claim;
- `numerically_validated`: value stable under declared higher-precision, projection, and factorization checks, but without rigorous enclosure;
- `interval_certified`: a computed lower bound with conservative enclosures of all inputs and numerical errors.

Otherwise use `unresolved`. Cross-precision agreement is not automatically a formal certificate.

For a conservative numerical time lower bound, use a lower bound on the necessary-tail numerator and an upper bound on access. Underestimating `mu_k` exaggerates the bound. Account for polynomial-subspace error and the actual implementation's departure from the nominal tanh features.

### 14.2 Precision ladder

Run FP64 for the training experiment. Recompute representative difficult diagnostics at, for example, 80 then 120 decimal digits; increase further only when checks demand it. Rebuild targets, features, coordinate maps, and polynomial projections from their defining parameters at that precision. Casting an already rounded matrix into a high-precision dtype does not recover lost information.

Also analyze the exact-real interpretation of the **stored FP64 matrix** as a separate numerical linear problem when useful. That is not the same object as reevaluated high-precision tanh at exact centers. Use different artifact identifiers.

Check the polynomial matrix's numerical conditioning and the orthogonality/nesting of its basis. Unpivoted QR is required for nested degree prefixes; a globally pivoted Vandermonde basis destroys that interpretation. If conditioning prevents reliable prefixes, use higher precision or a separately validated discrete orthogonal-polynomial construction. Do not silently truncate polynomial rank while retaining the nominal degree label.

### 14.3 Numerical feature errors

If a validated bound `||J_num-J_exact||<=eta_J` is available, then

$$
\|Q_kJ_{\rm num}\|
\le\|Q_kJ_{\rm exact}\|+\eta_J,
$$

so the corresponding squared-access upper bound is `(sqrt(B_k)+eta_J)^2` for the exact projector. Projector errors require their own term. The triangle inequality proves this relation. Do not claim a violation of the analytic theorem when the nominal bound lies far below feature-evaluation uncertainty.

For a small purported tail-gradient norm, check both projection error and dot-product accumulation. When the resolution floor dominates, report a bound/interval or unresolved status, not measured zero.

### 14.4 Refit and spectrum controls

- Factor `J`, not `J.T@J`; the latter can destroy weak spectral information.
- Test at least two SVD algorithms or a high-precision reference on representative cells.
- A power/Ritz iteration ordinarily supplies a lower estimate of the largest singular value, not a certified upper bound. Do not use an unchecked underestimate of `b_k` or `L` as a rigorous access/curvature upper bound; use validated residual/error bounds or label it a numerical estimate.
- Report cutoff ladders and coefficient norms. The old `1e-13` relative cutoff is a historical diagnostic, not a mathematical rank oracle.
- Retained spectral predictions describe the retained model. A discarded weak mode may be irrelevant at the plotted horizon or may carry necessary precision; quantify its energy rather than assume either.
- Right/left singular vectors can rotate within clustered singular values. Compare subspaces or target-weighted predictions, not individual vector signs/order across gamma.
- Compute tiny orthogonal residual norms directly; avoid `||y||^2-||U.T@y||^2` cancellation.
- Least-squares postprocessing never changes the trained readout.
- Independent-grid accuracy is a different observable from the sampled loss in the theorem.

### 14.5 Tightness is measured honestly

A lower bound lying below a trajectory only checks consistency. To claim empirical significance, report an absolute certified delay and/or the multiplicative gap to actual hitting time. No universal tightness threshold is prerequired, but a bound of a fraction of one update does not explain a long plateau.

Do not retune the analytic constants to close this gap. The hierarchy `mu_k<=b_k<=B_k` identifies where information is lost.

---

## 15. Tests and acceptance criteria

The coding agent should implement these before long training. Use scale-relative tolerances and independently validated reference values; a blanket absolute `1e-12` tolerance is inappropriate for `1e-30` access.

| Test | Required property |
|---|---|
| Model normalization | `0.5*norm(J theta-y)^2` equals half physical empirical MSE. |
| Gradient | Autodiff equals `J.T @ r` and the structured map's pullback. |
| Frozen geometry | Slopes, hidden biases, centers, and map arrays unchanged, ideally bitwise. |
| Map identities | Encode/decode round trip; raw and neighboring physical predictions agree within validated arithmetic; final anchor retained. |
| Scalar coordinate control | GD and correctly rescaled Adam trajectories match the scalar-rescaling identities in Section 10.3. |
| Zero target | Handle zero target separately; no meaningless relative norm division. |
| Already accurate initialization | Return hitting time zero; do not evaluate an invalid `epsilon_res>=1` formula. |
| Polynomial target | For a known degree-`d` target, `E_k=0` to validated resolution at `k>=d`; no huge certificate from roundoff. |
| Projection orthogonality | `P_k Q_k≈0`, basis nesting, reconstruction and norm preservation under the Householder transform. |
| Full versus implicit QR | Explicit projector and transformed-tail computations agree on small well-resolved fixtures. |
| Lost complement guard | For `K_max<m-1`, random targets retain complementary rows; a thin polynomial coefficient vector is not the whole residual. |
| Access identity | `mu_k=norm(J.T q_k)^2` agrees with the auxiliary unit-probe loss gradient. |
| Structural hierarchy | `mu_k<=b_k<=s_k<=B_k` for valid Frobenius-based bounds within precision enclosures. |
| Cap monotonicity | Analytic `e_k(gamma)` is nondecreasing in gamma and nonincreasing in degree. Actual directional `mu_k` is **not** required monotone. |
| Target tail monotonicity | `E_{k+1}<=E_k` within projection uncertainty. |
| Repeated-column sharpness | Repeating one feature gives `b_k=W*norm(Q_k phi)^2`. |
| One-mode equality | Two-sample tanh example attains the flow prefactor, pure-mode GD rate, discrete conversion at `L_0=nu`, and damping Jensen equality. |
| Rank deficiency | Null residual energy persists in exact spectral calculations. Zero denominator with positive numerator gives infinity; zero numerator gives zero. |
| General-residual GD | Random diagonal/PSD fixtures satisfy (C2), (C3), and the direct displacement inequality; include mixed zero and nonzero modes. |
| Damping implementation | SVD filter and augmented solve agree; one-step remaining norm is at least `zeta/(mu+zeta)` in resolved cases. |
| Nonzero initialization | Shifted-target increment trajectory matches the original run; target-relative versus residual-relative tolerance conversion checked. |
| Nonmutation | Adding diagnostics does not change the GD/Adam parameter trajectory or moment states. |
| Log arithmetic | No underflow-to-zero envelope, overflow-to-infinite prediction, or wrong `0^0` at step zero. |
| Artifact replay | Saved configurations and seeds reproduce smoke curves; plotting reads artifacts only. |

Acceptance before large runs: formulas match independent small-case calculations, tests pass, precision labels are implemented, the main figure cannot accidentally include least-squares in panel (b), and ordinary Adam is verified not to call the historical line-search wrapper.

If a test fails, quarantine the affected results and report the first counterexample. Do not make the test pass by weakening or clipping the quantity under test without mathematical justification.

---

## 16. Implementation layout, outputs, and execution order

### 16.1 Suggested modules

Reserve an unused experiment ID and a descriptive suffix such as `frozen_gamma_access`; inspect the current tree first. Suggested responsibilities:

```text
experiments/<new_id>_frozen_gamma_access/
    README.md                # contract, provenance, commands, resource estimate
    config.yaml              # frozen campaign specification
    geometry.py              # frozen feature bank; reuse verified allowances
    readout_maps.py           # decode, encode, pullback, explicit R for diagnostics
    targets.py                # explicit target IDs and high-precision evaluators
    theorem_bounds.py        # e_k, all B_k variants, GF/GD/damping certificates
    polynomial_access.py     # implicit QR, tails, mu_k, b_k, precision checks
    spectral.py              # SVD filters, exact trajectories, hitting times
    train.py                 # ONLY ordinary GD/Adam
    capacity.py              # detached refits and coefficient-budget curves
    damping.py               # independent one-step probes
    audit.py                 # consistency, uncertainty, provenance checks
    plot.py                  # artifact-only banner and supplements
    run.py                   # stages, resumes, resource accounting

tests/
    test_<new_id>_frozen_gamma_access.py

results/checkpoint_D_optimizers/<new_id>_frozen_gamma_access/
    REPORT.md
    manifest.json
    config_resolved.yaml
    tables/
    arrays/
    figures/
    validation/
```

The directory name is a proposal, not an assertion that an unused ID exists. Follow the repository's tracking/data rules and approved scheduler. Do not modify previous experiment outputs or merge new training into old result files.

### 16.2 Artifacts and schema

**Global manifest:** source commit; working-diff hash; configuration hash; target/grid/map formulas and hashes; date; hardware; library versions; dtype/precision; seeds; scheduler/job IDs; approved budget; attempted/completed/failed cells; code-test report.

**Dictionary table:** `dict_id, N,H,W,m,h,gamma,Gamma,lambda,center_hash,sample_hash,map_id,map_hash,alpha_ref,norm_R,L_estimate,L_upper_status,feature_eval_policy`.

**Access table:** `dict_id,target_id,init_id,seed,quantity_basis={target,initial_residual,probe},k,E_k,delta_k,log_mu,log_b,log_frobenius_tail_sq,log_B_cap,log_B_hetero,log_B_columns,log_B_used,tail_energy,projection_error_estimate,precision,validity_status`.

**Certificate table:** `run_id,epsilon_target,epsilon_res,certificate_type={flow,gd_cap,gd_subspace,gd_direction,gd_effective_generator},log_bound,k_star,eta,L0,chi,numerator,denominator_bound,precision_status,capacity_status`.

**Training trace:** update index, half-MSE, train-relative error, validation/evaluation errors at declared checkpoints, native/physical coefficient norms, gradient/step norms, learning rate, epsilon_A, zero-motion and nonfinite flags. Adam checkpoints include moments and counters. Store all tuning outcomes.

**Hitting-time table:** `run_id,tolerance_basis,epsilon,first_hit_lower,first_hit_upper,sustained_hit,executed_budget,spectral_prediction_log10,status`. Suggested statuses: `reached_exact_step`, `reached_interval`, `budget_censored`, `spectral_extrapolation`, `numerically_unresolved`, `diagnostic_capacity_infeasible`, `nonfinite_failure`. Avoid JSON NaN/Infinity; use explicit status and nullable numeric fields.

**Damping table:** `dict_id,probe_id,k,probe_norm_before_normalization,zeta,varrho,remaining_norm,remaining_energy,mu,B_bound,lower_measured,lower_analytic,native_step_norm,physical_step_norm,span_residual_estimate,precision_status`.

**Supporting capacity table:** solver, preprocessing, precision, cutoff, retained rank, train/validation/evaluation error, physical/native norm, conditioning estimates. This does not feed optimizer updates.

### 16.3 Compute and storage discipline

The QR/spectral analysis may be expensive but is offline. Estimate memory before materializing feature/evaluation banks; stream evaluation grids where needed. Reuse the same dictionary across targets and the same polynomial transform across gamma. Avoid a full SVD at every cutoff. Do not retain every dense `m x W` array at every training step.

Training reports should separate update count, wall time, compilation/setup, hyperparameter-search cost, and offline diagnostic cost. Dense diagnostics are not free optimizer steps, and do not claim Adam-like storage for an audit that temporarily materializes `J`.

Follow repository/scheduler policies for GPUs and concurrent jobs. This note authorizes no background execution by itself; the user/coding-agent workflow selects and runs approved jobs. Save resumable state and report a revised budget before expanding an unexpectedly costly sweep.

### 16.4 Required hand-back from coding agents

1. A short verified inventory of what was reused versus newly implemented.
2. A passing test/precision report, including any unresolved ranges.
3. An offline certificate screen before the full training campaign.
4. The three-panel banner with the agreed inferential roles and **no least-squares curve in panel (b)**.
5. Supporting access, damping, capacity, initialization, and neighboring plots.
6. Machine-readable arrays and manifest sufficient to reproduce every displayed point.
7. A concise results report separating:
   - gamma intervention's gain in trained digits;
   - GD bound validity and quantitative informativeness;
   - Adam persistence, attenuation, reversal, or absence;
   - construction/span changes;
   - numerical limitations and unexecuted predictions.
8. One evidence ledger of claims supported, unsupported, or requiring further work. Do not promote an aspiration into a finding.

### 16.5 Suggested first checkpoint

The first report should contain one target-rich case and the quadratic control, the gamma subset `[1,4,16,64]`, raw and one reference-scaled readout, zero initialization, short direct GD, and the offline `E_k/mu_k/b_k/B_k` measurements. This is enough to detect normalization, projection, target-definition, and certificate failures before long runs. Expand to neighboring and ordinary Adam after these checks, without requiring the first screen to give a favorable scientific outcome.

---

## 17. References and provenance

### Supplied mathematical basis

- **[S1]** Continuous MLPs, *Bounded slopes and weak access to function corrections: main theorem and fixed-geometry learning-time consequences*, supplied `bounded_slope_weak_access_theorem(1).pdf`, September 2026. Provides the sampled setup, interior-ellipse structural bound, and pure-polynomial-tail flow/GD deductions. The sharp pole envelope, general target-tail prefactor, coordinate refinements, and damped diagnostic above are the developed extensions, proved in this handoff. The explicit general-residual GD conversion in Section 5.2 is derived here and should receive independent code review.
- **[S2]** NIST Digital Library of Mathematical Functions, [§4.36, Eq. 4.36.2](https://dlmf.nist.gov/4.36.E2), product for `cosh`. The partial-fraction use and approximation estimates are derived explicitly above.
- **[S3]** Kingma and Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980), 2015. Used to specify ordinary Adam, not to claim a convergence bound for this audit.
- **[S4]** Trefethen, *Approximation Theory and Approximation Practice*, extended edition, 2019, Chapter 8, Theorems 8.1–8.2; [book reference](https://doi.org/10.1137/1.9781611975949). Analytic polynomial approximation context. Upper approximation bounds alone do not supply a necessary target-tail lower bound.
- **[S5]** SciPy, [QR documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.qr.html), raw/economic/full and pivoting conventions. Check installed-version behavior.
- **[S6]** LAPACK, [DORMQR](https://www.netlib.org/lapack/explore-html/d7/d50/group__unmqr_ga768bd221f959be1b3d15bd177bb5c1b3.html), applying the orthogonal transformation represented by Householder reflectors.

The current manuscript's Section 3 supplies the reference model, width/halo convention, and bandwidth context. The older QI derivation notes motivate the construction but are **not** used here as an optimization theorem or as a guarantee that every target has two-sided geometric polynomial tails.

### Repository sources, pinned to the checked snapshot

All links below use commit `d7d26e66d96141fca578cf22c77ce752c404a1f6`. Fetch current files again before implementing if the repository has advanced; record divergences instead of silently mixing versions.

- **[R0]** [Requirements](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/docs/REQUIREMENTS.md), [index](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/docs/INDEX.md). Distinguish this offline theorem audit from the older scalable-optimizer program.
- **[R1]** [Scale-mismatch evidence ledger](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/docs/scale_mismatch_evidence_ledger.md). Read its measurement rules and Section 4 limitations.
- **[R2]** [C08 anchor-rule results](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/results/checkpoint_C_geometry/expC08_anchor_rule/expC08_results.md). Target definitions and construction-side bandwidth evidence.
- **[R3]** [D05 scale-initialization results](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/results/checkpoint_D_optimizers/expD05_scale_init_story/expD05_results.md). Candidate evidence for panel (a).
- **[R4]** [D26 frozen/readout-spectrum results](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/results/checkpoint_D_optimizers/expD26_freeze_and_readout_spectrum/expD26_results.md). Reuse its spectral sanity checks, not its different geometry/sample conventions silently.
- **[R5]** [D06 relative-rate results](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/results/checkpoint_D_optimizers/expD06_fixed_center_scales/relative_rate_results.md). Readout-map effects and distinction between ordinary joint training and Armijo-wrapped frozen solvers.
- **[R6]** [D06 parameter-scale results](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/results/checkpoint_D_optimizers/expD06_fixed_center_scales/parameter_scale_results.md). Individual coordinates with paired physical initialization.
- **[R7]** [D06 `core.py`](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/experiments/expD06_fixed_center_scales/core.py). Geometry/allowances, target formulas, legacy initializers, ordinary optimizer primitives.
- **[R8]** [D06 `difference_training.py`](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/experiments/expD06_fixed_center_scales/difference_training.py). Decode/encode/pullback formulas. Its historical update routine also moves slopes; do not reuse it unchanged.
- **[R9]** [Neighboring-difference conditioning note](https://github.com/samlayton99/precision-mlps/blob/d7d26e66d96141fca578cf22c77ce752c404a1f6/docs/neighbor_difference_conditioning.md). Idealized whole-line bounds and their stated limits; not a full sampled-system or Adam guarantee.

**End state sought:** a reproducible, target-specific measurement of how gamma affects readout access and trainable precision, with an honest quantitative comparison to the theorem. The experiment succeeds as an audit even when it identifies where the theorem is too conservative to explain a particular observed plateau.
