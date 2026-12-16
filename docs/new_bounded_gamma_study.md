---
title: "Gamma-dependent readout spectra"
subtitle: "Exact Fourier law, target-specific convergence, and a finite-window validation package"
author: "Continuous MLPs — working theory note"
date: "September 2026"
---

## 1. Objective and scope

**Gamma changes the curvature available to a spatial correction; the target's spectral loading determines the time required to learn that correction.** We prove this directly for uniformly translated tanh differences, retaining the full readout operator rather than passing through polynomial-tail witnesses.

The construction's notation is retained: $h=2/N$, physical slope $\gamma>0$, and relative bandwidth $\lambda=\gamma h$. The manuscript's actual MLP is nonperiodic, has $W=N+2H+1$ hidden units including halo centers, and fits every readout coefficient from in-domain samples [S1]. The periodic reference below instead has $N$ periodized neighboring columns. We distinguish these models throughout.

The note proves three results. **Theorem 1** gives the exact periodic spectrum, a two-sided gamma law, and exact target-specific learning curves. **Theorem 2** supplies the corresponding exact formula for sampled periodic training, including coherent sampling aliases. **Theorem 3** retains the actual finite interval, halo, bias, anchor, and readout map. A perturbation proposition states when a simplified operator gives valid bounds for a different finite operator.

The derivative-kernel transform and the translated-difference Gramian are established ingredients [S2–S4]; their derivations are included. The target-weighted least-squares evolution is standard [S5]. The frequency-resolved bounds, explicit periodic and sampled normalizations, finite-model realization, and validation protocol are the deductions organized and proved here. This is not a claim that periodic output modes are the eigenvectors of every finite tanh matrix, or that a close finite-window forecast has already been validated on D36.

The numerical reference is `precision-mlps`, branch `experiment/frozen-gamma-probe`, checked at commit `8b2385a98e53cd3811cc44f91d060d7df01af105`. Existing D36 outcomes are identified as reported results; the experiments proposed here have not been run as a new D36 campaign [S6–S7]. The accompanying script performs only small independent CPU checks.

### 1.1 Norms, coordinates, and the training clock

Use the Fourier-transform convention

$$
\widehat g(\omega)=\int_{\mathbb R}g(t)e^{-i\omega t}\,dt,
\qquad
g(t)=\frac1{2\pi}\int_{\mathbb R}\widehat g(\omega)e^{i\omega t}\,d\omega.
\tag{1}
$$

On the period-two interval, $\langle u,v\rangle=\frac12\int_{-1}^1\overline{u(x)}v(x)\,dx$. Its orthonormal Fourier functions are $e_\ell(x)=e^{i\pi\ell(x+1)}$, with $\widehat f_\ell=\langle e_\ell,f\rangle$. In the sampled problem use normalized values $y_i=f(z_i)/\sqrt m$ and normalized feature columns, so $\frac12\|J\theta-y\|^2$ is half empirical MSE. Parameter norms are Euclidean in the coordinates actually trained.

Write $L=\|J\|^2$ for maximum readout curvature. Plain GD is

$$
\theta_{n+1}=\theta_n-\eta J^*(J\theta_n-y),\qquad \theta_0=0.
\tag{2}
$$

Here $n_\epsilon$ is an **integer number of GD updates**, not core resolution $N$ and not wall-clock time. $T_\epsilon$ denotes continuous gradient-flow time. All main rate statements assume $0<\eta L<1$, which keeps every modal factor positive. The wider stable GD range is not needed. Relative tolerances satisfy $0<\epsilon<1$. Empty hitting-time sets have value $+\infty$.

For nonzero initialization, replace the target by the correction $y-J\theta_0$ and track tolerance normalization. The same fixed operator governs readout increments. No rate theorem for Adam or moving hidden parameters is asserted.

## 2. The exact periodic spectral law

Set

$$
\psi_\lambda(t)=\tanh(\lambda t)-\tanh(\lambda(t-1)),\qquad
\rho_\lambda(t)=\frac\lambda2\operatorname{sech}^2(\lambda t).
\tag{3}
$$

For $j=0,\ldots,N-1$, with $N\ge2$, periodize the neighboring columns:

$$
\Psi_j(x)=\sum_{q\in\mathbb Z}
\psi_\lambda\!\left(\frac{x+1}{h}-j-qN\right),\qquad
\mathcal J_\gamma c=\sum_{j=0}^{N-1}c_j\Psi_j.
\tag{4}
$$

The columns decay before periodization, so these sums converge uniformly. This analytical reference contains no extra bias coordinate: $\sum_j\Psi_j=2$, so constants are already represented. Adding a redundant trainable bias would change the kernel and its largest curvature.

Let $\mathcal I_N=\{-\lfloor N/2\rfloor,\ldots,\lceil N/2\rceil-1\}$ and $\theta_r=2\pi r/N$. Define

$$
M_\lambda(\theta)=\frac{\pi\theta/(2\lambda)}{\sinh(\pi\theta/(2\lambda))},
\quad M_\lambda(0)=1,
\quad A_\lambda(\theta)=2e^{-i\theta/2}\operatorname{sinc}(\theta/2)M_\lambda(\theta),
\tag{5}
$$

where $\operatorname{sinc}(u)=\sin(u)/u$ and $\operatorname{sinc}(0)=1$. $A_\lambda$ is the transform of one neighboring feature; it is not the physical feature matrix.

### Theorem 1. Gamma-dependent spectrum and target-weighted GD

Define the positive alias-summed Gramian

$$
G_\lambda(\theta)=\sum_{q\in\mathbb Z}|A_\lambda(\theta+2\pi q)|^2
=4\sum_{q\in\mathbb Z}\operatorname{sinc}^2\!\left(\frac{\theta+2\pi q}{2}\right)
M_\lambda(\theta+2\pi q)^2.
\tag{6}
$$

**Spectrum.** The coefficient Fourier vectors

$$
v_r(j)=N^{-1/2}e^{i\theta_rj}
$$

are eigenvectors of $\mathcal J_\gamma^*\mathcal J_\gamma$, with eigenvalues

$$
\boxed{\nu_r=\frac{G_\lambda(\theta_r)}{N},\qquad L=\frac4N.}
\tag{7}
$$

All $\nu_r$ are positive. For $s_r=\nu_r/L$, $c_r=\operatorname{sinc}^2(\theta_r/2)$, and $m_r=M_\lambda(\theta_r)^2$,

$$
\boxed{c_rm_r\le s_r\le m_r,\qquad \frac4{\pi^2}\le c_r\le1.}
\tag{8}
$$

Thus the two-sided normalized spectral bracket has multiplicative width at most $\pi^2/4$, and much less at low grid frequencies. For fixed $N$ and $r$, $s_r$ is nondecreasing in $\gamma$.

**Target allocation.** The normalized output functions $u_r=\mathcal J_\gamma v_r/\sqrt{\nu_r}$ are orthonormal and have Fourier coefficients

$$
\widehat u_r(r+qN)=\frac{A_\lambda(\theta_r+2\pi q)}{\sqrt{G_\lambda(\theta_r)}},
\qquad \widehat u_r(\ell)=0\quad(\ell\not\equiv r\pmod N).
\tag{9}
$$

For any nonzero $f\in L^2([-1,1])$, interpreted on this periodic interval, set

$$
\alpha_r=\frac{\sum_{q\in\mathbb Z}\overline{A_\lambda(\theta_r+2\pi q)}\,
\widehat f_{r+qN}}{\sqrt{G_\lambda(\theta_r)}},\quad
p_r=\frac{|\alpha_r|^2}{\|f\|^2},\quad
p_\perp=1-\sum_rp_r.
\tag{10}
$$

Here $p_\perp$ is the squared relative error of orthogonal projection onto the periodic feature span. An output mode is an **aliased Fourier packet**, not generally a single sinusoid. Both $p_r$ and $p_\perp$ can depend on gamma.

**Learning curve and hitting time.** For $\eta=\chi/L$ with $0<\chi<1$, zero-start GD satisfies

$$
\boxed{\mathcal E(n)^2:=\frac{\|\mathcal J_\gamma c_n-f\|^2}{\|f\|^2}
=p_\perp+\sum_rp_r(1-\chi s_r)^{2n}.}
\tag{11}
$$

In particular,

$$
\boxed{n_\epsilon=\min\{n\in\mathbb N_0:\mathcal E(n)^2\le\epsilon^2\}.}
\tag{12}
$$

The explicit fast and slow curves

$$
\begin{aligned}
\mathcal E_{\rm fast}(n)^2&=p_\perp+\sum_rp_r(1-\chi m_r)^{2n},\\
\mathcal E_{\rm slow}(n)^2&=p_\perp+\sum_rp_r(1-\chi c_rm_r)^{2n}
\end{aligned}
\tag{13}
$$

obey $\mathcal E_{\rm fast}(n)\le\mathcal E(n)\le\mathcal E_{\rm slow}(n)$. Their first crossings satisfy

$$
\boxed{n_{\rm fast}(\epsilon)\le n_\epsilon\le n_{\rm slow}(\epsilon).}
\tag{14}
$$

These are necessary and sufficient update counts, respectively, in this model. The bounds use the same exact target weights in all three curves. A narrow curvature bracket is not by itself a universal relative bound on the hitting time, particularly at a tolerance near $\sqrt{p_\perp}$.

### 2.1 Full proof of Theorem 1

**Convolution and transform.** Integrating $\tanh'$ gives

$$
2\int_0^1\rho_\lambda(t-u)\,du
=\tanh(\lambda t)-\tanh(\lambda(t-1))=\psi_\lambda(t).
\tag{15}
$$

Thus $\psi_\lambda=2\rho_\lambda*\mathbf1_{[0,1]}$. We verify the transform constant. For $\xi>0$, integrate $e^{-i\xi z}/\cosh^2z$ over the positively oriented rectangle with horizontal sides at imaginary parts zero and $\pi$. The vertical integrals vanish as its real endpoints tend to infinity. Since $\cosh(z+i\pi)=-\cosh z$, the top side is $-e^{\pi\xi}$ times the bottom. The only enclosed pole is $z_0=i\pi/2$; it is second order and has residue $i\xi e^{\pi\xi/2}$. Therefore

$$
(1-e^{\pi\xi})\int_{\mathbb R}\operatorname{sech}^2(t)e^{-i\xi t}\,dt
=-2\pi\xi e^{\pi\xi/2}.
$$

The integral is $\pi\xi/\sinh(\pi\xi/2)$. Evenness and continuity supply negative and zero frequencies. Scaling and dividing by two give $\widehat\rho_\lambda=M_\lambda$. Also,

$$
\widehat{\mathbf1_{[0,1]}}(\theta)=e^{-i\theta/2}\operatorname{sinc}(\theta/2),
$$

so the convolution theorem proves (5). This agrees with the normalized transform in the manuscript [S2] and the classical logistic-derivative calculation [S4].

**Periodization and eigenvectors.** Let $t=(x+1)/h\in[0,N]$. Unfolding the periodization integral shows that the Fourier-series coefficient of $\Psi_j$ at physical Fourier index $\ell$ is

$$
\widehat\Psi_j(\ell)=\frac1N A_\lambda(2\pi\ell/N)e^{-2\pi i\ell j/N}.
\tag{16}
$$

Uniform exponential convergence justifies exchanging sum and integral. For $v_r$,

$$
\widehat{\mathcal J_\gamma v_r}(\ell)
=\frac{A_\lambda(2\pi\ell/N)}{N\sqrt N}
\sum_{j=0}^{N-1}e^{2\pi i(r-\ell)j/N}
=\begin{cases}
A_\lambda(\theta_r+2\pi q)/\sqrt N,&\ell=r+qN,\\
0,&\text{otherwise}.
\end{cases}
\tag{17}
$$

Different residues $r$ have disjoint Fourier supports. Parseval therefore makes their outputs orthogonal, with squared norms $G_\lambda(\theta_r)/N$. The coefficient vectors $v_r$ form an orthonormal basis, proving the diagonalization and (9). Positivity follows by keeping the central alias: $M_\lambda(\theta)>0$ and $\operatorname{sinc}(\theta/2)>0$ for $|\theta|\le\pi$.

**The sinc alias identity.** We use

$$
\sum_{q\in\mathbb Z}\operatorname{sinc}^2((\theta+2\pi q)/2)=1.
\tag{18}
$$

Here is a proof fixing the constants. The autocorrelation of $\mathbf1_{[0,1]}$ is $b(t)=(1-|t|)_+$, with transform $\operatorname{sinc}^2(\theta/2)$. The integer Fourier coefficient of the left side of (18) is, by unfolding the integral over $[-\pi,\pi]$, the inverse transform $b(n)$. This is one at $n=0$ and zero at every other integer. The alias series converges uniformly, so its continuous periodic sum is identically one.

**Two-sided law and maximum curvature.** Keeping the central term in (6) gives $G_\lambda/4\ge c_rm_r$. For the upper bound, $|\theta+2\pi q|\ge|\theta|$ on $[-\pi,\pi]$. The function $z/\sinh z$ decreases for $z\ge0$: the numerator of its derivative is $\sinh z-z\cosh z\le0$, since $z\cosh z-\sinh z$ vanishes at zero and has derivative $z\sinh z\ge0$. Hence every multiplier in the alias sum is at most the central multiplier. Equation (18) proves $G_\lambda/4\le m_r$.

At zero, all noncentral sinc terms vanish, so $G_\lambda(0)=4$. Since $M_\lambda\le1$, this is the maximum. Thus $L=4/N$. The elementary inequality $\operatorname{sinc}(\theta/2)\ge2/\pi$ gives the uniform constant in (8). Increasing lambda increases every $M_\lambda$ term while leaving the sinc terms unchanged. Since $L$ is constant at fixed $N$, each normalized eigenvalue is nondecreasing in gamma. This assertion concerns the periodic unscaled spectrum; it does not hold automatically for arbitrary nonuniform readout maps.

**Target weights.** Equations (9) and Parseval give (10). The sums converge by Cauchy–Schwarz: the Fourier coefficients of $f$ are square summable and the packet coefficients are square summable. Decompose

$$
f=f_\perp+\sum_r\alpha_ru_r,\qquad f_\perp\perp\operatorname{range}(\mathcal J_\gamma).
$$

Then $\|f_\perp\|^2/\|f\|^2=p_\perp$. No analyticity or polynomial approximation condition on $f$ is used.

**Dynamics and brackets.** With $r_n=\mathcal J_\gamma c_n-f$, equation (2) gives $r_{n+1}=(I-\eta\mathcal J_\gamma\mathcal J_\gamma^*)r_n$. Each $u_r$ component contracts by $1-\eta\nu_r$ and $f_\perp$ remains unchanged. Orthogonality proves (11). Because $x\mapsto(1-\chi x)^{2n}$ decreases on $[0,1]$, (8) proves (13). Before the fast curve crosses the tolerance the true curve cannot have crossed; when the slow curve crosses the true curve has crossed. This proves (14), including empty crossing sets. The same complex diagonalization applies to real training by pairing conjugate modes; no complex-valued optimizer is required. $\square$

### 2.2 Consequences and the meaning of tightness

For a target entirely in one output eigenspace, the update count for an amplitude reduction by $\delta\in(0,1)$ is exactly

$$
n_\delta=\left\lceil\frac{\log(1/\delta)}{-\log(1-\chi s_r)}\right\rceil.
\tag{19}
$$

For gradient flow the corresponding modal time is $T_\delta=\log(1/\delta)/\nu_r$. General-target flow replaces each term in (11) by $p_re^{-2t\nu_r}$. Discrete step count is not obtained by setting $n=t$.

Write $\theta=h\omega$ and $z=\pi|\omega|/(2\gamma)=\pi|\theta|/(2\lambda)$. Then

$$
M_\lambda(\theta)^2=\left(\frac z{\sinh z}\right)^2
\sim4z^2e^{-2z}\quad(z\to\infty).
\tag{20}
$$

For fixed nonzero grid frequency and fixed normalized step, modal acquisition contains the exponential factor $\exp(\pi|\theta|/\lambda)=\exp(\pi|\omega|/\gamma)$, together with the inverse quadratic factor in $z$ and $\log(1/\delta)$. Constant gamma under grid refinement gives exponential suppression for fixed nonzero grid-frequency modes. Gamma proportional to $1/h$ keeps their normalized spectral response fixed. Fixed *physical* frequencies are a different experiment: the law uses their fixed $|\omega|/\gamma$, without assuming that the target develops grid-scale content as width grows.

For $|\theta|<\pi$, the central alias dominates as $\lambda\downarrow0$, so the lower side of (8) is asymptotically exact. At $|\theta|=\pi$, two equal leading aliases contribute; they must both be retained. As $\lambda\to\infty$, dominated convergence in (6), using (18), gives $G_\lambda(\theta)\to4$, and the upper side becomes exact. The alias-summed law is exact for every positive lambda, not only asymptotically.

At $N=512$ and physical frequency $10\pi$, $\theta=20\pi/512$ and $\operatorname{sinc}^2(\theta/2)\simeq0.998746$. Thus the two sides of the spectral bracket differ by about $0.126\%$ at that frequency. This is an evaluation of the analytical reference law, not a claim about an eigenvalue of the finite raw D36 matrix or about its total hitting-time error.

For a target bandlimited strictly below the grid Nyquist frequency, (10) simplifies to

$$
p_r=\frac{|\widehat f_r|^2}{\|f\|^2}
\frac{|A_\lambda(\theta_r)|^2}{G_\lambda(\theta_r)}.
\tag{21}
$$

This distinguishes the available projection from its acquisition rate. Keeping these gamma-dependent weights is essential; eigenvalue monotonicity alone does not order the total errors for every fixed target.

## 3. Exact sampled periodic training

Using a sampled objective without accounting for sampling aliases would leave a gap between the theorem and even its periodic numerical control. The next result closes it.

### Theorem 2. Coherent aliases on a periodic sample grid

Let $m=dN$, where the integer $d\ge1$ is the number of samples per cell. Use the $m$ distinct points

$$
z_i=-1+\frac{2(i+a)}m,\qquad i=0,\ldots,m-1,\qquad 0\le a<1,
\tag{22}
$$

with no duplicated periodic endpoint. Let $J^{m,a}_{ij}=\Psi_j(z_i)/\sqrt m$. For $r\in\mathcal I_N$ and $b=0,\ldots,d-1$, define

$$
C_{r,b}^{d,a}
=\sum_{q\in\mathbb Z}
A_\lambda\bigl(\theta_r+2\pi(b+qd)\bigr)e^{2\pi iqa},
\qquad
G_r^{d,a}=\sum_{b=0}^{d-1}|C_{r,b}^{d,a}|^2.
\tag{23}
$$

The vectors $v_r$ remain coefficient eigenvectors, now with eigenvalues $\nu_r^{m,a}=G_r^{d,a}/N$. The largest eigenvalue is again exactly $4/N$. Some eigenvalues can be zero under special sampling rules; zero packets contribute to the target's unrepresented energy.

For each positive packet, form the sampled unit Fourier vectors

$$
e_\ell^{m,a}(i)=m^{-1/2}e^{2\pi i\ell(i+a)/m}.
$$

The normalized output eigenvector is

$$
u_r^{m,a,\mathrm{out}}
=\frac{\sum_{b=0}^{d-1}C_{r,b}^{d,a}e_{r+bN}^{m,a}}{\sqrt{G_r^{d,a}}}.
\tag{24}
$$

Target weights are squared projections onto the output vectors (24). Equivalently, with

$$
\widetilde f_\ell^{m,a}=\frac1m\sum_i f(z_i)e^{-2\pi i\ell(i+a)/m},
$$

the modal target amplitude is $\sum_b\overline{C_{r,b}^{d,a}}\widetilde f_{r+bN}^{m,a}/\sqrt{G_r^{d,a}}$. The exact learning formula (11) applies with these sampled eigenvalues and weights.

**The coherent sum in (23) is inside the squared modulus.** The continuum alias sum of squares cannot be substituted for it without a sampling-error bound. The continuum two-sided bracket (8) therefore is not asserted for arbitrary $d,a$.

### Proof

From (17), the sampled output for coefficient mode $r$ is

$$
J^{m,a}v_r=\frac1{\sqrt N}\sum_{\ell\in\mathbb Z}
A_\lambda(\theta_r+2\pi\ell)e_{r+\ell N}^{m,a}.
$$

Write $\ell=b+qd$. Since $m=dN$,

$$
e_{r+(b+qd)N}^{m,a}=e^{2\pi iqa}e_{r+bN}^{m,a}.
$$

Grouping equal sampled Fourier directions gives (23)–(24). The directions indexed by the pairs $(r,b)$ exhaust the $m$ discrete Fourier residues and are orthonormal. Outputs associated with different $r$ are therefore orthogonal, proving the eigenvalue formula and target projection expression.

To establish the maximum curvature independently, every $\Psi_j$ is nonnegative and $\sum_j\Psi_j=2$. On this sample grid, moving $j$ by one is a cyclic shift by $d$ rows, so all column means are equal to $2/N$. The Gram matrix has nonnegative entries and constant row sum $4/N$. Its constant vector is an eigenvector at $4/N$, and its operator spectral radius is at most its maximum absolute row sum. Since it is positive semidefinite, the largest eigenvalue is $4/N$. The modal GD argument is unchanged. $\square$

**A sampling control with a genuine null mode.** If $N$ is even, $d=1$, and $a=0$, the alternating coefficient mode is zero on the sample grid. Indeed $\psi_\lambda(1-t)=\psi_\lambda(t)$; pairing integer samples $t$ and $1-t$ cancels their alternating signs. This is an exact sampling alias cancellation, not a numerical-rank decision. Use it as a unit test. With an oversampled grid this specific cancellation does not generally annihilate the full packet.

## 4. Truncation bounds for computable predictions

All infinite sums in the preceding theorems have explicit absolute remainders. These are mathematical truncation bounds; floating-point rounding requires separate treatment.

### 4.1 Alias truncation

For $\theta\in[-\pi,\pi]$, retain aliases $|q|\le K$ in (6), where $K\ge0$. Put $b_\lambda=\pi^2/\lambda$ and $u_K=b_\lambda(K+1/2)$. Then

$$
\begin{aligned}
\sum_{|q|>K}|A_\lambda(\theta+2\pi q)|
&\le R_1(K,\lambda)
:=\frac{8\pi}{\lambda}
\frac{e^{-u_K}}{(1-e^{-2u_K})(1-e^{-b_\lambda})},\\
\sum_{|q|>K}|A_\lambda(\theta+2\pi q)|^2
&\le R_2(K,\lambda)
:=\frac{32\pi^2}{\lambda^2}
\frac{e^{-2u_K}}{(1-e^{-2u_K})^2(1-e^{-2b_\lambda})}.
\end{aligned}
\tag{25}
$$

**Proof.** Equation (5) also gives

$$
|A_\lambda(v)|=\frac{2\pi}{\lambda}
\frac{|\sin(v/2)|}{\sinh(\pi|v|/(2\lambda))}.
$$

For $|q|>K$, $|\theta+2\pi q|\ge(2|q|-1)\pi$, so the argument of $\sinh$ is at least $u_K$. Use $\operatorname{csch} u=2e^{-u}/(1-e^{-2u})$ and sum the two geometric tails. Squaring the termwise bound gives the second estimate. $\square$

Thus $G_K\le G\le G_K+R_2$. In the sampled formula, if all coherent groups are truncated using the same global alias set, the vector of omitted group amplitudes has Euclidean norm at most $R_1$. Therefore

$$
[\|C_K\|-R_1]_+^2\le G^{d,a}\le(\|C_K\|+R_1)^2.
\tag{26}
$$

Do not use $R_2$ alone for coherent sampled aliases. For arbitrary $L^2$ targets, the omitted numerator of (10) is bounded by $\sqrt{R_2}\|f\|$ by Cauchy–Schwarz. For a finite Fourier target, its numerator can instead be evaluated exactly. To obtain certified target weights, propagate both numerator and denominator uncertainty; a small eigenvalue interval alone does not certify a spectral weight.

### 4.2 Spatial periodization

For $x\in[-1,1]$ and every $j$, retaining $|q|\le K$ in (4) has uniform error at most

$$
\delta_\Psi(K)=\frac{4e^{-2\lambda NK}}{1-e^{-2\lambda N}}.
\tag{27}
$$

**Proof.** The convolution representation gives $0\le\psi_\lambda(t)\le2e^{-2\lambda\operatorname{dist}(t,[0,1])}$ outside the cell. For $t\in[0,N]$ and $j\in\{0,\ldots,N-1\}$, each omitted translate at index $q$ has distance at least $(|q|-1)N$ from the cell. Sum the two tails starting at $|q|=K+1$. $\square$

On either normalized sample space or the period-two continuous space, the resulting synthesis-operator error is at most $\sqrt N\,\delta_\Psi$. A fixed readout map multiplies this bound by its operator norm.

## 5. The actual finite-window tanh MLP

The periodic law is an exact reference mechanism. D36 has endpoint samples, halo neurons, a bias, an anchor in neighboring coordinates, and nonuniform coefficient scales. We now retain these components exactly. This respects the nonperiodic construction and in-domain fitting specified in Section 3 of the manuscript [S1].

### Theorem 3. Exact finite-sample gamma-dependent Gramian and learning curve

Let $x_j\in\mathbb R$, $j=1,\ldots,W$, be prescribed centers and $z_i\in[-1,1]$, $i=1,\ldots,m$, arbitrary observations. Put

$$
\phi_j(z)=\tanh(\gamma(z-x_j)),\quad
A_{i0}=m^{-1/2},\quad A_{ij}=m^{-1/2}\phi_j(z_i),\quad
y_i=m^{-1/2}f(z_i).
$$

Write $\bar\phi_j=m^{-1}\sum_i\phi_j(z_i)$. The raw Gram matrix $\mathsf H_\gamma=A^*A$ has entries

$$
\begin{aligned}
(\mathsf H_\gamma)_{00}&=1,&
(\mathsf H_\gamma)_{0j}&=\bar\phi_j,\\
(\mathsf H_\gamma)_{jj}&=m^{-1}\sum_i\phi_j(z_i)^2,&&\\
(\mathsf H_\gamma)_{j\ell}
&=1-\coth\!\bigl(\gamma(x_\ell-x_j)\bigr)(\bar\phi_j-\bar\phi_\ell),
&&x_j\ne x_\ell.
\end{aligned}
\tag{28}
$$

Coincident centers use the corresponding diagonal product, not the singular-looking off-diagonal expression. The formula covers exterior centers without modification.

Assume $\|y\|>0$. For any fixed invertible native-coordinate map $c=R\theta$, define

$$
\mathsf H_{\gamma,R}=R^*\mathsf H_\gamma R,\qquad
g_{\gamma,R}=R^*A^*y.
\tag{29}
$$

Let $\mathsf H_{\gamma,R}v_i=\nu_iv_i$ with orthonormal $v_i$. For each $\nu_i>0$,

$$
p_i=\frac{|v_i^*g_{\gamma,R}|^2}{\nu_i\|y\|^2},\qquad
p_\perp=1-\sum_{\nu_i>0}p_i.
\tag{30}
$$

Zero-start GD at its actual prescribed step satisfies

$$
\boxed{E(n)^2=p_\perp+\sum_{\nu_i>0}p_i(1-\eta\nu_i)^{2n}.}
\tag{31}
$$

Thus (28)–(31), followed by integer bisection, give an exact-arithmetic finite-model hitting-time prediction from the prescribed geometry, sample grid, target, and map. They do not require a measured GD trajectory. They still require evaluating and diagonalizing a finite operator; they are not a scalar closed form for the eigenvalues of every finite dictionary.

### Proof

For real $u\ne v$,

$$
\tanh u-\tanh v=\frac{\sinh(u-v)}{\cosh u\cosh v},\qquad
1-\tanh u\tanh v=\frac{\cosh(u-v)}{\cosh u\cosh v}.
$$

Their ratio gives $\tanh u\tanh v=1-\coth(u-v)(\tanh u-\tanh v)$. Substitute $u=\gamma(z-x_j)$ and $v=\gamma(z-x_\ell)$ and average over observations. This proves (28); the bias and diagonal formulas are immediate.

The map identity $J=AR$ proves (29). For every positive eigenvalue, $u_i=Jv_i/\sqrt{\nu_i}$ is an orthonormal output eigenvector and $u_i^*y=v_i^*g/\sqrt{\nu_i}$. These vectors span the range of $J$, giving (30). Apply the residual recurrence $r_{n+1}=(I-\eta JJ^*)r_n$ and decompose into these vectors and the orthogonal complement, exactly as in Theorem 1. This proves (31). $\square$

**Continuous finite interval.** With measure $dx/2$, the same Gram identity holds with means replaced by integrals. In particular,

$$
\bar\phi_j^{I}=\frac{\log\cosh(\gamma(1-x_j))-\log\cosh(\gamma(-1-x_j))}{2\gamma},
$$

$$
(\mathsf H_\gamma^{I})_{jj}
=1-\frac{\tanh(\gamma(1-x_j))-\tanh(\gamma(-1-x_j))}{2\gamma}.
\tag{32}
$$

These follow by integrating tanh and $\tanh^2=1-\operatorname{sech}^2$. The empirical means in (28) remain the correct quantities for D36; substituting (32) changes the loss unless the sampling error is included.

### 5.1 Preserve neighboring coordinates and the raw metric

Order the centers. Let $E\in\mathbb R^{W\times W}$ be lower bidiagonal with diagonal one and subdiagonal minus one; it maps cumulative coefficients $q$ to physical weights $w=Eq$. Define $D=\operatorname{diag}(1,E)$. Then

$$
C:=AD=[\mathbf1,\phi_1-\phi_2,\ldots,\phi_{W-1}-\phi_W,\phi_W]/\sqrt m,
\qquad J=C D^{-1}R.
\tag{33}
$$

The last tanh is the anchor. Bias is separate. The identity follows by telescoping the sum of physical tanh weights. It also proves that raw GD is not unscaled neighboring GD: raw coordinates use $D^{-1}$ in the localized representation. Nonuniform reference scales are applied through $R$, exactly once.

For equal center spacing, the whole-line neighboring Gram block, with measure $dx/2$, is generated by the same symbol:

$$
(\mathsf H^{\mathbb R}_{\rm bump})_{j\ell}
=\frac{h}{4\pi}\int_{-\pi}^{\pi}G_\lambda(\theta)e^{i(j-\ell)\theta}\,d\theta.
\tag{34}
$$

This follows by applying Plancherel to the translated functions in (15) and folding frequencies by $2\pi$. The continuous finite-interval and empirical blocks satisfy the exact decomposition

$$
\mathsf H^{\rm sample}_{\rm bump}
=\mathsf H^{\mathbb R}_{\rm bump}-\mathsf H^{\rm exterior}_{\rm bump}
+\mathsf Q^{\rm sample}_{\rm bump},
\tag{35}
$$

where the exterior block is $\frac12\int_{\mathbb R\setminus[-1,1]}\psi_j(x)\psi_\ell(x)\,dx$ and is positive semidefinite, and $\mathsf Q^{\rm sample}$ is the sample-minus-interval-integral discrepancy. The bias/anchor blocks remain finite-interval blocks. Neither the exterior matrix nor its target effect is assumed small or low rank.

Equations (33)–(35) exhibit the same smoothing law inside the full finite problem while preserving the parts that prevent exact Fourier diagonalization. If an approximation replaces or omits these terms, validate the resulting operator; a hybrid block construction is not automatically positive semidefinite. A finite Toeplitz section also is not generally diagonalized by the finite DFT.

## 6. When a simplified law gives bounds for a finite model

A close periodic eigenvalue bracket is a theorem for that periodic operator, not automatically for a different finite-window matrix. The following result provides an explicit, no-commutation-required transfer test.

### Proposition 4. Kernel-approximation error and a hitting-time bracket

Let $K$ and $\widetilde K$ act on the **same output sample space**, use the same target $y\ne0$, and satisfy

$$
0\preceq\eta K\preceq I,\qquad0\preceq\eta\widetilde K\preceq I.
$$

Write $T=I-\eta K$, $S=I-\eta\widetilde K$, and let $E_n=\|T^ny\|/\|y\|$, $\widetilde E_n=\|S^ny\|/\|y\|$. Then

$$
\boxed{|E_n-\widetilde E_n|\le d_n
:=\frac{\eta}{\|y\|}\sum_{j=0}^{n-1}\|(K-\widetilde K)S^jy\|
\le n\eta\|K-\widetilde K\|.}
\tag{36}
$$

Consequently $\ell_n=[\widetilde E_n-d_n]_+\le E_n\le u_n=\min\{1,\widetilde E_n+d_n\}$. The first $n$ with $\ell_n\le\epsilon$ is a necessary-time bound; the first with $u_n\le\epsilon$ is a sufficient-time bound, if such a crossing exists.

### Proof

The telescoping identity, valid without commutation, is

$$
T^n-S^n=\sum_{j=0}^{n-1}T^{n-1-j}(T-S)S^j.
$$

Both $T$ and $S$ are contractions and $T-S=-\eta(K-\widetilde K)$. Apply the identity to $y$ and use the triangle inequality, followed by the reverse triangle inequality for norms. This proves (36). The norm bound follows from $\|S^j\|\le1$. If the true curve has crossed then the lower curve has crossed by that time; if the upper curve crosses then the true curve has crossed. No monotonicity of the uncertainty envelope is required. $\square$

If the synthesis approximation has $\|J-\widetilde J\|\le\delta_J$, then

$$
\|JJ^*-\widetilde J\widetilde J^*\|
\le(2\|\widetilde J\|+\delta_J)\delta_J.
\tag{37}
$$

Expand $J=\widetilde J+(J-\widetilde J)$ to prove it. This connects the spatial remainder (27), Fourier truncation, or another proved synthesis approximation to (36). At long horizons a global bound can be uninformative; the target-sensitive sum is often the more pertinent diagnostic. Numerical estimates of these errors are not certified enclosures unless their rounding errors are controlled.

Crucially, ordered coefficient eigenvalues alone do not transfer target weights between two models. Nor does a Loewner ordering of Hessians justify ordering arbitrary powers of their GD maps. Use common-mode bounds as in Theorem 1, or a same-output-space transfer such as (36).

## 7. Experimental validation: three distinct evidence roles

The main hypothesis is that the explicit smoothing law explains the target-relevant change in convergence with gamma. A close forecast obtained by rebuilding the entire exact Gram matrix verifies that finite realization, but is not by itself evidence that the simplified scalar multiplier explains every finite-window rate. We will test both levels, with predictions saved before comparing to training traces.

| Stage | Prediction inputs | Comparison | Evidence role |
|:--|:--|:--|:--|
| Periodic law | Gamma, spacing, aliases, target Fourier data | Periodic coefficients trained by GD | Verify the explicit law and its rate bracket |
| Finite realization | Geometry, actual sample rule, target, map, saved step | Existing D36 first hits and curves | Validate the actual-model forecast |
| Simplification audit | A declared bulk/window/sampling approximation | Full finite realization and D36 | Determine how much structure is needed |

The primary rate metric is **training relative residual**, at the same tolerance and step as the theorem. Independent-grid relative error remains the practical precision metric. The latter is not substituted into an empirical-loss hitting-time certificate.

### 7.1 Package A: small periodic controls

Use $N\in\{64,128\}$, $\gamma\in\{4,16,64\}$, and sample counts $m=dN$ with $d\in\{4,16\}$, on distinct periodic points. Use offsets zero and one half, with a separate small $d=1$, zero-offset Nyquist null-mode test. These settings are proposed controls, not changes to the D36 campaign.

For each dictionary calculate the exact continuous symbol (6), its bracket (8), sampled packets (23), and truncation remainders (25)–(27). Independently assemble the periodized tanh columns in physical sample space and run ordinary coefficient GD. Do not simulate only the spectral scalar recursion and label it an optimizer run.

Use two target families. A normalized real output mode generated by a coefficient cosine or sine isolates one eigenvalue and tests (19); this is explicitly a gamma-dependent probe. Fixed targets test the full target allocation: individual sine components and the D36 mixture $\sin(2\pi x)+0.5\sin(6\pi x)+0.25\sin(10\pi x)$. Real and imaginary Nyquist special cases must be handled without creating a zero sine probe.

Compare spectrum, mode shapes up to phase, residual curves, and first hits. For a continuous-theory comparison, either use an accurately controlled quadrature or include a synthesis/kernel transfer bound. For sampled training, use Theorem 2 directly. Increase alias and spatial cutoffs until their proved contribution is below the declared diagnostic tolerance. Retain structural zero modes and numerical unresolved modes as different statuses.

Run short GD trajectories only for predicted tractable modal horizons. Predeclare a cap, for example 20,000 updates per small control; a forecast beyond it is recorded as a forecast. No new large GPU allocation is needed for the initial implementation checks.

### 7.2 Package B: predict already executed D36 hits

Start with $N=512$, the sine mixture, raw and collective neighboring coordinates, and $\gamma\in\{4,12,16,64\}$. Read geometry, reference scales, sample grid, initial state, and the actual GD step from saved artifacts. D36 uses $m=16N+1$ endpoint samples, not $dN$ periodic samples; apply Theorem 3, not Theorem 2, to these runs. The declared primary rule is $\eta=0.5/L$ [S6–S7].

The following are existing reported checks, not predictions produced by this note:

| Map | Gamma | Executed first hit at 1% training relative error |
|:--|--:|--:|
| Raw | 12 | 186,057 |
| Raw | 16 | 61,792 |
| Raw | 64 | 16,013 |
| Collective neighboring | 64 | 8,105 |
| Raw | 4 | Not reached by 200,000 |
| Collective neighboring | 4 | Not reached by 200,000 |

Source: D36 full-sweep report [S6], necessary-versus-executed table and adjacent text. Gamma-4 long horizons cannot be assigned an executed hit from these runs.

Implement two independent finite realizations: (i) Gram entries from (28) and target correlations; (ii) the neighboring whole-line/window/sample decomposition (33)–(35), followed by the actual coordinate map. Saved SVD eigenpairs are validation references, not prediction inputs. For a direct numerical baseline, a fresh high-accuracy rectangular factorization is also useful, but label it as measured spectrum rather than a compact gamma-law forecast.

Compute the full target weights and curve (31), then find predicted first hits by doubling and integer bisection. Use the **saved actual step** even if the prediction has a different estimate of $L$. Report $\eta L_{\rm model}$ and flag a model violating the contraction premise. Resetting every model to its own $\chi=0.5$ changes the clock and invalidates the comparison.

After the first cells pass implementation checks, apply the same code without time-scale fitting to all five existing targets, all eleven gamma values, and all five readout maps. Use the six existing tolerances $10^{-2},10^{-4},10^{-6},10^{-8},10^{-10},10^{-12}$, with the existing cutoff/resolution diagnostics. Reuse width controls at $N=128,256,512,1024$. Prediction need not be restricted to horizons executed by training; output statuses must distinguish them.

### 7.3 Package C: quantify the accuracy of the simplified gamma law

The requested scientific comparison is not only whether the exact modal recurrence holds. Evaluate a declared sequence of models: the periodic law; a finite unscaled neighboring interior model; the finite-window model with exterior energy removed; its sampled realization; and the full bias/anchor/halo/native-map model. Recompute target loadings for each operator rather than borrowing them from the final measured SVD.

For a comparison that changes the output model, label it as a model approximation. Apply (36) only after both kernels are realized on the same observations with the same target and actual step. Do not compare unscaled-periodic step counts directly to raw-coordinate D36 and call that a theorem violation. Preserve the exact finite assembly as a reference when omitting a term; record whether any hybrid matrix ceases to be positive semidefinite.

Measure discrepancies in the spectral mass near the chosen tolerance, in predicted learning curves, and in gamma-dependent hitting-time ratios. Global matrix norm or a median singular value is not an adequate target-specific accuracy metric. The planned comparison determines whether the simple multiplier is sufficient, or whether particular finite terms are essential. It does not assume the outcome.

Target-component and phase controls are optional follow-ups, not replacements for the primary target. Decompose the mixture into its three sines, retain their cross terms in the finite eigenbasis, and compare endpoint and interior residual energy. A sign change in one component tests target alignment at the same frequency magnitudes. This follows the evidence question without selecting a new target merely to obtain a closer bound.

### 7.4 Adam and the intervention panel

Reuse the already executed ordinary-Adam results as the empirical baseline showing whether the slope-dependent precision effect persists beyond GD. Do not claim that (11), (23), or (31) predicts Adam updates. Retain the predeclared selection protocol; no retrospective optimization over final endpoints is added. There is no need to rerun the large Adam sweep solely to validate the spectral-GD law.

Readout refits remain a supplementary capacity control. They identify tolerances that the retained numerical models can reach and expose coefficient cost. They are **not** the visual benchmark in the main trained-precision panel, and recovery of their entire precision floor is not the success criterion for the gamma explanation.

## 8. Figures, metrics, and implementation contract

### 8.1 Main three-panel banner

**(a) Scaling mismatch.** Keep the declared end-to-end learned-slope versus width comparison and the construction reference. Use the actual statistic, seeds, and budgets. A median slope is not a maximum slope cap.

**(b) Optimization significance.** Show independent-grid GD and ordinary-Adam error versus frozen gamma at fixed compute. Keep the actual map fixed within each panel, mark the construction reference gamma, and show no least-squares curve. This panel measures the additional trained precision associated with correcting gamma, not the remaining gap to a direct solve.

**(c) Quantitative prediction.** Show executed GD first hits versus gamma, the declared gamma-law forecast, and any valid lower/upper bracket. Distinguish the periodic-model bracket from a finite-model bracket. Budget-censored cases use open markers at the executed budget; extrapolations are separately styled. Do not replace unresolved values by arbitrary finite floors. Old C2 curves may be retained in a companion figure, not confused with the new point prediction.

### 8.2 Required diagnostic figures

A periodic control should display the multiplier bracket and alias-summed spectrum, followed by predicted and executed modal decay. A finite-model comparison should show predicted versus executed hitting times on logarithmic axes with a diagonal reference, distinguishing simplified and full predictions. A curve diagnostic should overlay predictions and checkpoints through the transition from early fitting to refinement. A final gamma-speedup comparison should plot predicted versus observed $n_\epsilon(\gamma_1)/n_\epsilon(\gamma_2)$ on matched reached cases.

### 8.3 Quantities to report

For a reached first hit, store

$$
d_{\rm hit}=\log_{10}\frac{\widehat n_\epsilon}{n_\epsilon^{\rm exec}},\qquad
q_{\rm bracket}=\frac{n_{\rm slow}}{n_{\rm fast}}.
\tag{38}
$$

Also report whether the bracket contains the executed hit, absolute and relative discrepancy of the predicted error curve at saved checkpoints, and the error in predicted gamma speedups. Do not fit multiplicative time constants at each gamma. A bracket that contains a hit but spans many orders of magnitude is not a tight prediction.

Record $N,W,H,\gamma,\lambda,m$, grid offsets/endpoints, target definition and normalization, full map identifier and hash, actual $\eta$, model $L$, initial residual norm, approximation residual, spectrum and target-loading uncertainty, alias and spatial cutoffs, source hashes, and precision. Aggregate errors over the same declared case set; keep reached and censored cases separate. Report the number of cases omitted as unresolved.

### 8.4 Suggested new artifacts and code boundaries

Add a read-only refinement under `experiments/expD36_frozen_gamma_probe/`, rather than rewriting the completed campaign. Suggested modules are `fourier_law.py` (multipliers, alias bounds, sampled packets), `finite_gamma_gram.py` (finite assembly and map identities), `fourier_forecast.py` (curves, crossings, and uncertainty), and `fourier_validate.py` (joins to existing evidence). Names are proposals, not claims that these files already exist.

Write results under `full_sweep/refinements/fourier_law/`: `manifest.json`, `predictions.json`, `curves.npz`, `spectral_checks.json`, `hit_comparison.csv`, `validation.json`, figure files, and a report. Each predicted curve needs a `prediction_kind` such as `periodic_continuous`, `periodic_sampled`, `finite_gamma_gram`, `declared_bulk_approximation`, or `measured_svd_reference`.

Use statuses `executed_hit`, `budget_censored`, `model_unattainable`, `beyond_forecast_cap`, and `numerically_unresolved`. An SVD cutoff supplies a retained numerical model, not an exact mathematical rank. Only an analytic zero-mode argument supplies a structural rank claim.

The first implementation milestone is two maps, one target, four gamma values, and the already saved first hits. Then expand the read-only analysis across the existing evidence. Dense factorizations are diagnostic calculations, not optimizer updates or proposals for a scalable optimizer. No new remote budget is implied by this note.

### 8.5 Numerical safeguards and tests

Use `log1p(-eta*nu)` and logarithmic decay accumulation for large step counts. Evaluate $z/\sinh z$ by a small-$z$ series or $2z e^{-z}/(1-e^{-2z})$ to avoid cancellation and overflow. Near a feature-center coincidence, use the repeated-center limit in (28), not an unstable `coth` subtraction. Forming a Gram matrix squares the condition number; perform difficult finite predictions at higher precision and check against the rectangular design.

Compute tiny perpendicular target errors by an explicit residual or controlled arithmetic, not blindly by $1-\sum p_i$. Track the nominal real dictionary, exact arithmetic on stored FP64 entries, and actual FP64 optimizer evolution as different objects. High-precision agreement is a numerical check, not an interval enclosure. A rigorous hitting-time bracket needs enclosures for the operator, target weights or synthesized modes, and arithmetic; the transfer proposition supplies one route. Finite-precision optimizer residual-injection errors, if bounded, add through the same contraction argument.

Tests must cover: transform and convolution constants; alias remainders; periodized partition of unity; Fourier diagonalization; coherent sampling aliases and the exact Nyquist null control; target-packet loading and Parseval; one-mode and mixed-mode learning; first-hit indexing and ceiling; finite Gram identity including repeated centers; anchored-map round trips; scalar coefficient rescaling with the corresponding step; perturbation transfer without commutation; and no mutation of any saved training state.

Scientific pass conditions are not software assertions. Failure of the simplified law to match a target's finite-model rate should be recorded, not repaired by an unreported fitted constant, altered target, or hidden preconditioner.

## 9. Checks executed while preparing this note

The bundled `verify_spectral_law.py` runs independent CPU checks with NumPy and SciPy. It does not access D36 data, launch remote jobs, or validate a full finite-window forecast for the campaign. The saved `verification_results.json` records 1,505 multiplier-bracket checks, 20 alias-remainder checks, 27 sampled-periodic synthesis/kernel comparisons, and two exact sampling-null controls. Maximum relative synthesis and output-kernel discrepancies are $2.90\times10^{-15}$ and $2.27\times10^{-15}$, respectively.

In the small mixed-target control, 2,000 ordinary coefficient-GD updates agree with the sampled prediction to $3.34\times10^{-16}$ in relative-error difference, and both first hit 1% at update 20. The corresponding accurately resolved continuous fast/exact/slow crossings are 18 / 20 / 20. Six finite-Gram identity checks have maximum relative discrepancy $2.91\times10^{-14}$; a 1,000-update finite-Gram forecast differs from direct GD by at most $1.06\times10^{-13}$ in relative error. A 100-step noncommuting-kernel perturbation check also passes.

These are implementation checks supporting the derivation, not proofs in place of the analytical arguments and not a new result about D36 tightness. Run `python verify_spectral_law.py --output verification_results.json` from the bundle to reproduce them. Dependencies and package versions should be recorded for campaign-scale use.

## 10. Conclusion

The proved reference law is two-sided and frequency resolved: gamma attenuates readout curvature by the squared factor $[z/\sinh z]^2$, with explicit cell and alias corrections. The target enters through its complete loading on the associated output packets. Ordinary GD then gives an exact learning curve and computable necessary/sufficient crossing bounds, without a coefficient-displacement relaxation.

The finite-window theorem preserves the architecture and metric of the experiments. Its exact realization provides the correct comparison point; the proposed validation determines how much of that realization can be reduced to the compact smoothing law while retaining useful rate predictions. This makes the remaining empirical question specific: **does the explicit gamma-dependent operator predict the target-relevant change in acquisition time on the already executed runs?**

## Sources and provenance

**[S1]** Supplied manuscript, *QI MLPs — ICLR 2027 Submission (8)*, Section 3.1, Equations (1)–(4): nonperiodic grid, halo, common-slope tanh MLP, in-domain readout fit, and $\lambda=\gamma h$. The manuscript's construction/recovery theorem is not used as a convergence theorem for GD.

**[S2]** Supplied *workshop_continuous.pdf*, Appendix A.1.1 and Appendix A.1.3, Proposition 1 (pp. 12 and 15): unnormalized forward Fourier transform and the transform of $\tfrac12\operatorname{sech}^2$. Only these normalization/transform statements are used; other claims in historical drafts are not prerequisites of this proof.

**[S3]** `precision-mlps`, [neighbor_difference_conditioning.md](https://github.com/samlayton99/precision-mlps/blob/8b2385a98e53cd3811cc44f91d060d7df01af105/docs/neighbor_difference_conditioning.md), pinned commit `8b2385a`: convolution identity, whole-line translated-difference Gramian, and coordinate/window distinctions. The present note uses $dx/2$ where that note uses $dx$; the factor is retained in (34).

**[S4]** A. H. Bilge and Y. Ozdemir, [*The Fourier Transform of the First Derivative of the Generalized Logistic Growth Curve*](https://arxiv.org/abs/1502.07182), 2015. Classical transform reference; the needed special case is proved here.

**[S5]** A. Ali, J. Z. Kolter, and R. J. Tibshirani, [*A Continuous-Time View of Early Stopping for Least Squares Regression*](https://proceedings.mlr.press/v89/ali19a.html), AISTATS 2019, PMLR 89:1370–1378. Background on spectral least-squares dynamics; our finite-step formulas are also derived explicitly.

**[S6]** `precision-mlps`, [D36 full-sweep REPORT.md](https://github.com/samlayton99/precision-mlps/blob/8b2385a98e53cd3811cc44f91d060d7df01af105/results/checkpoint_D_optimizers/expD36_frozen_gamma_probe/full_sweep/REPORT.md), same pinned commit. Source for reported executed hits, empirical evidence roles, and numerical limitations. The new Fourier-law validation is not claimed to have been performed by that report.

**[S7]** `precision-mlps`, [full_config.yaml](https://github.com/samlayton99/precision-mlps/blob/8b2385a98e53cd3811cc44f91d060d7df01af105/experiments/expD36_frozen_gamma_probe/full_config.yaml) and [experiment README](https://github.com/samlayton99/precision-mlps/blob/8b2385a98e53cd3811cc44f91d060d7df01af105/experiments/expD36_frozen_gamma_probe/README.md), same pinned commit. Source for the gamma/map/target matrices, tolerance grid, saved artifacts, and original execution protocol. The new module and directory names in Section 8 are proposed additions.
