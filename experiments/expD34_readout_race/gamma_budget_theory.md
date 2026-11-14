# Loss and momentum energy budgets for the RMS slope scale

The GD argument in the supplied note extends directly to a general update
direction, including ordinary Adam. The extension is conditional: Adam's
momentum can violate the required descent conditions. The experiment records
such violations and does not assign a bound to the affected interval.
That completed audit used the loss alone. The separate augmented-energy
extension below has different premises and is not ruled out by failure of
the loss-only audit. Only the slope block is bounded.

**Notation.** All norms on parameter blocks are Euclidean; the loss averages
over the training samples.

| Symbol | Meaning |
|---|---|
| $L_n$ | Half mean squared training residual |
| $E_n=\sqrt{2L_n}$ | Full training residual RMS |
| $\gamma_n\in\mathbb R^W$ | Signed first-layer slopes |
| $\gamma_{\mathrm{RMS},n}=\|\gamma_n\|/\sqrt W$ | Slope scale being bounded |
| $g_n=\nabla L(\theta_n)$ | Full gradient |
| $d_n$ | Direction in the actual update $\theta_{n+1}=\theta_n-\eta d_n$ |
| $a_n=\langle g_n,d_n\rangle$ | Gradient alignment of that direction |
| $H_n\ge0$, $F_n=\sqrt{2H_n}$ | Alternative energy and its square-root scale |
| $c_H$, $K_H$ | Minimum energy-decrease coefficient and maximum outward-growth ratio |

## Conditional theorem for a general direction

Fix an interval $n_0\le n<T$ and a constant $\eta>0$. Suppose that each
nonstationary update has $a_n>0$ and, for finite constants $K,C\ge0$,

$$
L_n-L_{n+1}\ge\frac\eta2 a_n,\qquad
E_n[-\langle\gamma_n,d_{\gamma,n}\rangle]_+\le K a_n,\qquad
\|d_{\gamma,n}\|^2\le C a_n.
$$

Stationary updates $d_n=0$ satisfy the corresponding non-strict inequalities
and contribute nothing. Then every $n_0\le t\le T$ satisfies

$$
\|\gamma_t\|^2\le\|\gamma_{n_0}\|^2
+4K(E_{n_0}-E_t)+2\eta C(L_{n_0}-L_t).
$$

In particular,

$$
\gamma_{\mathrm{RMS},t}\le
\sqrt{\gamma_{\mathrm{RMS},n_0}^2+
\frac{4KE_{n_0}+\eta C E_{n_0}^2}{W}}.
$$

**Proof.** For $E_n>0$, expand the exact slope update:

$$
\|\gamma_{n+1}\|^2-\|\gamma_n\|^2
=-2\eta\langle\gamma_n,d_{\gamma,n}\rangle
+\eta^2\|d_{\gamma,n}\|^2
\le\frac{2\eta K a_n}{E_n}+\eta^2 C a_n.
$$

Sufficient decrease implies $E_{n+1}\le E_n$ and

$$
E_n-E_{n+1}
=\frac{2(L_n-L_{n+1})}{E_n+E_{n+1}}
\ge\frac{\eta a_n}{2E_n}.
$$

The two terms in the slope increment are therefore bounded by
$4K(E_n-E_{n+1})$ and $2\eta C(L_n-L_{n+1})$. Summation telescopes.
Nonnegativity of the terminal loss and residual gives the constant ceiling.
If $E_n=0$, squared loss has $g_n=0$; the premises permit only a stationary
update at that point. This proves the endpoint case as well.

For a completed interval, the loss-dependent expression at its final update
also bounds **every earlier slope norm in that interval**. In fact, loss
monotonicity makes its right-hand side nondecreasing in $t$. Thus

$$
\max_{n_0\le t\le T}\gamma_{\mathrm{RMS},t}
\le V_T:=\sqrt{\gamma_{\mathrm{RMS},n_0}^2+
\frac{4K_T(E_{n_0}-E_T)+2\eta C_T(L_{n_0}-L_T)}{W}}
\le U_T,
$$

where $U_T$ is the constant ceiling displayed above. Both statements use the
same checked premises and interval maxima. $V_T$ retains the actual loss
decrease; $U_T$ replaces it by the entire remaining loss budget. The
experiment reports both, including cases where $U_T$ exceeds the QUILL
reference. Neither statement extrapolates beyond the audited interval.

## GD and Adam specializations

For GD, $d_n=g_n$ and $a_n=\|g_n\|^2$. Taking $C=1$ gives exactly the
original note's theorem, because $\|g_{\gamma,n}\|^2\le\|g_n\|^2$.

For the experiment's Adam implementation,

$$
m_{n+1}=0.9m_n+0.1g_n,\quad
v_{n+1}=0.999v_n+0.001g_n^2,\quad
d_n=\frac{m_{n+1}/(1-0.9^{n+1})}
{\sqrt{v_{n+1}/(1-0.999^{n+1})}+10^{-8}},
$$

with componentwise operations. The bias-correction count is the actual
optimizer age, including updates preceding $n_0$. Neither optimizer state nor
the age is reset at the bound restart.

For positive $a_n$, the measured quantities are

$$
k_n=\frac{E_n[-\langle\gamma_n,d_{\gamma,n}\rangle]_+}{a_n},
\qquad c_n=\frac{\|d_{\gamma,n}\|^2}{a_n}.
$$

Take $K_T=\max_{n_0\le n<T}k_n$ and $C_T=\max_{n_0\le n<T}c_n$.
For GD the audit deliberately keeps $C=1$ to match the supplied theorem.
If Adam has a nonstationary update with $a_n\le0$, the interval fails the
premises. An invalid candidate ceiling is never interpreted as a bound.

## General energy lemma

Let $H_n\ge0$, $F_n=\sqrt{2H_n}$, and $q_n=\|d_n\|^2$. Suppose throughout
an interval that, for constants $c_H>0$ and $K_H\ge0$,

$$
H_n-H_{n+1}\ge c_H\eta q_n,\qquad
F_n[-\langle\gamma_n,d_{\gamma,n}\rangle]_+\le K_Hq_n.
$$

The first inequality includes zero-update steps, on which the energy must
not increase. There is no separate gradient-alignment premise. Then

$$
\|\gamma_t\|^2\le\|\gamma_{n_0}\|^2
+\frac{2K_H}{c_H}(F_{n_0}-F_t)
+\frac{\eta}{c_H}(H_{n_0}-H_t).
$$

**Proof.** The exact squared-slope increment is at most
$2\eta K_Hq_n/F_n+\eta^2q_n$, using
$\|d_{\gamma,n}\|^2\le q_n$. Energy decrease gives
$\eta q_n\le(H_n-H_{n+1})/c_H$, while
$F_n-F_{n+1}=2(H_n-H_{n+1})/(F_n+F_{n+1})\ge(H_n-H_{n+1})/F_n$.
Substitution and summation prove the claim. If $H_n=0$, nonnegativity
and the decrease premise force $q_n=0$, so no division is needed.

The resulting constant RMS ceiling is

$$
U_T^H=\sqrt{\gamma_{\mathrm{RMS},n_0}^2+
\frac{(2K_H/c_H)F_{n_0}+(\eta/c_H)H_{n_0}}{W}}.
$$

Keeping the terminal energy instead gives a tighter $V_T^H$ by replacing
$F_{n_0}$ with $F_{n_0}-F_T$ and $H_{n_0}$ with $H_{n_0}-H_T$.
Monotonicity implies $\max_{n_0\le t\le T}\gamma_{\mathrm{RMS},t}\le V_T^H$.
At $c_H=1/2$, these constants reduce to the note's GD constants. A small
$K_H$ alone is insufficient when $c_H$ is small. The sampled coefficient

$$
c_n^H=\frac{H_n-H_{n+1}}{\eta\|d_n\|^2},\qquad
k_n^H=\frac{F_n[-\langle\gamma_n,d_{\gamma,n}\rangle]_+}{\|d_n\|^2}
$$

must be checked at every nonzero update before its interval minimum and
maximum can be used in this lemma. Positive coefficients at sparse
checkpoints cannot establish the interval premise.

## Block endpoints and excursions between them

Choose a block length $B$ and endpoints $t_j=n_0+jB$. The native optimizer
continues at every update, with its existing buffers and bias-correction
clock. Define its net block direction

$$
s_j=\frac{\theta_{t_j}-\theta_{t_{j+1}}}{\eta}
=\sum_{n=t_j}^{t_{j+1}-1}d_n.
$$

Apply the general energy lemma to $s_j$, $H_{t_j}$, and
$\gamma_{t_j}$. Its premises now concern complete blocks:

$$
H_{t_j}-H_{t_{j+1}}\ge c_B\eta\|s_j\|^2,\qquad
\sqrt{2H_{t_j}}[-\langle\gamma_{t_j},s_{\gamma,j}\rangle]_+
\le K_B\|s_j\|^2.
$$

These give exactly the lemma's $U$ and $V$ bounds at every block endpoint,
with $K_H,c_H$ replaced by $K_B,c_B$. The direction is the net vector;
the sum of individual squared direction norms cannot replace its squared
norm. A zero net direction still requires nonincreasing endpoint energy.
The experiment tests both $H=L$ and the previous-preconditioner momentum
energy. Neither variant assumes decrease inside a block.

For native Adam initialized with zero moments, an explicit excursion bound
covers those intermediate updates. Let $\beta_1^2<\beta_2$ and put

$$
M_\beta=\frac{1-\beta_1}
{\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}}.
$$

Every coordinate of the bias-corrected Adam direction obeys
$|d_{n,i}|\le M_\beta$. To prove this, set $t=n+1$ and
$r=\beta_1^2/\beta_2$. Cauchy--Schwarz on the moment sums gives

$$
\frac{|\widehat m_{n,i}|}{\sqrt{\widehat v_{n,i}}}
\le M_\beta\frac{\sqrt{(1-\beta_2^t)(1-r^t)}}{1-\beta_1^t}
\le M_\beta.
$$

The last inequality follows from
$\beta_2^t+r^t\ge2\beta_1^t$ and $\beta_2r=\beta_1^2$.
Adding the nonnegative Adam epsilon to the denominator decreases the ratio.
If the second moment is zero, all preceding gradients in that coordinate
are zero and the direction is zero. The bound therefore includes that case.
At a late restart the argument uses the entire native moment history, not
a newly zeroed buffer.

Any iterate inside a complete block is at most $\lfloor B/2\rfloor$
updates from one of its endpoints. Consequently, if $V$ bounds the RMS
slopes at every endpoint through $T$, then

$$
\max_{n_0\le n\le T}\gamma_{\mathrm{RMS},n}
\le V+\eta\lfloor B/2\rfloor M_\beta.
$$

The same statement holds with $U$ in place of $V$. This uses a uniform
coordinate displacement bound and the triangle inequality; it does not
use the observed maximum gamma as an assumption. With the experimental
momenta $(0.9,0.999)$, $M_\beta=7.27029$. For $B=100$ and $\eta=10^{-3}$,
the excursion allowance is $0.363515$, or $1.98\%$ of the smallest QUILL
reference $18.375$. The population mean absolute slope is bounded by this
RMS ceiling, and its population median by $\sqrt2$ times the ceiling.

The first block experiment replays 1,000 updates from each saved epoch
30k, 50k, and 100k for all 3,456 primary Adam runs. It tests blocks of
1 (a control), 10, 50, and 100 updates, aligned to each restart. A failure
in any of these windows rules out that setting for the aligned 30k--200k
interval. Passing the three windows does not validate the intervening
updates. Any full-interval conclusion requires a continuous replay of
the remaining candidates. This is an exploratory audit of existing
training trajectories, not held-out model evaluation.

## Normalized momentum and fixed preconditioning

Use the indexing $m_n=\beta m_{n-1}+(1-\beta)g_n$ and
$\theta_{n+1}=\theta_n-\eta m_n$, with $0\le\beta<1$. Put
$a=\beta\eta/[2(1-\beta)]$ and
$H_n=L_n+a\|m_{n-1}\|^2$. For the exact first-order remainder
$R_n=L_{n+1}-L_n+\eta\langle g_n,m_n\rangle$,

$$
H_n-H_{n+1}=\eta\|m_n\|^2+a\|m_n-m_{n-1}\|^2-R_n.
$$

This follows by substituting
$g_n=(m_n-\beta m_{n-1})/(1-\beta)$ and using
$2\langle u,u-v\rangle=\|u\|^2-\|v\|^2+\|u-v\|^2$.
If the gradient is $\ell$-Lipschitz on the update segment, the descent
lemma gives $R_n\le\ell\eta^2\|m_n\|^2/2$. Thus $\eta\ell\le1$
is sufficient for $c_H=1/2$. This step-size convention includes the
factor $1-\beta$ multiplying the new gradient in the parameter update.

For a fixed symmetric positive-definite $D$, use $d_n=Dm_n$ and
$H_n=L_n+a\|m_{n-1}\|_D^2$. The same calculation gives

$$
H_n-H_{n+1}\ge
\eta\left[\frac1{\lambda_{\max}(D)}-\frac{\eta\ell}{2}\right]\|d_n\|^2
+a\|m_n-m_{n-1}\|_D^2.
$$

Consequently a positive bracket supplies $c_H>0$, with the corresponding
constants in the general energy lemma. The kinetic term at a late restart
must include the existing momentum buffer.

## Native Adam with the previous preconditioner in its energy

In this section $m_n$ and $v_n$ denote the newly updated buffers, as in the
momentum convention above. The production state at optimizer age $n$
stores $m_{n-1},v_{n-1}$; this is an index shift from the earlier code-based
notation. For the [standard Adam update](https://arxiv.org/pdf/1412.6980),

$$
D_n=\operatorname{diag}\left(
\frac1{(1-\beta^{n+1})[\sqrt{v_n/(1-\beta_2^{n+1})}+\epsilon]}
\right),\qquad d_n=D_nm_n.
$$

With $H_n=L_n+a m_{n-1}^{\mathsf T}D_{n-1}m_{n-1}$ and
$R_n=L_{n+1}-L_n+\eta g_n^{\mathsf T}d_n$, direct algebra gives

$$
H_n-H_{n+1}=
\eta m_n^{\mathsf T}D_nm_n
+a\|m_n-m_{n-1}\|_{D_n}^2-R_n
-a m_{n-1}^{\mathsf T}(D_n-D_{n-1})m_{n-1}.
$$

To verify the identity, first apply the fixed-metric calculation with
$D=D_n$ on this single step, then replace the previous kinetic term's
$D_n$ by $D_{n-1}$. Their difference is exactly the final term.
Both bias corrections belong inside $D_n$; the restart does not reset
them. At native initialization $m_{-1}=0$, any finite positive $D_{-1}$
gives the same zero kinetic term; the diagnostic uses the identity matrix.
When $d_n=0$, positivity of $D_n$ gives $m_n=0$, so
$H_{n+1}=L_n\le H_n$ and the zero-update premise holds automatically.

The adaptive identity is exact but does not guarantee energy decrease.
Positive preconditioner-change and remainder terms consume the positive
dissipation terms. The numerical diagnostic records all four terms,
$c_n^H$, $k_n^H$, and the identity residual. It does not replace a negative
or unresolved $c_n^H$ by a positive regularizer, and it does not infer a
full-interval ceiling from sparse checkpoints.

## Scope of the production loss audit

The production loss-based audit inspects every native update. The separate
augmented-energy checkpoint screen is sparse and cannot certify an interval.
$K_T$ and $C_T$ below are the loss-based audit's descriptive constants
for a completed interval. They are not estimates calibrated to predict a
later interval. Increasing $T$ can increase these constants, so the absence
of an explicit step count in the theorem is not a proof of permanent slope
confinement.

The code records the raw sufficient-decrease slack. Slacks within
$64\epsilon_{\mathrm{FP64}}\max(L_n,L_{n+1},\eta|a_n|)$ are marked unresolved
for nonstationary updates. Negative slacks beyond that scale are failures.
This is a floating-point audit, not an interval-arithmetic certificate.
Zero denominators are not replaced with an arbitrary positive epsilon.

The comparison scale is explicitly $\gamma_Q=(1/4)/(2/N)=N/8$. At
$(N,R,W)=(147,24,196),(512,96,705),(1024,192,1409)$ it is respectively
$18.375,64,128$. The experiment reports the ceiling-to-reference ratio and
the observed RMS-slope-to-reference ratio. These statements concern gamma;
they introduce no population-to-output conclusion.
