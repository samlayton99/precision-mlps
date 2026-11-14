# A loss budget for the RMS slope scale

The GD argument in the supplied note extends directly to a general update
direction, including ordinary Adam. The extension is conditional: Adam's
momentum can violate the required descent conditions. The experiment records
such violations and does not assign a bound to the affected interval.
Only the slope block is bounded.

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

## Meaning of the empirical audit

Every native update is inspected. $K_T$ and $C_T$ are descriptive constants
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
