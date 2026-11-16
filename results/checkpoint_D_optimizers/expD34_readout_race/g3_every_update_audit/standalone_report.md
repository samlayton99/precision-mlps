---
title: "QUILL Appendix G.3: Every-update numerical audit"
subtitle: "Standalone evidence report for submission version (67)"
date: "November 2026"
fontsize: 11pt
geometry: [letterpaper, margin=0.72in, headheight=15pt]
mainfont: texgyrepagella-regular.otf
mainfontoptions: [BoldFont=texgyrepagella-bold.otf, ItalicFont=texgyrepagella-italic.otf, BoldItalicFont=texgyrepagella-bolditalic.otf]
sansfont: texgyreheros-regular.otf
sansfontoptions: [BoldFont=texgyreheros-bold.otf, ItalicFont=texgyreheros-italic.otf]
monofont: lmmono10-regular.otf
monofontoptions: [Scale=0.88]
mathfont: latinmodern-math.otf
colorlinks: true
linkcolor: blue
header-includes:
  - \usepackage{attachfile2}
  - \usepackage{fancyhdr}
  - \usepackage{etoolbox}
  - \usepackage{fvextra}
  - |
    \pagestyle{fancy}
    \fancyhf{}
    \fancyhead[L]{\small\sffamily QUILL / Appendix G.3}
    \fancyhead[R]{\small\sffamily Numerical audit}
    \fancyfoot[C]{\small\thepage}
    \renewcommand{\headrulewidth}{0.3pt}
    \setlength{\emergencystretch}{2em}
    \AtBeginEnvironment{longtable}{\footnotesize}
    \DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,commandchars=\\\{\}}
---

# Finding and decision

**The audit is complete.** All 58 original gradient-descent trajectories were checked at every update over global updates 25,000-125,000: 5,800,000 executed updates and 5,800,058 states, including both endpoints. No diagnostic-envelope, radius, non-affine-output, slope-ceiling, training-error-floor, or residual-cap violation exceeded the stated FP64 tolerance.

The previous implementation used raw interpolation without establishing its between-record upper-envelope property. Replaying the original trajectories supplies the missing numerical evidence. Recomputing the paper's discrete recurrence with actual per-update inputs leaves **all 174 reported durations unchanged**, including every Table 5 entry and the **79,000-update minimum primary target-refined duration**. The numerical conclusions stand.

**Table 1. Symbols used in this report. All sample-space norms use the original training measure.**

| Symbol | Meaning |
|----------|------------------------------------|
| $n$, $t=n-25000$ | Global update index and updates after the comparison restart |
| $W$, $h$ | Hidden width and original construction reference spacing |
| $\lVert v\rVert_Z$ | Training RMS: $(2048^{-1}\sum_i v_i^2)^{1/2}$ |
| $M_h$, $\chi_k$ | Hidden-parameter squared norm and normalized neuron-energy moment |
| $q_H$, $R_n$ | Non-affine network output and affine-tracking gradient component |
| $B_n$, $Q_n(B_n)$ | Radius ceiling and non-affine-output ceiling |
| $E_0$ | Training residual RMS at the fixed 25k restart |
| G / P / T | Generic / affine-projected / target-refined comparison |

**Table 2. Old-versus-verified manuscript Table 5. Durations count updates after the restart. Full coverage means 100,000 updates.**

| Panel | Comparison | Old median | Verified median | Old full | Verified full |
|-----|-------------|--------:|--------:|------:|------:|
| Primary | Generic | 16,500 | 16,500 | 0/46 | 0/46 |
| Primary | Affine-projected | 87,750 | 87,750 | 8/46 | 8/46 |
| Primary | Target-refined | 100,000 | 100,000 | 32/46 | 32/46 |
| Wider | Affine-projected | 100,000 | 100,000 | 6/6 | 6/6 |

This report provides numerical verification at FP64 tolerance, explicit raw discrepancies, and an embedded evidence bundle. Uninformative bounds remain accounted for.

\newpage

# Preserved experiment and exact target set

The model and loss are

$$
q_\theta(x)=a_0+\sum_{j=1}^{W}a_j\tanh(\gamma_jx+b_j),\qquad
L(\theta)=\tfrac12\lVert q_\theta-y\rVert_Z^2,
\qquad \theta_{n+1}=\theta_n-0.002\nabla L(\theta_n).
$$

All parameters are trained jointly with the original full-batch FP64 implementation. The training grid is $x_i=-1+2(i+1/2)/2048$, $i=0,\ldots,2047$, so neither endpoint is included. No new initialization, target, training interval, or optimizer was introduced. The original initialization draws slopes, hidden biases, and readout weights independently uniformly on $[-\alpha_W,\alpha_W]$, $\alpha_W=\sqrt{6/(W+1)}$, with output bias zero and pairing across targets. Replay starts from the actual archived 25k parameters.

**Table 3. Scientific cohort. Widths include halo units.**

| Panel | Targets | Seeds | Width | Reference spacing | Runs |
|---|---:|---|---:|---|---:|
| Primary | All 23 below | 30, 31 | 705 | $2/512$ | 46 |
| Confirmation | Six reference targets | 33 | 705 | $2/512$ | 6 |
| Wider | Six reference targets | 31 | 1,409 | $2/1024$ | 6 |

The six reference targets are `moment5`, `mixed_sine`, `gauss_left`, `bump_right`, `step_right`, and `kink_abs`. Effective-flow variants and width-177 experiments in the archive are outside these 58 trajectories and are not included.

For the definitions below, $\psi_k$ is the degree-$k$ polynomial with positive leading coefficient, orthonormal on the fixed training grid. The implementation obtains these polynomials by a QR factorization of the degree-nine Legendre Vandermonde matrix, with diagonal signs fixed positive. Define

$$
\begin{aligned}
m_k(x)&=0.3\psi_0(x)+0.4\psi_1(x)+\sqrt{0.75}\,\psi_k(x),\\
b_s(x)&=0.3\psi_0(x)+0.4\psi_1(x)
 +\sqrt{0.75}\bigl(s\psi_3(x)+\sqrt{1-s^2}\psi_9(x)\bigr),\\
S(x)&=\sin(2\pi x)+\tfrac12\sin(6\pi x)+\tfrac14\sin(14\pi x),\\
\mathcal B(u)&=\begin{cases}\exp\bigl(1-(1-u^2)^{-1}\bigr),&|u|<1,\\0,&|u|\ge1.\end{cases}
\end{aligned}
$$

**Normalization is preserved, not homogenized across targets.** The `sine` and `runge` targets are used without RMS rescaling. The polynomial targets have unit training RMS by construction and use scale 1. Every remaining target is divided by its own RMS on the original 2,048-point grid. This fixed scale also applies to any auxiliary evaluation grid. There is no centering or additional input transformation except the chirp's explicitly defined $u=(x+1)/2$.

\newpage

**Table 4. Exact 23-target registry used by the audited trajectories. Every input domain is $[-1,1]$. Apply the normalization rules on the preceding page.**

| Target identifier(s) | Raw definition and parameters | Count |
|---|---|---:|
| `sine` | $\sin(2\pi x)$; no RMS rescaling | 1 |
| `runge` | $(1+25x^2)^{-1}$; no RMS rescaling | 1 |
| `moment3`, `moment4`, `moment5`, `moment9` | $m_k(x)$ for $k=3,4,5,9$ | 4 |
| `blend_m010`, `blend_p001`, `blend_p010`, `blend_p030` | $b_s(x)$ for $s=-0.1,0.01,0.1,0.3$, respectively | 4 |
| `mixed_sine` | $S(x)$ | 1 |
| `localized_sine` | $S(x)\exp[-(x/0.4)^2/2]$ | 1 |
| `chirp` | $\sin[2\pi(u+4u^2)]$, $u=(x+1)/2$ | 1 |
| `exp_right`, `exp_left` | $\exp(2x)$, $\exp(-4x)$, respectively | 2 |
| `gauss_left`, `gauss_right` | $\exp[-((x+0.35)/0.22)^2]$, $\exp[-((x-0.42)/0.09)^2]$ | 2 |
| `bump_left`, `bump_right` | $\mathcal B((x+0.30)/0.40)$, $\mathcal B((x-0.35)/0.22)$ | 2 |
| `step_left`, `step_right` | $\tanh[6(x+0.27)]$, $\tanh[14(x-0.31)]$ | 2 |
| `kink_abs`, `kink_relu` | $\lvert x+0.23\rvert$, $\max(x-0.37,0)$ | 2 |
| **Total** | **Exactly the 23 distinct targets in the completed cohort** | **23** |

The polynomial family uses the empirical orthonormal basis, rather than substituting continuous Legendre normalization. The target coefficients in the comparison are also computed on this same training grid.

## What was measured

The hidden population mass excludes the output bias:

$$
\rho_j^2=\gamma_j^2+b_j^2+a_j^2,\qquad
M_h=\sum_j\rho_j^2,\qquad
\chi_k=W^{k/2-1}\frac{\sum_j\rho_j^k}{M_h^{k/2}},
\quad k\in\{4,6,10,14\}.
$$

The measured slope is the RMS **within each network**, $s=\lVert\gamma\rVert_2/\sqrt W$. The paper compares its normalized value $hs$ to $hB/\sqrt W$. This G.3 comparison uses the reference value $1/4$; it is distinct from the later G.4 width-196 study.

Let $U$ have training-sample columns $1$ and $x/\lVert x\rVert_Z$. Then $U^TU/2048=I$, and $P_H=I-UU^T/2048$ removes the affine part. The actual non-affine output is $q_H=P_Hq$, and the fine residual is $P_H(q-y)$. All reported errors below use the training grid. The separate 8,192-point evaluation errors in the archive are not substituted for training errors.

\newpage

# Exact comparison calculation

Let $J$ be the full output Jacobian with respect to $(\gamma,b,a,a_0)$ and $r=q-y$. The original numerical decomposition is

$$
\begin{aligned}
g&=J^Tr/2048, & C&=U^TJ/2048, & G_C&=CC^T,\\
v&=J^TP_Hr/2048, & F&=v-C^TG_C^{-1}Cv, & R&=g-F.
\end{aligned}
$$

Thus `tracking_norm` is the Euclidean norm of the **full** $R$, not a slope-only component. The replay evaluates $\tanh'(z)$ as $1-\tanh(z)^2$, exactly as the original kernel. The coarse Gram matrix $G_C$ is checked for positivity throughout the replay.

At the restart set $B_0=\sqrt{M_h(\theta_{25000})}$ and $E_0=\lVert q_{\theta_{25000}}-y\rVert_Z$. The same values are retained throughout. For a candidate radius $B$, define

$$
S_{4,n}(B)=\chi_{4,n}B^4/W,\qquad S_{6,n}(B)=\chi_{6,n}B^6/W^2,
\qquad T_{k,n}(B)=\sqrt{\chi_{k,n}}B^{k/2}/W^{k/4-1/2}.
$$

Only $T_6,T_{10},T_{14}$ are used. With $\mu_k=2048^{-1}\sum_i x_i^k$, the constants are

$$
\begin{aligned}
v_2&=\mu_4-\mu_2^2, & v_3&=\mu_6-\mu_4^2/\mu_2,\\
D_3&=\sqrt{8v_2/27+3v_3/16}, & B_3&=\sqrt{v_2/64+3v_3/256},\\
A_3&=\sqrt6/8, & A_5&=\frac{2}{15}\frac{2^{5/2}5^{5/2}}{6^3},\\
A_7&=\frac{17}{315}\frac{2^{7/2}7^{7/2}}{8^4},
& (C_3,C_5,C_7)&=(4A_3,6A_5,8A_7).
\end{aligned}
$$

Here $B_3=0.04070311391027527$ and $D_3=0.17499462032760585$ on the training grid. Let $\tau_3$ be the norm of the target's empirical degree-2 and degree-3 polynomial coefficients, and $\tau_5$ the norm of its degree-2 through degree-5 coefficients. These are fixed target quantities.

All three comparisons use the same output function

$$
Q_n(B)=\min\{A_3S_{4,n}(B),\ B_3S_{4,n}(B)+A_5S_{6,n}(B)\}.
$$

The four available gradient-speed expressions, evaluated at the same $B$, are

$$
\begin{aligned}
V^{\rm gen}_n(B)&=C_3E_0T_{6,n}(B),\\
V^{\rm proj}_n(B)&=E_0[D_3T_{6,n}(B)+C_5T_{10,n}(B)],\\
V^{(3)}_n(B)&=D_3T_{6,n}(B)[\tau_3+Q_n(B)]+C_5E_0T_{10,n}(B),\\
V^{(5)}_n(B)&=D_3T_{6,n}(B)\tau_3+C_5T_{10,n}(B)\tau_5\\
&\quad+[D_3T_{6,n}(B)+C_5T_{10,n}(B)]Q_n(B)+C_7E_0T_{14,n}(B).
\end{aligned}
$$

\newpage

The generic comparison uses $V^{\rm gen}$; affine projection uses $\min(V^{\rm gen},V^{\rm proj})$; target refinement uses the minimum of all four expressions. Each maintains its own radius sequence. With local index $t=n-25000$, the discrete update is

$$
B_{t+1}=B_t+0.002\,[V_{25000+t}(B_t)+\lVert R_{25000+t}\rVert_2],
\qquad t=0,\ldots,99999.
$$

Inputs are evaluated at the **pre-update state**. State 125,000 is included in the output-bound checks but supplies no extra update. The same formulas are evaluated once with the original linearly interpolated fields and once with actual replayed fields.

The comparisons checked at each state are

$$
\begin{aligned}
\sqrt{M_h(\theta_n)}&\le B_{n-25000},\\
\lVert q_H(\theta_n)\rVert_Z&\le Q_n(B_{n-25000}),\\
h\,\lVert\gamma_n\rVert_2/\sqrt W&\le hB_{n-25000}/\sqrt W,\\
\frac{[\lVert P_Hy\rVert_Z-Q_n(B_{n-25000})]_+}{\lVert y\rVert_Z}
&\le\frac{\lVert q_{\theta_n}-y\rVert_Z}{\lVert y\rVert_Z}.
\end{aligned}
$$

The residual cap is checked directly as $\lVert q_{\theta_n}-y\rVert_Z\le E_0$; the fine-residual cap is also checked. These checks are separate from whether a ceiling or floor remains informative.

## Duration convention and original recording grid

The informative criteria are strictly

$$
hB_t/\sqrt W<0.25,\qquad
[\lVert P_Hy\rVert_Z-Q_{25000+t}(B_t)]_+/\lVert y\rVert_Z>0.01.
$$

Both must hold. The first failed criterion is located among **every evaluated state**. The reported duration is the last original diagnostic checkpoint strictly before that failure, or 100,000 updates if no criterion fails. A failure at a checkpoint therefore returns the preceding checkpoint.

The original diagnostic grid in this interval contains 241 states: local offsets $0,100,\ldots,5000$ and $5500,6000,\ldots,100000$. It corresponds to 100-update spacing through global 30k, then 500-update spacing. Reporting durations on this grid does not reduce the resolution of the verification.

Some growing scalar comparisons overflow after losing informativeness. Their upper bounds are retained as $+\infty$ and their error floors as zero. At the endpoint, this occurs for 117 of the 174 run/comparison pairs under either input method. Such bounds are vacuous. No nonfinite **measured trajectory diagnostic** was encountered.

\newpage

# Source gap, replay checks, and numerical tolerance

The inspected source branch remained at commit `4c8cc5a0b201e80d6aff9aa2579a707f3a2ac2a7`. All 12 recovered source files match that snapshot, and the original execution hashes match the recovered numerical kernels.

The original driver evaluated diagnostics only at its saved offsets. Its postprocessor linearly interpolated `C4`, `C6`, `C10`, `C14`, and `tracking_norm`, with no interpolation-error allowance, interval maxima, or independent between-record verification. The available postprocessor still contained continuous-time integrations; the paper's current **discrete** calculation was reconstructed explicitly for this audit. That reconstruction matches all 174 archived durations. Thinning the same records or reproducing the interpolation would not independently establish an upper envelope.

## Replay protocol

1. Match each trajectory to its original target, width, seed, and checkpoint metadata. The key `case{i}_gd_5000` is the global 25k state because the driver started at global 20k.
2. Run the original uninstrumented GD kernel from 25k to 30k and compare with the archived 30k parameters.
3. Run the instrumented version, recording diagnostics at every state, and compare its parameters with both the original kernel and archived states at global 30k and 80k.
4. Compare replayed diagnostics with all 241 original diagnostic records through 125k. Independently check the five disputed diagnostic formulas in NumPy at every restart.
5. Check the four comparison inequalities, residual caps, and coarse-Gram positivity at every state. Repeat the scalar comparison using actual per-update inputs. No replay extends past global 125k.

**Table 5. Replay validation, aggregated over all 58 trajectories.**

| Check | Measured result |
|---|---:|
| Original-kernel 25k-to-30k maximum parameter error | $8.326672684688674\times10^{-17}$ |
| Instrumented 30k/80k maximum parameter error | $2.220446049250313\times10^{-16}$ |
| Instrumented versus original 5k replay, bitwise equality | 58/58 |
| Saved diagnostic comparisons passing | 58/58 |
| Largest saved-diagnostic error divided by its gate | $8.913967076287393\times10^{-5}$ |
| Independent NumPy restart checks passing | 58/58 |
| Largest independent diagnostic error divided by its gate | $0.035829115858060576$ |

For an inequality $a\le b$, the raw signed error is $a-b$. A violation is substantive if

$$
a-b>256\epsilon_{64}\max(1,|a|,|b|),\qquad \epsilon_{64}=2^{-52}.
$$

No raw value is clipped to make a check pass. Parameter replay gates are $10^{-12}+10^{-10}|\text{reference}|$. Saved-diagnostic gates are $10^{-12}+10^{-9}|\text{reference}|$. Independent NumPy gates are $256\epsilon_{64}(1+|\text{reference}|)$. Component checks also confirm the half-MSE update, all three scalar recurrences against the original formulas, and endpoint/duration indexing.

\newpage

# Diagnostic-envelope evidence

For each diagnostic, the audited error is actual minus interpolated. Each moment field covers 5,800,058 state values across the cohort; tracking covers 5,800,000 executed pre-update values. Case IDs are the zero-based manifest indices listed in the trajectory tables below.

**Table 6. Largest raw undershoot over the entire interval, including saved nodes. Values are printed to 12 significant digits; the embedded tables preserve full precision.**

| Field | Case | Global update | Actual minus interpolated | Tolerance there |
|----|---:|-------:|---------------:|---------------:|
| $\chi_4$ | 25 | 32,000 | $1.33226762955\times10^{-15}$ | $7.60204315777\times10^{-14}$ |
| $\chi_6$ | 40 | 121,500 | $1.77635683940\times10^{-14}$ | $5.79909484262\times10^{-13}$ |
| $\chi_{10}$ | 40 | 123,000 | $3.41060513165\times10^{-12}$ | $6.22232129001\times10^{-11}$ |
| $\chi_{14}$ | 40 | 123,000 | $6.11180439591\times10^{-10}$ | $9.03062802863\times10^{-9}$ |
| $\lVert R\rVert_2$ | 9 | 43,360 | $9.99418509028\times10^{-16}$ | $5.68434188608\times10^{-14}$ |

**Table 7. Actual and interpolated inputs at the Table 6 extrema.**

| Field | Actual | Interpolated |
|---|---:|---:|
| $\chi_4$ | 1.3373655754913345 | 1.3373655754913332 |
| $\chi_6$ | 10.201875536055102 | 10.201875536055084 |
| $\chi_{10}$ | 1094.6423376205378 | 1094.6423376205344 |
| $\chi_{14}$ | 158868.48837753435 | 158868.48837753374 |
| $\lVert R\rVert_2$ | $6.178971179064819\times10^{-13}$ | $6.168976993974543\times10^{-13}$ |

The four moment extrema above occur at saved checkpoints. The following independent interior check excludes every saved checkpoint.

**Table 8. Largest raw undershoot strictly between diagnostic checkpoints.**

| Field | Case | Global update | Actual minus interpolated | Tolerance there |
|----|---:|-------:|---------------:|---------------:|
| $\chi_4$ | 52 | 26,796 | $8.88178419700\times10^{-16}$ | $7.48845890483\times10^{-14}$ |
| $\chi_6$ | 52 | 25,201 | $2.22044604925\times10^{-15}$ | $1.18224453045\times10^{-13}$ |
| $\chi_{10}$ | 52 | 28,701 | $5.32907051820\times10^{-15}$ | $4.28036007282\times10^{-13}$ |
| $\chi_{14}$ | 52 | 28,701 | $1.42108547152\times10^{-14}$ | $2.14755631899\times10^{-12}$ |
| $\lVert R\rVert_2$ | 9 | 43,360 | $9.99418509028\times10^{-16}$ | $5.68434188608\times10^{-14}$ |

Raw positive counts are 2,453, 2,871, 3,949, 4,676, and 561,770 for these five fields, respectively. **Every substantive-violation count is zero**, including at and between checkpoints. The largest error/tolerance ratio over all five fields and all runs is 0.14175850410892604. Thus raw interpolation is not asserted to be an exact real-arithmetic upper envelope; the actual-input recurrence removes reliance on that assertion.

\newpage

# Bound checks, residual cap, and complete group summaries

For each input method, each of the four comparison checks covers 174 run/comparison pairs and 100,001 states per pair: **17,400,174 state comparisons**. Finite comparisons are counted separately from vacuous infinite upper bounds.

**Table 9. Every-state comparison audit. G, P, and T are all included.**

| Check | Finite, interpolated | Finite, actual | Raw positive, old/new | Violations, old/new |
|---------------|---------:|---------:|---------:|--------:|
| Radius | 12,375,276 | 12,375,291 | 9 / 9 | 0 / 0 |
| Non-affine output | 12,375,124 | 12,375,146 | 0 / 0 | 0 / 0 |
| Normalized RMS slope | 12,375,276 | 12,375,291 | 0 / 0 | 0 / 0 |
| Relative training-error floor | 17,400,174 | 17,400,174 | 0 / 0 | 0 / 0 |

The largest raw radius excess is $4.440892098500626\times10^{-16}$ at global 25k in case 12, below tolerance. The smallest observed output, normalized-slope, and relative-error margins are $0.0013171369097033135$, $0.00005489549318296659$, and $0.0014365755126094504$, respectively. They occur at global 25k in cases 54, 53, and 54. These extrema agree for both input methods.

The total-residual and fine-residual caps each cover all 5,800,058 states, with no substantive violations. The largest total-residual ratio to $E_0$ is **1.0000000000000002**, at the restart of case 0, with absolute excess $1.1102230246251565\times10^{-16}$. The largest fine-residual ratio is **0.9999999999999919**, at the restart of case 52. The minimum coarse-Gram eigenvalue is **1.269607659508499**, at the restart of case 29. The decomposition is numerically invertible throughout.

**Table 10. Complete group summaries. Every value is identical for archived durations, reconstructed interpolation, and actual-input verification. Durations are updates after the restart.**

| Panel | Comparison | Runs | Median | Minimum | Full interval |
|---|---|---:|---:|---:|---:|
| Primary | G | 46 | 16,500 | 15,000 | 0/46 |
| Primary | P | 46 | 87,750 | 71,500 | 8/46 |
| Primary | T | 46 | 100,000 | 79,000 | 32/46 |
| Confirmation | G | 6 | 16,500 | 16,000 | 0/6 |
| Confirmation | P | 6 | 86,250 | 76,000 | 1/6 |
| Confirmation | T | 6 | 100,000 | 86,500 | 4/6 |
| Wider | G | 6 | 35,250 | 32,500 | 0/6 |
| Wider | P | 6 | 100,000 | 100,000 | 6/6 |
| Wider | T | 6 | 100,000 | 100,000 | 6/6 |

Independent aggregation using the ordinary median confirms all 27 source/panel/comparison summaries. No trajectory is missing, incomplete, or excluded because a criterion failed.

\newpage

# Complete trajectory results: primary seed 30

All rows use width 705, $h=2/512$, and seed 30. Durations below are identical for the archived, interpolated-input, and actual-input calculations. The final column is the maximum absolute parameter discrepancy against the archived 30k and 80k states, printed to six significant digits.

**Table 11. All 23 primary seed-30 trajectories. G/P/T durations are updates after global 25k.**

| Case | Target | G | P | T | Maximum parameter error |
|----|----------------|-------:|-------:|-------:|-------------------:|
| 0 | `moment5` | 16,500 | 89,500 | 100,000 | $1.66533\times10^{-16}$ |
| 1 | `mixed_sine` | 16,000 | 91,500 | 100,000 | $9.71445\times10^{-17}$ |
| 2 | `gauss_left` | 17,500 | 79,000 | 90,000 | $1.11022\times10^{-16}$ |
| 3 | `bump_right` | 16,500 | 77,500 | 100,000 | $1.66533\times10^{-16}$ |
| 4 | `step_right` | 20,500 | 80,500 | 90,000 | 0 |
| 5 | `kink_abs` | 32,000 | 100,000 | 100,000 | 0 |
| 6 | `sine` | 23,500 | 100,000 | 100,000 | $8.32667\times10^{-17}$ |
| 7 | `runge` | 53,000 | 100,000 | 100,000 | 0 |
| 8 | `moment3` | 16,500 | 94,000 | 94,000 | $1.24900\times10^{-16}$ |
| 9 | `moment9` | 16,500 | 89,500 | 100,000 | $9.71445\times10^{-17}$ |
| 10 | `localized_sine` | 16,000 | 91,500 | 100,000 | $6.93889\times10^{-17}$ |
| 11 | `chirp` | 16,500 | 92,000 | 100,000 | $6.93889\times10^{-17}$ |
| 12 | `moment4` | 16,500 | 89,500 | 100,000 | $1.24900\times10^{-16}$ |
| 13 | `blend_m010` | 16,500 | 89,000 | 100,000 | $1.11022\times10^{-16}$ |
| 14 | `blend_p001` | 16,500 | 90,000 | 100,000 | $8.32667\times10^{-17}$ |
| 15 | `blend_p010` | 16,500 | 90,500 | 100,000 | $1.24900\times10^{-16}$ |
| 16 | `blend_p030` | 16,500 | 91,500 | 100,000 | $1.38778\times10^{-16}$ |
| 17 | `exp_right` | 36,500 | 100,000 | 100,000 | $1.52656\times10^{-16}$ |
| 18 | `exp_left` | 21,500 | 95,000 | 95,500 | $2.22045\times10^{-16}$ |
| 19 | `gauss_right` | 16,500 | 84,000 | 100,000 | $8.32667\times10^{-17}$ |
| 20 | `bump_left` | 17,500 | 75,500 | 83,000 | $1.24900\times10^{-16}$ |
| 21 | `step_left` | 23,000 | 80,500 | 84,500 | 0 |
| 22 | `kink_relu` | 21,000 | 86,000 | 86,000 | 0 |

Every listed trajectory completed all 100,000 replay updates and has 100,001 finite diagnostic states. Each passes the original-kernel replay, instrumented replay, saved-diagnostic, and independent diagnostic checks. Each has zero substantive diagnostic-envelope, radius, output, slope, error-floor, and residual-cap violations. These statements also apply to every trajectory in Tables 12 and 13.

The full run identifier is `primary_<target>_w705_s30`. Thus the case index, target, and page-level settings identify every trajectory unambiguously.

\newpage

# Complete trajectory results: primary seed 31

All rows use width 705, $h=2/512$, and seed 31. Duration definitions and parameter-error reporting are the same as in Table 11.

**Table 12. All 23 primary seed-31 trajectories. Every duration is unchanged by actual-input verification.**

| Case | Target | G | P | T | Maximum parameter error |
|----|----------------|-------:|-------:|-------:|-------------------:|
| 23 | `sine` | 22,500 | 100,000 | 100,000 | $1.11022\times10^{-16}$ |
| 24 | `runge` | 49,500 | 100,000 | 100,000 | 0 |
| 25 | `moment3` | 16,000 | 89,000 | 89,000 | $1.52656\times10^{-16}$ |
| 26 | `moment5` | 15,500 | 84,500 | 100,000 | $1.11022\times10^{-16}$ |
| 27 | `moment9` | 15,500 | 84,500 | 100,000 | $1.24900\times10^{-16}$ |
| 28 | `mixed_sine` | 15,500 | 88,000 | 100,000 | $9.71445\times10^{-17}$ |
| 29 | `localized_sine` | 15,000 | 85,500 | 100,000 | $8.32667\times10^{-17}$ |
| 30 | `chirp` | 15,500 | 87,500 | 100,000 | $6.93889\times10^{-17}$ |
| 31 | `moment4` | 15,500 | 84,500 | 100,000 | $1.11022\times10^{-16}$ |
| 32 | `blend_m010` | 15,500 | 84,000 | 100,000 | $1.11022\times10^{-16}$ |
| 33 | `blend_p001` | 15,500 | 84,500 | 100,000 | $1.11022\times10^{-16}$ |
| 34 | `blend_p010` | 15,500 | 85,000 | 100,000 | $9.71445\times10^{-17}$ |
| 35 | `blend_p030` | 15,500 | 86,000 | 100,000 | $9.71445\times10^{-17}$ |
| 36 | `exp_right` | 35,000 | 100,000 | 100,000 | $1.24900\times10^{-16}$ |
| 37 | `exp_left` | 21,500 | 95,500 | 95,500 | $1.38778\times10^{-16}$ |
| 38 | `gauss_left` | 17,000 | 75,000 | 85,500 | $1.52656\times10^{-16}$ |
| 39 | `gauss_right` | 15,500 | 79,500 | 100,000 | $9.71445\times10^{-17}$ |
| 40 | `bump_left` | 16,500 | 71,500 | 79,000 | $1.52656\times10^{-16}$ |
| 41 | `bump_right` | 15,500 | 74,000 | 100,000 | $1.11022\times10^{-16}$ |
| 42 | `step_left` | 22,000 | 82,000 | 87,000 | 0 |
| 43 | `step_right` | 19,500 | 78,500 | 88,000 | 0 |
| 44 | `kink_abs` | 30,500 | 100,000 | 100,000 | 0 |
| 45 | `kink_relu` | 20,000 | 82,500 | 83,000 | 0 |

The full run identifier is `primary_<target>_w705_s31`. Case 40 attains the minimum primary target-refined duration of 79,000 updates. Its exact first failed criterion moves from local update 79,015 to 79,016 with actual inputs; both lie after the same 79,000 checkpoint.

\newpage

# Complete trajectory results: confirmation and wider panels

**Table 13a. All six confirmation trajectories. Width 705, $h=2/512$, seed 33.**

| Case | Target | G | P | T | Maximum parameter error |
|----|----------------|-------:|-------:|-------:|-------------------:|
| 46 | `moment5` | 16,000 | 88,000 | 100,000 | $1.66533\times10^{-16}$ |
| 47 | `mixed_sine` | 16,000 | 90,500 | 100,000 | $8.32667\times10^{-17}$ |
| 48 | `gauss_left` | 17,000 | 76,000 | 86,500 | $1.24900\times10^{-16}$ |
| 49 | `bump_right` | 16,000 | 77,500 | 100,000 | $1.11022\times10^{-16}$ |
| 50 | `step_right` | 21,000 | 84,500 | 94,000 | 0 |
| 51 | `kink_abs` | 31,500 | 100,000 | 100,000 | 0 |

The full identifiers are `confirmation_<target>_w705_s33`.

**Table 13b. All six wider trajectories. Width 1,409, $h=2/1024$, seed 31.**

| Case | Target | G | P | T | Maximum parameter error |
|----|----------------|-------:|-------:|-------:|-------------------:|
| 52 | `moment5` | 33,500 | 100,000 | 100,000 | $9.71445\times10^{-17}$ |
| 53 | `mixed_sine` | 32,500 | 100,000 | 100,000 | $1.11022\times10^{-16}$ |
| 54 | `gauss_left` | 36,500 | 100,000 | 100,000 | $1.80411\times10^{-16}$ |
| 55 | `bump_right` | 34,000 | 100,000 | 100,000 | $9.71445\times10^{-17}$ |
| 56 | `step_right` | 44,500 | 100,000 | 100,000 | 0 |
| 57 | `kink_abs` | 66,000 | 100,000 | 100,000 | 0 |

The full identifiers are `wider_<target>_w1409_s31`. All 58 trajectories are now enumerated once. Pilot and native-kernel validation replays are not additional scientific trajectories.

## What the counts establish

The generic comparison loses informativeness before 100k in every run. Affine projection covers the full interval in 8/46 primary runs, 1/6 confirmation runs, and 6/6 wider runs. Target refinement covers it in 32/46, 4/6, and 6/6, respectively. These are statements about the prescribed slope/error criteria, not whether an inequality has been violated.

The audit finds no substantive bound violations in either the old interpolated or new actual-input calculations. Its evidence supports the original G.3 interpretation: target refinement preserves informative bounds over most of each primary continuation, and affine projection suffices over the full wider continuations.

\newpage

# Exact threshold changes and manuscript correction

**Table 14. All 17 changed first-failure indices. Indices are local updates after global 25k; add 25,000 for global indices. Every shift is later by one update. Reported durations remain unchanged.**

| Case | Comparison | Old first failure | Actual-input first failure | Duration, both |
|---|---|---:|---:|---:|
| 2 | T | 90,220 | 90,221 | 90,000 |
| 4 | P | 80,680 | 80,681 | 80,500 |
| 11 | P | 92,361 | 92,362 | 92,000 |
| 18 | T | 95,813 | 95,814 | 95,500 |
| 20 | P | 75,652 | 75,653 | 75,500 |
| 20 | T | 83,209 | 83,210 | 83,000 |
| 21 | P | 80,780 | 80,781 | 80,500 |
| 21 | T | 84,838 | 84,839 | 84,500 |
| 22 | T | 86,250 | 86,251 | 86,000 |
| 37 | P | 95,586 | 95,587 | 95,500 |
| 40 | T | 79,015 | 79,016 | 79,000 |
| 42 | P | 82,430 | 82,431 | 82,000 |
| 42 | T | 87,005 | 87,006 | 87,000 |
| 43 | P | 78,756 | 78,757 | 78,500 |
| 45 | T | 83,117 | 83,118 | 83,000 |
| 48 | T | 86,660 | 86,661 | 86,500 |
| 50 | P | 84,559 | 84,560 | 84,500 |

## Minimal manuscript edit

Replace the opening interpolation sentence of G.3 with the following. Preserve the restart definitions, theorem, thresholds, Table 5, and interpretation.

```latex
We evaluate (G.6) at every update using the actual $\chi_k$ and
$\|R_n\|$, recovered by replaying the archived GD trajectories.
The replay audit verifies the residual cap, the radius and output
comparisons, and (G.7) at every iterate to float64 tolerance;
all durations in Table~5 are unchanged from the interpolated calculation.
```

## Limits of the finding

This is an exhaustive numerical check on the specified discrete trajectories, not an outward-rounded proof in exact arithmetic. No uncertainty estimate for another initialization, target, learning rate, or optimizer is implied. The reference-window concentration diagnostic before 25k was not newly replayed; the present audit addresses the requested G.3 comparisons over 25k-125k. No G.4 or Adam conclusion is added. All measured trajectory diagnostics are finite; uninformative scalar ceilings are explicitly retained.

\newpage

# Provenance and evidence included in this PDF

The audited manuscript is **QI MLPs / ICLR 2027 Submission, version (67)**. Its G.3 appears on printed page 51. The manuscript's SHA-256 is:

```text
757359bd5ca8e26a09d6dd9999b478a779a7de7af447e27a0fa140408e82ddb2
```

The original branch is `paper/population-acquisition`. Source and completed audit revisions are:

```text
Original: 4c8cc5a0b201e80d6aff9aa2579a707f3a2ac2a7
Audit:    ec90287c56b11c64e0866d6d030c7af95b86d6ec
```

Original cases were recovered from five collections dated 2026-09-25: development, panel30, panel31, confirmation, and widths. The manifest records each case's original collection, case index, checkpoint key, input hash, restart values, and target projection constants.

The source trace is explicit: `population_window_run.py` defines recording offsets at line 76 and evaluates/saves diagnostics and states at lines 89-104. `population_concentration_analysis.py` interpolates the moments at lines 70-74 and tracking at line 87; its lines 82 and 94 contain the archived continuous-time calculations. `population_concentration.py` defines the comparison formulas and a discrete helper. `mechanism_persistence_kernel.py` supplies the original joint gradient and $F+R$ decomposition. The three target-definition modules are `targets.py`, `adam_forces.py`, and `effective_feedback_holdout.py`. Their relevant numerical definitions have been reproduced in this report.

The completed replay used NVIDIA H100 80GB devices, JAX 0.11.1, NumPy 2.5.1, and enabled FP64. A three-case 5k pilot passed before the six production tasks. Production app `ap-2q3b832UBjJkZuxZDkiST5` completed all 58 trajectories. Slurm job 552 was cancelled while pending; no Slurm replay ran. The Modal launch was bounded by the approved $20 reservation cap. An initial import failure was fixed before the successful pilot and produced no scientific trajectory.

## Embedded, portable evidence

The following PDF attachment is the evidence bundle itself, not a link to an external filesystem. A reader that supports PDF attachments can save it directly. The printed report contains the definitions, all trajectory durations, all substantive-violation outcomes, and the extrema needed to assess the stated conclusions even without extracting it.

\textattachfile[color={0 0.2 0.5},mimetype=application/zip,description={Full-precision QUILL G.3 audit evidence and replay inputs}]{output/pdf/QUILL_G3_Audit_Evidence.zip}{\textbf{Embedded attachment: QUILL G.3 audit evidence (ZIP, 5.35 MB)}}

The 140-file bundle includes all six full-precision audit CSVs, summary and independent-verification JSON, 58 individual replay execution records, 58 recovered input packs containing the target arrays and archived 25k/30k/80k states, the original source archive, and the audit implementation. The comparison CSV contains 1,392 run/method/bound/check records; the diagnostic-envelope CSV has 290 run/field records. Each retains the every-update extrema, counts, and worst-case location. The complete 5.8-million-update time series is summarized by these audit records rather than printed or embedded as hundreds of megabytes of trajectory arrays.

The evidence bundle SHA-256 is:

```text
62b9417c527d52e06a4a4d317276382133e01b7bfc7c0511d5a8bc7c5f68241f
```

The attached implementation makes the reconstruction procedure inspectable: start from each archived 25k state, perform exactly 100,000 original GD updates while measuring the stated fields, verify the archived 30k/80k parameters and diagnostic nodes, then advance each scalar recurrence with left-endpoint inputs and apply the strict duration convention. No local document reference is needed to understand the result or the proposed manuscript correction.
