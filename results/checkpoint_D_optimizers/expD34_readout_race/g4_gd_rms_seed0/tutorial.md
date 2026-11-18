---
title: "Why GD has a slope-growth budget"
subtitle: "A tutorial on QUILL Appendix G.4"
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
  - \usepackage{fancyhdr}
  - \usepackage{etoolbox}
  - |
    \pagestyle{fancy}
    \fancyhf{}
    \fancyhead[L]{\small\sffamily QUILL / Appendix G.4}
    \fancyhead[R]{\small\sffamily A slope-budget tutorial}
    \fancyfoot[C]{\small\thepage}
    \renewcommand{\headrulewidth}{0.3pt}
    \setlength{\emergencystretch}{2em}
    \AtBeginEnvironment{longtable}{\small}
---

# The idea

GD can increase the network's slopes while reducing its training loss. Appendix G.4 connects these two changes: **if each step delivers sufficient loss decrease, and outward slope motion is controlled relative to the full gradient, the remaining loss and residual provide a finite budget for RMS-slope growth.** The argument is a conditional theorem, with conditions that we measure along each trajectory.

In the completed study, all 288 GD trajectories satisfy the checked conditions from 30k through 400k updates. Every resulting RMS ceiling stays below the QUILL construction reference, 18.375. This is strong evidence for a useful GD mechanism over the tested interval. Extending the conclusion indefinitely would require controlling the conditions indefinitely. We do not yet have a comparably informative, validated ceiling for Adam.

**Symbols. Slopes are measured across neurons within one network; aggregations across functions come afterward.**

| Symbol | Meaning |
|---------------|------------------------------------------------------|
| $\gamma$, $W$ | Vector of hidden-neuron slopes; hidden width |
| $A=\lVert\gamma\rVert^2$, $s=\sqrt{A/W}$ | Squared slope norm; RMS slope across neurons |
| $L$, $E=\sqrt{2L}$ | Half mean-squared training error; residual RMS |
| $g=\nabla L$, $G=\lVert g\rVert^2$ | Full joint gradient; its squared Euclidean norm |
| $c_n$ | Actual loss decrease divided by GD's first-order prediction |
| $k_n$, $K_{\rm obs}(T)$ | Outward-growth diagnostic; its maximum over executed updates in the analysis interval |
| $B_T$ | RMS-slope ceiling computed for one trajectory |

## The model and the comparison origin

We train every parameter of the scalar-input, scalar-output network

$$
q_\theta(x)=a_0+\sum_{j=1}^{W}a_j\tanh(\gamma_jx+b_j),
\qquad
L(\theta)=\frac{1}{2N_{\rm tr}}\sum_{i=1}^{N_{\rm tr}}
\bigl(q_\theta(x_i)-y_i\bigr)^2.
$$

The update is exactly $\theta_{n+1}=\theta_n-\eta g_n$, with constant $\eta$. Thus $G_n$ includes the gradients of the slopes, hidden biases, readout weights, and output bias. It is a sum of squares, with no averaging over parameters.

The budget starts at $n_0=30000$. We write $A_0=A_{n_0}$, $L_0=L_{n_0}$, $E_0=E_{n_0}$, and $s_0=s_{n_0}$; the subscript zero denotes this reference state. Training continues unchanged. A state indexed by $T$ is the state after exactly $T$ updates.

\newpage

# What the two diagnostics mean

## $c_n$: how reliably a GD step spends loss

For a nonzero full gradient, define

$$
c_n=\frac{L_n-L_{n+1}}{\eta G_n}.
$$

The first-order approximation to the loss change is
$L(\theta_n-\eta g_n)-L_n\approx-\eta G_n$. Therefore $c_n\approx1$ means the actual loss decrease closely matches that prediction. The condition $c_n\geq\tfrac12$ says that at least half the predicted decrease occurs. It lets us charge the squared step to a reduction in loss:

$$
\eta G_n\leq2(L_n-L_{n+1}).
$$

There is no general restriction $c_n\leq1$; a negative $c_n$ means the loss increased. If the gradient is $\ell$-Lipschitz along the update segment, the descent lemma gives $c_n\geq1-\eta\ell/2$. Hence $\eta\ell\leq1$ is a sufficient justification for the required decrease. The experiment measures the actual decrease directly, without estimating $\ell$.

## $k_n$: how much gradient activity points toward larger slopes

The slope update gives an exact identity:

$$
A_{n+1}-A_n
=-2\eta\langle\gamma_n,g_{\gamma,n}\rangle
 +\eta^2\lVert g_{\gamma,n}\rVert^2.
$$

The first term is the radial contribution: it increases $A_n$ when the slope update points outward. Define $[u]_+=\max(u,0)$ and

$$
k_n=\frac{E_n[-\langle\gamma_n,g_{\gamma,n}\rangle]_+}{G_n},
\qquad
K_{\rm obs}(T)=\max_{n_0\leq n<T} k_n.
$$

The numerator uses the **signed inner product summed over all neurons before taking the positive part**. Inward motion of some neurons can offset outward motion of others. The denominator measures the full gradient, including readout and bias updates. A readout-dominated gradient can therefore have a small $k_n$ even when some slopes move outward.

$k_n$ is neither a fraction nor a slope. It need not lie between zero and one. Its role is the inequality

$$
[-\langle\gamma_n,g_{\gamma,n}\rangle]_+
\leq K\,G_n/E_n.
$$

The factor $E_n$ is chosen so that this inequality combines with loss decrease to telescope in **residual RMS**. $K$ controls how much outward slope growth is allowed per unit of that budget. Larger $K$ permits more growth; larger lower bounds on $c_n$ constrain it more strongly. Even $k_n=0$ leaves the quadratic, $\eta^2$ term in the slope update.

If $g_n=0$ exactly, the step is stationary: set $k_n=0$, leave $c_n$ undefined, and check unchanged parameters and loss directly. A nonzero update lost to floating-point rounding is a separate numerical event.

\newpage

# The telescoping proof

Suppose that, on every executed update $n_0\leq n<T$ with nonzero gradient,

$$
c_n\geq\tfrac12,\qquad k_n\leq K.
$$

For nonzero gradients under squared loss, $E_n>0$. Stationary steps contribute zero and can be omitted from the divisions below.

**1. Bound the one-step increase in squared slope norm.** Use the outward part of the inner product and $\lVert g_{\gamma,n}\rVert^2\leq G_n$:

$$
A_{n+1}-A_n\leq 2\eta K\frac{G_n}{E_n}+\eta^2G_n.
$$

**2. Convert gradient size to loss decrease.** Since $c_n\geq\tfrac12$,

$$
A_{n+1}-A_n
\leq 4K\frac{L_n-L_{n+1}}{E_n}
     +2\eta(L_n-L_{n+1}).
$$

**3. Convert the first term to residual-RMS decrease.** Loss is nonincreasing, so $0\leq E_{n+1}\leq E_n$ and

$$
\frac{L_n-L_{n+1}}{E_n}
=(E_n-E_{n+1})\frac{E_n+E_{n+1}}{2E_n}
\leq E_n-E_{n+1}.
$$

**4. Sum over updates.** Every intermediate loss and residual cancels with its neighbor, giving the refined bound

$$
\boxed{A_T\leq A_0+4K(E_0-E_T)+2\eta(L_0-L_T).}
$$

This is the telescoping step. The total permitted increase depends on how much residual and loss can be spent after the restart, rather than on an explicit factor of $T-n_0$.

**5. Obtain a simple RMS ceiling.** Drop the nonnegative remaining $E_T,L_T$ and divide by $W$:

$$
\boxed{s_T\leq B_T
=\sqrt{s_0^2+\frac{4K_{\rm obs}(T)E_0+\eta E_0^2}{W}}.}
$$

For each finite prefix, its own observed maximum is a valid choice of $K$. Every ceiling must also carry the prefix's decrease-validity flag.

**General decrease constant.** The same proof with $c_n\geq c>0$ gives

$$
A_T\leq A_0+\frac{2K}{c}(E_0-E_T)+\frac{\eta}{c}(L_0-L_T).
$$

The important ratio is $K/c$. The published figures use $c=\tfrac12$ throughout, even though measured minima are close to one. Their ceilings are not silently tightened using the latter values.

\newpage

# How to read a ceiling

## A worked example from the completed study

Consider the registered Airy target at $\eta=10^{-2}$ with default initialization. At the 30k origin and over the subsequent 370k updates, its recorded values are

$$
s_0=0.718640,\quad E_0=0.748709,\quad
K_{\rm obs}(400000)=693.050837,\quad
c_{\min}=0.9999701422.
$$

With $W=196$, the ceiling's three contributions are

$$
\begin{aligned}
B^2
&=s_0^2+\frac{4KE_0}{196}+\frac{0.01E_0^2}{196}\\
&=0.51644349+10.58966667+0.00002860,\\
B&=3.332587.
\end{aligned}
$$

The measured endpoint RMS slope is $1.386817$. The ceiling is visibly loose, but it is only $18.14\%$ of the construction reference, $18.375$. Thus it still excludes reaching that reference on the checked interval. This is one illustrative run, chosen after the study; the next page reports all groups.

## Where the slack enters

The proof discards inward slope contractions, replaces each $k_n$ with the worst value in the prefix, and bounds the slope-gradient norm by the full gradient norm. It also uses the conservative decrease constant $1/2$ and, for the simple ceiling, allows all remaining loss and residual to be spent. These steps explain why the ceiling can be much larger than the observed RMS slope.

A loose ceiling is still useful when it separates the entire checked trajectory from a relevant comparison scale. It need not predict the exact final slope. Because $K_{\rm obs}$ is measured on the same trajectory, the experimental ceiling is an **a posteriori bound**, rather than an independent forecast made before training.

## Why a time-free formula is not automatically a forever theorem

$B_T$ has no explicit multiplicative factor of $T$, but $K_{\rm obs}(T)$ can grow with $T$. Its measured value through 400k does not bound unseen future updates. To obtain indefinite confinement below 18.375 from this argument, one would need to establish the decrease condition and a sufficiently small **uniform** upper bound on all future $k_n$.

Finite loss decrease alone does not bound parameter growth. An elementary example outside this benchmark is $L(\gamma)=\tfrac12e^{-2\gamma}$, with $\gamma_0=0$ and $0<\eta\leq\tfrac12$. GD obeys

$$
\gamma_{n+1}=\gamma_n+\eta e^{-2\gamma_n},\qquad
k_n=\gamma_ne^{\gamma_n}.
$$

Here $L''(\gamma)\leq2$ on the trajectory, so $c_n\geq\tfrac12$. Nevertheless $\gamma_n$ diverges: if it were bounded above by $M$, every increment would be at least $\eta e^{-2M}>0$. Consequently $k_n$ is unbounded. This example explains the logical need for the $K$ condition; it makes no claim about the benchmark's long-time behavior.

\newpage

# What the completed experiment establishes

The study contains all $32\times3\times3=288$ configurations: 32 targets, learning rates $10^{-2},10^{-3},10^{-4}$, and initialization scales $1,2,4$. Every network has width 196 and trains for 400,000 full-batch FP64 GD updates. The 1,024 training points are $x_i=-1+2(i+1/2)/1024$, $i=0,\ldots,1023$. Targets are normalized by their discrete training RMS. These are training-trajectory measurements.

One native FP64 PyTorch-default initialization is cloned across functions and learning rates. The larger initializations multiply only its first-layer weights and biases by 2 or 4, preserving the initial readout. All parameters train at the same constant learning rate, without momentum, weight decay, clipping, or a schedule. There is one paired seed, so these results do not quantify variation across seeds.

**Table 1. Endpoint RMS slopes and ceilings at 400k, using the common 30k origin. Each row contains all 32 functions. Medians average the two middle per-run values. Displayed numbers are rounded.**

| Learning rate | Init. | Median measured $s$ | Median ceiling $B$ | Maximum ceiling $B$ |
|---------------|------:|-------------------:|-------------------:|--------------------:|
| $10^{-2}$ | 1 | 0.873 | 2.716 | 14.128 |
| $10^{-2}$ | 2 | 1.374 | 2.996 | 6.919 |
| $10^{-2}$ | 4 | 2.355 | 3.034 | 6.014 |
| $10^{-3}$ | 1 | 0.644 | 1.626 | 9.572 |
| $10^{-3}$ | 2 | 1.160 | 1.915 | 4.772 |
| $10^{-3}$ | 4 | 2.246 | 2.624 | 4.865 |
| $10^{-4}$ | 1 | 0.569 | 1.127 | 4.789 |
| $10^{-4}$ | 2 | 1.119 | 1.474 | 2.322 |
| $10^{-4}$ | 4 | 2.228 | 2.301 | 3.016 |

The group median ceilings are $6.13\%$--$16.51\%$ of 18.375; the largest individual ceiling is $76.89\%$. All 288 ceilings are applicable and below the reference. The maximum observed $K$ is 11,331.8193: success is determined by the resulting ceiling, not by meeting the old, fixed allowance of roughly 1,000.

## Checks cover every update

The audit includes updates $30000,\ldots,399999$, totaling 106,560,000 executed updates across the 288 trajectories. A final forward evaluation at the 400k state closes the last loss-decrease check. A gradient at that endpoint is excluded from $K_{\rm obs}(400000)$.

The global minimum $c_n$ is **0.9999351019803431**, above $1/2$. At every completed update, the code also checks the refined slack

$$
D_T=A_0+4K_{\rm obs}(T)(E_0-E_T)+2\eta(L_0-L_T)-A_T
$$

and the simpler inequality $s_T\leq B_T$. The smallest raw refined slack is $6.00750\times10^{-10}>0$. There are zero failed-decrease, unresolved, nonfinite, stationary, or arithmetic-audit events in these analysis prefixes, and no missing runs. Plot records are spaced by 500 updates; cumulative and block extrema cover all intervening updates. The arithmetic-audit tolerance is $128\epsilon_{64}$ times the relevant magnitude scale and never modifies $k_n$, $c_n$, or the decrease flag.

For numerical stability, the loss difference is computed as $\tfrac12\operatorname{mean}[(r_n-r_{n+1})(r_n+r_{n+1})]$, using successive training-residual vectors. No denominator floor or diagnostic clipping is applied.

\newpage

# Reading the figures

<figure>

![](figures/figure1_rms_slope_budget.png){width=100%}

<figcaption>

**Figure 1. Completed G.4 study.** Each column is an initialization scale. The upper panels show the median across 32 functions of each run's maximum $k_n$ so far. In the lower panels, solid curves are median current RMS slopes, dashed curves are median ceilings, and shading extends from the median to the maximum ceiling. Thin upper boundaries retain the worst ceiling. The gray line is the QUILL construction reference; the vertical guide marks 200k. Every run remains eligible throughout the window.

</figcaption>
</figure>

The median describes a typical target. The maximum ceiling answers the separate question of whether every tested function remains below the reference. The shading represents variation across functions, not a confidence interval or variability across initialization seeds. All per-run RMS slopes and ceilings are computed before aggregation; multiplying median $K$ by median $E_0$ would not give the median ceiling.

Larger initialization need not produce a larger ceiling. It changes the restart slope $s_0$, residual $E_0$, and later allowance $K$. Their combined effect determines $B$. A large maximum for default initialization therefore does not contradict the higher median measured slope at $4\times$ initialization.

The 18.375 line is the RMS slope used by the comparison construction. This G.4 argument controls a network's RMS slope; it does not itself establish that every accurate network must attain that value, bound every individual neuron by $B$, or derive a training-error floor. Those would require separate approximation statements with their own assumptions.

\newpage

# What changes for Adam

The GD proof depends on the identity between the gradient and the applied direction. Standard Adam instead updates

$$
\theta_{n+1}=\theta_n-\eta d_n,\qquad
d_n=\frac{\widehat m_n}{\sqrt{\widehat v_n}+\varepsilon},
$$

where division is coordinatewise and the hats denote bias-corrected moments. The slope-norm identity now involves $d_{\gamma,n}$, while the first-order loss prediction involves $\langle g_n,d_n\rangle$. Reusing GD diagnostics with denominator $\lVert g_n\rVert^2$ does not connect these quantities in the required way.

## The conditional route is still available

For the actual applied direction, define instead

$$
c_n^d=\frac{L_n-L_{n+1}}{\eta\lVert d_n\rVert^2},\qquad
k_n^d=\frac{E_n[-\langle\gamma_n,d_{\gamma,n}\rangle]_+}
{\lVert d_n\rVert^2}.
$$

If every nonzero step satisfies $c_n^d\geq c>0$ and $k_n^d\leq K$, exactly the same algebra gives

$$
A_T\leq A_0+\frac{2K}{c}(E_0-E_T)+\frac{\eta}{c}(L_0-L_T).
$$

The difficulty is obtaining an informative pair of constants for the actual Adam trajectory. Adaptive scaling can make $\lVert d_n\rVert$ large relative to the loss decrease, making $c_n^d$ very small. Momentum can also produce temporary loss increases. A small $K$ alone is insufficient when $K/c$ is large or the positive-decrease premise fails.

Another route is a nonnegative energy $H_n$ that includes stored momentum. Replace $L_n$ by $H_n$ and $E_n$ by $\sqrt{2H_n}$ in these diagnostics and in the proof. For normalized momentum $m_n=\beta m_{n-1}+(1-\beta)g_n$, with $0\leq\beta<1$, a natural candidate is $H_n=L_n+\beta\eta\lVert m_{n-1}\rVert^2/[2(1-\beta)]$. Adam additionally changes its preconditioner, so such an energy is not automatically decreasing. Controlling that change, while retaining an informative $K/c$, remains a substantive obligation.

## A precise statement of our current understanding

**For GD, we have a rigorous conditional mechanism linking loss dissipation to RMS-slope growth, and exhaustive numerical support for its premises and inequalities on the completed 32-target, 30k--400k study. For Adam, we do not yet have a comparably informative, validated slope-budget bound.**

This is more specific than saying we fully understand GD. Even for GD, deriving a useful uniform bound on $K$ from the architecture and initialization, rather than measuring it afterward, remains open in this argument. Empirically small Adam slopes would likewise be an observation; they would not by themselves establish the premises needed for a theorem.

\newpage

# Source notes and reproducibility

This tutorial explains the completed 32-function study. It introduces no new training, no altered ceilings, and no new Adam empirical result. It is self-contained for the theorem, its interpretation, and the principal measured results. The following repository-relative links identify the underlying evidence for readers with the checkout.

**Evidence sources. Paths below are provenance, not additional assumptions of the theorem.**

| Source | Role |
|--------------------------|--------------------------------------------|
| [Study report](README.md), [configuration](config.json), [completion record](completion.json) | Fixed protocol, cohort accounting, audit totals, and execution provenance |
| [Per-trajectory table](rebuttal_tables/per_trajectory.csv) | All 288 values of $K$, minimum $c$, restart $s_0,E_0$, endpoint $s$, and ceiling |
| [Table R1](rebuttal_tables/table_R1.csv), [Table R2](rebuttal_tables/table_R2.csv) | Full-precision grouped diagnostics and slope/ceiling summaries |
| [Every-update kernel](../../../../experiments/expD34_readout_race/gd_rms_budget/kernel.py) | Half-MSE gradient, GD update, raw diagnostics, extrema, validity, and arithmetic audits |
| [Analysis](../../../../experiments/expD34_readout_race/gd_rms_budget/analyze.py), [plotting](../../../../experiments/expD34_readout_race/gd_rms_budget/plot.py) | Aggregation of measured artifacts and the current median-to-maximum ceiling figure |
| [Validation](validation.json), [artifact checks](artifact_checks.csv), [aggregation checks](median_aggregation_checks.csv) | Independent implementation checks and consistency of saved outputs |

The fixed paired seed is 0. The scientific execution revision is `bebdd27c57cb162eab3f9215dbc66d7335e7eef1`. The worked example uses run `airy8__lr0.01__init1__s0`, with full-precision values

$$
\begin{aligned}
s_0&=0.7186400281363209,& E_0&=0.7487093862974757,\\
K&=693.0508372980458,& s_T&=1.386816873574171,\\
B_T&=3.332587397977253.
\end{aligned}
$$

Independent single-run FP64 PyTorch checks verified the loss, all gradient blocks, actual update, and diagnostics against the batched implementation. Nine configurations duplicated across the compute backends through 31k matched bitwise in the checked arrays; these duplicates are excluded from the 288 scientific trajectories. Original validation also checked endpoint indexing, restart preservation, an exactly stationary case, and a deliberately failing decrease step.

The earlier technical note, `formalization/k_bound_subsection.pdf`, contains the short proof but an older empirical section based on 24 functions and checkpoint diagnostics. Its empirical cohort and historical fixed-$K$ discussion do not describe the completed study used here. The G.3 population-comparison audit is a separate experiment and is not evidence for the G.4 theorem checks.

To render this directly authored Markdown source from the repository root, use Pandoc with XeLaTeX and this study directory as the resource path:

```bash
pandoc \
  results/checkpoint_D_optimizers/expD34_readout_race/\
g4_gd_rms_seed0/tutorial.md \
  --standalone --pdf-engine=xelatex \
  --resource-path=results/checkpoint_D_optimizers/\
expD34_readout_race/g4_gd_rms_seed0 \
  --output=output/pdf/QUILL_G4_Slope_Budget_Tutorial.pdf
```

The displayed table rounds RMS quantities to three decimals. The source CSVs retain full available precision. No rounded value is used to decide applicability or comparison with 18.375.
