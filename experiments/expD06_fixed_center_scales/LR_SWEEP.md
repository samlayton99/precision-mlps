# Constant physical learning-rate sweep

This experiment compares nine fixed readout/slope rate prescriptions under GD
and post-normalization Adam. It uses total widths 256, 512, and 1024, unit-RMS
sine, mixed-frequency sine, and Runge targets, and seed 0. The complete matrix
has 162 runs of 20,000 updates; no rate selection seeds or automatic extensions
are part of this campaign.

The initial physical parameters are shared by every prescription at a width.
With independent standard-normal draws $z_j,\xi_j$ and
$s_W=\sqrt{2/(W+1)}$, initialize

$$
c_{j,0}=\sqrt{\alpha_j}s_W\xi_j\operatorname{sign}(z_j),\qquad
\gamma_{j,0}=\frac53s_W|z_j|,\qquad b_0=0.
$$

This is `core.initial_physical(..., "xavier_a_reference")`: Gaussian Xavier
coefficients in construction-scaled readout coordinates, with small physical
Xavier slopes. It supersedes the signed-envelope initialization for this sweep.
All centers, including halos, stay fixed; signed slopes remain unconstrained.

| Row | Readout factor | Slope factor |
|---|---|---|
| 1 | $1$ | $1$ |
| 2 | $\sqrt h$ | $h^{-1}$ |
| 3 | $h$ | $h^{-1}$ |
| 4 | $\sqrt h$ | $h^{-2}$ |
| 5 | $h$ | $h^{-2}$ |
| 6 | $\sqrt{\alpha_j}$ | $h^{-1}$ |
| 7 | $\alpha_j$ | $h^{-1}$ |
| 8 | $\sqrt{\alpha_j}$ | $h^{-2}$ |
| 9 | $\alpha_j$ | $h^{-2}$ |

The scalar anchor is $\eta_0=0.01$ for GD and $0.001$ for Adam. Uniform
prescriptions use $\eta_c=\eta_\gamma=\eta_0$. For $A_j=\alpha_j^p$, use
$\eta_c=\eta_0(h/\alpha_{\rm ordinary})^p$ to match ordinary-neuron rates to
the corresponding uniform prescription. Bias uses that same ordinary rate.
All factors remain constant. Adam's physical-gradient moments use
$(\beta_1,\beta_2)=(0.9,0.999)$ and $\epsilon=10^{-8}$; factors are applied
only after normalization.

Training uses simultaneous full-batch FP64 updates on half-MSE at $16N+1$
uniform samples, where $(W,N)=(256,225),(512,467),(1024,961)$ and $h=2/N$.
Targets are normalized by their continuous RMS, independently of the training
grid. Rank configurations by arithmetic mean executed MSE over updates
18,001–20,000. The midpoint grid and detached readout refits diagnose accuracy
and acquired features; they do not select checkpoints. There is no separate
selection/final-estimation seed split. These are single-seed comparisons at
prescribed rates, not optimal-rate or initialization-robustness claims.

Run the numerical checks with:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/test_expD06_lr_sweep.py -q
```
