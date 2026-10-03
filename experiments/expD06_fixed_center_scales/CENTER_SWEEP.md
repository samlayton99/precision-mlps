# Two-seed replication with learnable centers

This campaign extends the [constant-rate sweep](LR_SWEEP.md) to seeds 0 and 1
and center factors $C\in\{0,h,\sqrt h,1\}$. It reuses the 162 completed
fixed-center seed-0 outcomes and adds 162 fixed-center seed-1 runs and 972
moving-center runs: 1,134 new trajectories and 1,296 outcomes in total.
Widths, targets, nine readout/slope prescriptions, 20,000 updates, FP64,
training samples, final-window scoring, and Adam conventions are unchanged.

The model is $q(u)=b+\sum_jc_j\tanh(\gamma_j(u-x_j))$. Learn physical
$\gamma_j$ and $x_j$ directly. Center updates are
$\Delta x_j=-\eta_0 C v_j^x$, where $\eta_0=0.01$ for GD and $0.001$ for
Adam, and $v^x$ is the physical gradient or Adam's normalized moment direction.
The center factors act after Adam, independently of readout factors.

Centers start at their existing construction locations with no jitter.
Readouts and slopes use the existing construction-scaled Gaussian Xavier
initialization, with identical physical arrays within each width/seed across
all targets and prescriptions. All new trajectories start from initialization.
Every center, including halos, may cross other centers and leave the domain;
there is no projection, sorting, or movement penalty. Reference spacing $h$,
allowances $\alpha_j$, and initial core/halo identities remain fixed.

The numerical kernel accepts `seed` and `center_factor` in `setup` and
`manifest`, retaining seed 0 and frozen centers as defaults. Moving-center
states add physical centers, their moments and gradients, and cumulative RMS
center movement in units of $h$. The first ten trace columns preserve the
existing diagnostics; five additional columns record center steps, cumulative
movement, gradient and direction norms, and epsilon dominance.

Numerical checks:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/test_expD06_lr_sweep.py tests/test_expD06_center_sweep.py -q
```
