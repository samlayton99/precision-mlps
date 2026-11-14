# Figure 3 target definitions: appendix handoff

Copy the complete contents of [appendix_with_targets.tex](appendix_with_targets.tex)
over the finite-kernel appendix supplied in the conversation. It is a LaTeX
section for the existing paper, with the original figure asset path and no
document preamble.

The added subsection, **Target functions and normalization for Figure 3**, sits
immediately before **Empirical validation of the readout bounds**. It gives the
six exact functions, the 2048-point midpoint grid, training RMS normalization,
the discrete polynomial basis, and the compact bump definition. Figure 3(a,b)
uses only the mixed-sine target; Figure 3(c) uses all six targets. The table
records target definitions; the finite-kernel theorem still concerns the
frozen-feature GD recurrence.

## Placement and cross-references

The supplied appendix is the finite-kernel appendix. The earlier placement
suggestion referred to F.5, **Adam intervention and plotted quantities**, in the
current PDF's separate slow-feature-acquisition appendix. This replacement
keeps all target definitions together in the supplied appendix and lets F.5
refer to that shared subsection. Include the definitions once.

Add the following sentence to the main Figure 3 caption:

```latex
Panels (a,b) use the mixed-sine target; panel (c) uses the six targets
defined, with their normalization, in
Appendix~\ref{app:figure3-targets}, Table~\ref{tab:figure3-targets}.
```

In F.5, replace its opening sentence with:

```latex
The completed study uses $\eta=0.002$, $(\beta_1,\beta_2)=(0.9,0.999)$,
$\epsilon=10^{-8}$, the six targets in Table~\ref{tab:figure3-targets}
(with the definitions and normalization in
Appendix~\ref{app:figure3-targets}), widths $705,1409$, and seeds $30,31$.
```

Keep its following sentence, beginning “Alongside the native second moment,”
and the intervention protocol as written. The new subsection uses literal
`Figure~3` because the main figure's LaTeX label was not supplied; replace that
literal with the paper's actual figure reference if desired.

## Changes and scope

- Added the target-definition subsection, its table, and three labeled equations.
- Corrected the supplied empirical-validation reference from
  `fig:note-spectrum` to `fig:note-spectrum2`, matching the figure label in
  the supplied section.
- Retained the original theorem, proof, bounds, numerical values, and figure
  caption. This edit does not constitute a fresh audit of the rate proof.
- Retained the separate $9.20\times10^{11}$ example's 263 endpoint-inclusive
  samples and $\sin(10\pi x)$ term. That configuration differs from Figure 3's
  2048-point midpoint grid and mixed-sine target with $\sin(14\pi x)$.

## Definition provenance

The main panel's saved
[manifest](../../../results/checkpoint_D_optimizers/expD36_frozen_gamma_probe/figure4_scratch_20260926/production/w128/base/manifest.json)
records the mixed-sine formula and normalization. The panel (c) definitions
were checked against the executed campaign's source files in the
`paper/population-acquisition` history:

| Source under `experiments/expD34_readout_race/` | Definition checked |
|---|---|
| `population_adam_run.py`, `SIX` and `data` | Six-target cohort and function dispatch |
| `adam_forces.py`, `target_values` and `data` | Mixed-sine frequencies and fixed training-grid normalization |
| `targets.py`, `grid`, `polynomial_map`, and `values` | Midpoint grid and discrete degree-five polynomial |
| `effective_feedback_holdout.py`, `raw_values` and `data` | Gaussian, compact bump, smooth step, kink, and normalization |

The degree-five polynomial uses coefficients $0.3$, $0.4$, and $\sqrt{0.75}$
in a discrete orthonormal basis; it is not simply the unnormalized fifth
Legendre polynomial. The Gaussian exponent has no factor of $1/2$.

## Validation

The complete section compiled with `latexmk` in a temporary article wrapper
using the existing readout figure. The final build had no LaTeX warnings,
undefined references, or overfull boxes, and all five rendered pages were
visually checked. The wrapper supplied a placeholder only for the external
main-text theorem reference; the delivered section retains the original
`thm:note-output` label reference. Pagination in the paper depends on its
template.

All 29 labels are unique, and all references within the supplied appendix
resolve. The source polynomial basis was checked for discrete orthonormality;
its degree-five target has training RMS one. The mixed-sine raw training RMS
matches $\sqrt{21/32}=0.8100925873009825$.
