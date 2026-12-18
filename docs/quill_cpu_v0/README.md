# QUILL CPU v0

The annotated Git tag `quill-cpu-v0` pins the code, compiler dependencies, weights and measured results for the compact programmable processor.

## The Explanation

[Verbatim Markdown](the_explanation.md) · [Word document](the_explanation.docx) · [Executable example](../../experiments/quill_machine/explanation.py)

The Markdown preserves the original chat response exactly. The Word copy typesets its math, tables and source code. The Python example assembles the code blocks in execution order and checks the heat–wave example against the saved model and the analytic functions.

## Frozen implementation

The [41-program model](../../results/quill_machine/stress/workloads.pt) is the artifact described in The Explanation. It contains the [original 15-program machine](../../results/quill_machine/matrix_machine.pt) and a larger program catalog. The other exports under `stress/` test capacity and address corruption. They are separate experimental variants.

- [Processor source](../../src/quill_machine/) and [shared function bank](../../src/quill_ops/)
- [Program format and execution paths](../../experiments/quill_machine/README.md)
- [Baseline measurements](../../results/quill_machine/report.md) and [stress tests and limitations](../../results/quill_machine/stress/report.md)
- [SHA-256 checksums](SHA256SUMS) for the explanation and model artifacts

For an exact replay use the tagged files. Rebuilding benchmarks can overwrite their outputs and timing logs. The CPU environment used Python 3.12.13, PyTorch 2.14.1, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.3.0 and pytest 9.1.1. The optional fused CPU operator requires a C++17 compiler.

From the repository root, the following checks leave the stored model unchanged.

```sh
shasum -a 256 -c docs/quill_cpu_v0/SHA256SUMS
python -m experiments.quill_machine.explanation
python -m pytest -q tests/test_quill_machine.py tests/test_quill_machine_stress.py tests/test_quill_ops.py tests/test_polynomial_qi_compiler.py
```
