# QUILL CPU v1

The annotated local tag `quill-cpu-v1` preserves the 28-program [pivot layer](../../src/quill_layer/README.md), its weights, two fixed exports and the original measurements. The implementation comes from `3cf5ee9094867d6950b024f36cbdfdc3ae7060a6`. The [41-program CPU v0](../quill_cpu_v0/README.md) remains available as `quill-cpu-v0`.

## The Explanation

[Markdown](the_explanation.md) · [Word document](the_explanation.docx) · [Executable trace](trace.py) · [Recorded values](trace.json)

For a first run, use the stored weights and the trace check below. A single call can mix matrix products, graph closures and numerical elimination. The [sequence](../../src/quill_layer/temporal.py) and [kernel ridge](../../src/quill_layer/kernel_system.py) modules reuse the same weight tensors. The caller chooses the module and supplies a cue for each example.

## Which file to load

| File | Contents | Input contract |
|---|---|---|
| [layer.pt](../../results/quill_layer/layer.pt) | 34,981 bytes. The base checkpoint contains frozen tensors and metadata. | Use [reload_model](../../experiments/quill_layer/verify.py) for variable sizes, optional supports and a final mask. |
| [layer4.pt2](../../results/quill_layer/layer4.pt2) | 989,920 bytes. The base graph with four steps. | Batch 28, side 4. Pass cues, A, B, both supports and the mask as FP64 tensors. |
| [correlated.pt2](../../results/quill_layer/correlated.pt2) | 1,171,658 bytes. A separate graph with the 29th program for correlated path probabilities. | Batch 6, side 5. Pass cues, A, B and both supports as FP64 tensors. See [the mixed example](../../experiments/quill_layer/primitives.py). |

Both exports load with `torch.export.load(path).module()`. Their batch dimensions describe the captured examples. The program count is independent of the batch size.

## Measurements

The [research report](../../results/quill_layer/status.md) describes the results before the release. The tag includes all eight generated files that were local and ignored during the experiments. In the timing logs, labels such as `v1_fixed` refer to earlier specialized circuits. The new mixed graph is labeled `layer`.

- [Verification](../../results/quill_layer/verification.json) covers mixed batches, noisy cues, ablations, operation counts and accepted inaccurate solves.
- [Timings](../../results/quill_layer/timings.json) compare 38 workload and size combinations on one CPU thread.
- [Profile study](../../results/quill_layer/primitives.json) compares full and compact QI profiles, direct fitting and the correlated extension.
- [Sequence results](../../results/quill_layer/temporal.json) cover five recurrent laws and finite-horizon comparisons with v0.
- [Kernel ridge results](../../results/quill_layer/kernel_system.json) measure agreement with dense numerical predictions on synthetic and Airfoil inputs.

The four base reports record the SHA-256 of `layer.pt`. The profile study uses a separately built extended bank. The [release checksums](SHA256SUMS) identify the exact saved files.

## Verify the checkpoint

Run these commands from the repository root. They leave the saved models and measurements unchanged.

```sh
shasum -a 256 -c docs/quill_cpu_v1/SHA256SUMS
shasum -a 256 -c docs/quill_cpu_v0/SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m docs.quill_cpu_v1.trace --check
python -m pytest -q tests/test_quill_layer*.py tests/test_quill_machine*.py \
  tests/test_quill_v1.py tests/test_quill_cpu_*.py tests/test_quill_ops.py \
  tests/test_polynomial_qi_compiler.py
```

The release checks ran on arm64 with Python 3.12.13, PyTorch 2.14.1, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.3.0 and pytest 9.1.1. The combined suite passed 136 tests and skipped one CUDA-only test. The older fused CPU baseline uses a C++17 compiler.

The [experiment commands](../../experiments/quill_layer/README.md) regenerate files under `results/quill_layer/` and can replace the saved timings. Airfoil inputs and the two older GELU LU checkpoints are optional local assets. Their original measurements are included here.
