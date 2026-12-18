# QUILL CPU v1

December 18, 2026 · [Implementation and reproduction](../../experiments/quill_cpu/README.md) · Base v0 e93f9abc

## What is installed

The general model contains **45 programs** on a shared recurrent register cell. It retains 41 v0 programs and adds four pairwise algorithms. A compiler removes the cell's decoding work for individual programs or families that share wiring. Six additional matrix and graph problems share a separate elimination circuit. These six have a different input signature and are excluded from the 45.

| Local export | Interface | Bytes |
|---|---|---:|
| cpu.pt | TorchScript, 45 programs, FP64 cue and packed frame | 250,788 |
| pairs8.pt2 | Four shared two-stage algorithms, four examples of size 8 | 520,588 |
| pivots8.pt2 | Six elimination problems, six examples of size 8 with two right-hand sides | 647,709 |

The CPU holds 24,745 buffer elements, including control and compatibility tables. Its 800 hidden units share 25 directions and 32 shifts with 20 output columns. The four-program circuit stores 5,804 scalars with the compact grid or 24,075 with the original 3,825-unit QI grid. The compact elimination gate stores just 883 scalars copied from the baseline Schur head. Larger exported files include unrolled wiring. The three checkpoints were saved, reopened and tested on fresh inputs. The exports and raw JSON measurements are generated locally under this directory.

## Checks

- All 24 v0 manifest checksums match. Recovered instruction fields match all 41 frozen pages. A v0 direct frame served as the reference for 36 trials per program at sizes 2 through 32. Each trial gave the new models a blank header. The cue-selected path received six sign flips.
- The routed model matched all 1,476 reference frames exactly. Compiled circuits matched every status and presence plane with maximum payload discrepancy 4.00e−13. Of these, 936 cases also had independent workload references, with at most 5.41e−12 error. The other 540 compare implementations only. The strict general forward pass was checked on 410 of those cases at sizes 2 and 3, with maximum discrepancy 3.78e−15.
- All 41 fixed programs were exported at size 3. Thirteen require zero tanh stages once specialized. Their elementary graph operations use affine wiring and ReLU. The remaining 28 invoke the QUILL bank. The isolated four-program family has two dependent tanh stages, even when different programs run in one batch. Its maximum error against direct formulas was 2.32e−12 across both profiles. The compact fused version ran through size 64, the full profile through 16. Inputs were scaled by 0.85/√n to keep the next stage in range.
- A two-example, size-2 strict export has 33,416 operator calls, 18 recurrent steps and 54 scheduled tanh calls. Matrix multiplications used constant weights. The only input division was cue normalization. No data-dependent indexing or branching was found in that graph. The routed and indexed sparse alternatives deliberately use data-dependent operations.
- The full QI elimination circuit passed 240 mixed problems of sizes 2, 4, 8, 12 and 16 with cue noise of norm 0.59. It rejected all 30 invalid probes. Maximum solution error was 8.13e−14, determinant error 2.21e−14 and discrepancy against independent graph walk sums 8.12e−14. A second sweep with the compact Schur readout reached size 64 with maximum solution error 7.02e−13. These were bounded systems, without row pivoting or a conditioning guarantee.
- The 45-program model recovered 4,096 of 4,096 cues at additive noise norm 0.5, all 2,880 contiguous six-sign bursts, and rejected all 2,880 seven-sign bursts. It rejected every equal mixture of two keys and 100,000 sampled unrelated directions. Replacing a cue with another valid cue selects the wrong program. The guarantee applies to engineered unit keys under norm error strictly below 0.6 in real arithmetic. At norm 0.75, 2,080 were recovered and 2,016 were rejected. Presence bits have an optional separate guard. Numerical operands are not denoised.
- A separate 48.4 MB synthetic installation executed 65,536 distinct eight-command compositions of four laws after one sign flip, all within 3.18e−13 of their four-element NumPy probes. Its threshold was 0.92. This measures instruction storage and recall within one family of programs.

## Speed and limits

One arm64 CPU thread, PyTorch 2.14.1, FP64. Across 31 program and size combinations, the median ratio of v0 routed time to fixed circuit time was 2.86×. With both sides using the v0 C++ profile kernel it was 8.71×. Each ratio uses five warm calls. Model creation, input packing and capture are excluded. Portable tracing took 6–316 ms in this run. The general routed CPU took a median 1.01× the time of v0. Speed gains therefore depend on reusing specialized schedules.

| Four different programs in one batch, median of three warm calls in ms | Strict CPU | Routed CPU | Compiled family | Fused family |
|---|---:|---:|---:|---:|
| Side 4 | 43.45 | 4.54 | 1.67 | 0.42 |
| Side 8 | 209.69 | 15.54 | 10.05 | 1.14 |
| Side 16 | unmeasured | 87.75 | 73.32 | 6.65 |

Six size-64 compact solve and graph requests took 419.82 ms together. A conventional batched torch.linalg.solve on the prepared systems took 0.072 ms for the solutions alone. The network also selects the systems, validates inputs and computes determinants. Its cubic work, sequential pivots and large local nonlinear cost make conventional dense solvers much faster here. CUDA was unavailable.

The long unstable test repeats sin(1.4x) 96 times from zero. v0 returned 0.572 and specialization returned 0.687. The optional odd projection evaluates both signs and subtracts them, keeping zero exact in this test. At x₀ = 1e−12 the true result is already 0.98042. Enforcing symmetry preserves the equilibrium, with no general protection against amplification. The v0 comparison ramp also persists. A positive gap of 1.5 × 2⁻³² gives 0.5. Negative cycles, numerical conditioning and convergence need algorithm-specific checks.

The focused suite passed 88 tests and skipped one CUDA-only test. During integration the coordinator combined the recurrent and elimination work, added fixed and shared-family compilation, resolved the prefix saturation and iterator regressions from independent review, and repeated release parity. No LLM integration or GPU throughput claim.
