# Programmable QUILL network · December 17, 2026

[Portable network](matrix_machine.pt) · [Measurements](metrics.json) · [Architecture and reproduction](../../experiments/quill_machine/README.md) · [Single-file demo](../../experiments/quill_machine/demo.py)

The saved FP64 module is 166,050 bytes with 16,007 stored tensor entries. A query selects one of 15 installed programs, or a sixteenth key reads commands directly from the activation. A single call mixed the 15 stored queries on identical matrix data with a sixteenth previously uninstalled program. The reference and routed results differed by at most 8.89e−16. The fused CPU variant differed by at most 1.91e−14. There are separate checks of operation semantics in the [regression suite](../../tests/test_quill_machine.py).

The local function bank retained all 25 directions and 16 fields, replacing 153 centers per direction with 32. I selected the shorter grid from an exploratory sweep. On 8,201 validation inputs, maximum absolute error was 2.25e−13 against the old bank and 4.58e−13 against source functions. One hundred consecutive forward pendulum updates on 128 trajectories differed from repeated reference solves by at most 5.21e−13. This last check isolates the compressed bank. The end-to-end tests exercise program selection and feedback separately. All errors are sampled.

## CPU measurements

Warm medians of three calls after warm-up on this Apple silicon host, one PyTorch thread and up to four C++ workers. They exclude input preparation, model construction, compilation of the CPU kernel and verification.

| Same 32×32 plus-times program | Time |
|---|---:|
| New controller with the previous 3,825-unit bank, full evaluation | 2,036 ms |
| Compact 800-unit bank, full evaluation | 451 ms |
| Compact bank, live lanes only | 163 ms |
| Compact bank, live lanes and fused CPU evaluation | 43.3 ms |

The combined improvement is about 47× against the first row. NumPy matrix multiplication took 0.0016 ms here. The neural design remains orders of magnitude slower for ordinary dense arithmetic. For side 128 the accelerated product took 1.63 s with maximum absolute error 6.82e−13. Fixed-order LU on a near-identity matrix took 1.34 s with relative Frobenius residual 1.14e−13.

| Sparse two-stage nonlinear program | Directed edges | Fused CPU | Largest absolute error |
|---|---:|---:|---:|
| 128 vertices | 512 | 2.39 ms | 3.22e−14 |
| 4,096 vertices | 16,384 | 22.2 ms | 5.47e−14 |
| 16,384 vertices | 65,536 | 89.4 ms | 5.43e−14 |
| 65,536 vertices | 262,144 | 354 ms | 5.58e−14 |

Each receiver has four randomly selected distinct sources. The first step takes the maximum of nonlinear diffusion messages. The second takes the minimum of phase interactions using the preceding result. The large input uses about 25.2 MB of packed activation plus 2.1 MB of indices, excluding workspace. Sparse inference uses an explicit topology argument, indexed gathers, and active-lane compaction. The same 128-vertex workload with dense register storage took 11.3 ms on the routed backend.

## Graph checks

All 4,096 directed four-vertex loopless binary configurations matched reference reflexive reachability. All 4,096 directed three-vertex configurations with absent, zero, one or two edge costs matched all-pairs distances. Both used explicit diagonals. On an additional 65,536-vertex graph with integer weights 1–9, every single-source distance agreed exactly with SciPy. The repeated min-plus network took 1.10 s versus 11.7 ms for SciPy Dijkstra. These path tests exercise programmable affine and ReLU circuitry. The nonlinear message experiment above is the graph test of QUILL.

The model assumes a supplied representation, correct query and bounded numerical intermediates. No pretrained language model, GPU throughput or unrestricted GraphBLAS compatibility was evaluated.
