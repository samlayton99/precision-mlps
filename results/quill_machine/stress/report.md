# How far the programmable QUILL matrix network scaled

December 17, 2026 · FP64 on an Apple silicon CPU · PyTorch 2.14.1

The original 166,050-byte [network](../matrix_machine.pt) has six registers, 12 instruction slots per program, 15 stored programs and a direct instruction input. Its SHA-256 stayed `d82852523ee12eac732913bda239d875a1f497a01200b7179b94c4bdec880e0c`. Each experiment below varies one of program memory, depth, numerical width, input size or workload. The maxima come from separate runs.

## New workloads

I ran 26 additional programs on 36 cases each, using the direct input and then the [41-program export](workloads.pt). Every decoded command and routed output matched the direct version bit for bit. All 936 outputs passed the reference checks. The original dense forward call also passed all 650 cases at sides 2–6. The largest dense versus routed discrepancy there was 5.56e−17. The other sizes were 8, 12, 16 and 32. Each side through 8 had five seeds and each larger side had two.

| Computation | Programs | Cases | Worst absolute error |
|---|---:|---:|---:|
| Strong components, component labels, triangle counts, common-neighbor link scores, shortest nonempty cycles, widest paths, longest paths in a DAG | 7 | 252 | 0 |
| Reliable paths, six personalized PageRank steps, HMM forward and Viterbi scores for four observations, eight nonlinear propagation stages | 5 | 180 | 6.80e−13 |
| Coupled pendulums, a two-sample kernel statistic, diffusing exposure risk, discounted optimal values | 4 | 144 | 5.41e−12 |
| Commutator, squared distances, centered scatter, matrix cube derivative, scaled Newton–Schulz, fixed-point iteration, symmetric Chebyshev T4 | 7 | 252 | 6.99e−13 |
| Six-step pendulum, switched dynamics and forward/reverse round trips | 3 | 108 | 4.34e−14 |

The references use NumPy, SciPy, independent graph traversals and high-accuracy ODE integration. Presence patterns and discrete graph answers require equality. Other outputs require absolute error ≤1e−9. The caller supplies problem data including oriented edges, normalized transitions, masks, initial conditions and constants. The program computes requested values. For instance, Viterbi returns scores without traceback. The control problem returns five-step optimal values without extracting actions. The kernel statistic is n² times the biased squared MMD. The inverse example stores a half-scaled inverse.

**Executing a finite iteration correctly does not guarantee convergence.** The six PageRank steps missed the fixed point by up to 0.10846, despite matching the six-step reference to 6.80e−13. The analogous gaps were 7.18e−5 for six linear fixed-point steps and 2.30e−11 for the rescaled three-step inverse on near-identity inputs.

### How much work did QUILL do?

I zeroed output columns and biases on copies, leaving selectors and registers intact. Across six new seeds at side five, 7/26 programs passed every case with all QUILL outputs disabled. Restoring only multiplication raised that to 18/26. The other eight programs used the specialized fields. They comprise the nonlinear propagation workload, the four hybrid computations and the three pendulum variants.

For example, four coupled pendulum steps occupy the full 12 commands. Each step maps every node's angle and angular velocity through two QUILL time maps, then multiplies the velocity vector by a stochastic mixing matrix. A reference solver integrates the ODE independently between the same mixing events. This directly exercises reuse of specialized weights, feedback and matrix operations. The ablation establishes dependence on these readouts in this implementation. It cannot show that other representations are impossible.

### Numerical width

Every bank has 25 projection directions and 16 fields. Changing the number of tanh centers changes the width and precision. The timing column uses a single routed batch of 156 tasks of side five and reports the median after warmup. File sizes here use a uniform in-memory serialization method, whose archive overhead differs slightly from the on-disk exports.

| Tanh units | Serialized bytes | Batch ms | Passed out of 156 | Passed out of 936 | Worst error on 936 |
|---:|---:|---:|---:|---:|---:|
| 400 | 114,291 | 128 | 42 | — | — |
| 500 | 127,155 | 147 | 47 | — | — |
| 600 | 139,955 | 162 | 156 | 919 | 5.09e−9 |
| 700 | 152,819 | 175 | 156 | 936 | 7.70e−11 |
| 800 | 165,619 | 192 | 156 | 936 | 5.41e−12 |
| 3,825 | 553,843 | 681 | 156 | — | — |

At 600 units the 17 misses were ten kernel statistics, three squared distances, two PageRank cases and two log-survival aggregations. None triggered rejection. The 700-unit bank is the smallest passing candidate in this sweep. The production snapshot still uses 800. The sweep does not test every possible width or provide a general accuracy guarantee.

## Memory and control

The expanded exports wrap the original executor in an affine/ReLU selector and instruction decoder. The input supplies a 16-coordinate signed key and data. Fixed tensors store addresses, one dictionary of instruction templates and 12 template IDs per program. The decoder supplies the command activation to the original direct input. For named programs the 41-key export is 190,199 bytes, with 93 nonzero templates. Each distinct template costs 13 FP64 numbers plus decoder metadata. The original 15 embedded entries in the child are bypassed and never double-counted.

The synthetic catalog holds eight-stage compositions. Each stage applies product, heat, wave or flux to the running result and one of four other registers in rotation. The test exhausts all 4⁸ possible ordered choices. Only the largest synthetic export is retained.

| Programs | File bytes | Recall ms | Routed 2×2 call including recall, ms |
|---:|---:|---:|---:|
| 16 | 175,812 | 0.014 | 4.33 |
| 256 | 229,572 | 0.019 | 4.27 |
| 4,096 | 1,089,732 | 0.037 | 4.29 |
| 16,384 | 3,842,244 | 0.105 | 4.40 |
| 65,536 | 14,852,292 | 0.481 | 4.67 |

Each additional program in this fixed dictionary takes 224 bytes, from (16 + 12) doubles. The selector scans the whole table. The largest model recalled all 65,536 programs exactly and matched NumPy within 3.18e−13 on one fixed four-element probe per program. All rounded output vectors were distinct at nine decimal places, with one collision at six. Batches of 64 completed the recall-and-execution check in 33.98 s. A 32-program sample also passed full forward evaluation. This exhausts the chosen address format. It measures combinations of four functions on a small input.

**Address failures.** Reversing one sign picked a wrong valid program on all 512 probes at full occupancy. The [protected variant](protected.pt) uses 2,048 signed vectors separated by at least four sign changes, with 41 named programs and 2,007 generated programs. It recovered every command in 32,768 single-flip cases and rejected all 32,768 adjacent double flips. I also executed each of the 2,048 programs with a sign flipped. The named programs reproduced direct execution and the others matched NumPy within 3.09e−13.

A stricter [guarded variant](guarded.pt) penalizes near-zero coordinates. It retained all 32,768 single-flip corrections and reduced accidental hits on 20,000 fresh unrelated unit vectors from 432 to one. The cost was 1,239 rejections out of 4,096 legitimate queries with additive noise of norm 0.25, versus zero before. Both versions recovered 4,096/4,096 at norm 0.12. The original selector separately triggered a stored key 874 times in 100,000 unrelated unit vectors. Treat these keys as an explicit interface.

## Input size and speed

The scale measurements use the original executor with active-lane routing, one PyTorch thread and up to four workers in the fused C++ bank. Sparse calls accept externally supplied neighbor indices and use indexed gathers. The controller can stop when finished. Full forward evaluates inactive branches too. Timings exclude compilation, input construction and reference checks. Except for the wave sweep, model times below are warm medians of three calls. CPU comparisons describe this implementation only.

| Input and program | Machine | Conventional reference | Largest error |
|---|---:|---:|---:|
| 256² dense ordinary multiplication | 12.42 s | NumPy 0.079 ms | 1.31e−12 |
| 128² dense wave sum | 1.65 s | NumPy 16.9 ms | 3.66e−12 |
| 256² dense wave sum | 12.33 s | NumPy 111 ms | 5.95e−12 |
| 512² dense wave sum | 98.78 s | NumPy 755 ms | 1.06e−11 |
| 262,144 nodes, four nonlinear stages | 3.08 s | NumPy 34.9 ms | 1.82e−13 |
| Same topology, positive integer shortest paths | 5.77 s | SciPy Dijkstra 48.4 ms | 0 |

The wave sweep times one call per size after two small warmups. It sums a damped oscillatory function of each pair over the inner dimension. At side 512 that is 134,217,728 terms, 25.17 MB of packed input and 741 MiB process peak. Doubling side takes about eight times the work. The dense layout accepts widths up to 4,096, which is an input check only. The largest dense benchmark was 512. At side 32, ordinary multiplication took 437 ms full forward, 165 ms routed and 46 ms with fusion.

The four sparse stages alternate maxima and minima of diffusion, phase, heat and wave messages. Four predecessors per node give 1,048,576 edges on the largest graph. At 4,096, 16,384, 65,536 and 262,144 nodes, elapsed time was 43.8, 177, 717 and 3,080 ms. At 16,384 nodes, raising degree from two to 32 increased time from 89 to 1,436 ms. Work scales with the number of padded edges per round. The largest input plus indices took 109.05 MB. Process peak reached 1,831 MiB including the harness, references and both graph tasks.

The shortest-path program uses affine/ReLU relaxation and required 24 rounds on the largest graph according to an independent synchronous reference. The SciPy timing is for a different algorithm solving the same problem. With 4,096 nodes and 4,095 directed edges, a star took 2.10 ms, a binary tree 12.4 ms and a chain 3,838 ms. Every distance was correct. Having to propagate one hop at a time can dominate cost.

## Depth and adversarial failures

- The original rejects a 13th instruction. Increasing just the tape capacity to 1,024 with the same function bank produced a 1,849,587-byte model in memory. Two 2×2 programs together ran in 636 ms routed. Four pendulums starting at angle zero followed 512 steps within 1.16e−11 of the analytic Jacobi elliptic solution.
- On the original, 12 repeated instructions on side eight apply x ← sin(1.4x) 96 times. The exact orbit from zero stays zero. The dense and routed results were 0.572 and the fused result was 0.697. All returned success. The local derivative is 1.4 at zero, so minute approximation differences grow. At 144 steps the dense error exceeded 0.1 in 27 of 144 tests with different second operands. A write mask kept zero fixed but also froze a 1e−12 start whose true 96-step answer is about 0.9804.
- Greater-than returned 0 for 1e−12 versus zero, and 0.5 at a gap of about 3.49e−10. Both were accepted. A direct opcode change by 0.30 rejected the tape, while a change by one silently executed a different operation.
- Fixed-order LU rejected 124 of 800 block rotations, all with condition number one. Accepted cases matched the pivot restrictions and had relative reconstruction error ≤6.46e−14. A final zero pivot can yield a valid factorization of a singular matrix. Success cannot certify invertibility. The Chebyshev program rejected 47 of 64 nonsymmetric samples whose intermediate operands left the supported interval. No accepted case missed tolerance there.
- A reachable negative cycle produced finite distances with success, violating the problem's no-negative-cycle precondition. A nonassociative fold changed by 0.4901 on reversal even though each order matched its specified reference within 2.51e−13. An optimized implementation must preserve that order.

**Priorities.** Preserve exact symmetries such as the zero fixed point in the compiled functions and test near-zero trajectories. Separate execution status from convergence, comparison margins and numerical reliability. Use error-correcting addresses when queries can be corrupted. For speed, fuse sparse gathers, local evaluation and reduction, then benchmark a smaller active frontier for long graph traversals. No GPU results or speedups are implied.

## Reproduction and evidence

The [experiment sources](../../../experiments/quill_machine/stress/) use the original [snapshot](../matrix_machine.pt) and write alongside this report. Run modules from the repository root with the project Python environment. The larger runs require several minutes and a C++17 compiler.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for module in suite catalog protected keys width compression depth adversarial scale topology wave
do
    python -m experiments.quill_machine.stress."$module" || exit 1
done
```

To select a named slot, use `key=model.signs[i]/4` and pack the input with `frame(model.machine, data, key=key)`. Call `model(h)` or `model.routed(h)` and use `unpack(model.machine, output)`. The [named log](workloads.json) lists slot order and per-case errors. Additional logs cover [capacity](capacity.json), [protected keys](protected.json), [rejection](keys.json), [ablation](width.json), [compression](compression.json), [depth](depth.json), [adversaries](adversarial.json), [scale](scaling.json), [topology](topology.json) and [wave](wave.json). Each records the baseline fingerprint. The [regression tests](../../../tests/test_quill_machine_stress.py) rebuild a fresh model and check serialization, programs, error correction and the analytic reference.
