# QUILL CPU v1

[Results and caveats](../../results/quill_cpu/status.md) · [Frozen v0](../../docs/quill_cpu_v0/README.md) · [Research direction](../quill_v1/DIRECTION.md)

The default installation extends the frozen 41 programs with four new programs and four additional QUILL readouts. It shares one bank across all positions, steps and program choices. The code also manufactures fixed circuits for specific workloads. There is no low-rank requirement. A separate elimination circuit uses the same Schur coefficients to compute solves and graph quantities.

## How programs become networks

1. [Recover the release](../../src/quill_cpu/catalog.py). Load the original directional weights, shifts, readouts, register configuration and program memory. Expand the frozen dictionary and reassemble every program to check its exact fields.
2. [Install numerical laws](../../src/quill_cpu/laws.py). Sample each new bounded two-input function offline. Project it with the repository's finite-ball polynomial and QI–Radon construction. The full bank has 25 directions and 153 tanh shifts per direction. The compact release uses 32 shifts with a least-squares refit of the directional profiles. The four new outputs use the same grid as the base. Sample checks cover the unit box, without a uniform error certificate. The functions must extend to the enclosing disk of radius √2.
3. [Install programs](../../src/quill_cpu/recurrent.py). The default model stores 45 unit vectors of length 64, a 45 × 12 matrix of instruction numbers, and 99 rows of 13 instruction fields including stop. One hard cosine threshold after normalization gives an indicator vector or silence. A linear map, triangular ReLU indicators at the integer instruction numbers, and another linear map recover the fields. No address from the cue is used as a Python index. All coefficients are frozen buffers.
4. [Execute](../../src/quill_machine/core.py). Six square value planes have six matching presence planes. An absent entry differs from a stored zero. The operations are pointwise intersection, union, generalized matrix product, pivot broadcast, matrix-vector update, row reduction, and packed LU. The original masks, transpose, accumulators, ordered custom folds, repetition, range checks and rollback remain. One local QUILL layer evaluates a pair by projecting it onto each direction, adding shifts, applying tanh, then multiplying by the readout columns and adding biases.
5. [Specialize](../../src/quill_cpu/circuit.py). An individual circuit fixes all choices offline. A family fixes the register wiring, repetitions, layouts and masks while leaving pair functions, reductions and accumulators selectable by cue. The compiler batches independent contraction terms across the inner dimension. It keeps sequential dependencies for pivots, arbitrary folds and repeated writes. Additive scans are used for bounded heads. Unbounded elementary terms retain per-prefix clipping. Row tiles limit activation memory. The eager module describes the wiring in Python. A fixed-shape export unrolls the schedule. The output header records the chosen instruction sequence for inspection.

## Choosing the execution path

| Interface | Inputs and remaining control |
|---|---|
| *cpu(cue,h)* | The cue replaces the packed header. All examples use a fixed worst-case schedule. Thresholding the normalized cue is discrete. |
| *cpu.guarded(cue,h)* | Additionally snaps presence entries within 0.25 of either bit, clears absent values and rejects ambiguous metadata. Present numbers are unchanged. |
| *cpu.routed(cue,h)* | Same installation with data-dependent retirement of completed examples, fixed-point tests and pruning of disabled QUILL lanes. |
| *cpu.sparse(cue,h,index)* | Padded neighbor indices and gathers for pointwise, row and matrix-vector operations. Indices are supplied externally. |
| *cpu.machine* and *cpu.legacy* | Original 15 keys or direct instructions, and compatibility with the previous 41-key catalog. Appended keys can occupy previously unused addresses. |
| *Circuit(machine, program)* | One compiled tape. The input header is ignored. The caller chooses the model. |
| *Family.from_cpu(cpu, subset)* | A compatible subset of installed tapes keeps exactly its original cues. A standalone Family has its own cue table. |
| *PivotCircuit(n, machine=cpu.machine)* | Separate six-cue network using a copy of the same compact Schur weights. It takes matrices directly. Omitting the machine constructs the full QI gate. |

Use FP64 throughout. The v0 packing helper validates values and exact support. A square frame has 173 header entries followed by 12n² numbers. A successful output has status 1 at index 16. New names are compiled with the v1 assembler. The v0 direct assembler retains its original vocabulary. Program installation is offline. Appending to an eager CPU leaves existing keys intact if the separation check succeeds. Larger tables can require a higher threshold. No model learns to infer a program from natural language here.

## Two examples of shared wiring

The [four new programs](../../src/quill_cpu/standard.py) all compute

\[
L_{ij}=\sum_{k} f(A_{ik},B_{kj}),\qquad Y_{ij}=g(L_{ij}).
\]

The first operation writes register 2. The second applies a pair law that ignores its second argument and writes register 3. Each intermediate consumed by a QUILL law must lie in [−1,1]. On full matrices the programs have these meanings.

| Program | Local law \(f(x,y)\) | Final law \(g(s)\) |
|---|---|---|
| Two-hop reliability | \(\log(1-0.2xy)\) | \(1-e^s\) |
| Product Cauchy kernel | \(-\log(1+0.16(x-y)^2)\) | \(e^s\) |
| Gaussian kernel | \(-0.2(x-y)^2\) | \(e^s\) |
| Exponential dot kernel | \(xy\) | \(e^s\) |

The first formula assumes independent path events with probabilities \(0.2xy\). Supply nonnegative probability factors. The numerical range check alone does not enforce these assumptions. With structural sparsity only jointly present pairs contribute. An empty intersection leaves an absent result.

[Elimination](../../src/quill_cpu/pivot.py) starts with system \(M\) and right-hand sides \(R\). Hard control gates select \(M=A,A^T,I-Q\) or \(I-\gamma P\), and \(R=B\), identity columns or ones. Eliminating the first block of \(\left[\begin{smallmatrix}M&R/2\\-I/2&0\end{smallmatrix}\right]\) leaves \(M^{-1}R/4\). Future identity rows have only zeros in previously eliminated columns, so a single row is introduced at each step. Each pivot updates all active positions in parallel. For pivot \(p\), let \(u=(p-0.85)/0.17\) and \(S(t,u)=t^2/(1+0.2u)\). The same learned field gives

\[
ab/p=\big[S((a+b)/2,u)-S((a-b)/2,u)\big]/0.85.
\]

A balanced tree uses the same law at \(p=1\) for the determinant. For a graph, \(Q\) holds transient transitions and \(B\) holds immediate exit probabilities. The solve returns eventual exit probabilities. With ones as the right-hand side it returns expected exit times. Discounted rewards use a stochastic transition matrix \(P\). The determinant always belongs to the selected system. Pivoting is absent. Computed pivots must lie in [0.68,1.02], both signed coordinates in [−1,1], and graph probability rows must pass the mass check. Invalid requests return zeros and false status. Format limits are much larger than demonstrated practical sizes.

## Build and verify

Run these modules from the repository root in the QUILL environment. The first writes the portable checkpoints and catalog. The others write measurements. The optional CPU benchmark and family tests use the v0 C++ kernel and need a C++17 compiler.

~~~sh
python -m experiments.quill_cpu.export
python -m experiments.quill_cpu.parity
python -m experiments.quill_cpu.recall
python -m experiments.quill_cpu.pivots
python -m experiments.quill_cpu.families
python -m experiments.quill_cpu.benchmark
python -m pytest -q tests/test_quill_cpu*.py
~~~

The optional [fused backend](../../src/quill_cpu/native.py) evaluates the same selected tanh columns using the exponential identity in the v0 kernel. It is CPU inference code with a custom operator. The portable exports use ordinary tensor operations. The fixed exports have a fixed batch and matrix size. Rebuild for other shapes. The measured models and raw JSON files live under results/quill_cpu in the local workspace.
