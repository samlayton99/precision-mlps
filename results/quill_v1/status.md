# QUILL CPU v1

Coordinator on the mini, 2026-12-18. Context revision `7da1541e691ddfd2654b060ead8359c6a61bd101`.

The four objectives are useful QUILL operations, ordinary batched neural execution, noise robustness and efficient storage and inference. LLM integration is deferred.

The [method and reproduction instructions](../../experiments/quill_v1/README.md) describe the implementation on `codex/quill-cpu-v1`. The original `quill-cpu-v0` tag at `e93f9abc` is unchanged. Scope is two-input maps and their matrix contractions with additive reduction. The 41-program v0 interface remains available separately. No LLM was integrated. The numerical tests below use designed keys and controlled perturbations.

## Useful QUILL operations

The eight demonstration outputs cover six statistics of a binary prediction with an uncertain logit and two coordinates of a full three-time-unit nonlinear flow. Against higher-order quadrature and six independently integrated half-steps, the accurate gated model had a worst absolute error of 7.33e−11 over 8,201 points. The FP32 version reached 1.32e−6. These are sampled maxima.

The most distinctive use of the existing bank is changing its readout to average over a bounded disk of possible inputs. I applied one shared 1D transform to the eight compiled maps without calling their source functions or adding neurons. At radius 0.2 the unchanged model evaluated at the center differed from the target expectation by up to 0.00502. The transformed bank missed by 3.42e−13 and the smaller gated version by 7.10e−11. The independent reference used 6 radial nodes and 24 angles at 73 centers. Radii 0.1 and 0.35 passed too. All disk centers stayed far enough inside the domain. This is model-based averaging under uniform noise, not a claim of recovering the clean input.

The scalar QI encoder was **dispensable on this benchmark**. Keeping directional polynomial projection and skipping the intermediate scalar QI encoding changed predictions by at most 1.43e−14 at degree 31. Global least squares on the same 1,025 fitting points and hidden features reached 1.84e−12 at the best cutoff tested, compared with 2.59e−13 for the complete teacher. Fitting the gated model directly on a 33 × 33 grid achieved 8.68e−11, close to the QUILL-derived model's 7.33e−11. The strongest case for the compiler here is reusing structured weights and transforming their functions without fresh target samples. The tests do not establish uniqueness.

## Neural structure and storage

The public gated interface uses fixed tensor operations for selection, two dense projections and one product plus sum. A matrix contraction uses one additional batched multiplication. Its exported point graph has no dynamic gather, instruction dispatch or data-dependent loop. The gate is discrete and returns an acceptance flag. Invalid results are zeroed. There is still linear work in catalog size to select the weights.

The accurate eight-program archive was 35,512 bytes for the all-heads variant. Appending an independently compiled damped-angle program added 3,328 bytes of tensor storage including its 64-dimensional address. The old outputs in the mixed test were unchanged. The new output missed its reference by 1.29e−11 or less. A separate 89,810-byte archive contains 16 v0 primitives and the eight new maps, with both point and sum-of-pairs interfaces. Converting the original 16 fields from existing weights changed the sampled outputs by at most 9.92e−11.

The larger test installed 256 horizons of the same trajectory with 128-dimensional keys. All 256 under perturbations of norm 0.4 passed against the analytic zero-initial-angle solution, with 16 velocities per horizon and worst error 1.84e−11. The archive occupied 928,342 bytes. At 32 requests with 32 items each, selecting factors first took 392 µs versus 2,564 µs for computing all outputs. With only eight programs the same pair of times was 374 and 348 µs. Which order wins depends on the catalog size.

## Robustness and failure modes

For the same 41 labels and 4,096 random cue perturbations of norm 0.5, v0 recovered 660, misrouted one, and rejected 3,435. Putting the new gate on v0's original crowded 16-dimensional keys required a threshold of 0.97325 and recovered only one. Switching to 64-dimensional orthogonal keys recovered all 4,096. The improvement depends on key geometry. The radius 0.6 guarantee applies to unit orthogonal addresses at threshold 0.8 in real arithmetic, with numerical slack near the boundary. It does not apply to arbitrary hidden vectors.

For 64 keys, midpoint mixtures and 4,096 unrelated random unit vectors were all rejected. Moving 60% toward another key selected the wrong program in all 4,096 trials. At random noise norm 0.75 the same reader answered 2,044 and rejected 2,052. A confident but wrong key cannot be repaired by the execution layer.

The Hazy-inspired raw bilinear and ridge-whitened readers performed well on separated keys. For 256 clustered keys and a 40% move toward the nearest competitor, raw bilinear retrieval got 3,360 of 4,096 top choices right, ridge and plain cosine got all 4,096. Under isotropic noise of norm 1.0 on the same clustered keys, cosine got 3,841, raw bilinear 3,433, and ridge 3,264. These are forced choices. The quadratic features also identify opposite inputs. There was no consistent reason to prefer the quadratic reader for these controlled addresses.

For 2,560 numerical inputs including boundary points, Gaussian noise with standard deviation 0.001 changed the reference by up to 0.00498 after clipping. Evaluation error relative to the perturbed operands stayed below 7.34e−11. In the separate unstable sine recurrence, the plain approximation left zero and reached −0.98042 in 128 steps. Exploiting known odd symmetry kept zero exactly fixed and still moved a 1e−10 input to +0.98042. Only use the odd projection when that symmetry is a property of the target.

## Latency

Apple silicon CPU, PyTorch 2.14.1, one PyTorch thread, up to four workers for the fused v0 bank. Warm median inference times exclude packing, compilation and checks. The matched v0 calls use direct commands, avoiding v0 catalog retrieval. V1 times include cue selection and range checks. The flow uses two v1 requests for the two output coordinates.

| 64 × 64 workload | V0 | V1 | Maximum v0–v1 difference |
|---|---:|---:|---:|
| Six pendulum steps | 39.58 ms | 2.69 ms | 2.16e−11 |
| Sum of log survival terms | 207.45 ms | 1.23 ms | 1.08e−10 |

The comparison with dedicated numerical code is mixed. A 16-term power series using 16 ordinary matrix products took 0.132 ms for 64 × 64 log survival versus 1.047 ms for the gated model in the same trial. For a 64 × 64 sum of information gain terms, the preselected gated computation took 1.01 ms versus 77.86 ms for explicit 32-node quadrature. Their maximum difference was 5.84e−11. This comparison uses a materialized quadrature tensor and does not establish a speedup over every approximation or optimized implementation.

For one request containing one item, the full accurate gated model took 29.2 µs versus 16.2 µs for the six statistical outputs evaluated by direct quadrature. The FP32 gated version took 20.0 µs. These are CPU dispatch costs as well as arithmetic. The actual GPU latency, precision tradeoff and crossover sizes remain unmeasured.

The CPU runs produced `cpu.json`, `gated_cpu.json`, `scale_cpu.json`, `noise.json`, `payload.json`, `average.json` and `ablations.json` alongside this report. The Python scripts reproduce them. The seven v1 regression tests and 48 applicable v0 tests passed. The CUDA-only v0 test was skipped.
