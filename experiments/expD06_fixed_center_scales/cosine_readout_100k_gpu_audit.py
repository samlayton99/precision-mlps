"""Short H100 arithmetic audit; run after the two-worker campaign finishes."""
import hashlib
import json
from pathlib import Path

import modal

from . import cosine_readout_100k as study
from .phase_space_100k_modal import image, volume

app = modal.App("precision-mlps-cosine-kernel-audit")


@app.function(image=image, gpu="H100", cpu=2, memory=16384, max_containers=1,
              timeout=600, volumes={"/results": volume})
def audit():
    import jax
    import jax.numpy as jnp
    import numpy as np

    assert jax.devices()[0].platform == "gpu" and jax.config.x64_enabled
    volume.reload()
    row = next(r for r in study.controls.manifest()
               if (r["target"], r["seed"], r["setting"]) == ("chirp", 0, "C"))
    source = Path("/results")/study.controls.RUN/row["group"]
    cases = json.loads((source/"configuration.json").read_text())["cases"]
    checkpoint = source/"step_050000.pkl"
    batch = jax.tree.map(jnp.asarray, study.read_pickle(checkpoint))
    index = cases.index(row)
    single = jax.tree.map(lambda a: a[index:index+1], batch)
    g, _, x, y = study.controls.setup("chirp", 0)
    rc, rg, rt = study.base.physical_rates(g, .001, row["prescription"], "sqrt_h")
    original = study.sweep.make_chunk("adam", g, x, y, 8)
    old_state, old_trace = original(single, rc[None], jnp.array([rg]), jnp.array([rt]))
    new_state, (new_trace, _) = study.make_chunk(g, x, y, 1, 8, 8, rc[0], rc[0])(single)

    def compare(first, second):
        assert jax.tree.structure(first) == jax.tree.structure(second)
        a, b = [list(map(np.asarray, jax.tree.leaves(tree))) for tree in (first, second)]
        return dict(bitwise_equal=all(np.array_equal(u, v) for u, v in zip(a, b)),
                    max_absolute_difference=max(float(np.max(np.abs(u.astype(float)-v.astype(float))))
                                                for u, v in zip(a, b)))

    constant = compare((old_state, old_trace), (new_state, new_trace))
    assert constant["bitwise_equal"], constant
    batch_rates = map(jnp.asarray, zip(*(study.base.physical_rates(g, .001, r["prescription"], "sqrt_h")
                                       for r in cases)))
    batched_state, batched_trace = original(batch, *batch_rates)
    selected_state = jax.tree.map(lambda a: a[index:index+1], batched_state)
    batching = compare((old_state, old_trace), (selected_state, batched_trace[:, index:index+1]))
    chunk = study.make_chunk(g, x, y, *study.BOUNDS["late"], length=4)
    middle, (trace1, rates1) = chunk(single)
    split, (trace2, rates2) = chunk(middle)
    whole, (trace, rates) = study.make_chunk(g, x, y, *study.BOUNDS["late"], length=8)(single)
    resume = compare((split, jnp.concatenate([trace1, trace2]), jnp.concatenate([rates1, rates2])),
                     (whole, trace, rates))
    assert resume["bitwise_equal"], resume
    return dict(device=jax.devices()[0].device_kind, x64_enabled=jax.config.x64_enabled,
                source_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                source_group=row["group"], source_case_index=index, source_batch_size=len(cases),
                start=50000, updates_per_comparison=8, constant_kernel=constant,
                original_single_vs_batched=batching, split_schedule=resume,
                note="Short correctness probes only; no study trajectory was changed.")


@app.local_entrypoint()
def main():
    result = audit.remote()
    result["audit_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    study.old.write_json(study.ROOT/"gpu_kernel_audit.json", result)
    print(json.dumps(result), flush=True)
