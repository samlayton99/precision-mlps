"""Continue only the sixteen approved trajectories, using at most two H100s."""
import json
from pathlib import Path

import modal

from . import readout_gradient_300k as study
from .phase_space_100k_modal import image, volume

app = modal.App("precision-mlps-readout-gradient-300k")


@app.function(image=image,gpu="H100",cpu=2,memory=16384,max_containers=2,
              timeout=12*3600,scaledown_window=10,volumes={"/results":volume})
def train(row: dict, stop: int):
    import jax
    import jax.numpy as jnp
    import numpy as np
    if jax.devices()[0].platform != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("Continuation requires GPU FP64")
    volume.reload()
    if stop==study.START:
        source=Path("/results")/study.prior.RUN
        selected,_,_,lineage=study.origin_state(row,source)
        folder=source/row["group"]
        cfg=json.loads((folder/"configuration.json").read_text())
        whole=study.prior.read_pickle(folder/"latest.pkl")["state"]
        g,_,x,y=study.prior.data.setup(row["target"],row["seed"])
        step=study.prior.kernel.make_chunk(g,x,y,row["rule"],1)
        def advance(state,rows):
            rates=tuple(jnp.array([r[k] for r in rows]) for k in ("rate_c","rate_gamma","rate_center"))
            return jax.block_until_ready(step(jax.tree.map(jnp.asarray,state),*rates))
        single,st=advance(selected,[row]);batch,bt=advance(whole,cfg["cases"])
        index=lineage["source_index"]
        extracted=jax.tree.map(lambda a:a[index:index+1],batch)
        differences=[];exact=True
        for a,b in zip(jax.tree.leaves(single),jax.tree.leaves(extracted)):
            a,b=np.asarray(a),np.asarray(b)
            np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-14)
            differences.append(float(np.max(abs(a-b))))
            exact &= np.array_equal(a,b)
        np.testing.assert_allclose(st,bt[:,index:index+1],rtol=1e-10,atol=1e-18)
        return dict(run_id=row["run_id"],lineage=lineage,state_max_abs_difference=max(differences),
                    state_bitwise_equal=bool(exact),device_kind=jax.devices()[0].device_kind,
                    x64_enabled=jax.config.x64_enabled)
    return study.run_case(row,Path("/results")/study.RUN,Path("/results")/study.prior.RUN,
                          stop=stop,commit=volume.commit)


@app.local_entrypoint()
def main(phase: str="benchmark", output: str=str(study.ROOT)):
    if phase not in ("audit","benchmark","run"):
        raise ValueError(phase)
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    rows=study.manifest()
    if phase in ("audit","benchmark"):rows=[r for r in rows if r["target"]=="five_sine" and r["seed"]==0]
    study.prior.io.write_csv(root/f"{phase}_manifest.csv",rows)
    results=[]
    stop={"audit":study.START,"benchmark":105000,"run":study.STEPS}[phase]
    for result in train.starmap([(r,stop) for r in rows],order_outputs=False):
        results.append(result)
        study.prior.io.write_json(root/f"{phase}.json",results)
        print(json.dumps(result),flush=True)
