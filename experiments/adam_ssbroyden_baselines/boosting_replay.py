"""Audit completed tanh artifacts using saved residual scales and frozen training code.

Run this file with PYTHONPATH pointing at the original training snapshot. This
keeps its source check intact while recording this verifier's separate hash.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from experiments.adam_ssbroyden_baselines import boosting_run as runner


def check_metrics(actual,recorded):
    """Gate on primary metrics, including at the FP64 floor; report diagnostics."""
    drift={}
    for key,value in actual.items():
        if key.startswith("primary/"):
            np.testing.assert_allclose(value,recorded[key],rtol=1e-8,atol=0.,err_msg=key)
        elif not np.isclose(value,recorded[key],rtol=1e-8,atol=128*np.finfo(float).eps):
            drift[key]=dict(recorded=recorded[key],replayed=value)
    return drift


def verify(root,download=True):
    jax.config.update("jax_enable_x64",True)
    if download and (len(jax.devices())!=1 or jax.devices()[0].platform!="gpu"):
        raise RuntimeError("Artifact replay requires one allocated GPU")
    read=lambda p:json.loads(p.read_text())
    if read(root/"source.json")!=runner.source_record():raise ValueError("Changed frozen training source")
    cfg=read(root/"config.json");summary=read(root/"summary.json")
    if summary["status"]!="complete" or cfg["kind"]!="tanh":raise ValueError("Only completed tanh sequences")
    with tempfile.TemporaryDirectory() as tmp:
        ids=read(root/"artifacts.json") if download else {}
        if download:
            import wandb
            api=wandb.Api()
        def artifact(identifier,label,local):
            if not download:return local
            folder=Path(api.artifact(identifier).download(root=str(Path(tmp)/label)))
            for path in folder.rglob("*"):
                if path.is_file() and path.read_bytes()!=(local/path.relative_to(folder)).read_bytes():
                    raise ValueError("Artifact bytes differ: "+str(path))
            return folder
        model=artifact(ids.get("model"),"model",root)
        state=artifact(ids.get("state"),"state",root)
        parent,stages=runner.load_model(model)
        provenance=read(model/"parent-provenance.json")
        if runner.digest_arrays(parent)!=provenance["parameters_sha256"]:raise ValueError("Changed parent")
        with np.load(model/"best-validation.npz") as saved:
            np.testing.assert_array_equal(saved["merged_parameters"],runner.merge_tanh(parent,stages))
        actual=runner.metrics(parent,stages,cfg)
        diagnostics={"root":check_metrics(actual,summary["selected"])}
        if (state/"imported-stages.json").exists():
            for name,digest in read(state/"imported-stages.json")["files"].items():
                if hashlib.sha256((state/name).read_bytes()).hexdigest()!=digest:
                    raise ValueError("Imported-stage bytes changed")
        prior=[];prefixes={};residual_replay=[]
        cfg=dict(cfg,parent_updates=provenance["total_updates"])
        for record in summary["stages"]:
            stage=record["stage"];folder=state/f"stage-{stage}";init=read(folder/"initialization.json")
            with np.load(folder/"best-validation.npz") as saved:
                selected=jnp.asarray(saved["parameters"]);scale=jnp.asarray(saved["scale"])
            if float(scale)!=init["scale"] or float(scale)!=record["scale"]:
                raise ValueError("Saved residual scale differs from training metadata")
            if runner.digest_arrays(parent,*[s["parameters"] for s in prior])!=init["previous_model_hash"]:
                raise ValueError("Previous-stage parameters differ")
            x,y=runner.grids(cfg)["train"]
            residual=y-jax.jit(lambda:runner.ensemble(parent,prior,"tanh",x))()
            replay_scale,_=runner.normalize_residual(residual)
            normalized=np.asarray(residual)/float(scale)
            saved_residual=folder/"training-residual.npz"
            if saved_residual.exists():
                with np.load(saved_residual,allow_pickle=False) as saved:
                    if float(saved["scale"])!=float(scale):
                        raise ValueError("Saved residual scale differs from training metadata")
                    normalized=saved["normalized"]
                if runner.digest_arrays(normalized)!=init["residual_hash"]:
                    raise ValueError("Saved training residual differs from its recorded hash")
            residual_replay.append(dict(stage=stage,saved_scale=float(scale),recomputed_scale=float(replay_scale),
                used_saved_residual=saved_residual.exists(),
                original_residual_hash_matches=runner.digest_arrays(normalized)==init["residual_hash"]))
            p,fixed,_=runner.initialize("tanh",cfg["width"],normalized,x,cfg["seed"],stage)
            previous=None
            for phase in ("adam","ssbroyden"):
                template,advance=runner.phase_components(parent,prior,cfg,p,fixed,scale,jnp.asarray(normalized),
                    phase,previous,record["adam"]["updates"])
                restored=runner.load_tree(folder/phase/"state.npz",template)
                local=runner.load_tree(root/f"stage-{stage}"/phase/"state.npz",template)
                for a,b in zip(jax.tree.leaves(advance(restored,1)),jax.tree.leaves(advance(local,1))):
                    np.testing.assert_array_equal(a,b)
                cap=cfg["warmup_updates"] if phase=="adam" else cfg["cap"]
                if int(restored[0]["steps"])!=record[phase]["updates"] or int(restored[0]["steps"])>cap:
                    raise ValueError("Stage update accounting differs")
                p=restored[0]["best_x"];previous=restored[2]
            np.testing.assert_array_equal(selected,previous["best_x"])
            if record["kept"]:prior.append(dict(parameters=selected,scale=scale,fixed=fixed))
            prefixes[stage+1]=list(prior)
        np.testing.assert_array_equal(runner.merge_tanh(parent,stages),runner.merge_tanh(parent,prior))
        endpoints={}
        for count in cfg.get("endpoint_stages",[]):
            local=root/"endpoints"/f"stages-{count}"
            folder=artifact(ids.get("endpoints",{}).get(str(count)),f"endpoint-{count}",local)
            ep,es=runner.load_model(folder);expected=prefixes.get(count,prior)
            np.testing.assert_array_equal(ep,parent)
            merged=runner.merge_tanh(ep,es)
            np.testing.assert_array_equal(merged,runner.merge_tanh(parent,expected))
            with np.load(folder/"best-validation.npz") as saved:
                np.testing.assert_array_equal(saved["merged_parameters"],merged)
            endpoint=read(folder/"summary.json")
            if (endpoint["width"]!=count*cfg["width"] or endpoint["total_stages"]!=count
                    or endpoint["deployed_parameters"]!=merged.size):raise ValueError("Endpoint capacity differs")
            replay=runner.metrics(ep,es,cfg)
            diagnostics[str(count)]=check_metrics(replay,endpoint["selected"])
            endpoints[str(count)]=dict(verified=True,selected=replay,
                model=ids.get("endpoints",{}).get(str(count)),parameters_sha256=runner.digest_arrays(merged))
        result=dict(verified=True,selected=actual,
            model_parameters_sha256=runner.digest_arrays(parent,*[s["parameters"] for s in stages]),
            endpoint_verification=endpoints,verification_policy="saved-scales-primary-relative-1e-8-v1",
            verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            auxiliary_metric_drift=diagnostics,residual_replay=residual_replay,
            resume_scope=("Downloaded and local states under exact saved training residuals"
                if all(r["used_saved_residual"] for r in residual_replay) else
                "Downloaded and local states under reconstructed residuals where original arrays were not saved"),
            **ids)
        runner.write_json(root/"verification.json",result)
        return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path);parser.add_argument("--manifest",type=Path)
    parser.add_argument("--index",type=int,default=0)
    args=parser.parse_args()
    root=args.root if args.root else Path(json.loads(args.manifest.read_text())["tasks"][args.index]["output"])
    print(json.dumps(verify(root)),flush=True)
