"""Frozen seven-target, three-seed parameter-efficiency experiment."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np
from threadpoolctl import threadpool_limits

from .boosting_run import configuration as boost_configuration
from .campaign_run import configuration as parent_configuration
from .run import HARD_TARGETS, digest_arrays, source_record, target, write_json
from .theorem_svd import BANDWIDTHS, RCOND, construct, relative_error

CAMPAIGN = "hard-functions-boosting-fp64-v1"
TARGETS = HARD_TARGETS
SEEDS = (20,21,22)
WIDTHS = (8,16,32,64,128,256,512,1024)
COMPONENT_WIDTHS = tuple(sorted({w//n for w,n in product(WIDTHS,(2,4))}))
PARENT_WIDTHS = tuple(sorted(set(WIDTHS)|set(COMPONENT_WIDTHS)))
PREFLIGHT = (("chirp4",2), ("ripple20",32), ("chirp16",256), ("chirp8_ripple20",1024))
METHODS = ("construction","joint","boost-2","boost-4")


def read(path):
    return json.loads(Path(path).read_text())


def parent_name(name,width,seed):
    return f"{name}-w{width}-s{seed}"


def manifest(root):
    root=Path(root);parents=[];sequences=[]
    for name,width,seed in product(TARGETS,PARENT_WIDTHS,SEEDS):
        label=parent_name(name,width,seed)
        spec=parent_configuration(dict(method="ssbroyden",target=name,width=width,seed=seed,
            stage="confirmation",seed_sets=dict(development=[10,11,12],confirmation=list(SEEDS)),
            initialization="lecun_normal",evaluation="stable",validation_evaluation="standard",
            objective="log",warmup_updates=10000,search=dict(line_search="approx-wolfe"),
            label="ssb-final",campaign=CAMPAIGN,wandb_group=CAMPAIGN,
            job_type="hard-functions-parent",log_stride=20,strict_primary_replay=True))
        parents.append(dict(name=label,output=str(root/"parents"/label),
            config=str(root/"configs"/(label+".json")),spec=spec))
    for name,width,seed in product(TARGETS,COMPONENT_WIDTHS,SEEDS):
        endpoints=[n for n in (2,4) if n*width in WIDTHS]
        label=f"{name}-cw{width}-s{seed}"
        spec=boost_configuration(dict(target=name,seed=seed,campaign=CAMPAIGN,
            variant="repeated-tanh" if 4 in endpoints else "michaud-tanh",
            component_width=width,endpoint_stages=endpoints,
            parent=str(root/"parents"/parent_name(name,width,seed)),
            save_training_residual=True,run_name=label,job_type="hard-functions-boosting",
            step_metric="cumulative_updates"))
        sequences.append(dict(name=label,output=str(root/"cases"/label),
            config=str(root/"configs"/(label+".json")),spec=spec))
    return dict(parents=parents,sequences=sequences)


def prepare(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    matrix=manifest(root)
    protocol=dict(campaign=CAMPAIGN,source=source_record(),targets=list(TARGETS),widths=list(WIDTHS),
        seeds=list(SEEDS),**matrix,expected_endpoints=504,construction_cells=56,
        unique_parents=210,unique_sequences=189,maximum_corrections=525,
        maximum_trained_components=735,maximum_concurrent_gpus=3,
        maximum_gpu_seconds=86400,worker_seconds=27900,final_evaluation_seconds=2700,
        samples=4096,validation_samples=8192,report_samples=8192,
        report=dict(kind="one uniform random point per equal-width cell",seed=20261113,
                    selection="Frozen before generating or evaluating the reporting grid"),
        targets_definition=dict(chirp="sin(a*pi*(x+1)^2); a=4,8,16",
            ripple="sin(2*pi*x)+1e-3*sin(2*pi*k*x); k=10,20,40",
            combined="sin(8*pi*(x+1)^2)+1e-3*sin(40*pi*x)",domain=[-1,1]),
        construction=dict(relative_cutoff=RCOND,delta=.25,bandwidths=list(BANDWIDTHS),
            full_certificate=False,selection="minimum ordinary validation L2RE"),
        comparison="Parameter efficiency; not equal training compute",
        preflight=[dict(target=t,component_width=w,seed=20) for t,w in PREFLIGHT])
    if (root/"protocol.json").exists():
        if read(root/"protocol.json")!=protocol:raise ValueError("Changed frozen hard-function protocol")
        return protocol
    for folder in ("configs","parents","cases","logs","construction","analysis"):
        (root/folder).mkdir(exist_ok=True)
    for task in matrix["parents"]+matrix["sequences"]:write_json(Path(task["config"]),task["spec"])
    write_json(root/"protocol.json",protocol)
    return protocol


def require_gpu():
    jax.config.update("jax_enable_x64",True)
    if len(jax.devices())!=1 or jax.devices()[0].platform!="gpu":
        raise RuntimeError("Expected exactly one allocated FP64 GPU")


def reference(root,online=True):
    require_gpu()
    protocol=read(root/"protocol.json")
    if protocol["source"]!=source_record():raise ValueError("Construction source differs")
    output=root/"construction";output.mkdir(exist_ok=True)
    if (output/"verification.json").exists():return read(output/"verification.json")
    x=jnp.linspace(-1.,1.,4096,dtype=jnp.float64)
    xv=-1+(jnp.arange(8192,dtype=jnp.float64)+.5)*2/8192
    labels={t:(target(t,x),target(t,xv)) for t in TARGETS}
    candidates=[];selected=[]
    with threadpool_limits(limits=2):
        for width in WIDTHS:
            factors={};best={}
            for bandwidth in BANDWIDTHS:
                for name in TARGETS:
                    begin=time.monotonic();y,yv=labels[name]
                    saved,row=construct(name,width,bandwidth,x,y,factor_cache=factors)
                    if saved is not None:
                        p=saved["parameters"]
                        row.update(train_l2re=float(relative_error(p,x,y)),
                                   validation_l2re=float(relative_error(p,xv,yv)))
                        filename=f"{name}-w{width}-lambda{bandwidth:g}.npz"
                        np.savez_compressed(output/filename,**saved);row["model"]=filename
                        if name not in best or row["validation_l2re"]<best[name]["validation_l2re"]:
                            best[name]=dict(row)
                    row["seconds"]=time.monotonic()-begin;candidates.append(row)
            selected.extend(best.get(name,dict(target=name,width=width,
                status="invalid_envelope_pole_distance",selected=None)) for name in TARGETS)
            write_json(output/"candidates.json",candidates);write_json(output/"selected.json",selected)
            print(f"Constructed all targets at width {width}",flush=True)
            del factors;jax.clear_caches()
    write_json(output/"source.json",source_record())
    if online:
        import wandb
        with wandb.init(entity="hazy-research",project="precision-mlps-baselines",group=CAMPAIGN,
                name=CAMPAIGN+"-construction",job_type="hard-functions-construction",dir=str(root)) as wb:
            artifact=wandb.Artifact(CAMPAIGN+"-construction",type="model")
            for path in sorted(output.iterdir()):
                if path.suffix in (".json",".npz") and path.name not in ("artifacts.json","verification.json"):
                    artifact.add_file(str(path),name=path.name)
            uploaded=wb.log_artifact(artifact,aliases=["best-validation"]);uploaded.wait()
            write_json(output/"artifacts.json",dict(model=uploaded.qualified_name,run_url=wb.url))
    return selected


def verify_reference(root,download=True):
    if download:require_gpu()
    local=root/"construction"
    with tempfile.TemporaryDirectory() as tmp:
        folder=local;ids={}
        if download:
            import wandb
            ids=read(local/"artifacts.json")
            folder=Path(wandb.Api().artifact(ids["model"]).download(root=tmp))
            for path in folder.iterdir():
                if path.read_bytes()!=(local/path.name).read_bytes():raise ValueError("Construction artifact bytes differ")
        if read(folder/"source.json")!=source_record():raise ValueError("Changed construction source")
        rows=read(folder/"selected.json");candidates=read(folder/"candidates.json")
        if {(r["target"],r["width"]) for r in rows}!=set(product(TARGETS,WIDTHS)):
            raise ValueError("Missing construction cells")
        x=jnp.linspace(-1.,1.,4096,dtype=jnp.float64)
        xv=-1+(jnp.arange(8192,dtype=jnp.float64)+.5)*2/8192
        checks=[]
        for row in rows:
            valid=[r for r in candidates if (r["target"],r["width"])==(row["target"],row["width"]) and r["status"]=="complete"]
            if not valid:
                if row["status"]!="invalid_envelope_pole_distance":raise ValueError("Missing construction explanation")
                continue
            if row["model"]!=min(valid,key=lambda r:r["validation_l2re"])["model"]:raise ValueError("Wrong bandwidth selection")
            with np.load(folder/row["model"]) as saved:
                p=saved["parameters"]
                if p.dtype!=np.float64 or p.size!=3*row["width"]+1 or digest_arrays(p)!=row["parameter_hash"]:
                    raise ValueError("Invalid construction parameters")
                np.testing.assert_array_equal(saved["scales"],np.sqrt(saved["alpha"]))
                np.testing.assert_array_equal(np.r_[p[-1],p[2*row["width"]:-1]],saved["scales"]*saved["native_coefficients"])
                if row["rank"]!=int(np.sum(saved["singular_values"]>RCOND*saved["singular_values"][0])):
                    raise ValueError("Wrong SVD cutoff")
            for label,grid in (("train",x),("validation",xv)):
                value=float(relative_error(p,grid,target(row["target"],grid)))
                np.testing.assert_allclose(value,row[label+"_l2re"],rtol=1e-8,atol=0.)
            checks.append(dict(target=row["target"],width=row["width"],parameter_hash=digest_arrays(p)))
        result=dict(verified=True,valid=len(checks),unavailable=len(rows)-len(checks),
                    relative_svd_cutoff=RCOND,models=checks,**ids)
        write_json(local/"verification.json",result)
        return result


def report_grid():
    """Used only after model selection has been frozen."""
    rng=np.random.default_rng(20261113)
    return -1+2*(np.arange(8192,dtype=np.float64)+rng.uniform(size=8192))/8192


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--action",choices=("prepare","reference","verify-reference"),required=True)
    args=p.parse_args()
    if args.action=="prepare":prepare(args.root)
    elif args.action=="reference":reference(args.root)
    else:verify_reference(args.root)
