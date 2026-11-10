"""Separate FP64 explicit-QI and QUILLS references at actual neuron counts."""
import argparse
import hashlib
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import lstsq

from .campaign_study import TARGETS,WIDTHS
from .run import digest_arrays,predict,target,write_json
from .stable_pairs import make_pairing,paired_predict

ROOT=Path(__file__).resolve().parents[2]
QI=ROOT/"src/construction/qi_mpmath.py"
SELECTOR=ROOT/"docs/lambda_theorem_compatibility/choosing_optimal_lambda/choose_lambda.py"


def provenance():
    return dict(files={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (QI,SELECTOR,Path(__file__),Path(__file__).with_name("run.py"),Path(__file__).with_name("stable_pairs.py"))},
        packages={name:version(name) for name in ("numpy","scipy","jax","jaxlib")},
        device=jax.devices()[0].device_kind)


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def target_numpy(name,x,derivative=False):
    x=np.asarray(x,dtype=np.float64)
    if name == "sine":return 2*np.pi*np.cos(2*np.pi*x) if derivative else np.sin(2*np.pi*x)
    if name == "sine_mixture":
        frequencies=np.array([2.,6.,14.])*np.pi;amplitudes=np.array([1.,.5,.25])
        return np.sum(amplitudes*(frequencies*np.cos(x[...,None]*frequencies) if derivative else np.sin(x[...,None]*frequencies)),axis=-1)
    if name == "runge":return -50*x/(1+25*x*x)**2 if derivative else 1/(1+25*x*x)
    raise ValueError(name)


def qi_geometry(width,qi):
    admissible=[n for n in range(1,width,2) if n+2*qi.default_halo(n,lambda_star=.30)+1 <= width]
    if not admissible:return None
    n=max(admissible)
    return n,(width-n-1)//2


def construct(method,name,width,samples,cache):
    tick=time.monotonic()
    qi=load_module(QI,"campaign_qi")
    if method == "explicit-qi":
        geometry=qi_geometry(width,qi)
        if geometry is None:return None,dict(status="inadmissible_width",width=width,minimum_width=120)
        n,halo=geometry
        result=qi.construct_qi(lambda x:target_numpy(name,x),lambda x:target_numpy(name,x,True),n,
            precision="fp64",lambda_star=.30,Kc=160,halo=halo,cache_dir=cache)
        p=np.r_[np.full(width,result.gamma),-result.gamma*result.centers,result.a_coeffs,result.c0]
        info=dict(N=n,halo=halo,bandwidth=.30,toeplitz_residual=result.toeplitz_residual,
                  fitted_to_samples=False,uses_target_derivative=True)
    elif method == "quills":
        halo=24;n=width-2*halo-1
        if n < 1:raise ValueError("QUILLS width cannot accommodate its halo")
        h=2/n;centers=-1+np.arange(-halo,n+halo+1,dtype=np.float64)*h
        frequency={"sine":2*np.pi,"sine_mixture":34*np.pi/7,"runge":5.}[name]
        selector=load_module(SELECTOR,"campaign_lambda")
        rule=selector.choose_lambda("tanh",spacing=h,e_tol=np.finfo(float).eps,omega_scale=frequency)
        gamma=rule["gamma"]
        if gamma is None:raise ValueError("No feasible bandwidth")
        grid=jnp.linspace(-1.,1.,samples,dtype=jnp.float64)
        # Use the same physical affine arithmetic and labels as trained models.
        slopes=jnp.full(width,gamma);biases=-gamma*jnp.asarray(centers)
        features=jax.jit(lambda x:jnp.tanh(x[:,None]*slopes+biases))(grid)
        matrix=np.column_stack((np.asarray(features),np.ones(samples,dtype=np.float64)))
        labels=np.asarray(target(name,grid))
        weights,_,rank,singular=lstsq(matrix,labels,cond=2.**-52,lapack_driver="gelsd")
        p=np.r_[np.asarray(slopes),np.asarray(biases),weights]
        info=dict(N=n,halo=halo,bandwidth=rule["lambda"],bandwidth_rule=rule["rule"],
                  frequency_scale=frequency,rank=int(rank),largest_singular_value=float(singular[0]),
                  readout_solver="FP64 scipy.linalg.lstsq gelsd, cond=2^-52",fitted_to_samples=True,
                  uses_target_derivative=False)
    else:raise ValueError(method)
    assert p.dtype == np.float64 and p.size == 3*width+1 and np.all(np.isfinite(p))
    return p,dict(info,status="complete",width=width,parameter_count=p.size,seconds=time.monotonic()-tick)


def evaluate(p,name,samples,pairing):
    grids=dict(train=jnp.linspace(-1.,1.,samples,dtype=jnp.float64),
        validation=-1+(jnp.arange(8192,dtype=jnp.float64)+.5)*2/8192,
        report=-1+(jnp.arange(8192,dtype=jnp.float64)+.25)*2/8192)
    result={}
    for evaluation,forward in (("standard",predict),("stable",lambda p,x:paired_predict(p,x,pairing))):
        for gridname,grid in grids.items():
            @jax.jit
            def metric(p):
                y=target(name,grid)
                error=forward(p,grid)-y
                return jnp.mean(error**2),jnp.sqrt(jnp.mean(error**2)/jnp.mean(y**2))
            mse,l2re=metric(jnp.asarray(p))
            result[evaluation+"/"+gridname+"_mse"]=float(mse)
            result[evaluation+"/"+gridname+"_l2re"]=float(l2re)
    return result


def run(root,samples,online):
    jax.config.update("jax_enable_x64",True)
    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":raise RuntimeError("Reference evaluation requires one allocated GPU")
    root.mkdir(parents=True,exist_ok=True);rows=[]
    for name in TARGETS:
        for width in WIDTHS:
            for method in ("explicit-qi","quills"):
                count=samples.get(name,4096)
                p,info=construct(method,name,width,count,root/"qi-cache")
                row=dict(info,target=name,method=method,samples=count,category="construction-reference")
                if p is not None:
                    pairing=make_pairing(jnp.asarray(p),jnp.linspace(-1.,1.,count,dtype=jnp.float64))
                    filename=f"{name}-w{width}-{method}.npz"
                    np.savez(root/filename,parameters=p,**pairing)
                    row.update(model=filename,parameter_hash=digest_arrays(p),selected=evaluate(p,name,count,pairing))
                rows.append(row);print(json.dumps(row),flush=True)
                write_json(root/"results.json",rows)
                jax.clear_caches()
    write_json(root/"source.json",provenance())
    if online:
        import wandb
        wb=wandb.init(entity="hazy-research",project="precision-mlps-baselines",group="fp64-campaign-20261110-references",
            name="explicit-QI-and-QUILLS-FP64",job_type="construction-reference",dir=str(root),
            config=dict(samples=samples,precision="fp64",widths=WIDTHS,targets=TARGETS))
        artifact=wandb.Artifact("fp64-campaign-construction-references",type="model")
        for path in [root/"results.json",root/"source.json",*root.glob("*.npz")]:artifact.add_file(str(path))
        uploaded=wb.log_artifact(artifact);uploaded.wait()
        write_json(root/"artifacts.json",dict(model=uploaded.qualified_name))
        wb.summary.update(dict(models=sum(r["status"]=="complete" for r in rows),inadmissible=sum(r["status"]!="complete" for r in rows)))
        wb.finish()
    return rows


def verify(root):
    import wandb
    jax.config.update("jax_enable_x64",True)
    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":raise RuntimeError("Verify references on GPU")
    artifact=json.loads((root/"artifacts.json").read_text())["model"]
    with tempfile.TemporaryDirectory() as tmp:
        downloaded=Path(wandb.Api().artifact(artifact).download(root=tmp))
        for filename in ("results.json","source.json"):
            if (downloaded/filename).read_bytes() != (root/filename).read_bytes():raise ValueError("Reference metadata differs")
        if json.loads((downloaded/"source.json").read_text()) != provenance():raise ValueError("Reference source/environment differs")
        rows=json.loads((downloaded/"results.json").read_text())
        for row in rows:
            if row["status"] != "complete":continue
            path=downloaded/row["model"]
            if path.read_bytes() != (root/row["model"]).read_bytes():raise ValueError("Reference artifact differs")
            with np.load(path) as saved:
                actual=evaluate(saved["parameters"],row["target"],row["samples"],{k:saved[k] for k in ("signs","pairs","single")})
            for metric,value in actual.items():np.testing.assert_allclose(value,row["selected"][metric],rtol=1e-8,atol=3e-14 if metric.endswith("l2re") else 1e-27)
            jax.clear_caches()
        write_json(root/"verification.json",dict(verified=True,artifact=artifact,models=sum(r["status"]=="complete" for r in rows)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--samples-json",type=Path);p.add_argument("--offline",action="store_true");p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:verify(args.root)
    else:run(args.root,json.loads(args.samples_json.read_text()) if args.samples_json else {},not args.offline)
