"""One bounded FP64 campaign trajectory, with shared warmups and exact resumes."""
import argparse
from dataclasses import asdict, replace
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import signal
import tempfile
import time
from uuid import uuid4

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .adaptive import AdaptiveRecipe, make_adaptive_solver
from .addons import build_training, transformed_loss
from .lbfgs import LBFGSRecipe, make_lbfgs_solver
from .optimizers import Recipe, STATUS
from .run import (curve_row, digest_arrays, load_tree, plateau_initial, plateau_step,
                  predict, problem, retain_validation, save_tree, source_record,
                  target, validation_initial, validation_problem, write_json)
from .stable_pairs import make_pairing, paired_predict


def configuration(spec):
    method = spec["method"]
    if method not in ("adam", "muon", "soap", "lbfgs", "ssbroyden", "bfgs"):
        raise ValueError(method)
    cap = 200000 if method in ("adam", "muon") else 30000
    cfg = dict(target="sine", width=128, seed=0, samples=4096, validation_samples=8192,
        report_samples=8192, method=method, evaluation="standard", objective="mse",
        coordinates="physical", recovery="gradient-scaled", warmup_updates=2000 if method in ("ssbroyden","lbfgs","bfgs") else 0,
        plateau_windows=[10000,20000,40000] if cap == 200000 else [2000,5000,10000],
        plateau_tolerance=1e-6, ema_decay=None, reset_moments_at_decay=False,
        stage="development", label=method, cap=cap)
    cfg.update(spec)
    if cfg["cap"] != cap or not 0 <= cfg["warmup_updates"] <= 10000:
        raise ValueError("Campaign update budgets are fixed")
    if method in ("adam","muon","soap") and cfg["warmup_updates"]:
        raise ValueError("Only quasi-Newton finishers use an Adam warmup")
    seeds = cfg.get("seed_sets", dict(development=(0,1), confirmation=(2,3,4)))
    if "seed_sets" in cfg:
        if (set(seeds) != {"development", "confirmation"}
                or any(len(values) != 3 or len(set(values)) != 3
                       or any(not isinstance(s, int) or s < 0 for s in values) for values in seeds.values())
                or set(seeds["development"]) & set(seeds["confirmation"])):
            raise ValueError("Specify disjoint three-seed development and confirmation sets")
    if (("seed_sets" in cfg and cfg["stage"] not in seeds)
            or (cfg["stage"] in seeds and cfg["seed"] not in seeds[cfg["stage"]])):
        raise ValueError("Use the declared development seeds or fresh seeds for confirmation")
    if cfg.get("initialization", "glorot") not in ("glorot", "lecun_normal"):
        raise ValueError("Unknown initialization")
    if cfg["evaluation"] not in ("standard","stable") or cfg["samples"] < 2 or cfg["validation_samples"] < 2:
        raise ValueError("Invalid evaluation or grids")
    if cfg.get("validation_evaluation",cfg["evaluation"]) not in ("standard","stable"):
        raise ValueError("Invalid validation evaluation")
    if cfg["ema_decay"] is not None and not 0 < cfg["ema_decay"] < 1:
        raise ValueError("EMA decay must lie in (0,1)")
    if method != "ssbroyden" and cfg["coordinates"] != "physical":
        raise ValueError("Neighbor coordinates currently require SSBroyden")
    cfg["adaptive"] = asdict(AdaptiveRecipe(**dict(dict(method=method if method in ("adam","muon","soap") else "adam",
        horizon=cap), **spec.get("adaptive",{}))))
    cfg["warmup"] = asdict(AdaptiveRecipe(**dict(dict(method="adam",horizon=10000), **spec.get("warmup",{}))))
    if cfg["adaptive"]["method"] != (method if method in ("adam","muon","soap") else "adam"):
        raise ValueError("Adaptive method disagrees with trajectory")
    if cfg["adaptive"]["horizon"] != cap or cfg["warmup"]["method"] != "adam":
        raise ValueError("Schedules must retain their full campaign horizon")
    update_rule="bfgs" if method == "bfgs" else "ssbroyden"
    cfg["search"] = asdict(Recipe(**dict(dict(line_search="approx-wolfe" if method == "lbfgs" else "legacy",update_rule=update_rule),
                                         **spec.get("search",{}))))
    if cfg["search"]["update_rule"] != update_rule:
        raise ValueError("Dense update rule disagrees with method")
    cfg["lbfgs"] = dict(dict(history_size=100, initial_metric="secant", reset_on_failure=True), **spec.get("lbfgs",{}))
    return cfg


def make_advance(step, validation, cfg):
    """Keep current-iterate curves and validation winners inside the compiled scan."""
    @eqx.filter_jit
    def advance(bundle, length):
        def one(bundle):
            old, plateau, val = bundle
            st = step(old)
            accepted = st["steps"] > old["steps"]
            plateau, done = plateau_step(plateau, st["best_f"], accepted,
                tuple(cfg["plateau_windows"]), cfg["plateau_tolerance"])
            st = dict(st, status=jnp.where((st["status"] == 0) & done, 5, st["status"]))
            val = jax.lax.cond(accepted, lambda v:retain_validation(v,st["x"],validation,1,st["steps"]), lambda v:v, val)
            current = val["current_f"]
            trial = (st["best_f"] < old["best_f"]) & jnp.any(st["best_x"] != st["x"])
            val = jax.lax.cond(trial, lambda v:retain_validation(v,st["best_x"],validation,2,st["steps"]), lambda v:v,val)
            if cfg["ema_decay"] is not None:
                ema = cfg["ema_decay"]*st["ema"]+(1-cfg["ema_decay"])*st["x"]
                st = dict(st,ema=jnp.where(accepted,ema,st["ema"]))
                val = jax.lax.cond(accepted,lambda v:retain_validation(v,st["ema"],validation,4,st["steps"]),lambda v:v,val)
            return st, plateau, dict(val,current_f=current)
        def scan(bundle,_):
            old=bundle[0]
            out=jax.lax.cond(old["status"] == 0,one,lambda b:b,bundle)
            st,_,val=out
            trace=dict(accepted=st["steps"]>old["steps"],attempted=old["status"]==0,
                accepted_updates=st["steps"],train_mse=st["f"],validation_mse=val["current_f"],
                best_validation_mse=val["best_f"],objective_evaluations=st["calls"],alpha=st["alpha"],
                resets=st.get("resets",jnp.array(0)),failure_code=st.get("last_failure",st["status"]),
                search_evaluations=st["calls"]-old["calls"])
            return out,trace
        return jax.lax.scan(scan,bundle,None,length=length)
    return advance


def components(handoff,cfg,pairing,setup=None):
    _,_,grid,labels=problem(cfg["target"],cfg["width"],cfg["seed"],cfg["samples"],cfg.get("initialization","glorot"))
    _,vg,vy=validation_problem(cfg["target"],cfg["validation_samples"])
    forwards=dict(standard=predict,stable=lambda p,x:paired_predict(p,x,pairing))
    forward=forwards[cfg["evaluation"]]
    raw=lambda p:jnp.mean((forward(p,grid)-labels)**2)
    validation=lambda p:jnp.mean((forwards[cfg.get("validation_evaluation",cfg["evaluation"])](p,vg)-vy)**2)
    decode=lambda p:p
    if cfg["method"] in ("ssbroyden","bfgs"):
        st,step,raw,validation,decode,setup=build_training(handoff,grid,raw,validation,Recipe(**cfg["search"]),
            cfg["objective"],cfg["coordinates"],cfg["recovery"],setup)
    else:
        objective,multiplier=transformed_loss(raw,float(jax.jit(raw)(handoff)),cfg["objective"])
        if cfg["method"] == "lbfgs":
            search=replace(Recipe(**cfg["search"]),curvature=cfg["search"]["curvature"]*multiplier)
            st,inner=make_lbfgs_solver(objective,handoff,LBFGSRecipe(**cfg["lbfgs"],search=search))
        else:
            st,inner=make_adaptive_solver(objective,handoff,AdaptiveRecipe(**cfg["adaptive"]))
        if cfg["objective"] == "mse":
            step=inner
        else:
            st=dict(st,objective_f=st["f"],objective_best_f=st["best_f"],objective_trial_f=st["trial_f"],
                    f=raw(handoff),best_f=raw(handoff),trial_f=raw(handoff))
            def step(s):
                out=inner(dict(s,f=s["objective_f"],best_f=s["objective_best_f"],trial_f=s["objective_trial_f"]))
                return dict(out,objective_f=out["f"],objective_best_f=out["best_f"],objective_trial_f=out["trial_f"],
                            f=raw(out["x"]),best_f=raw(out["best_x"]),trial_f=raw(out["trial_x"]))
    if cfg["ema_decay"] is not None:
        st=dict(st,ema=st["x"])
    bundle=(st,plateau_initial(st["best_f"]),validation_initial(st["x"],validation))
    advance=make_advance(step,validation,cfg)
    @jax.jit
    def evaluate(p):
        result={}
        grids=dict(train=(grid,labels),validation=(vg,vy))
        if cfg["stage"] == "confirmation":
            rg=-1+(jnp.arange(cfg["report_samples"],dtype=jnp.float64)+.25)*2/cfg["report_samples"]
            grids["report"]=(rg,target(cfg["target"],rg))
        for name,fn in forwards.items():
            for label,(xs,ys) in grids.items():
                mse=jnp.mean((fn(p,xs)-ys)**2)
                result[name+"/"+label+"_mse"]=mse
                result[name+"/"+label+"_l2re"]=jnp.sqrt(mse/jnp.mean(ys**2))
        return result
    return bundle,advance,evaluate,decode,setup,(float(jnp.mean(labels**2)),float(jnp.mean(vy**2)))


def trace_rows(trace,norms,offset=0,phase="optimizer",seconds=0.,call_offset=0):
    rows=[]
    for i in np.flatnonzero(trace["accepted"]):
        step=int(trace["accepted_updates"][i])
        row=curve_row(offset+step,trace["train_mse"][i],trace["validation_mse"][i],trace["best_validation_mse"][i],*norms)
        row.update(total_updates=offset+step,optimizer_updates=step if phase == "optimizer" else 0,
            phase=phase,training_seconds=seconds,objective_evaluations=call_offset+int(trace["objective_evaluations"][i]),
            alpha=float(trace["alpha"][i]),resets=int(trace["resets"][i]))
        rows.append(row)
    return rows


def append_history(path,rows):
    with gzip.open(path,"at") as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+"\n")


def warmup_cache(cfg,cache,provenance,stopped,deadline):
    key=dict(target=cfg["target"],width=cfg["width"],seed=cfg["seed"],samples=cfg["samples"],
             validation_samples=cfg["validation_samples"],updates=cfg["warmup_updates"],recipe=cfg["warmup"],
             source={k:provenance["files"][k] for k in ("run.py","adaptive.py","optimizers.py","campaign_run.py")},
             packages=provenance["packages"])
    if "initialization" in cfg:key["initialization"] = cfg["initialization"]
    digest=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:24]
    root=cache/digest;root.mkdir(parents=True,exist_ok=True)
    with (root/"lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/"complete.json").exists():
            return root
        p,loss,grid,ys=problem(cfg["target"],cfg["width"],cfg["seed"],cfg["samples"],cfg.get("initialization","glorot"))
        val,vg,vy=validation_problem(cfg["target"],cfg["validation_samples"])
        st,step=make_adaptive_solver(loss,p,AdaptiveRecipe(**cfg["warmup"]))
        bundle=(st,plateau_initial(st["f"]),validation_initial(p,val))
        local=dict(cfg,ema_decay=None,plateau_windows=[10001,10001,10001])
        advance=make_advance(step,val,local)
        if (root/"state.npz").exists():
            bundle=load_tree(root/"state.npz",bundle)
        begin=time.monotonic()
        while int(bundle[0]["steps"]) < cfg["warmup_updates"] and int(bundle[0]["status"]) == 0:
            if stopped[0] or time.time() >= deadline:
                raise InterruptedError("Campaign stopped during warmup; its state is saved")
            bundle,trace=advance(bundle,min(256,cfg["warmup_updates"]-int(bundle[0]["steps"])))
            trace=jax.device_get(trace)
            append_history(root/"history.jsonl.gz",trace_rows(trace,(float(jnp.mean(ys**2)),float(jnp.mean(vy**2))),phase="adam-warmup",seconds=time.monotonic()-begin))
            save_tree(root/"state.npz",bundle)
        st,_,validation=bundle
        np.savez(root/"handoff.npz",parameters=np.asarray(st["best_x"]))
        np.savez(root/"best-validation.npz",parameters=np.asarray(validation["best_x"]),origin_step=np.asarray(validation["best_step"]))
        write_json(root/"complete.json",dict(key,actual_updates=int(st["steps"]),calls=int(st["calls"]),
            seconds=time.monotonic()-begin,status=STATUS[int(st["status"])],handoff_hash=digest_arrays(st["best_x"])))
    return root


def reduce_rate(bundle,cfg):
    st,plateau,val=bundle
    if cfg["method"] not in ("adam","muon","soap") or cfg["adaptive"]["schedule"] != "plateau":
        return bundle,False
    if int(st["status"]) != 5 or int(st["lr_reductions"]) >= 3 or float(st["best_f"]) == 0:
        return bundle,False
    opt=st["opt"]
    if cfg["reset_moments_at_decay"]:
        if cfg["method"] == "soap":
            opt=tuple(dict(s,m=jnp.zeros_like(s["m"]),v=jnp.zeros_like(s["v"])) for s in opt)
        else:
            opt=jax.tree.map(jnp.zeros_like,opt)
    st=dict(st,opt=opt,status=jnp.array(0),rate_multiplier=st["rate_multiplier"]*.1,lr_reductions=st["lr_reductions"]+1)
    if cfg["reset_moments_at_decay"]:st=dict(st,moment_steps=jnp.array(0))
    return (st,plateau_initial(st["best_f"]),val),True


def run(args):
    jax.config.update("jax_enable_x64",True)
    if args.require_gpu and (len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu"):
        raise RuntimeError("Expected exactly one allocated GPU")
    cfg=configuration(json.loads(args.config.read_text()))
    root=args.output;root.mkdir(parents=True,exist_ok=True)
    provenance=source_record()
    for filename,record in (("config.json",cfg),("source.json",provenance)):
        if (root/filename).exists() and json.loads((root/filename).read_text()) != record:
            raise ValueError("Changed configuration/source; use a separate trajectory")
        write_json(root/filename,record)
    stopped=[False]
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):
        signal.signal(sig,lambda *_:stopped.__setitem__(0,True))
    p,_,grid,labels=problem(cfg["target"],cfg["width"],cfg["seed"],cfg["samples"],cfg.get("initialization","glorot"))
    _,vg,vy=validation_problem(cfg["target"],cfg["validation_samples"])
    warm=None
    if cfg["warmup_updates"]:
        warm=warmup_cache(cfg,args.warmup_cache,provenance,stopped,args.deadline)
        for name in ("handoff.npz","best-validation.npz","complete.json","state.npz"):
            shutil.copyfile(warm/name,root/("warmup-"+name))
        with np.load(warm/"handoff.npz") as saved: handoff=jnp.asarray(saved["parameters"])
        warmmeta=json.loads((warm/"complete.json").read_text())
    else:
        handoff=p;warmmeta=dict(actual_updates=0,calls=0,seconds=0.)
    offset=warmmeta["actual_updates"]
    np.savez(root/"initial.npz",parameters=np.asarray(p))
    np.savez(root/"handoff.npz",parameters=np.asarray(handoff))
    if (root/"pairing.npz").exists():
        with np.load(root/"pairing.npz") as saved: pairing=dict(saved)
    else:
        pairing=make_pairing(handoff,grid);np.savez(root/"pairing.npz",**pairing)
    setup=None
    if (root/"setup.npz").exists():
        with np.load(root/"setup.npz") as saved:setup=dict(saved)
    bundle,advance,evaluate,decode,setup,norms=components(handoff,cfg,pairing,setup)
    if setup is not None:np.savez(root/"setup.npz",**setup)
    if warm:
        from .addons import encode_parameters
        with np.load(warm/"best-validation.npz") as saved:
            wp=jnp.asarray(saved["parameters"]);ws=int(saved["origin_step"])
        wv=float(evaluate(wp)[cfg.get("validation_evaluation",cfg["evaluation"])+"/validation_mse"])
        if wv < float(bundle[2]["best_f"]):
            native=encode_parameters(wp,setup,cfg["coordinates"]) if setup is not None else wp
            bundle=(*bundle[:2],dict(bundle[2],best_x=native,best_f=jnp.asarray(wv),best_kind=jnp.array(3),best_step=jnp.asarray(ws-offset)))
    resumed=(root/"state.npz").exists()
    if resumed:bundle=load_tree(root/"state.npz",bundle)
    write_json(root/"hashes.json",dict(initialization=digest_arrays(p),handoff=digest_arrays(handoff),
        training_grid=digest_arrays(grid,labels),validation_grid=digest_arrays(vg,vy)))
    rung=cfg["cap"] if args.rung is None else min(args.rung,cfg["cap"])
    prior=json.loads((root/"summary.json").read_text()) if resumed else {}
    prior_seconds=prior.get("optimizer_seconds",0.)
    wb=None
    if args.wandb_mode != "disabled":
        import wandb
        idpath=root/"wandb-id.txt"
        runid=idpath.read_text().strip() if idpath.exists() else uuid4().hex[:12]
        idpath.write_text(runid+"\n")
        wb=wandb.init(entity="hazy-research",project="precision-mlps-baselines",id=runid,resume="allow",
            mode=args.wandb_mode,config=cfg,dir=str(root),
            group=cfg.get("wandb_group",cfg.get("campaign","fp64-campaign-20261110")+"-"+cfg.get("pilot_phase",cfg["stage"])),
            name=f"{cfg['target']}-w{cfg['width']}-s{cfg['seed']}-{cfg['label']}",job_type=cfg.get("job_type",cfg["stage"]),
            settings=wandb.Settings(x_file_stream_transmit_interval=30.))
        wb.define_metric("total_updates")
        wb.define_metric("*",step_metric="total_updates",step_sync=False)
    history=root/"history.jsonl.gz"
    stride=cfg.get("log_stride",20 if cfg["method"] in ("adam","muon") else 3)
    def log(rows,force=False):
        append_history(history,rows)
        if wb:
            for i,row in enumerate(rows):
                if row["total_updates"] % stride == 0 or (force and i == len(rows)-1):wb.log(row)
    if not resumed:
        if warm and (warm/"history.jsonl.gz").exists():
            with gzip.open(warm/"history.jsonl.gz","rt") as stream:
                rows=[json.loads(line) for line in stream]
            log(rows,True)
        st,_,val=bundle
        row=curve_row(offset,st["f"],val["current_f"],val["best_f"],*norms)
        log([dict(row,total_updates=offset,optimizer_updates=0,phase="optimizer",training_seconds=warmmeta["seconds"])],True)
    begin=time.monotonic();last_save=begin;first_chunk=None
    while True:
        st=bundle[0]
        stop=stopped[0] or time.time() >= args.deadline
        points=[]
        if not stop and int(st["status"]) == 0 and int(st["steps"]) < rung:
            tick=time.monotonic()
            bundle,trace=advance(bundle,min(args.chunk,rung-int(st["steps"])))
            trace=jax.device_get(trace)
            elapsed=time.monotonic()-tick
            if first_chunk is None:first_chunk=elapsed
            points=trace_rows(trace,norms,offset,seconds=warmmeta["seconds"]+prior_seconds+time.monotonic()-begin,
                              call_offset=warmmeta["calls"])
            failures=np.flatnonzero(trace["attempted"] & (trace["failure_code"] > 0) & (trace["failure_code"] < 5))
            if len(failures):
                with (root/"recovery-events.jsonl").open("a") as stream:
                    for i in failures:stream.write(json.dumps(dict(total_updates=offset+int(trace["accepted_updates"][i]),
                        failure=STATUS[int(trace["failure_code"][i])],resets=int(trace["resets"][i])))+"\n")
            bundle,reduced=reduce_rate(bundle,cfg)
            if reduced:
                with (root/"recovery-events.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(total_updates=offset+int(bundle[0]["steps"]),event="lr_decay",rate_multiplier=float(bundle[0]["rate_multiplier"])))+"\n")
        st,_,val=bundle
        stop=stop or stopped[0] or time.time() >= args.deadline or int(st["status"]) != 0 or int(st["steps"]) >= rung
        log(points,stop)
        if not stop and time.monotonic()-last_save < 30 and first_chunk != elapsed:continue
        selected={k:float(v) for k,v in evaluate(decode(val["best_x"])).items()}
        save_tree(root/"state.npz",bundle)
        np.savez(root/"best-validation.npz",parameters=np.asarray(decode(val["best_x"])),
            train_mse=selected[cfg["evaluation"]+"/train_mse"],validation_mse=np.asarray(val["best_f"]),
            origin=np.asarray(val["best_kind"]),origin_step=offset+np.asarray(val["best_step"]))
        outcome=STATUS[int(st["status"])]
        if float(st["best_f"]) == 0:outcome="zero_train_loss"
        elif outcome == "active":
            outcome=("update_cap_reached" if rung == cfg["cap"] else "rung_complete") if int(st["steps"]) >= rung else ("resource_interrupted" if stop else "active")
        summary=dict(method=cfg["method"],target=cfg["target"],width=cfg["width"],seed=cfg["seed"],
            status=outcome,optimizer_updates=int(st["steps"]),warmup_updates=offset,total_updates=offset+int(st["steps"]),
            objective_evaluations=warmmeta["calls"]+int(st["calls"]),optimizer_seconds=prior_seconds+time.monotonic()-begin,
            warmup_seconds=warmmeta["seconds"],first_chunk_seconds=first_chunk,cap=cfg["cap"],rung=rung,
            selected=selected,best_validation_origin_step=offset+int(val["best_step"]),
            best_validation_l2re=float(np.sqrt(float(val["best_f"])/norms[1])),
            resets=int(st.get("resets",0)),lr_reductions=int(st.get("lr_reductions",0)),
            reevaluation_required=outcome in ("update_cap_reached","resource_interrupted"))
        write_json(root/"summary.json",summary);print(json.dumps(summary),flush=True)
        if wb:
            wb.summary.update(summary)
            if stop and not points:
                endpoint=curve_row(offset+st["steps"],st["f"],val["current_f"],val["best_f"],*norms)
                wb.log(dict(endpoint,total_updates=offset+int(st["steps"]),optimizer_updates=int(st["steps"]),phase="optimizer"))
        last_save=time.monotonic()
        if stop:break
    if wb:
        model=wandb.Artifact("model-"+wb.id,type="model",metadata=summary)
        for name in ("best-validation.npz","pairing.npz","config.json","source.json","summary.json","hashes.json"):
            model.add_file(str(root/name))
        model=wb.log_artifact(model,aliases=["best-validation"])
        state=wandb.Artifact("state-"+wb.id,type="checkpoint")
        for name in ("state.npz","handoff.npz","initial.npz","pairing.npz","config.json","source.json","history.jsonl.gz",
                     "setup.npz","recovery-events.jsonl","warmup-state.npz","warmup-complete.json"):
            if (root/name).exists():state.add_file(str(root/name))
        state=wb.log_artifact(state,aliases=["last-valid"])
        model.wait();state.wait()
        write_json(root/"artifacts.json",dict(model=model.qualified_name,state=state.qualified_name))
        wb.finish()
    return summary


def verify(root,download=True):
    jax.config.update("jax_enable_x64",True)
    if download and (len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu"):
        raise RuntimeError("Downloaded verification requires one allocated GPU")
    with tempfile.TemporaryDirectory() as tmp:
        model=state=root
        if download:
            import wandb
            ids=json.loads((root/"artifacts.json").read_text());api=wandb.Api()
            model=Path(api.artifact(ids["model"]).download(root=str(Path(tmp)/"model")))
            state=Path(api.artifact(ids["state"]).download(root=str(Path(tmp)/"state")))
            for folder,names in ((model,("best-validation.npz","pairing.npz","config.json","source.json")),
                                 (state,("state.npz","handoff.npz","initial.npz","pairing.npz","config.json","source.json","history.jsonl.gz"))):
                for name in names:
                    if (folder/name).read_bytes() != (root/name).read_bytes():raise ValueError("Artifact bytes differ: "+name)
        cfg=json.loads((model/"config.json").read_text())
        if json.loads((model/"source.json").read_text()) != source_record():raise ValueError("Verification source differs")
        with np.load(state/"handoff.npz") as saved:handoff=jnp.asarray(saved["parameters"])
        with np.load(model/"pairing.npz") as saved:pairing=dict(saved)
        setup=None
        if (state/"setup.npz").exists():
            with np.load(state/"setup.npz") as saved:setup=dict(saved)
        template,advance,evaluate,*_=components(handoff,cfg,pairing,setup)
        with np.load(model/"best-validation.npz") as saved:
            p=jnp.asarray(saved["parameters"])
            if p.dtype != jnp.float64 or not np.all(np.isfinite(p)):raise ValueError("Invalid saved parameters")
            actual={k:float(v) for k,v in evaluate(p).items()}
            for metric in ("train_mse","validation_mse"):
                recorded=float(saved[metric]);bound=128*np.finfo(float).eps*np.sqrt(recorded)+128*np.finfo(float).eps**2
                evaluation=cfg.get("validation_evaluation",cfg["evaluation"]) if metric=="validation_mse" else cfg["evaluation"]
                np.testing.assert_allclose(actual[evaluation+"/"+metric],recorded,rtol=1e-8,atol=bound)
            if cfg.get("strict_primary_replay"):
                summary=json.loads((root/"summary.json").read_text())
                for key,value in actual.items():
                    if key.startswith("standard/"):
                        np.testing.assert_allclose(value,summary["selected"][key],rtol=1e-8,atol=0.)
        restored,local=load_tree(state/"state.npz",template),load_tree(root/"state.npz",template)
        for a,b in zip(jax.tree.leaves(advance(restored,1)),jax.tree.leaves(advance(local,1))):np.testing.assert_array_equal(a,b)
        result=dict(verified=True,selected=actual,parameters_sha256=digest_arrays(p))
        if download:result.update(ids)
        write_json(root/"verification.json",result);print(json.dumps(result),flush=True)
        return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path);p.add_argument("--output",type=Path)
    p.add_argument("--warmup-cache",type=Path,default=Path("warmup-cache"))
    p.add_argument("--rung",type=int);p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--deadline",type=float,default=1794342854.)
    p.add_argument("--wandb-mode",choices=["online","disabled"],default="online")
    p.add_argument("--require-gpu",action="store_true");p.add_argument("--verify",type=Path)
    args=p.parse_args()
    if args.verify:verify(args.verify)
    else:
        if args.config is None or args.output is None or args.chunk < 1 or (args.rung is not None and args.rung < 1):p.error("Provide config/output and positive chunk/rung")
        run(args)
