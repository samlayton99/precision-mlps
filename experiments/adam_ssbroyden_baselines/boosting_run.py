"""Train and verify one bounded residual ensemble; retain full-model validation winners."""
import argparse
from dataclasses import asdict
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
from .addons import build_training
from .boosting import (VARIANTS, correction, ensemble, initialize, merge_tanh,
                       normalize_residual, parameter_count, spectral_diagnostics, squared_norm)
from .campaign_run import append_history
from .optimizers import Recipe, STATUS
from .run import (digest_arrays, load_tree, plateau_initial, plateau_step, predict,
                  retain_validation, save_tree, source_record, target,
                  validation_initial, write_json)
from .stable_pairs import make_pairing, paired_predict


def configuration(spec):
    cfg = dict(samples=4096, validation_samples=8192, report_samples=8192,
               warmup_updates=10000, cap=30000, plateau_windows=[2000,5000,10000],
               plateau_tolerance=1e-6, campaign="boosting-fp64-20261112")
    cfg.update(spec)
    cfg.update(VARIANTS[cfg["variant"]])
    if "component_width" in cfg:
        width=cfg["component_width"]
        if cfg["kind"]!="tanh" or not isinstance(width,int) or width<1:
            raise ValueError("Component widths apply to positive-width tanh models")
        cfg.update(width=width,parent_width=width)
        endpoints=cfg.get("endpoint_stages",[cfg["stages"]+1])
        if not endpoints or len(set(endpoints))!=len(endpoints) or any(n not in (2,4) or n>cfg["stages"]+1 for n in endpoints):
            raise ValueError("Invalid two/four-stage endpoints")
        cfg["endpoint_stages"]=sorted(endpoints)
    for key,kind in (("correction_width","tanh"),("feature_width","periodic")):
        if key in cfg:
            if (cfg["kind"]=="tanh") != (kind=="tanh") or not isinstance(cfg[key],int) or cfg[key]<1:
                raise ValueError("Invalid "+key)
            cfg["width"]=cfg[key]
    if "hidden_width" in cfg and (cfg["kind"]=="tanh" or not isinstance(cfg["hidden_width"],int) or cfg["hidden_width"]<1):
        raise ValueError("Invalid hidden_width")
    cfg.setdefault("loss_power",10 if cfg["kind"] == "spectral" else 2)
    if cfg["loss_power"] not in (2,10):raise ValueError("Expected loss_power 2 or 10")
    cfg["objective"] = "log_squared_l10" if cfg["loss_power"] == 10 else "log_mse"
    cfg["primary_evaluation"] = "merged_standard" if cfg["kind"] == "tanh" else "staged_standard"
    if not 0 < cfg["warmup_updates"] <= 10000 or not 0 < cfg["cap"] <= 30000:
        raise ValueError("Correction budgets cannot exceed the approved per-stage caps")
    cfg["search"]=asdict(Recipe(line_search="approx-wolfe"))
    cfg["warmup"]=asdict(AdaptiveRecipe(horizon=cfg["warmup_updates"]))
    cfg["recovery"]="gradient-scaled"
    return cfg


def model_shape(cfg):
    return dict(width=cfg["width"],hidden_width=cfg.get("hidden_width",cfg["width"]))


def grids(cfg):
    xs = dict(train=jnp.linspace(-1.,1.,cfg["samples"],dtype=jnp.float64),
              validation=-1+(jnp.arange(cfg["validation_samples"],dtype=jnp.float64)+.5)*2/cfg["validation_samples"],
              report=-1+(jnp.arange(cfg["report_samples"],dtype=jnp.float64)+.25)*2/cfg["report_samples"])
    return {k:(x,target(cfg["target"],x)) for k,x in xs.items()}


def metrics(parent, stages, cfg):
    result = {}
    for name,(x,y) in grids(cfg).items():
        for label,staged in (("primary",False),("staged",True)):
            error = jax.jit(lambda:ensemble(parent,stages,cfg["kind"],x,staged,**model_shape(cfg))-y)()
            result[label+"/"+name+"_mse"] = float(jnp.mean(error**2))
            result[label+"/"+name+"_l2re"] = float(jnp.linalg.norm(error)/jnp.linalg.norm(y))
    if cfg["kind"] == "tanh":
        merged = merge_tanh(parent,stages)
        pairing = make_pairing(merged,grids(cfg)["train"][0])
        for name,(x,y) in grids(cfg).items():
            error = jax.jit(lambda:paired_predict(merged,x,pairing)-y)()
            result["stable/"+name+"_l2re"] = float(jnp.linalg.norm(error)/jnp.linalg.norm(y))
    return result


def save_model(root, parent, stages, cfg):
    arrays = dict(parent=np.asarray(parent))
    for i,s in enumerate(stages):
        arrays.update({f"parameters_{i}":np.asarray(s["parameters"]),
                       f"scale_{i}":np.asarray(s["scale"]),
                       f"amplitudes_{i}":np.asarray(s["fixed"]["amplitudes"])})
    if cfg["kind"] == "tanh":
        arrays["merged_parameters"] = np.asarray(merge_tanh(parent,stages))
    with (root/"best-validation.tmp").open("wb") as stream:
        np.savez(stream,**arrays)
    (root/"best-validation.tmp").replace(root/"best-validation.npz")


def load_model(root):
    with np.load(root/"best-validation.npz",allow_pickle=False) as saved:
        parent = jnp.asarray(saved["parent"])
        stages = [dict(parameters=jnp.asarray(saved[f"parameters_{i}"]),scale=jnp.asarray(saved[f"scale_{i}"]),
                       fixed=dict(amplitudes=jnp.asarray(saved[f"amplitudes_{i}"])))
                  for i in range(sum(k.startswith("parameters_") for k in saved.files))]
        if any(a.dtype != np.float64 or not np.all(np.isfinite(a)) for a in saved.values()):
            raise ValueError("Nonfinite or non-FP64 model artifact")
    return parent,stages


def phase_components(parent, stages, cfg, p, fixed, scale, normalized, phase, prior_val=None, warmup_actual=None):
    """Optimize a normalized correction; select using the deployed complete model."""
    data = grids(cfg); x,y = data["train"]; vx,vy = data["validation"]
    pairing = make_pairing(p,x) if cfg["kind"] == "tanh" and phase == "ssbroyden" else None
    raw = lambda q:squared_norm(correction(cfg["kind"],q,x,fixed,pairing,**model_shape(cfg))-normalized,
                                cfg.get("loss_power",10 if cfg["kind"] == "spectral" else 2))
    def complete(q,grid):
        return ensemble(parent,[*stages,dict(parameters=q,scale=scale,fixed=fixed)],cfg["kind"],grid,**model_shape(cfg))
    train = lambda q:jnp.mean((complete(q,x)-y)**2)
    validation = lambda q:jnp.mean((complete(q,vx)-vy)**2)
    if phase == "adam":
        st,step = make_adaptive_solver(raw,p,AdaptiveRecipe(**cfg["warmup"]))
        val = validation_initial(p,validation)
        baseline = jnp.mean((ensemble(parent,stages,cfg["kind"],vx,**model_shape(cfg))-vy)**2)
        val = dict(val,best_f=jnp.minimum(val["best_f"],baseline),
                   best_kind=jnp.where(baseline <= val["best_f"],-1,0))
    else:
        setup = dict(anchor=p,reference_mse=jax.jit(raw)(p))
        st,step,*_ = build_training(p,x,raw,validation,Recipe(**cfg["search"]),
                                   objective="log",recovery=cfg["recovery"],setup=setup)
        val = dict(prior_val,current_f=validation(p))
    bundle = (st,plateau_initial(st["best_f"]),val)
    offset = 0 if phase == "adam" else (cfg["warmup_updates"] if warmup_actual is None else warmup_actual)

    @eqx.filter_jit
    def advance(bundle,length):
        def one(b):
            old,plateau,val = b
            st = step(old)
            accepted = st["steps"] > old["steps"]
            if phase == "ssbroyden":
                plateau,done = plateau_step(plateau,st["best_f"],accepted,
                                            tuple(cfg["plateau_windows"]),cfg["plateau_tolerance"])
                st = dict(st,status=jnp.where((st["status"] == 0)&done,5,st["status"]))
            val = jax.lax.cond(accepted,
                lambda v:retain_validation(v,st["x"],validation,1,offset+st["steps"]),lambda v:v,val)
            current = val["current_f"]
            trial = (st["best_f"] < old["best_f"]) & jnp.any(st["best_x"] != st["x"])
            val = jax.lax.cond(trial,
                lambda v:retain_validation(v,st["best_x"],validation,2,offset+st["steps"]),lambda v:v,val)
            return st,plateau,dict(val,current_f=current)
        def scan(b,_):
            old = b[0]
            out = jax.lax.cond(old["status"] == 0,one,lambda b:b,b)
            st,_,val = out
            trace = dict(accepted=st["steps"]>old["steps"],updates=st["steps"],
                train_mse=train(st["x"]),validation_mse=val["current_f"],
                best_validation_mse=val["best_f"],normalized_squared_norm=st["f"],
                calls=st["calls"],resets=st.get("resets",jnp.array(0)),
                failure=st.get("last_failure",st["status"]))
            return out,trace
        return jax.lax.scan(scan,bundle,None,length=length)
    return bundle,advance


def import_parent(root, cfg):
    source = Path(cfg["parent"]); folder = root/"parent"; folder.mkdir(exist_ok=True)
    names = ("best-validation.npz","pairing.npz","config.json","summary.json","source.json",
             "verification.json","hashes.json","artifacts.json")
    for name in names:
        if not (folder/name).exists():shutil.copy2(source/name,folder/name)
        if (folder/name).read_bytes() != (source/name).read_bytes():
            raise ValueError("Frozen parent changed: "+name)
    pcfg = json.loads((folder/"config.json").read_text())
    for key,value in dict(target=cfg["target"],width=cfg["parent_width"],seed=cfg["seed"],
                          samples=cfg["samples"],validation_samples=cfg["validation_samples"]).items():
        if pcfg[key] != value:raise ValueError("Parent configuration mismatch: "+key)
    if not json.loads((folder/"verification.json").read_text())["verified"]:
        raise ValueError("Parent is not verified")
    with np.load(folder/"best-validation.npz") as saved:p=jnp.asarray(saved["parameters"])
    if p.dtype != jnp.float64 or not np.all(np.isfinite(p)):raise ValueError("Invalid parent parameters")
    summary = json.loads((folder/"summary.json").read_text())
    x,y = grids(cfg)["train"]
    actual = float(jax.jit(lambda:jnp.mean((predict(p,x)-y)**2))())
    expected = summary["selected"]["standard/train_mse"]
    np.testing.assert_allclose(actual,expected,rtol=1e-8,
                               atol=128*np.finfo(float).eps*np.sqrt(expected)+128*np.finfo(float).eps**2)
    record = dict(parameters_sha256=digest_arrays(p),total_updates=summary["total_updates"],
        training_seconds=summary["optimizer_seconds"]+summary["warmup_seconds"],
        files={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in names})
    write_json(root/"parent-provenance.json",record)
    return p,record


def import_stages(root,cfg,parentmeta):
    """Import completed corrections, never resume an unfinished foreign run."""
    if not cfg.get("import_from"):return {}
    source=Path(cfg["import_from"])
    old=json.loads((source/"config.json").read_text())
    summary=json.loads((source/"summary.json").read_text())
    verified=json.loads((source/"verification.json").read_text())
    provenance=json.loads((source/"source.json").read_text())
    current=source_record()
    if summary["status"]!="complete" or not verified["verified"]:
        raise ValueError("Only verified completed stages may be imported")
    keys=("target","seed","samples","validation_samples","report_samples","parent_width","width",
          "kind","objective","primary_evaluation","warmup_updates","cap","plateau_windows",
          "plateau_tolerance","search","warmup","recovery")
    if any(old[k]!=cfg[k] for k in keys):raise ValueError("Imported recipe differs")
    original_parent=json.loads((source/"parent-provenance.json").read_text())
    if original_parent!=parentmeta:raise ValueError("Imported parent differs")
    numerical=("run.py","adaptive.py","addons.py","optimizers.py","stable_pairs.py","boosting.py")
    if (provenance["packages"]!=current["packages"] or provenance["zoom_sha256"]!=current["zoom_sha256"]
            or any(provenance["files"][k]!=current["files"][k] for k in numerical)):
        raise ValueError("Imported numerical implementation differs")
    records=summary["stages"]
    if len(records)>cfg["stages"]:raise ValueError("Imported sequence exceeds requested stages")
    files={}
    for record in records:
        folder=source/f"stage-{record['stage']}"
        for path in sorted(folder.rglob("*")):
            if not path.is_file():continue
            relative=path.relative_to(source);destination=root/relative
            destination.parent.mkdir(parents=True,exist_ok=True)
            if not destination.exists():shutil.copy2(path,destination)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if hashlib.sha256(destination.read_bytes()).hexdigest()!=digest:
                raise ValueError("Imported checkpoint changed: "+str(relative))
            files[str(relative)]=digest
    record=dict(source_path=str(source),source=provenance,verification=verified,
                stages=[r["stage"] for r in records],files=files)
    write_json(root/"imported-stages.json",record)
    return record


def export_endpoint(root,parent,stages,cfg,parentmeta,records,count,imported):
    """Freeze the model and compute accounting at a requested stage boundary."""
    folder=root/"endpoints"/f"stages-{count}";folder.mkdir(parents=True,exist_ok=True)
    save_model(folder,parent,stages,cfg)
    endpoint_cfg=configuration(dict(cfg,variant="michaud-tanh" if count==2 else "repeated-tanh",
                                     endpoint_stages=[count]))
    write_json(folder/"config.json",endpoint_cfg)
    for name in ("source.json","parent-provenance.json"):
        shutil.copy2(root/name,folder/name)
    if imported:write_json(folder/"imported-stages.json",imported)
    updates=sum(r["updates"] for r in records)
    seconds=sum(r[phase]["seconds"] for r in records for phase in ("adam","ssbroyden"))
    imported_ids=imported.get("stages",[])
    summary=dict(status="complete",target=cfg["target"],seed=cfg["seed"],total_stages=count,
        component_width=cfg["width"],width=count*cfg["width"],nominal_parameters=3*count*cfg["width"]+1,
        completed_corrections=len(records),retained_corrections=len(stages),
        deployed_width=(merge_tanh(parent,stages).size-1)//3,
        deployed_parameters=int(merge_tanh(parent,stages).size),
        trained_parameters=int(parent.size+len(records)*(3*cfg["width"]+1)),
        selected=metrics(parent,stages,cfg),correction_updates=updates,
        cumulative_updates=parentmeta["total_updates"]+updates,
        cumulative_training_seconds=parentmeta["training_seconds"]+seconds,
        imported_correction_updates=sum(r["updates"] for r in records if r["stage"] in imported_ids),
        fresh_correction_updates=sum(r["updates"] for r in records if r["stage"] not in imported_ids),
        termination="zero_train_residual" if len(records)<count-1 else "stage_schedule_complete",
        stages=records)
    write_json(folder/"summary.json",summary)
    return summary


def trim_history(path, steps):
    if not path.exists():return
    with gzip.open(path,"rt") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    with gzip.open(path,"wt") as stream:
        for row in rows:
            if row["phase_updates"] <= steps:stream.write(json.dumps(row,allow_nan=False)+"\n")


def run_phase(folder, initial, advance, cap, cfg, stage, phase, offset, stopped, wb, chunk):
    folder.mkdir(exist_ok=True)
    bundle = load_tree(folder/"state.npz",initial) if (folder/"state.npz").exists() else initial
    record = json.loads((folder/"progress.json").read_text()) if (folder/"progress.json").exists() else {}
    prior_seconds = record.get("seconds",0.)
    history = folder/"history.jsonl.gz";trim_history(history,int(bundle[0]["steps"]))
    norms = {k:float(jnp.mean(y*y)) for k,(_,y) in grids(cfg).items()}
    begin = time.monotonic()
    while int(bundle[0]["steps"]) < cap and int(bundle[0]["status"]) == 0 and not stopped[0]:
        bundle,trace = advance(bundle,min(chunk,cap-int(bundle[0]["steps"])))
        trace = jax.device_get(trace)
        rows=[]
        for i in np.flatnonzero(trace["accepted"]):
            row={k:float(v[i]) for k,v in trace.items() if k != "accepted"}
            local=int(row.pop("updates"))
            row.update(stage=stage,phase=phase,phase_updates=local,new_updates=offset+local,
                       cumulative_updates=cfg["parent_updates"]+offset+local,
                       train_l2re=np.sqrt(row["train_mse"]/norms["train"]),
                       validation_l2re=np.sqrt(row["validation_mse"]/norms["validation"]),
                       best_validation_l2re=np.sqrt(row["best_validation_mse"]/norms["validation"]))
            if all(np.isfinite(v) for v in row.values() if isinstance(v,(int,float))):rows.append(row)
        append_history(history,rows)
        save_tree(folder/"state.npz",bundle)
        record=dict(updates=int(bundle[0]["steps"]),calls=int(bundle[0]["calls"]),
                    seconds=prior_seconds+time.monotonic()-begin,status=STATUS[int(bundle[0]["status"])],
                    resets=int(bundle[0].get("resets",0)))
        write_json(folder/"progress.json",record)
        if wb:
            for row in rows:
                if row["phase_updates"] % 20 == 0:wb.log(row)
            wb.summary.update(dict(stage=stage,phase=phase,new_updates=offset+record["updates"],
                best_validation_l2re=float(np.sqrt(float(bundle[2]["best_f"])/norms["validation"]))))
    if not (folder/"state.npz").exists():save_tree(folder/"state.npz",bundle)
    if stopped[0]:raise InterruptedError("Saved exact correction state for resume")
    record.update(updates=int(bundle[0]["steps"]),calls=int(bundle[0]["calls"]),
                  seconds=prior_seconds+time.monotonic()-begin,
                  status="update_cap_reached" if int(bundle[0]["steps"]) >= cap else STATUS[int(bundle[0]["status"])],
                  resets=int(bundle[0].get("resets",0)))
    write_json(folder/"progress.json",record)
    return bundle,record


def run(args):
    jax.config.update("jax_enable_x64",True)
    if args.require_gpu and (len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu"):
        raise RuntimeError("Expected exactly one allocated GPU")
    cfg=configuration(json.loads(args.config.read_text()))
    root=args.output;root.mkdir(parents=True,exist_ok=True)
    for name,record in (("config.json",cfg),("source.json",source_record())):
        if (root/name).exists() and json.loads((root/name).read_text()) != record:
            raise ValueError("Changed configuration/source; use a new pilot")
        write_json(root/name,record)
    parent,parentmeta=import_parent(root,cfg)
    imported=import_stages(root,cfg,parentmeta)
    cfg=dict(cfg,parent_updates=parentmeta["total_updates"])
    stopped=[False]
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):
        signal.signal(sig,lambda *_:stopped.__setitem__(0,True))
    wb=None
    if args.wandb_mode != "disabled":
        import wandb
        idpath=root/"wandb-id.txt"
        runid=idpath.read_text().strip() if idpath.exists() else uuid4().hex[:12]
        idpath.write_text(runid+"\n")
        name=cfg.get("run_name",f"{cfg['target']}-s{cfg['seed']}-{cfg['variant']}")
        if "component_width" in cfg:name+=f"-cw{cfg['component_width']}"
        wb=wandb.init(entity="hazy-research",project="precision-mlps-baselines",id=runid,resume="allow",
            config=cfg,group=cfg["campaign"],name=name,
            dir=str(root),job_type=cfg.get("job_type","boosting-pilot"),settings=wandb.Settings(x_file_stream_transmit_interval=30.))
        axis=cfg.get("step_metric","cumulative_updates")
        wb.define_metric(axis);wb.define_metric("*",step_metric=axis,step_sync=False)
    stages=[];records=[];updates=0
    baseline=metrics(parent,stages,cfg)
    write_json(root/"baseline.json",baseline)
    try:
        for stage in range(1,cfg["stages"]+1):
            folder=root/f"stage-{stage}";folder.mkdir(exist_ok=True)
            x,y=grids(cfg)["train"]
            residual_path=folder/"training-residual.npz"
            if residual_path.exists():
                with np.load(residual_path) as saved:
                    scale=float(saved["scale"]);normalized=saved["normalized"]
            else:
                previous=jax.jit(lambda:ensemble(parent,stages,cfg["kind"],x,**model_shape(cfg)))()
                scale,normalized=normalize_residual(y-previous)
                if cfg.get("save_training_residual"):
                    with (folder/"training-residual.tmp").open("wb") as stream:
                        np.savez(stream,scale=np.asarray(scale),normalized=np.asarray(normalized))
                    (folder/"training-residual.tmp").replace(residual_path)
            if scale == 0:break
            p,fixed,initmeta=initialize(cfg["kind"],cfg["width"],normalized,x,cfg["seed"],stage,
                                      hidden_width=cfg.get("hidden_width"))
            if cfg.get("spectral_diagnostics"):initmeta.update(spectral_diagnostics(normalized))
            scale=jnp.asarray(scale);normalized=jnp.asarray(normalized)
            initrecord=dict(initmeta,scale=float(scale),
                previous_model_hash=digest_arrays(parent,*[s["parameters"] for s in stages]),
                residual_hash=digest_arrays(normalized))
            if stage in imported.get("stages",[]) or (residual_path.exists() and (folder/"initialization.json").exists()):
                if json.loads((folder/"initialization.json").read_text())!=initrecord:
                    raise ValueError("Imported residual, scale, or initialization differs")
            else:write_json(folder/"initialization.json",initrecord)
            if (folder/"summary.json").exists():
                result=json.loads((folder/"summary.json").read_text())
                with np.load(folder/"best-validation.npz") as saved:selected=jnp.asarray(saved["parameters"])
            else:
                initial,advance=phase_components(parent,stages,cfg,p,fixed,scale,normalized,"adam")
                adam,adammeta=run_phase(folder/"adam",initial,advance,cfg["warmup_updates"],cfg,stage,"adam",updates,stopped,wb,args.chunk)
                handoff=adam[0]["best_x"]
                initial,advance=phase_components(parent,stages,cfg,handoff,fixed,scale,normalized,"ssbroyden",adam[2],adammeta["updates"])
                ssb,ssbmeta=run_phase(folder/"ssbroyden",initial,advance,cfg["cap"],cfg,stage,"ssbroyden",
                                    updates+adammeta["updates"],stopped,wb,args.chunk)
                selected=ssb[2]["best_x"]
                kept=int(ssb[2]["best_kind"]) != -1
                candidate=[*stages,dict(parameters=selected,scale=scale,fixed=fixed)] if kept else stages
                selected_metrics=metrics(parent,candidate,cfg)
                prior_metrics=records[-1]["selected"] if records else baseline
                # The exported graph is the final arbiter at the rounding floor.
                if selected_metrics["primary/validation_mse"] >= prior_metrics["primary/validation_mse"]:
                    kept=False;selected_metrics=prior_metrics
                result=dict(stage=stage,kept=kept,scale=float(scale),adam=adammeta,ssbroyden=ssbmeta,
                    updates=adammeta["updates"]+ssbmeta["updates"],
                    selected_origin_step=int(ssb[2]["best_step"]),selected=selected_metrics)
                np.savez(folder/"best-validation.npz",parameters=np.asarray(selected),scale=np.asarray(scale))
                write_json(folder/"summary.json",result)
            if result["kept"]:stages.append(dict(parameters=selected,scale=scale,fixed=fixed))
            updates+=result["updates"];records.append(result)
            save_model(root,parent,stages,cfg)
            if stage+1 in cfg.get("endpoint_stages",[]):
                export_endpoint(root,parent,stages,cfg,parentmeta,records,stage+1,imported)
            print(json.dumps(result),flush=True)
            if wb:
                wb.summary.update(dict(completed_stages=stage,selected=result["selected"]))
                wb.log(dict(stage=stage,new_updates=updates,cumulative_updates=parentmeta["total_updates"]+updates,
                            stage_best_validation_l2re=result["selected"]["primary/validation_l2re"]))
        save_model(root,parent,stages,cfg)
        for count in cfg.get("endpoint_stages",[]):
            if count>len(records)+1:
                export_endpoint(root,parent,stages,cfg,parentmeta,records,count,imported)
        summary=dict(status="complete",variant=cfg["variant"],target=cfg["target"],seed=cfg["seed"],
            completed_stages=len(records),retained_stages=len(stages),new_updates=updates,
            cumulative_updates=parentmeta["total_updates"]+updates,parent_training_seconds=parentmeta["training_seconds"],
            new_training_seconds=sum(r[phase]["seconds"] for r in records for phase in ("adam","ssbroyden")),
            baseline=baseline,selected=metrics(parent,stages,cfg),stages=records,
            trained_parameters=int(parent.size+len(records)*parameter_count(cfg["kind"],cfg["width"],cfg.get("hidden_width"))),
            deployed_parameters=int(merge_tanh(parent,stages).size if cfg["kind"]=="tanh" else parent.size+sum(s["parameters"].size for s in stages)),
            fixed_amplitudes=sum(int(s["fixed"]["amplitudes"].size) for s in stages),fixed_residual_scales=len(stages))
        summary["deployed_scalars"]=summary["deployed_parameters"]+(0 if cfg["kind"]=="tanh" else summary["fixed_amplitudes"]+len(stages))
        units=cfg["width"] if cfg["kind"]=="tanh" else cfg["width"]+cfg.get("hidden_width",cfg["width"])
        summary.update(trained_hidden_units=cfg["parent_width"]+len(records)*units,
            deployed_hidden_units=cfg["parent_width"]+len(stages)*units,
            termination="zero_train_residual" if len(records)<cfg["stages"] else "stage_schedule_complete")
        summary["cumulative_training_seconds"]=parentmeta["training_seconds"]+summary["new_training_seconds"]
        if "component_width" in cfg:
            summary.update(component_width=cfg["component_width"],endpoint_stages=cfg["endpoint_stages"],
                imported_corrections=len(imported.get("stages",[])))
        write_json(root/"summary.json",summary)
        if digest_arrays(parent) != parentmeta["parameters_sha256"]:raise ValueError("Frozen parent was modified")
        if wb:
            wb.summary.update(summary)
            model=wandb.Artifact("boost-model-"+wb.id,type="model",metadata=dict(variant=cfg["variant"],selection="complete-model validation"))
            for name in ("best-validation.npz","config.json","source.json","summary.json","parent-provenance.json","baseline.json"):
                model.add_file(str(root/name))
            model=wb.log_artifact(model,aliases=["best-validation"])
            endpoints={}
            for count in cfg.get("endpoint_stages",[]):
                folder=root/"endpoints"/f"stages-{count}"
                endpoint=wandb.Artifact(f"boost-model-{wb.id}-stages{count}",type="model")
                for path in sorted(folder.iterdir()):endpoint.add_file(str(path))
                endpoints[str(count)]=wb.log_artifact(endpoint,aliases=["best-validation"])
            state=wandb.Artifact("boost-state-"+wb.id,type="checkpoint")
            for path in sorted(root.rglob("*")):
                if path.parent==root and path.name in ("artifacts.json","verification.json","execution.json"):
                    continue  # Publication/replay records change after each upload.
                if path.is_file() and "wandb" not in path.relative_to(root).parts and path.suffix in (".npz",".json",".gz"):
                    state.add_file(str(path),name=str(path.relative_to(root)))
            state=wb.log_artifact(state,aliases=["last-valid"])
            model.wait();state.wait()
            ids=dict(model=model.qualified_name,state=state.qualified_name)
            if endpoints:
                for endpoint in endpoints.values():endpoint.wait()
                ids["endpoints"]={k:a.qualified_name for k,a in endpoints.items()}
            write_json(root/"artifacts.json",ids)
        return summary
    finally:
        if wb:wb.finish()


def verify(root,download=True):
    jax.config.update("jax_enable_x64",True)
    if download and (len(jax.devices())!=1 or jax.devices()[0].platform!="gpu"):
        raise RuntimeError("Artifact replay requires the allocated GPU")
    with tempfile.TemporaryDirectory() as tmp:
        model=state=root
        ids={}
        if download:
            import wandb
            ids=json.loads((root/"artifacts.json").read_text());api=wandb.Api()
            model=Path(api.artifact(ids["model"]).download(root=str(Path(tmp)/"model")))
            state=Path(api.artifact(ids["state"]).download(root=str(Path(tmp)/"state")))
            for folder in (model,state):
                for path in folder.rglob("*"):
                    if path.is_file() and path.read_bytes() != (root/path.relative_to(folder)).read_bytes():
                        raise ValueError("Artifact bytes differ: "+str(path))
        cfg=json.loads((model/"config.json").read_text())
        if json.loads((model/"source.json").read_text()) != source_record():raise ValueError("Changed verification source")
        parent,stages=load_model(model)
        provenance=json.loads((model/"parent-provenance.json").read_text())
        if digest_arrays(parent)!=provenance["parameters_sha256"]:raise ValueError("Changed parent")
        actual=metrics(parent,stages,cfg)
        summary=json.loads((model/"summary.json").read_text())
        for key,value in actual.items():
            np.testing.assert_allclose(value,summary["selected"][key],rtol=1e-8,
                                       atol=0. if key.startswith("primary/") else 128*np.finfo(float).eps)
        # Reconstruct every phase and compare one resumed transition from the
        # downloaded state with its local counterpart (including optimizer H).
        imported=state/"imported-stages.json"
        if imported.exists():
            for name,digest in json.loads(imported.read_text())["files"].items():
                if hashlib.sha256((state/name).read_bytes()).hexdigest()!=digest:
                    raise ValueError("Imported-stage bytes changed")
        prior=[];prefixes={};cfg=dict(cfg,parent_updates=provenance["total_updates"])
        for record in summary["stages"]:
            stage=record["stage"];folder=state/f"stage-{stage}";x,y=grids(cfg)["train"]
            if (folder/"training-residual.npz").exists():
                with np.load(folder/"training-residual.npz") as saved:
                    scale=float(saved["scale"]);normalized=saved["normalized"]
                init=json.loads((folder/"initialization.json").read_text())
                if (digest_arrays(normalized)!=init["residual_hash"] or scale!=init["scale"]
                        or digest_arrays(parent,*[s["parameters"] for s in prior])!=init["previous_model_hash"]):
                    raise ValueError("Saved training residual or preceding model changed")
            else:
                scale,normalized=normalize_residual(y-jax.jit(lambda:ensemble(parent,prior,cfg["kind"],x,**model_shape(cfg)))())
            p,fixed,_=initialize(cfg["kind"],cfg["width"],normalized,x,cfg["seed"],stage,
                                 hidden_width=cfg.get("hidden_width"))
            previous=None
            for phase in ("adam","ssbroyden"):
                template,advance=phase_components(parent,prior,cfg,p,fixed,jnp.asarray(scale),jnp.asarray(normalized),phase,previous,record["adam"]["updates"])
                restored=load_tree(folder/phase/"state.npz",template)
                local=load_tree(root/f"stage-{stage}"/phase/"state.npz",template)
                for a,b in zip(jax.tree.leaves(advance(restored,1)),jax.tree.leaves(advance(local,1))):
                    np.testing.assert_array_equal(a,b)
                p=restored[0]["best_x"];previous=restored[2]
                cap=cfg["warmup_updates"] if phase=="adam" else cfg["cap"]
                if int(restored[0]["steps"])>cap or int(restored[0]["steps"])!=record[phase]["updates"]:
                    raise ValueError("Stage budget accounting differs")
            if record["kept"]:
                with np.load(folder/"best-validation.npz") as saved:p=jnp.asarray(saved["parameters"])
                prior.append(dict(parameters=p,scale=jnp.asarray(scale),fixed=fixed))
            prefixes[stage+1]=list(prior)
        result=dict(verified=True,selected=actual,model_parameters_sha256=digest_arrays(parent,*[s["parameters"] for s in stages]),**ids)
        endpoints={}
        for count in cfg.get("endpoint_stages",[]):
            local=root/"endpoints"/f"stages-{count}";folder=local
            if download:
                folder=Path(api.artifact(ids["endpoints"][str(count)]).download(root=str(Path(tmp)/f"endpoint-{count}")))
                for path in folder.iterdir():
                    if path.read_bytes()!=(local/path.name).read_bytes():raise ValueError("Endpoint artifact bytes differ")
            ep,es=load_model(folder)
            expected=prefixes.get(count,prior)
            np.testing.assert_array_equal(ep,parent)
            np.testing.assert_array_equal(merge_tanh(ep,es),merge_tanh(parent,expected))
            endpoint_summary=json.loads((folder/"summary.json").read_text())
            if (endpoint_summary["width"]!=count*cfg["width"] or endpoint_summary["total_stages"]!=count
                    or endpoint_summary["deployed_parameters"]!=merge_tanh(ep,es).size):
                raise ValueError("Endpoint capacity differs")
            replay=metrics(ep,es,cfg)
            for key,value in replay.items():
                np.testing.assert_allclose(value,endpoint_summary["selected"][key],rtol=1e-8,
                    atol=0. if key.startswith("primary/") else 128*np.finfo(float).eps)
            endpoints[str(count)]=dict(verified=True,selected=replay,
                model=ids.get("endpoints",{}).get(str(count)),parameters_sha256=digest_arrays(merge_tanh(ep,es)))
        if endpoints:result["endpoint_verification"]=endpoints
        write_json(root/"verification.json",result)
        return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path);parser.add_argument("--output",type=Path)
    parser.add_argument("--chunk",type=int,default=256)
    parser.add_argument("--wandb-mode",choices=("online","disabled"),default="online")
    parser.add_argument("--require-gpu",action="store_true");parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    if args.verify:print(json.dumps(verify(args.verify)),flush=True)
    else:run(args)
