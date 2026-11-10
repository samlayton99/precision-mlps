"""Concrete manifests for the bounded optimizer campaign; one array task per case."""
import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

from .campaign_run import configuration
from .run import write_json

TARGETS=("sine","sine_mixture","runge")
WIDTHS=(64,128,256,512,1024)


def first_screen():
    recipes=[]
    for warmup,evaluation in product((0,2000,10000),("standard","stable")):
        recipes.append(dict(method="ssbroyden",label=f"ssb-{evaluation}-a{warmup}",
                            warmup_updates=warmup,evaluation=evaluation))
    for history in (20,100,300):
        recipes.append(dict(method="lbfgs",label=f"lbfgs-m{history}",lbfgs=dict(history_size=history)))
    for method in ("adam","muon","soap"):
        rates=(1e-3,3e-3,1e-2,3e-2,1e-1) if method == "muon" else (1e-4,3e-4,1e-3,3e-3,1e-2)
        for rate in rates:
            recipes.append(dict(method=method,label=f"{method}-lr{rate:g}",adaptive=dict(learning_rate=rate)))
    # Interleave methods within each target/width so early coverage is informative.
    return [dict(recipe,target=target,width=width,seed=0)
            for target,width in product(TARGETS,(128,512)) for recipe in recipes]


def confirmation(recipes,samples=None):
    if set(recipes) != {"adam","muon","soap","lbfgs","ssbroyden"}:
        raise ValueError("Confirmation requires five frozen recipes")
    samples=samples or {}
    return [dict(recipes[method],method=method,target=target,width=width,seed=seed,
                 stage="confirmation",samples=samples.get(target,4096))
            for seed in (2,3,4) for target,width,method in product(TARGETS,WIDTHS,recipes)]


def manifest(specs,root,name,rung=None):
    root.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for spec in specs:
        cfg=configuration(spec)
        case=f"{cfg['target']}-w{cfg['width']}-s{cfg['seed']}-{cfg['label']}-n{cfg['samples']}"
        config=root/"configs"/(case+".json");config.parent.mkdir(exist_ok=True)
        if config.exists() and json.loads(config.read_text()) != cfg:raise ValueError("Configuration name collision: "+case)
        write_json(config,cfg)
        tasks.append(dict(config=str(config.resolve()),output=str((root/cfg["stage"]/case).resolve()),
                          rung=rung or (10000 if cfg["method"] in ("adam","muon") else 3000)))
    path=root/(name+".json")
    if path.exists():raise FileExistsError(path)
    write_json(path,dict(name=name,tasks=tasks))
    return path


def execute(path,index,deadline):
    data=json.loads(path.read_text());task=data["tasks"][index]
    root=path.parent
    if time.time() >= deadline:
        print(json.dumps(dict(index=index,status="unstarted_deadline")),flush=True)
        return
    output=Path(task["output"])
    command=[sys.executable,"-m","experiments.adam_ssbroyden_baselines.campaign_run",
        "--config",task["config"],"--output",str(output),"--rung",str(task["rung"]),
        "--warmup-cache",str(root/"warmups"),"--deadline",str(deadline),"--require-gpu"]
    started=time.time();tick=time.monotonic()
    result=subprocess.run(command)
    run_seconds=time.monotonic()-tick
    verification=None
    if result.returncode == 0:
        verification=subprocess.run([sys.executable,"-m","experiments.adam_ssbroyden_baselines.campaign_run",
                                     "--verify",str(output)])
    output.mkdir(parents=True,exist_ok=True)
    record=output/"execution.json"
    previous=json.loads(record.read_text()) if record.exists() else []
    write_json(record,previous+[dict(started_unix=started,rung=task["rung"],run_seconds=run_seconds,
        total_seconds=time.monotonic()-tick,run_exit_code=result.returncode,
        verification_exit_code=None if verification is None else verification.returncode)])
    if result.returncode:raise SystemExit(result.returncode)
    if verification.returncode:raise SystemExit(verification.returncode)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path);p.add_argument("--screen",action="store_true")
    p.add_argument("--specs",type=Path);p.add_argument("--name",default="screen-01")
    p.add_argument("--rung",type=int);p.add_argument("--execute",type=Path);p.add_argument("--index",type=int)
    p.add_argument("--deadline",type=float,default=1794342854.)
    args=p.parse_args()
    if args.execute:execute(args.execute,args.index,args.deadline)
    else:
        specs=first_screen() if args.screen else json.loads(args.specs.read_text())
        print(manifest(specs,args.root,args.name,args.rung))
