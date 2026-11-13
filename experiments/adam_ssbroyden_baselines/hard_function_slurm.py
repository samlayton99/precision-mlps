"""Three bounded Together workers, with production preflight and final evaluation."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import jax

from .hard_function_results import complete
from .hard_function_study import (PARENT_WIDTHS, PREFLIGHT, SEEDS, TARGETS,
    prepare, read, require_gpu)
from .run import source_record, write_json

CODE=Path(__file__).resolve().parents[2]
WORKER_SECONDS=27900
REPORT_SECONDS=2700
MAX_GPU_SECONDS=86400


def submit(root,jobs,action,seed=None):
    key=str(seed) if action=="worker" else "report"
    if key in jobs["allocations"]:raise ValueError("Allocation already submitted")
    if action=="worker" and seed not in SEEDS:raise ValueError("Unexpected worker")
    seconds=WORKER_SECONDS if action=="worker" else REPORT_SECONDS
    if sum(r["limit_seconds"] for r in jobs["allocations"].values())+seconds>MAX_GPU_SECONDS:
        raise ValueError("Submission exceeds the 24 GPU-hour cap")
    options=jobs["options"]
    command=["sbatch","--parsable",f"--partition={options['partition']}","--nodes=1","--ntasks=1",
        "--cpus-per-task=2","--mem=16G","--gres=gpu:1",f"--time={seconds//60}","--signal=USR1@120",
        f"--export=ALL,PRECISION_BASE={options['base']},HARD_CODE={CODE}",
        f"--job-name=hard-functions-{key}",f"--output={root}/logs/{key}-%j.out",f"--error={root}/logs/{key}-%j.err"]
    for name in ("account","qos"):
        if options.get(name):command.append(f"--{name}={options[name]}")
    if action=="finish":
        dependencies=":".join(str(r["job_id"]) for k,r in jobs["allocations"].items() if k!="report")
        command.append("--dependency=afterany:"+dependencies)
    command.extend([str(Path(__file__).with_name("hard_function_job.sh")),action,str(root)])
    if seed is not None:command.append(str(seed))
    job_id=subprocess.check_output(command,text=True).strip()
    if not job_id.isdigit():raise RuntimeError("Unexpected sbatch response: "+job_id)
    jobs["allocations"][key]=dict(job_id=int(job_id),limit_seconds=seconds,submitted_at=time.time())
    write_json(root/"jobs.json",jobs)
    return int(job_id)


def launch(root,partition,account,qos,base):
    if (root/"jobs.json").exists():raise ValueError("Campaign already submitted; inspect its jobs")
    protocol=prepare(root)
    if protocol["source"]["diff"]:raise ValueError("Commit the numerical source before launching")
    jobs=dict(options=dict(partition=partition,account=account,qos=qos,base=str(base)),
              allocations={},source_revision=protocol["source"]["commit"],maximum_gpu_seconds=MAX_GPU_SECONDS)
    write_json(root/"jobs.json",jobs)
    return submit(root,jobs,"worker",20)


def after_preflight(root):
    if not read(root/"preflight.json")["verified"]:raise ValueError("Preflight is not verified")
    jobs=read(root/"jobs.json")
    for seed in (21,22):
        if str(seed) not in jobs["allocations"]:submit(root,jobs,"worker",seed)
    if "report" not in jobs["allocations"]:submit(root,jobs,"finish")


class BudgetStop(Exception):
    pass


def worker(root,seed):
    require_gpu()
    if seed not in SEEDS:raise ValueError("Unknown seed")
    if (root/"training-closed.json").exists():raise ValueError("Reporting has already closed training")
    protocol=read(root/"protocol.json")
    if protocol["source"]!=source_record():raise ValueError("Worker source differs")
    statefile=root/f"worker-{seed}.json"
    if statefile.exists():raise ValueError("Worker invocation already recorded; account for consumed budget before retrying")
    begin=time.monotonic();deadline=begin+WORKER_SECONDS-180
    state=dict(seed=seed,job_id=os.environ.get("SLURM_JOB_ID"),status="running",started_at=time.time(),
        device=jax.devices()[0].device_kind,verified_parents=[],verified_sequences=[],events=[])
    write_json(statefile,state);stopped=[False];child=[None]
    def stop(*_):
        stopped[0]=True
        if child[0] is not None and child[0].poll() is None:child[0].terminate()
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)

    def execute(module,arguments,label,folder):
        if stopped[0] or time.monotonic()>=deadline:raise BudgetStop("Worker allocation exhausted")
        folder.mkdir(parents=True,exist_ok=True)
        state.update(current=label,elapsed_seconds=time.monotonic()-begin);write_json(statefile,state)
        tick=time.monotonic()
        with (folder/(label.split(":")[-1]+".log")).open("w") as log:
            child[0]=subprocess.Popen([sys.executable,"-m","experiments.adam_ssbroyden_baselines."+module,*arguments],
                stdout=log,stderr=subprocess.STDOUT)
            while child[0].poll() is None:
                if stopped[0] or time.monotonic()>=deadline:
                    child[0].terminate()
                    try:child[0].wait(timeout=60)
                    except subprocess.TimeoutExpired:child[0].kill();child[0].wait()
                    raise BudgetStop("Saved available state before worker deadline")
                time.sleep(2)
        code=child[0].returncode;child[0]=None
        state["events"].append(dict(task=label,seconds=time.monotonic()-tick,exit_code=code))
        write_json(statefile,state)
        if stopped[0]:raise BudgetStop("Worker signalled to stop")
        if code:raise RuntimeError(f"{label} failed with exit {code}; see {folder}")

    parents={(t["spec"]["target"],t["spec"]["width"]):t for t in protocol["parents"] if t["spec"]["seed"]==seed}
    sequences={(t["spec"]["target"],t["spec"]["width"]):t for t in protocol["sequences"] if t["spec"]["seed"]==seed}
    def pair(name,width):
        for kind,tasks,module in (("parents",parents,"campaign_run"),("sequences",sequences,"boosting_run")):
            task=tasks.get((name,width))
            if task is None:continue
            if not complete(task,protocol["source"]):
                folder=Path(task["output"])
                args=["--config",task["config"],"--output",task["output"],"--require-gpu"]
                if kind=="parents":args.extend(["--warmup-cache",str(root/"warmups"),"--deadline","inf"])
                execute(module,args,task["name"]+":train",folder)
                execute(module,["--verify",task["output"]],task["name"]+":verify",folder)
                if not complete(task,protocol["source"]):raise RuntimeError("Case did not verify: "+task["name"])
            if task["name"] not in state["verified_"+kind]:state["verified_"+kind].append(task["name"])
            state["elapsed_seconds"]=time.monotonic()-begin;write_json(statefile,state)
            print("Verified "+task["name"],flush=True)
    try:
        if seed==20:
            for name,width in PREFLIGHT:pair(name,width)
            execute("hard_function_study",["--root",str(root),"--action","reference"],"construction:train",root/"construction")
            execute("hard_function_study",["--root",str(root),"--action","verify-reference"],"construction:verify",root/"construction")
            write_json(root/"preflight.json",dict(verified=True,source=source_record(),
                verified_parents=state["verified_parents"],verified_sequences=state["verified_sequences"],
                seconds=time.monotonic()-begin,events=state["events"],accuracy_gate=None))
            after_preflight(root)
        for width,name in product_order():pair(name,width)
        state["status"]="complete"
    except BudgetStop as exc:
        state.update(status="resource_interrupted",error=str(exc))
    except Exception as exc:
        state.update(status="failed",error=str(exc))
    finally:
        stop();state.update(elapsed_seconds=time.monotonic()-begin,ended_at=time.time());write_json(statefile,state)
        if seed==20:
            jobs=read(root/"jobs.json")
            if "report" not in jobs["allocations"]:submit(root,jobs,"finish")
    if state["status"]=="failed":raise RuntimeError(state["error"])
    return state


def product_order():
    return [(width,name) for width in PARENT_WIDTHS for name in TARGETS]


def finish(root):
    jobs=read(root/"jobs.json")
    if str(jobs["allocations"]["report"]["job_id"])!=os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Final evaluation must run in its dependency-controlled allocation")
    # Slurm's afterany dependency establishes that every submitted worker is terminal,
    # including a node failure that could not write a terminal local status.
    workers={str(seed):read(root/f"worker-{seed}.json") for seed in SEEDS if (root/f"worker-{seed}.json").exists()}
    accounting=subprocess.check_output(["sacct","-P","-j",",".join(str(r["job_id"]) for r in jobs["allocations"].values()),
        "--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES"],text=True)
    write_json(root/"training-closed.json",dict(time=time.time(),workers=workers,sacct=accounting,
        reason="All submitted workers terminal; no automatic training retries",source=source_record()))
    from .hard_function_results import finish as report
    return report(root)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--action",choices=("launch","worker","finish","status"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--partition")
    p.add_argument("--account");p.add_argument("--qos")
    p.add_argument("--base",type=Path,default=Path.home()/"precision-baselines-ssbroyden")
    args=p.parse_args();root=args.root.resolve()
    if args.action=="launch":
        if not args.partition:p.error("Supply the verified live Slurm partition")
        print(launch(root,args.partition,args.account,args.qos,args.base),flush=True)
    elif args.action=="worker":worker(root,args.seed)
    elif args.action=="finish":print(finish(root),flush=True)
    else:
        from .hard_function_results import collect
        print(collect(root)[1],flush=True)
        for path in sorted(root.glob("worker-*.json")):
            row=read(path);print({k:v for k,v in row.items() if k!="events"},flush=True)
