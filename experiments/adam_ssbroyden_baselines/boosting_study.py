"""The fixed 45-ensemble pilot and its three-GPU Slurm handoffs."""
import argparse
from collections import Counter
import fcntl
import hashlib
from itertools import product
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from .boosting import VARIANTS
from .boosting_run import configuration
from .run import source_record, write_json

CODE=Path(__file__).resolve().parents[2]
TARGETS=("sine","sine_mixture","runge")
SEEDS=(20,21,22)


def read(path):
    return json.loads(path.read_text())


def manifest(root,parent_root):
    tasks=[]
    for variant,target,seed in product(VARIANTS,TARGETS,SEEDS):
        width=VARIANTS[variant]["parent_width"]
        name=f"{target}-s{seed}-{variant}"
        cfg=configuration(dict(variant=variant,target=target,seed=seed,campaign=root.name,
            parent=str(parent_root/"confirmation"/f"{target}-w{width}-s{seed}-ssbroyden-final-n4096")))
        tasks.append(dict(name=name,config=str(root/"configs"/(name+".json")),
                          output=str(root/"cases"/name),spec=cfg,
                          preflight=target=="sine_mixture" and seed==20))
    return sorted(tasks,key=lambda t:not t["preflight"])


def prepare(root,parent_root):
    root.mkdir(parents=True,exist_ok=True)
    for name in ("configs","logs","cases"):(root/name).mkdir(exist_ok=True)
    tasks=manifest(root,parent_root)
    protocol=dict(campaign=root.name,source=source_record(),tasks=tasks,parent_root=str(parent_root),
        ensembles=45,maximum_new_corrections=117,maximum_concurrent_gpus=3,
        training_samples=4096,validation_samples=8192,report_samples=8192,
        report_grid_status="Exploratory reuse of the previously inspected quarter-cell grid",
        interpretation="Paper-inspired adaptations to regression and SSBroyden; not exact reproductions",
        compute_comparison="Additional budgets per correction; not an equal-update comparison",
        preflight="Five pilot cases; verify implementation and downloaded artifacts, with no accuracy gate")
    if (root/"protocol.json").exists():
        if read(root/"protocol.json")!=protocol:raise ValueError("Changed frozen pilot")
        return
    references=dict(construction=[],monolithic=[])
    construction=parent_root/"construction"
    if not read(construction/"verification.json")["verified"]:raise ValueError("Unverified construction")
    references["construction"]=[r for r in read(construction/"selected.json") if r["width"]==512]
    if len(references["construction"])!=3:raise ValueError("Missing width-512 construction references")
    for target,seed in product(TARGETS,SEEDS):
        path=parent_root/"confirmation"/f"{target}-w512-s{seed}-ssbroyden-final-n4096"
        if not read(path/"verification.json")["verified"]:raise ValueError("Unverified monolithic control")
        summary=read(path/"summary.json")
        references["monolithic"].append(dict(target=target,seed=seed,path=str(path),
            summary=summary,artifacts=read(path/"artifacts.json"),
            checkpoint_sha256=hashlib.sha256((path/"best-validation.npz").read_bytes()).hexdigest()))
    for task in tasks:
        if not read(Path(task["spec"]["parent"])/"verification.json")["verified"]:
            raise ValueError("Unverified frozen parent")
        write_json(Path(task["config"]),task["spec"])
    write_json(root/"references.json",references)
    write_json(root/"protocol.json",protocol)


def complete(task):
    root=Path(task["output"])
    paths=[root/name for name in ("summary.json","verification.json","artifacts.json")]
    if not all(p.exists() for p in paths):return False
    summary,verified,artifacts=map(read,paths)
    if not (summary["status"]=="complete" and verified["verified"] and all(
            verified.get(k)==artifacts[k] for k in ("model","state"))):return False
    for count in task["spec"].get("endpoint_stages",[]):
        endpoint=verified.get("endpoint_verification",{}).get(str(count),{})
        if (not endpoint.get("verified") or not endpoint.get("model")
                or endpoint["model"]!=artifacts.get("endpoints",{}).get(str(count))):return False
    return True


def tasks_for(root,phase):
    tasks=read(root/"protocol.json")["tasks"]
    return [t for t in tasks if t["preflight"] == (phase=="preflight")]


def status(root):
    tasks=read(root/"protocol.json")["tasks"]
    states=[]
    for task in tasks:
        path=Path(task["output"])
        states.append("verified" if complete(task) else "awaiting_verification" if (path/"summary.json").exists()
                      else "started" if (path/"config.json").exists() else "not_started")
    result=dict(expected=len(tasks),verified=states.count("verified"),states=dict(Counter(states)))
    if tasks and "component_width" in tasks[0]["spec"]:
        result.update(expected_endpoints=sum(len(t["spec"]["endpoint_stages"]) for t in tasks),
            verified_endpoints=sum(len(t["spec"]["endpoint_stages"]) for t,s in zip(tasks,states) if s=="verified"))
    return result


def worker(root,phase,attempt,index):
    task=read(root/f"{phase}-attempt{attempt}.json")["tasks"][index]
    if complete(task):return
    child=[None]
    def stop(sig,_):
        if child[0] is not None:child[0].send_signal(sig)
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    begin=time.monotonic();start=time.time()
    parent_done=trained=begin;training=verification=None
    path=Path(task["output"])/"execution.json";path.parent.mkdir(parents=True,exist_ok=True)
    try:
        if task.get("new_parent"):
            parent=Path(task["spec"]["parent"])
            if not (parent/"verification.json").exists():
                parent_command=[sys.executable,"-m","experiments.adam_ssbroyden_baselines.campaign_run"]
                child[0]=subprocess.Popen(parent_command+["--config",task["parent_config"],"--output",str(parent),
                    "--warmup-cache",str(root/"warmups"),"--deadline","inf","--require-gpu"])
                if child[0].wait():raise SystemExit(1)
                child[0]=subprocess.Popen(parent_command+["--verify",str(parent)])
                if child[0].wait():raise SystemExit(1)
            if not read(parent/"verification.json")["verified"]:raise ValueError("Unverified new parent")
        parent_done=time.monotonic()
        command=[sys.executable,"-m","experiments.adam_ssbroyden_baselines.boosting_run"]
        child[0]=subprocess.Popen(command+["--config",task["config"],"--output",task["output"],"--require-gpu"])
        training=child[0].wait();trained=time.monotonic()
        if training:raise SystemExit(1)
        child[0]=subprocess.Popen(command+["--verify",task["output"]])
        verification=child[0].wait()
        if verification or not complete(task):raise SystemExit(1)
    finally:
        records=read(path) if path.exists() else []
        records.append(dict(started_unix=start,run_exit_code=training,verification_exit_code=verification,
            parent_seconds=parent_done-begin,run_seconds=max(0.,trained-parent_done),total_seconds=time.monotonic()-begin))
        write_json(path,records)


def submit(root,jobs,phase,attempt=0):
    key=f"{phase}:{attempt}"
    if key in jobs["submitted"]:raise ValueError("Already submitted")
    tasks=[t for t in tasks_for(root,phase) if not complete(t)]
    if not tasks:return False
    write_json(root/f"{phase}-attempt{attempt}.json",dict(tasks=tasks))
    base=root.parents[1]
    common=["sbatch","--parsable","--partition=priority","--account=root","--qos=normal", "--nodes=1",
            "--ntasks=1","--cpus-per-task=2",f"--export=ALL,PRECISION_BASE={base},BOOST_CODE={CODE}"]
    script=str(Path(__file__).with_name("boosting_job.sh"))
    job=subprocess.check_output(common+["--gres=gpu:1","--mem=16G","--time=02:00:00","--signal=USR1@120",
        f"--array=0-{len(tasks)-1}%3","--job-name=boost-"+phase,
        "--output="+str(root/f"logs/{phase}-a{attempt}-%A_%a.out"),
        "--error="+str(root/f"logs/{phase}-a{attempt}-%A_%a.err"),script,"worker",str(root),phase,str(attempt)],text=True).strip()
    if not job.isdigit():raise ValueError(job)
    controller=subprocess.check_output(common+["--mem=8G","--time=01:00:00","--dependency=afterany:"+job,
        "--job-name=boost-next-"+phase,"--output="+str(root/"logs/next-%j.out"),
        "--error="+str(root/"logs/next-%j.err"),script,"advance",str(root),phase,str(attempt)],text=True).strip()
    if not controller.isdigit():raise ValueError(controller)
    jobs["submitted"][key]=dict(array=int(job),controller=int(controller),cases=len(tasks),submitted_unix=time.time())
    jobs.update(phase=phase,status="running");write_json(root/"jobs.json",jobs)
    return True


def advance(root,parent_root=None,phase=None,attempt=0,pilot_root=None):
    width_mode=pilot_root is not None or ((root/"protocol.json").exists()
        and read(root/"protocol.json").get("mode")=="width-sweep")
    if width_mode:
        from .boosting_width_results import publish
    else:
        from .boosting_results import publish
    root.mkdir(parents=True,exist_ok=True)
    with (root/"pipeline.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=root/"jobs.json"
        jobs=read(path) if path.exists() else dict(submitted={},status="preflight")
        if phase is None:
            if jobs["submitted"]:raise ValueError("Pilot is already running")
            if width_mode:
                from .boosting_width_study import prepare as prepare_widths
                prepare_widths(root,parent_root,pilot_root)
            else:prepare(root,parent_root)
            publish(root,final=False)
            submit(root,jobs,"preflight")
            return
        key=f"{phase}:{attempt}"
        if jobs["submitted"][key].get("handled"):return
        pending=[t for t in tasks_for(root,phase) if not complete(t)]
        jobs["submitted"][key]["handled"]=True
        if pending:
            if attempt>=2:
                jobs.update(status="needs_attention");write_json(path,jobs)
                raise RuntimeError("Three technical attempts did not verify "+phase)
            submit(root,jobs,phase,attempt+1)
            return
        if phase=="preflight":
            checked=tasks_for(root,phase)
            if width_mode:
                from .boosting_width_study import PREFLIGHT
                if {(t["spec"]["target"],t["spec"]["component_width"],t["spec"]["seed"]) for t in checked}!=set(PREFLIGHT):
                    raise ValueError("Expected six width-sweep preflight cases")
            elif len(checked)!=5 or len({t["spec"]["variant"] for t in checked})!=5:
                raise ValueError("Expected one verified case per variant")
            for task in checked:
                if read(Path(task["output"])/"source.json")!=read(root/"protocol.json")["source"]:
                    raise ValueError("Mixed source revisions")
            write_json(root/"gate.json",dict(verified=True,cases=[t["name"] for t in checked],accuracy_threshold=None))
            publish(root,final=False)
            submit(root,jobs,"remaining")
        else:
            publish(root,final=True)
            jobs.update(status="complete",phase="complete");write_json(path,jobs)
        write_json(root/"status.json",status(root))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True);parser.add_argument("--parent-root",type=Path)
    parser.add_argument("--pilot-root",type=Path)
    parser.add_argument("--phase");parser.add_argument("--attempt",type=int,default=0)
    parser.add_argument("--index",type=int,default=0);parser.add_argument("--worker",action="store_true")
    parser.add_argument("--status",action="store_true")
    args=parser.parse_args()
    if args.status:print(json.dumps(status(args.root)))
    elif args.worker:worker(args.root,args.phase,args.attempt,args.index)
    else:advance(args.root,args.parent_root,args.phase,args.attempt,args.pilot_root)
