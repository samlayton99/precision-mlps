"""Slurm handoffs for the finite paper campaign; four serial cases per GPU task."""
import argparse
from collections import Counter
import fcntl
import json
import math
from pathlib import Path
import signal
import subprocess
import time

from .campaign_study import execute
from .paper_study import prepare, read_task
from .run import write_json

PHASES = ("recipes","lr0","lr1","lr2","confirmation")
PACK = 4
CODE = Path(__file__).resolve().parents[2]


def tasks(root,phase):
    return json.loads((root/(phase+".json")).read_text())["tasks"]


def pending(root,phase):
    return [task for task in tasks(root,phase) if not read_task(root,task)[1]["complete"]]


def status(root):
    result = {}
    for phase in PHASES:
        if not (root/(phase+".json")).exists():continue
        rows = [read_task(root,t)[1] for t in tasks(root,phase)]
        result[phase] = dict(expected=len(rows),verified=sum(r["complete"] for r in rows),
            states=dict(Counter(r["status"] for r in rows)))
    return result


def worker(root,phase,attempt,index):
    path = root/f"{phase}-attempt{attempt}.json"
    data = json.loads(path.read_text())["tasks"]
    stopped = [False]
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda *_:stopped.__setitem__(0,True))
    rows = []; failed = False
    output = root/"workers";output.mkdir(exist_ok=True)
    for task_index in range(index*PACK,min((index+1)*PACK,len(data))):
        if stopped[0]:failed=True;break
        task = data[task_index]
        if read_task(root,task)[1]["complete"]:continue
        start = time.monotonic()
        try:
            execute(path,task_index,float("inf"))
            code = 0
        except (SystemExit,Exception) as error:
            code = int(error.code or 0) if isinstance(error,SystemExit) else 1
            print(f"Case {task_index} failed: {error}",flush=True)
        complete = read_task(root,task)[1]["complete"]
        failed |= bool(code or not complete)
        rows.append(dict(output=task["output"],exit_code=code,verified_complete=complete,
                         seconds=time.monotonic()-start))
        write_json(output/f"{phase}-a{attempt}-{index}.json",dict(cases=rows,stopped=stopped[0]))
    if failed:raise SystemExit(1)


def submit(root,jobs,phase,attempt=0):
    key = f"{phase}:{attempt}"
    if key in jobs["submitted"]:raise ValueError("Phase attempt is already submitted")
    mode = phase if phase in ("gate","reference") else "worker"
    if mode == "worker":
        remaining = pending(root,phase)
        if not remaining:return False
        write_json(root/f"{phase}-attempt{attempt}.json",dict(name=phase,tasks=remaining))
        slots = math.ceil(len(remaining)/PACK)
        array = [f"--array=0-{slots-1}%3"]
    else:
        remaining=[];slots=1;array=[]
    base = root.parents[1]
    common = ["sbatch","--parsable","--partition=priority","--account=root","--qos=normal",
        "--nodes=1","--ntasks=1","--cpus-per-task=2",
        f"--export=ALL,PRECISION_BASE={base},PAPER_CODE={CODE}"]
    script = str(Path(__file__).with_name("paper_job.sh"))
    gpu = common+["--gres=gpu:1","--mem=16G","--time=02:00:00","--signal=USR1@120",*array,
        "--job-name=paper-"+phase,"--output="+str(root/f"logs/{phase}-a{attempt}-%A_%a.out"),
        "--error="+str(root/f"logs/{phase}-a{attempt}-%A_%a.err"),script,mode,str(root),phase,str(attempt)]
    job = subprocess.check_output(gpu,text=True).strip()
    if not job.isdigit():raise ValueError(job)
    # afterany lets the controller retry interrupted infrastructure jobs. It
    # checks verified case completion before any scientific selection occurs.
    controller = subprocess.check_output(common+["--mem=8G","--time=02:00:00",
        "--dependency=afterany:"+job,"--job-name=paper-next-"+phase,
        "--output="+str(root/"logs/next-%j.out"),"--error="+str(root/"logs/next-%j.err"),
        script,"advance",str(root),phase,str(attempt)],text=True).strip()
    if not controller.isdigit():raise ValueError(controller)
    jobs["submitted"][key] = dict(array=int(job),controller=int(controller),
        cases=len(remaining),allocation_tasks=slots,pack_size=PACK,submitted_unix=time.time())
    jobs.update(phase=phase,status="running")
    write_json(root/"jobs.json",jobs)
    return True


def advance(root,after=None,attempt=0):
    from .paper_results import publish
    root.mkdir(parents=True,exist_ok=True);(root/"logs").mkdir(exist_ok=True)
    with (root/"pipeline.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs_path = root/"jobs.json"
        jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else dict(
            source=(CODE/"SOURCE_REVISION").read_text().strip(),submitted={},status="preflight")
        if after is None:
            if jobs["submitted"]:raise ValueError("Campaign is already running")
            prepare(root,"recipes")
            publish(root,final=False)
            submit(root,jobs,"gate")
            return
        key = f"{after}:{attempt}"
        if jobs["submitted"][key].get("handled"):return
        if after == "gate":
            complete = (root/"gate.json").exists() and json.loads((root/"gate.json").read_text())["verified"]
        elif after == "reference":
            verification = root/"construction/verification.json"
            complete = verification.exists() and json.loads(verification.read_text())["verified"]
        else:complete = not pending(root,after)
        if not complete:
            jobs["submitted"][key]["handled"] = True
            if attempt >= 2:
                jobs.update(status="needs_attention",phase=after)
                write_json(jobs_path,jobs)
                publish(root,final=False)
                raise RuntimeError("Three technical attempts did not complete: "+after)
            submit(root,jobs,after,attempt+1)
            return
        if after == "reference":
            from .paper_results import analyze
            analyze(root)
            publish(root,final=True)
            jobs.update(status="complete",phase="complete")
            jobs["submitted"][key]["handled"] = True
            write_json(jobs_path,jobs)
            return
        write_json(root/"status.json",status(root))
        publish(root,final=False)
        next_index = 0 if after == "gate" else PHASES.index(after)+1
        jobs["submitted"][key]["handled"] = True
        while next_index < len(PHASES):
            phase = PHASES[next_index]
            prepare(root,phase)
            if submit(root,jobs,phase):return
            next_index += 1
        submit(root,jobs,"reference")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--worker",action="store_true");parser.add_argument("--status",action="store_true")
    parser.add_argument("--phase");parser.add_argument("--attempt",type=int,default=0)
    parser.add_argument("--index",type=int,default=0)
    args=parser.parse_args()
    if args.status:print(json.dumps(status(args.root)),flush=True)
    elif args.worker:worker(args.root,args.phase,args.attempt,args.index)
    else:advance(args.root,args.phase,args.attempt)
