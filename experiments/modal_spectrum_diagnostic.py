"""Run the approved 24-case diagnostic on at most three bounded Modal GPUs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import modal

LOCAL=Path(__file__).resolve().parents[1]
if modal.is_local():sys.path.insert(0,str(LOCAL))
from experiments.adam_ssbroyden_baselines.spectrum_diagnostic import CAMPAIGN, manifest

REVISION=os.environ.get("PRECISION_SOURCE_REVISION")
if REVISION is None:
    REVISION=subprocess.check_output(["git","-C",str(LOCAL),"rev-parse","HEAD"],text=True).strip()
app=modal.App("precision-spectrum-diagnostic")
volume=modal.Volume.from_name("precision-spectrum-diagnostic",create_if_missing=True)


image=(modal.Image.debian_slim(python_version="3.12")
    .pip_install("jax[cuda12]==0.8.2","optax==0.2.6","equinox==0.13.8","optimistix==0.1.0",
                 "numpy==2.5.4","scipy==1.18.1","wandb==0.31.0","matplotlib==3.10.8")
    .run_commands("python -m pip install --no-deps --force-reinstall https://github.com/IvanBioli/optimistix/archive/8cd4931713658f8dfe4423ead6f11b348b675540.zip")
    .run_commands("python -c \"import hashlib; from pathlib import Path; from optimistix._solver import zoom; "
                  "assert hashlib.sha256(Path(zoom.__file__).read_bytes()).hexdigest() == "
                  "'fbba4a0335c456ce649ca0428f66bf5ef1accba7c0b03fee54c19dbe8766fe25'\"")
    .env(dict(PYTHONPATH="/opt/precision",PRECISION_SOURCE_REVISION=REVISION,
              JAX_ENABLE_X64="true",XLA_PYTHON_CLIENT_PREALLOCATE="false",OMP_NUM_THREADS="2",
              WANDB_BASE_URL="https://api.forge.coreweave.com",MPLBACKEND="Agg"))
    .run_commands("mkdir -p /opt/precision",f"printf '%s\\n' '{REVISION}' > /opt/precision/SOURCE_REVISION")
    .add_local_dir(str(LOCAL/"experiments/adam_ssbroyden_baselines"),
                   "/opt/precision/experiments/adam_ssbroyden_baselines",copy=True)
    .add_local_file(str(LOCAL/"experiments/__init__.py"),"/opt/precision/experiments/__init__.py",copy=True))
ROOT=Path("/data");RUNS=ROOT/CAMPAIGN
COMMON=dict(image=image,volumes={"/data":volume},secrets=[modal.Secret.from_name("wandb-secret")])


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,indent=2)+"\n");temporary.replace(path)


@app.function(**COMMON,gpu="H100!",cpu=2,memory=8192,max_containers=3,min_containers=0,
              scaledown_window=2,timeout=2300,retries=0)
def run_seed(seed):
    # Exactly three invocations, each capped at 2300 s; 300 s remain for startup/teardown.
    begin=time.monotonic();deadline=begin+2190
    volume.reload()
    execution=RUNS/f"seed-{seed}.json"
    if execution.exists():raise RuntimeError("Seed invocation already recorded; audit remaining budget before a retry")
    record=dict(seed=seed,status="running",source_revision=REVISION,verified=[],started_at=time.time())
    write(execution,record);volume.commit()
    try:
        hardware=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"],text=True)
        record["hardware"]=hardware.strip()
        for task in (t for t in manifest(ROOT) if t["seed"]==seed):
            folder=RUNS/"cases"/task["run_name"];folder.mkdir(parents=True,exist_ok=True)
            config=RUNS/"configs"/(task["run_name"]+".json");write(config,task)
            record["current"]=task["run_name"];write(execution,record);volume.commit()
            print("Starting "+task["run_name"],flush=True)
            for phase,arguments in (("train",["--config",str(config),"--output",str(folder),"--require-gpu"]),
                                    ("verify",["--verify",str(folder)])):
                with (folder/(phase+".log")).open("w") as log:
                    child=subprocess.Popen([sys.executable,"-m","experiments.adam_ssbroyden_baselines.boosting_run",*arguments],
                                            stdout=log,stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if time.monotonic()>=deadline:
                            child.terminate()
                            try:child.wait(timeout=45)
                            except subprocess.TimeoutExpired:child.kill();child.wait()
                            raise TimeoutError("Seed GPU budget exhausted; checkpoint preserved")
                        time.sleep(2)
                if child.returncode:
                    tail=(folder/(phase+".log")).read_text()[-5000:]
                    raise RuntimeError(f"{task['run_name']} {phase} failed: {tail}")
            verified=json.loads((folder/"verification.json").read_text())
            if not verified["verified"]:raise RuntimeError("Unverified model")
            record["verified"].append(task["run_name"])
            record["elapsed_seconds"]=time.monotonic()-begin
            write(execution,record)
            if seed==20 and len(record["verified"])==1:
                write(RUNS/"preflight.json",dict(verified=True,run=task["run_name"],seconds=record["elapsed_seconds"]))
            volume.commit()
            print("Verified "+task["run_name"],flush=True)
        record["status"]="complete"
    except Exception as exc:
        record.update(status="resource_interrupted" if isinstance(exc,TimeoutError) else "failed",error=str(exc))
        print(record["error"],flush=True)
    finally:
        record["elapsed_seconds"]=time.monotonic()-begin
        write(execution,record);volume.commit()
    return record


@app.function(**COMMON,cpu=2,memory=8192,timeout=600)
def finish():
    from experiments.adam_ssbroyden_baselines.spectrum_diagnostic import analyze
    volume.reload()
    result=analyze(ROOT,publish=True)
    archive=RUNS/"evidence.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as out:
        for path in RUNS.rglob("*"):
            if not path.is_file() or path==archive or "wandb" in path.parts:continue
            relative=path.relative_to(RUNS)
            if ("analysis" in relative.parts or path.suffix==".json"
                    or path.name in ("best-validation.npz","training-residual.npz")):
                out.write(path,str(relative))
    volume.commit();return result


@app.function(**COMMON,cpu=.25,memory=1024,timeout=5100)
def orchestrate():
    volume.reload()
    if not json.loads((ROOT/"access.json").read_text())["ready"]:raise RuntimeError("Missing CPU artifact preflight")
    launch=RUNS/"launch.json"
    if launch.exists():raise RuntimeError("This bounded campaign was already launched; inspect it instead of spending again")
    record=dict(source_revision=REVISION,expected=24,max_gpus=3,max_aggregate_gpu_seconds=7200,
                worker_timeout_seconds=2300,calls={})
    write(RUNS/"protocol.json",dict(record,tasks=manifest(ROOT),
        report_grid_status="Exploratory reuse of previously inspected quarter-cell grid"))
    write(launch,record);volume.commit()
    calls={20:run_seed.spawn(20)};record["calls"]["20"]=calls[20].object_id
    write(launch,record);volume.commit()
    try:
        while True:
            volume.reload()
            if (RUNS/"preflight.json").exists():break
            try:
                early=calls[20].get(timeout=0)
                raise RuntimeError("GPU preflight did not finish: "+str(early))
            except TimeoutError:pass
            time.sleep(5)
        for seed in (21,22):
            calls[seed]=run_seed.spawn(seed);record["calls"][str(seed)]=calls[seed].object_id
        write(launch,record);volume.commit()
        pending=dict(calls);completed={}
        while pending:
            for seed,call in list(pending.items()):
                try:result=call.get(timeout=0)
                except TimeoutError:continue
                completed[seed]=result;del pending[seed]
                if result["status"]=="failed":raise RuntimeError(result["error"])
            time.sleep(5)
        volume.reload();write(RUNS/"workers.json",completed);volume.commit()
        return finish.remote()
    except Exception:
        for call in calls.values():call.cancel(terminate_containers=True)
        raise


@app.function(**COMMON,cpu=.25,memory=1024,timeout=60)
def status():
    volume.reload();result={}
    for path in sorted(RUNS.glob("seed-*.json")):result[path.stem]=json.loads(path.read_text())
    result["verified"]=len(list(RUNS.glob("cases/*/verification.json")))
    for key,name in (("preflight","preflight.json"),("analysis","analysis/status.json")):
        if (RUNS/name).exists():result[key]=json.loads((RUNS/name).read_text())
    return result


@app.local_entrypoint()
def main(action: str="run"):
    if action=="run":
        dirty=subprocess.check_output(["git","-C",str(LOCAL),"status","--porcelain"],text=True)
        if dirty:raise RuntimeError("Commit the experiment before exporting its source")
        result=orchestrate.remote()
    elif action=="status":result=status.remote()
    elif action=="collect":result=finish.remote()
    else:raise ValueError(action)
    print(json.dumps(result,indent=2))
