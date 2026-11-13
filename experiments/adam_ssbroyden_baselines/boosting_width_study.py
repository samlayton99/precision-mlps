"""Fixed two/four-stage tanh width matrix, sharing completed prefixes."""
import hashlib
from itertools import product
from pathlib import Path

from .boosting_run import configuration
from .boosting_study import TARGETS, SEEDS, read
from .run import source_record, write_json

WIDTHS=(8,12,16,24,32,48,64,128,256,512,1024)
PREFLIGHT=(("sine",2,20),("sine_mixture",3,20),("runge",4,20),
           ("sine",128,20),("sine_mixture",256,20),("sine_mixture",512,20))


def manifest(root,parent_root,pilot_root):
    tasks=[]
    components=sorted({width//count for width,count in product(WIDTHS,(2,4))})
    for width,target,seed in product(components,TARGETS,SEEDS):
        endpoints=[count for count in (2,4) if count*width in WIDTHS]
        name=f"{target}-cw{width}-s{seed}-tanh"
        parent_name=f"{target}-w{width}-s{seed}-ssbroyden-final-n4096"
        new_parent=width<8
        parent=(root/"parents" if new_parent else parent_root/"confirmation")/parent_name
        spec=dict(variant="repeated-tanh" if 4 in endpoints else "michaud-tanh",
            component_width=width,endpoint_stages=endpoints,target=target,seed=seed,
            campaign=root.name,parent=str(parent))
        imported=0
        if width in (128,256):
            variant="repeated-tanh" if width==128 else "michaud-tanh"
            spec["import_from"]=str(pilot_root/"cases"/f"{target}-s{seed}-{variant}")
            imported=3 if width==128 else 1
        tasks.append(dict(name=name,config=str(root/"configs"/(name+".json")),
            output=str(root/"cases"/name),spec=configuration(spec),new_parent=new_parent,
            parent_config=str(root/"configs"/(parent_name+".json")) if new_parent else None,
            imported_corrections=imported,preflight=(target,width,seed) in PREFLIGHT))
    return sorted(tasks,key=lambda t:not t["preflight"])


def prepare(root,parent_root,pilot_root):
    from .campaign_run import configuration as parent_configuration
    root.mkdir(parents=True,exist_ok=True)
    for name in ("configs","logs","cases","parents","warmups"):(root/name).mkdir(exist_ok=True)
    tasks=manifest(root,parent_root,pilot_root)
    protocol=dict(mode="width-sweep",campaign=root.name,source=source_record(),tasks=tasks,
        parent_root=str(parent_root),pilot_root=str(pilot_root),widths=list(WIDTHS),seeds=list(SEEDS),
        ensembles=198,sequences=117,new_parents=36,maximum_new_corrections=279,
        reused_endpoints=27,maximum_concurrent_gpus=3,training_samples=4096,
        validation_samples=8192,report_samples=8192,
        report_grid_status="Exploratory reuse of the previously inspected quarter-cell grid",
        interpretation="Two/four equal-width tanh components; ordinary merged FP64 evaluation",
        compute_comparison="Full prefix cost includes parents, imports and rejected corrections; shared work executes once",
        preflight="Six production cases; downloaded-artifact and implementation checks, with no accuracy gate")
    if (root/"protocol.json").exists():
        if read(root/"protocol.json")!=protocol:raise ValueError("Changed frozen width sweep")
        return
    construction=parent_root/"construction"
    verified=read(construction/"verification.json")
    if not verified["verified"] or verified["relative_svd_cutoff"]!=2.**-53:
        raise ValueError("Construction must use the verified FP64 cutoff")
    references=dict(construction=[],monolithic=[])
    for row in read(construction/"selected.json"):
        record=dict(row)
        if row.get("model"):
            path=construction/row["model"]
            record.update(path=str(path),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        references["construction"].append(record)
    if {(r["target"],r["width"]) for r in references["construction"]}!=set(product(TARGETS,WIDTHS)):
        raise ValueError("Missing construction width references")
    for target,width,seed in product(TARGETS,WIDTHS,SEEDS):
        path=parent_root/"confirmation"/f"{target}-w{width}-s{seed}-ssbroyden-final-n4096"
        verification=read(path/"verification.json");artifacts=read(path/"artifacts.json")
        if not verification["verified"]:raise ValueError("Unverified joint control")
        references["monolithic"].append(dict(target=target,width=width,seed=seed,path=str(path),
            summary=read(path/"summary.json"),verification=verification,artifacts=artifacts,
            checkpoint_sha256=hashlib.sha256((path/"best-validation.npz").read_bytes()).hexdigest()))
    for task in tasks:
        cfg=task["spec"]
        if task["new_parent"]:
            template=parent_root/"confirmation"/f"{cfg['target']}-w8-s{cfg['seed']}-ssbroyden-final-n4096"
            parent=parent_configuration(dict(read(template/"config.json"),width=cfg["component_width"],
                campaign=root.name,pilot_phase="parents"))
            write_json(Path(task["parent_config"]),parent)
        elif not read(Path(cfg["parent"])/"verification.json")["verified"]:
            raise ValueError("Unverified frozen parent")
        if cfg.get("import_from"):
            source=Path(cfg["import_from"])
            old=read(source/"verification.json");ids=read(source/"artifacts.json")
            if (not old["verified"] or any(old.get(k)!=ids[k] for k in ("model","state"))
                    or len(read(source/"summary.json")["stages"])!=task["imported_corrections"]):
                raise ValueError("Unverified imported prefix")
        write_json(Path(task["config"]),cfg)
    write_json(root/"references.json",references)
    write_json(root/"protocol.json",protocol)
