"""Complete-coverage paper figures and evidence publication for the fixed sweep."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import tarfile
import tempfile
from uuid import uuid4

import numpy as np

from .campaign_plots import COLORS, TITLES
from .campaign_rank import late_improvement
from .campaign_run import configuration
from .paper_study import (CAMPAIGN, METHODS, SEEDS, TARGETS, WIDTHS, final_specs, read_task)
from .run import digest_arrays, write_json


def read(path):
    return json.loads(path.read_text())


def coverage(rows):
    expected = set(product(METHODS,TARGETS,WIDTHS,SEEDS["confirmation"]))
    keys = [(r["method"],r["target"],r["width"],r["seed"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("The paper figure requires exactly 594 cases, with three fresh seeds in every cell")


def collect(root):
    frozen, rates = read(root/"frozen-recipes.json"), read(root/"frozen-rates.json")
    if frozen["status"] != "frozen" or rates["status"] != "frozen":
        raise ValueError("The paper figure cannot use provisional recipes")
    campaign=read(root/"protocol.json")["campaign"] if (root/"protocol.json").exists() else CAMPAIGN
    expected = {tuple(s[k] for k in ("method","target","width","seed")):configuration(s)
        for s in final_specs(frozen["recipes"],
            {(r["method"],r["target"],r["width"]):r["learning_rate"] for r in rates["selections"]},campaign)}
    rows=[];initial={};handoffs={};grids={}
    source = read(root/"gate.json")["source"]
    for task in read(root/"confirmation.json")["tasks"]:
        cfg,row = read_task(root,task)
        key=tuple(cfg[k] for k in ("method","target","width","seed"))
        if cfg != expected.get(key):raise ValueError("Confirmation differs from the frozen protocol")
        if not row["complete"]:raise ValueError("The paper figure requires verified terminal trajectories")
        path=root/"confirmation"/Path(task["output"]).name
        if read(path/"source.json") != source:raise ValueError("Mixed source revisions")
        summary,verified,hashes=(read(path/name) for name in ("summary.json","verification.json","hashes.json"))
        for table,k,value in ((initial,key[1:],hashes["initialization"]),
            (handoffs,(*key[1:],cfg["warmup_updates"],json.dumps(cfg["warmup"],sort_keys=True)),hashes["handoff"]),
            (grids,cfg["target"],(hashes["training_grid"],hashes["validation_grid"]))):
            if table.setdefault(k,value) != value:raise ValueError("Unmatched initialization, warmup, or data")
        with np.load(path/"best-validation.npz") as saved:
            p=saved["parameters"]
        if p.dtype != np.float64 or p.size != 3*cfg["width"]+1 or not np.isfinite(p).all():
            raise ValueError("Invalid FP64 checkpoint")
        metrics=verified["selected"]
        if any(not np.isfinite(v) or v < 0 for v in metrics.values()):raise ValueError("Invalid replay metrics")
        for evaluation in ("standard","stable"):
            if evaluation+"/report_l2re" not in metrics:raise ValueError("Missing independent report-grid evaluation")
        late=late_improvement(path,summary["optimizer_updates"])
        rows.append(dict(row,**metrics,recipe=cfg["recipe_label"],evaluation=cfg["evaluation"],
            learning_rate=cfg["adaptive"]["learning_rate"],warmup_updates=summary["warmup_updates"],
            best_validation_origin_step=summary["best_validation_origin_step"],resets=summary["resets"],
            objective_evaluations=summary["objective_evaluations"],late_relative_improvement=late,
            capped_and_improving=summary["status"]=="update_cap_reached" and late>.01,
            parameter_hash=digest_arrays(p)))
    coverage(rows)
    return rows


def reference(root):
    import jax
    import jax.numpy as jnp
    from .campaign_references import evaluate
    from .stable_pairs import make_pairing
    from .theorem_svd import RCOND, run
    output=root/"construction"
    run(output,widths=WIDTHS)
    candidates,selected=read(output/"candidates.json"),read(output/"selected.json")
    assert {(r["target"],r["width"]) for r in selected} == set(product(TARGETS,WIDTHS))
    checks=[]
    x=jnp.linspace(-1.,1.,4096,dtype=jnp.float64)
    for row in selected:
        valid=[r for r in candidates if (r["target"],r["width"])==(row["target"],row["width"]) and r["status"]=="complete"]
        if not valid:
            assert row["status"] == "invalid_envelope_pole_distance" and row["selected"] is None
            continue
        assert row["model"] == min(valid,key=lambda r:r["validation_l2re"])["model"]
        with np.load(output/row["model"]) as saved:
            p=saved["parameters"];singular=saved["singular_values"]
            assert all(saved[k].dtype == np.float64 for k in saved.files)
            np.testing.assert_array_equal(saved["scales"],np.sqrt(saved["alpha"]))
            weights=saved["scales"]*saved["native_coefficients"]
            np.testing.assert_array_equal(np.r_[p[-1],p[2*row["width"]:-1]],weights)
            assert row["rank"] == int(np.sum(singular>RCOND*singular[0]))
        assert p.size == 3*row["width"]+1 and digest_arrays(p)==row["parameter_hash"]
        actual=evaluate(p,row["target"],4096,make_pairing(jnp.asarray(p),x))
        for metric,value in actual.items():np.testing.assert_allclose(value,row["selected"][metric],rtol=1e-8,atol=0.)
        checks.append(dict(target=row["target"],width=row["width"],parameter_hash=row["parameter_hash"]))
        jax.clear_caches()
    write_json(output/"verification.json",dict(verified=True,valid=len(checks),unavailable=len(selected)-len(checks),
        relative_svd_cutoff=RCOND,models=checks))


def table(path,rows):
    write_json(path.with_suffix(".json"),rows)
    with path.with_suffix(".csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader();writer.writerows(rows)


def draw(rows,construction,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter
    coverage(rows)
    reference={(r["target"],r["width"]):r for r in construction}
    if len(construction)!=33 or set(reference)!=set(product(TARGETS,WIDTHS)):
        raise ValueError("Incomplete construction coverage")
    output.mkdir(parents=True,exist_ok=True)
    colors=dict(COLORS,bfgs="#7C3E9D")
    labels=dict(ssbroyden="SSBroyden",bfgs="BFGS",lbfgs="L-BFGS",adam="Adam",muon="Muon",soap="SOAP")
    stats=[]
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"}):
        for evaluation in ("standard","stable"):
            metric=evaluation+"/report_l2re"
            fig,axes=plt.subplots(1,3,figsize=(7.4,3.05),sharey=True)
            for ax,target in zip(axes,TARGETS):
                for method in METHODS:
                    medians=[];lower=[];upper=[]
                    for width in WIDTHS:
                        values=np.array([r[metric] for r in rows if (r["method"],r["target"],r["width"])==(method,target,width)])
                        if not np.isfinite(values).all() or np.any(values<=0):raise ValueError("Log figure requires positive finite errors")
                        medians.append(float(np.median(values)));lower.append(float(values.min()));upper.append(float(values.max()))
                        ref=reference[target,width]
                        ref_error=ref["selected"][metric] if ref["status"]=="complete" else None
                        stats.append(dict(method=method,target=target,width=width,evaluation=evaluation,seeds=3,
                            median_l2re=medians[-1],minimum_l2re=lower[-1],maximum_l2re=upper[-1],
                            construction_l2re=ref_error,median_ratio_to_construction=medians[-1]/ref_error if ref_error else None))
                    ax.plot(WIDTHS,medians,"o-",color=colors[method],ms=2.5,lw=1.15)
                    ax.fill_between(WIDTHS,lower,upper,color=colors[method],alpha=.10,lw=0.)
                ref=[reference[target,w] for w in WIDTHS if reference[target,w]["status"]=="complete"]
                ax.plot([r["width"] for r in ref],[r["selected"][metric] for r in ref],"s--",color="#171717",ms=3,lw=1.6)
                ax.set(xscale="log",yscale="log",xlim=(7,1180),xlabel="Hidden neurons",title=TITLES[target])
                ax.set_xticks((8,32,128,512,1024),("8","32","128","512","1024"))
                ax.xaxis.set_minor_formatter(NullFormatter());ax.tick_params(axis="x",labelsize=7)
                ax.grid(alpha=.18,which="major")
            axes[0].set_ylabel(r"Relative $L^2$ error")
            handles=[Line2D([],[],color=colors[m],marker="o",ms=3,lw=1.2,label=labels[m]) for m in METHODS]
            handles.append(Line2D([],[],color="#171717",marker="s",ms=3,ls="--",label="Construction + scaled SVD"))
            fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,0),ncol=4,frameon=False,
                       columnspacing=1.4,handlelength=1.6,fontsize=7.5)
            fig.subplots_adjust(left=.09,right=.99,top=.91,bottom=.29,wspace=.17)
            for ext in ("pdf","svg","png"):
                fig.savefig(output/f"accuracy-vs-width-{evaluation}.{ext}",dpi=240,bbox_inches="tight")
            plt.close(fig)
    table(output/"seed-statistics",stats)


def analyze(root):
    rows=collect(root);output=root/"figures"
    if not read(root/"construction/verification.json")["verified"]:raise ValueError("Unverified construction")
    construction=read(root/"construction/selected.json")
    draw(rows,construction,output)
    table(output/"per-seed-results",rows)
    if read(root/"protocol.json").get("mode") != "final-only":
        anchors=[read_task(root,t) for t in read(root/"recipes.json")["tasks"]]
        matched={(c["target"],c["width"],c["seed"]):r for c,r in anchors if c["label"]=="ssb-stable-a10000-log-approx-wolfe"}
        audit=[dict(target=c["target"],width=c["width"],seed=c["seed"],glorot_l2re=r["validation_l2re"],
                    lecun_l2re=matched[c["target"],c["width"],c["seed"]]["validation_l2re"])
               for c,r in anchors if c.get("initialization_audit")]
        table(output/"initialization-audit",audit)
    write_json(output/"verification.json",dict(verified=True,cases=len(rows),seeds=SEEDS["confirmation"],
        stop_reasons=dict(Counter(r["status"] for r in rows)),
        capped_and_improving=sum(r["capped_and_improving"] for r in rows),
        aggregation="Median and min/max of three seeds; bands are not confidence intervals",
        primary_evaluation="standard/report_l2re",report_grid="8192 quarter-cell points, separate from checkpoint selection",
        construction="Measured FP64 theorem dictionary and D=sqrt(alpha) scaled SVD, relative cutoff 2^-53; no error certificate",
        source=read(root/"gate.json")["source"],
        protocol=read(root/"protocol.json"),
        input_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (root/"confirmation.json",root/"frozen-recipes.json",root/"frozen-rates.json",root/"construction/selected.json")}))


def publish(root,final=False):
    import wandb
    from .paper_pipeline import status
    report=root/"report.json"
    runid=read(report)["id"] if report.exists() else uuid4().hex[:12]
    protocol=read(root/"protocol.json");counts=status(root)
    campaign=protocol["campaign"]
    wb=wandb.init(entity="hazy-research",project="precision-mlps-baselines",id=runid,resume="allow",
        name=campaign,group=campaign+"-analysis",job_type="analysis",dir=str(root),config=protocol)
    receipt=dict(id=runid,url=wb.url)
    write_json(report,receipt)
    wb.summary.update(dict(status="complete" if final else "in_progress",phase_counts=counts,
        confirmation_expected=594,confirmation_verified=counts.get("confirmation",{}).get("verified",0)))
    with tempfile.TemporaryDirectory() as tmp:
        archive=Path(tmp)/"campaign-inputs.tar.gz"
        with tarfile.open(archive,"w:gz") as tar:
            for path in sorted(root.glob("*.json")):
                if path.name != "report.json":tar.add(path,arcname=path.name)
            tar.add(root/"configs",arcname="configs")
        artifact=wandb.Artifact(campaign,type="paper-evidence",metadata=dict(final=final,counts=counts))
        files=[archive,root/"source.tar.gz"]
        if final:
            files += sorted((root/"figures").glob("*"))+sorted((root/"construction").glob("*.json"))
            files += [root/"construction"/r["model"] for r in read(root/"construction/selected.json") if r["status"]=="complete"]
        names=[]
        for path in files:
            name=path.name if path.parent != root/"construction" else "construction/"+path.name
            artifact.add_file(str(path),name=name);names.append((path,name))
        uploaded=wb.log_artifact(artifact,aliases=["latest","complete" if final else "in-progress"]);uploaded.wait()
        downloaded=Path(wandb.Api().artifact(uploaded.qualified_name).download(root=str(Path(tmp)/"download")))
        for path,name in names:
            if path.read_bytes() != (downloaded/name).read_bytes():raise ValueError("Published evidence bytes differ")
        receipt.update(artifact=uploaded.qualified_name,verified=True,final=final,counts=counts)
        write_json(report,receipt)
    if final:
        wb.log({"accuracy_vs_width":wandb.Image(str(root/"figures/accuracy-vs-width-standard.png"))})
        wb.summary.update(read(root/"figures/verification.json"))
    wb.finish()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--reference",action="store_true");parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    if args.reference:reference(args.root)
    elif args.publish:publish(args.root,final=(args.root/"figures/verification.json").exists())
    else:analyze(args.root)
