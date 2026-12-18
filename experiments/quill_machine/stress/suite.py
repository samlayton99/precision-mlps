"""Run the new algorithms on the untouched export, then through a larger program ROM."""
from collections import defaultdict

import numpy as np
import torch

from src.quill_machine import library
from .catalog import encode, export
from .common import SEED, frame, load, unpack, save, delta
from .workloads import cases

TOL=1e-9


def batches():
    for n in (2,3,4,5,6,8,12,16,32):
        yield n, [SEED+n*100+j for j in range(5 if n<=8 else 2)]


def check(task, accepted, values, presence):
    if not accepted:
        return "rejected",None
    err=0.
    for reg,value in task.answers.items():
        y,p=value if isinstance(value,tuple) else (value,np.ones_like(value))
        if not np.array_equal(p,presence[reg].numpy()):
            return "support_failure",None
        err=max(err,delta(values[reg],y))
    limit=0. if task.family=="graph" else TOL
    return ("correct" if err<=limit else "numeric_failure"),err


def solution_error(task,x):
    # Difference to the solution at convergence, separate from execution error.
    if task.name.startswith("personalized PageRank"):
        return delta(x[1,:,0],np.linalg.solve(np.eye(len(task.data[0]))-task.data[0],task.data[2][:,0]))
    if task.name.startswith("fixed-point"):
        return delta(x[1,:,0],np.linalg.solve(np.eye(len(task.data[0]))-task.data[0],task.data[3][:,0]))
    if task.name.startswith("Newton-Schulz"):
        return delta(2*x[1],np.linalg.inv(task.data[0]))


@torch.inference_mode()
def main():
    model=load()
    original={k:v.clone() for k,v in model.state_dict().items()}
    tasks=list(cases(3,SEED))
    all_programs=list(library().values())+[task.program for task in tasks]
    names=list(library())+[task.name for task in tasks]
    enlarged=encode(model, all_programs)
    catalog,stat=export(enlarged,"workloads.pt")
    # Both the stored key and the explicit program drive the same executor.
    offset=len(library())
    stat.update(names=names,templates=len(catalog.dictionary)-1)
    errors=defaultdict(list)
    results=[]
    for n,seeds in batches():
        for seed in seeds:
            tasks=list(cases(n,seed))
            inputs=torch.cat([frame(model,t.data,program=t.program) for t in tasks])
            routed=model.routed(inputs)
            assert torch.isfinite(routed).all()
            ok,x,p=unpack(model,routed)
            strict_delta=None
            if n<=6:
                strict=model(inputs)
                strict_delta=delta(strict,routed)
                assert strict_delta < TOL
                ok0,x0,p0=unpack(model,strict)
            stored=inputs.clone()
            stored[:,:model.prefix]=0.
            stored[:,:16]=catalog.signs[offset:]/4.
            decoded=catalog.enter(stored)
            assert torch.equal(decoded,inputs)
            loaded=catalog.routed(stored)
            assert torch.equal(loaded,routed)
            for i,t in enumerate(tasks):
                state,err=check(t,bool(ok[i]),x[i],p[i])
                if strict_delta is not None:
                    assert check(t,bool(ok0[i]),x0[i],p0[i])[0]==state
                gap=solution_error(t,x[i].numpy()) if ok[i] else None
                row=dict(n=n,seed=seed,algorithm=t.name,family=t.family,commands=len(t.program),
                         status=state,max_abs=err,converged_gap=gap,strict_batch_delta=strict_delta)
                results.append(row)
                if state!="correct":
                    print("exception",row,flush=True)
                elif gap is not None:
                    errors[t.name].append(gap)
        print("size",n,"tested",len(results),flush=True)
    assert all(torch.equal(v,original[k]) for k,v in model.state_dict().items())
    print("converged gaps",{k:max(v) for k,v in errors.items()})
    print("correct",sum(row["status"]=="correct" for row in results),len(results))
    save("workloads",catalog=stat,absolute_tolerance=TOL,rows=results)


if __name__=="__main__":
    main()
