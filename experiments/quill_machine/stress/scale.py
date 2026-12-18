"""Each measurement process has its own RSS high water mark."""
import json
import subprocess
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch

from .common import I, SEED, accelerated, delta, frame, load, peak_mib, save, timed, unpack


def dense(m,n,rng):
    a,b = rng.uniform(-.8,.8,(2,n,n))
    data = {0:a,1:b}
    h = frame(m,data,key=m.bank.keys[0])
    ref,base = timed(np.matmul,a,b,repeats=7)
    result = dict(side=n, cells=n*n, terms=n**3, bytes=h.numel()*8,
                  numpy_ms=base["median_ms"])
    y,t = timed(m.routed,h)
    ok,x,_ = unpack(m,y)
    assert ok.item()
    result["native"] = dict(**t,max_error=delta(x[0,2],ref))
    assert result["native"]["max_error"] < 1e-9
    if n<=32:
        portable=load()
        for name,fn in [("strict",portable), ("routed",portable.routed)]:
            y,t = timed(fn,h)
            ok,x,_ = unpack(portable,y)
            assert ok.item()
            result[name] = dict(**t,max_error=delta(x[0,2],ref))
            assert result[name]["max_error"] < 1e-9
    return result


def graph(m,n,rng,d):
    # Directed ring plus d-1 random predecessors without replacement per row.
    offsets=rng.integers(2,n,(n,d-1))
    while True:
        dup=(np.diff(np.sort(offsets,axis=1),axis=1)==0).any(1)
        if not dup.any():
            break
        offsets[dup]=rng.integers(2,n,(int(dup.sum()),d-1))
    rows=np.arange(n)[:,None]
    sources=(rows-np.column_stack((np.ones(n,dtype=int),offsets)))%n
    ids=torch.from_numpy(sources)
    w=rng.uniform(-.7,.7,(n,d))
    x=rng.uniform(-.5,.5,n)
    # Four nonlinear neighborhood layers with alternating reductions.
    prog=[I("mxv",1,0,1,fn,op) for fn,op in
          [("diffusion","max"),("phase","min"),("heat","max"),("wave","min")]]
    h=frame(m,{0:w,1:x[:,None].repeat(d,1)},neighbors=ids,program=prog)
    def native_ref():
        a=(w*np.exp(-.4*w*w*(1+.4*x[sources])+.2*x[sources])).max(1)
        b=(np.sin(1.5*w)*np.exp(-.25*(w-.6*a[sources])**2)).min(1)
        z=b[sources]
        c=np.exp(-.6*(w*w+z*z)+.32*w*z).max(1)
        z=c[sources]
        return (np.cos(1.2*w*z+.25*z)*np.exp(-.35*(w*w+z*z))).min(1)
    ref,base=timed(native_ref)
    y,tm=timed(m.sparse,h,ids[None])
    ok,v,s=unpack(m,y,ids)
    assert ok.item() and s[:,1].all()
    err=delta(v[0,1,:,0],ref)
    assert err < 1e-9
    result=dict(n=n,degree=d,edges=n*d,terms=4*n*d,bytes=(h.numel()+ids.numel())*8,
                nonlinear=dict(**tm,max_error=err,numpy_ms=base["median_ms"]))
    del h,y,v,s
    # Same topology, but use actual Bellman-Ford fixed-point convergence.
    costs=rng.integers(1,10,(n,d))
    initial=np.zeros_like(costs)
    valid=np.zeros_like(costs)
    valid[0]=1
    h=frame(m,{0:costs,1:(initial,valid)},key=m.bank.keys[3],neighbors=ids)
    adj=csr_matrix((costs.ravel(),(sources.ravel(),np.broadcast_to(rows,sources.shape).ravel())),shape=(n,n))
    ref,base=timed(lambda:dijkstra(adj,indices=0,directed=True))
    y,tm=timed(m.sparse,h,ids[None])
    ok,v,s=unpack(m,y,ids)
    assert ok.item() and s[:,1].all()
    err=delta(v[0,1,:,0],ref)
    assert err == 0
    # Count rounds by a separate synchronous reference, outside the timings.
    x=np.full(n,np.inf)
    x[0]=0
    for rounds in range(1,n+1):
        z=np.minimum(x,(costs+x[sources]).min(1))
        if np.array_equal(z,x):
            break
        x=z
    assert delta(z,ref)==0
    result["paths"]=dict(**tm,rounds=rounds,max_error=err,scipy_ms=base["median_ms"])
    return result


@torch.inference_mode()
def one(kind,size,degree):
    m=accelerated(load(),4)
    rng=np.random.default_rng(SEED+size+degree)
    start=peak_mib()
    r=dense(m,size,rng) if kind=="dense" else graph(m,size,rng,degree)
    print(json.dumps(dict(**r,start_peak_mib=start,peak_mib=peak_mib())),flush=True)


def run():
    info={"dense":[],"graph":[]}
    # Hold the maximum input at ~105 MiB, no full graph adjacency materialization.
    plan=[("dense",n,0) for n in (8,16,32,64,128,256)]
    plan+=[("graph",n,4) for n in (1024,4096,16384,65536,131072,262144)]
    plan+=[("graph",16384,d) for d in (2,8,16,32)]
    for kind,size,degree in plan:
        row=json.loads(subprocess.check_output([sys.executable,"-W","ignore","-m",
                      "experiments.quill_machine.stress.scale",kind,str(size),str(degree)],text=True))
        info[kind].append(row)
        print(kind,size,degree,[round(v["median_ms"],2) for v in row.values()
                                if isinstance(v,dict) and "median_ms" in v],round(row["peak_mib"]),flush=True)
        save("scaling",**info)


if __name__=="__main__":
    if len(sys.argv)>1:
        one(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    else:
        run()
