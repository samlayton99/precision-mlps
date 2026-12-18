"""Rebuild, reload, verify and time the exact same program-controlled network."""
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch

from src.quill_machine import frame, Instruction as I, library, unpack, Machine
from src.quill_machine.compact import compact
from src.quill_machine.native import accelerated
from src.quill_ops.dynamics import suite, oracle
from src.quill_ops.examples import laws
from src.quill_ops.compiler import box_points

ROOT = Path(__file__).resolve().parents[2]/"results/quill_machine"


def check(value, expected, tol=1e-9):
    error = float(np.max(np.abs(np.asarray(value,dtype=float)-np.asarray(expected,dtype=float))))
    assert error <= tol, error
    return error


def timed(fn, *args, repeats=3):
    fn(*args)
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        result = fn(*args)
        elapsed.append(1000*(perf_counter()-start))
    return result, median(elapsed)


def graphs(net, n, costs):
    """All graphs without self edges. Include distance-zero paths by construction."""
    values = [-1, 0, 1, 2] if costs else [-1, 1]
    edges = np.array(list(product(values, repeat=n*(n-1))))
    row, col = np.where(~np.eye(n,dtype=bool))
    template = frame(net,{0:np.eye(n)},key=net.bank.keys[5 if costs else 4])
    for batch in np.array_split(edges,64):
        h = template.repeat(len(batch),1)
        _,v,p = unpack(net,h)
        v[:,0] = torch.eye(n)*(0. if costs else 1.)
        p[:,0] = torch.eye(n)
        v[:,0,row,col] = torch.tensor(np.maximum(batch,0),dtype=torch.double)
        p[:,0,row,col] = torch.tensor(batch>=0,dtype=torch.double)
        # Reference via bounded synchronous relaxation, independent of pivots.
        dist = np.where(p[:,0].numpy()!=0, v[:,0].numpy() if costs else 1., np.inf)
        dist[:,np.arange(n),np.arange(n)] = 0
        base = dist.copy()
        for _ in range(n-1):
            dist = np.minimum(dist,(dist[:,:,:,None]+base[:,None,:,:]).min(2))
        ok,y,q = unpack(net,net.routed(h))
        assert ok.all()
        check(q[:,0],np.isfinite(dist),0.)
        check(y[:,0],np.where(np.isfinite(dist),dist,0.) if costs else np.isfinite(dist),0.)
    return len(edges)


def same_input(net, fast):
    a = np.array([[.95, .1,0],[.2,.94,.1],[0.,.15,.98]])
    b = np.array([[.2,.4,.6],[.3,-.1,.4],[.6,.1,-.2]])
    h = frame(net,{0:a,1:b,3:np.eye(3)},key=net.bank.keys[0]).repeat(16,1)
    h[:,:16] = net.bank.keys
    h[15,17:net.prefix] = frame(net,{0:a,1:b},program=[
        I("zip",4,0,1,"heat"),I("zip",2,4,1,"phase")])[0,17:net.prefix]
    # The first 15 rows differ in the first 16 cue coordinates only.
    assert torch.equal(h[:15,16:],h[0,16:].expand(15,-1))
    y = net(h)
    ok,x,s = unpack(net,y)
    assert ok.all()
    expected = (a[:,:,None]+b[None,:,:]).min(1)
    check(x[0,2],a@b)
    check(x[1,2],expected)
    check(x[2,2],(a!=0)@(b!=0))
    check(x[12,2],a.max(1,keepdims=True))
    heat = np.exp(-.6*(a*a+b*b)+.32*a*b)
    check(x[15,2],np.sin(1.5*heat)*np.exp(-.25*(heat-.6*b)**2))
    pair = np.stack(np.broadcast_arrays(a,b),-1)
    pend = oracle(pair.reshape(-1,2)).reshape(3,3,2)
    check(x[11,2:4].permute(1,2,0),pend)
    return dict(rows=len(h),routed_error=check(net.routed(h),y),
                native_error=check(fast.routed(h),y),slots=list(library()),
                plus_times=x[0,2].tolist(), min_plus=x[1,2].tolist())


def profiles(net,full):
    z = box_points(2,13,seed=16327)
    points = torch.from_numpy(z)
    y = net.bank.all_values(points).numpy()
    ref = full.all_values(points).numpy()
    err = check(y,ref)
    actual = np.column_stack([f(z) for f in laws().values()]+[oracle(z,j) for j in range(4)])
    state = torch.tensor(np.random.default_rng(378).uniform(-.5,.5,(128,2)))
    target = state.numpy()
    for _ in range(100):
        target = oracle(target)
        state = net.bank.all_values(state)[:,8:10]
    return dict(points=len(z), versus_full=err, versus_sources=check(y,actual),
                per_channel=np.max(np.abs(y-actual),axis=0).tolist(),
                repeated_100=check(state,target,1e-8))


def dense(net, fast, full, rng):
    rows = []
    for n in (8,32,64,128):
        a,b = rng.uniform(-.75,.75,(2,n,n))
        h = frame(net,{0:a,1:b},key=net.bank.keys[0])
        stats = dict(n=n)
        for label,fn in [("native_routed",fast.routed),("portable_routed",net.routed),
                         ("portable_forward",net),("original_width_forward",full)]:
            if label!="native_routed" and n>32:
                continue
            y,ms = timed(fn,h)
            ok,vals,p = unpack(net,y)
            assert ok.all() and p[:,2].all()
            stats[label] = dict(ms=ms,error=check(vals[0,2],a@b))
        _,stats["numpy_matmul_ms"] = timed(np.matmul,a,b,repeats=7)
        x = np.eye(n)+.04*rng.standard_normal((n,n))/np.sqrt(n)
        h = frame(net,{0:x},key=net.bank.keys[6])
        y,ms = timed(fast.routed,h)
        ok,v,_ = unpack(net,y)
        assert ok.all()
        packed = v[0,0].numpy()
        res = np.linalg.norm((np.tril(packed,-1)+np.eye(n))@np.triu(packed)-x)/np.linalg.norm(x)
        assert res < 1e-8
        stats["lu"] = dict(ms=ms, relative_residual=float(res))
        rows.append(stats)
        print("dense",stats,flush=True)
    return rows


def sparse(net, fast, rng):
    rows = []
    for n in (128,4096,16384,65536):
        d = 4
        # Random distinct sources for each receiver. Any source may have weight zero.
        index = rng.integers(n,size=(n,d))
        while True:
            repeat = (np.diff(np.sort(index,axis=1),axis=1)==0).any(1)
            if not repeat.any():
                break
            index[repeat] = rng.integers(n,size=(int(repeat.sum()),d))
        ids = torch.from_numpy(index)
        w = rng.uniform(-.7,.7,(n,d))
        v = rng.uniform(-.6,.6,n)
        h = frame(net,{0:w,1:np.repeat(v[:,None],d,1)},neighbors=ids,key=net.bank.keys[9])
        target = (w*np.exp(-.4*w*w*(1+.4*v[index])+.2*v[index])).max(1)
        target = (np.sin(1.5*w)*np.exp(-.25*(w-.6*target[index])**2)).min(1)
        stats = dict(n=n,edges=n*d,activation_bytes=h.numel()*8,topology_bytes=index.nbytes)
        for name,m in [("native",fast),("portable",net)]:
            if n>16384 and name=="portable":
                continue
            y,ms = timed(m.sparse,h,ids[None])
            ok,x,p = unpack(net,y,ids)
            assert ok.all() and p[:,1].all()
            stats[name] = dict(ms=ms,error=check(x[0,1,:,0],target))
        if n==128:
            a = np.zeros((n,n))
            present = np.zeros_like(a)
            a[np.arange(n)[:,None],index] = w
            present[np.arange(n)[:,None],index] = 1
            dense_frame = frame(net,{0:(a,present),1:np.repeat(v[:,None],n,1)},key=net.bank.keys[9])
            y,ms = timed(fast.routed,dense_frame)
            ok,x,_ = unpack(net,y)
            assert ok.all()
            stats["dense_layout"] = dict(ms=ms,error=check(x[0,1,:,0],target))
        rows.append(stats)
        print("neighbors",stats,flush=True)
    return rows


def paths(net, fast, n=65536):
    """A complete positive-cost single-source solve, verified via a priority queue."""
    rng = np.random.default_rng(119)
    # One directed ring ensures connectivity. The three other offsets are
    # random and distinct within each receiver row.
    offsets = rng.integers(2,n,size=(n,3))
    while True:
        dup = (np.diff(np.sort(offsets,axis=1),axis=1)==0).any(1)
        if not dup.any():
            break
        offsets[dup] = rng.integers(2,n,size=(int(dup.sum()),3))
    dst = np.arange(n)[:, None]
    src = (dst-np.column_stack((np.ones(n,dtype=int),offsets))) % n
    weights = rng.integers(1,10,size=src.shape)
    d0 = np.zeros_like(weights)
    source = d0.copy()
    source[0,:] = 1
    ids = torch.tensor(src)
    h = frame(net,{0:weights,1:(d0,source)},key=net.bank.keys[3],neighbors=ids)
    graph = csr_matrix((weights.ravel(),(src.ravel(),np.broadcast_to(dst,src.shape).ravel())),shape=(n,n))
    ref,ref_ms = timed(lambda:dijkstra(graph,directed=True,indices=0))
    y,ms = timed(fast.sparse,h,ids[None])
    ok,x,p = unpack(net,y,ids)
    assert ok.all() and p[:,1].all() and np.isfinite(ref).all()
    return dict(n=n, edges=src.size, ms=ms, scipy_ms=ref_ms, max_distance=float(ref.max()),
                error=check(x[0,1,:,0],ref,0.))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    full = suite()[0].pair.bank
    small = compact(full)
    path = ROOT/"matrix_machine.pt"
    torch.jit.script(Machine(small).eval()).save(str(path))
    net = torch.jit.load(str(path),map_location="cpu")
    fast = accelerated(net,4)
    rng = np.random.default_rng(34819)
    info = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                runtime=torch.__version__, buffers=sum(t.numel() for t in net.buffers()),
                cue_batch=same_input(net,fast),profiles=profiles(net,full))
    print("cue_batch and profiles",info,flush=True)
    info["closure"] = graphs(net,4,False)
    info["all_pairs"] = graphs(net,3,True)
    info["dense"] = dense(net,fast,torch.jit.script(Machine(full)),rng)
    info["sparse"] = sparse(net,fast,rng)
    info["shortest_paths"] = paths(net,fast)
    print("full shortest paths",info["shortest_paths"],flush=True)
    (ROOT/"metrics.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
