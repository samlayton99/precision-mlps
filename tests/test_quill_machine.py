"""Every algorithm below is run by the same saved network."""
import io
from itertools import product

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import torch

from src.quill_machine import Instruction as I, frame, unpack, library
from src.quill_machine.compact import build_machine, replace_law
from src.quill_machine.native import accelerated
from src.quill_ops.dynamics import oracle
from src.quill_ops.examples import laws


@pytest.fixture(scope="module")
def net():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    m = build_machine()
    buf = io.BytesIO()
    torch.jit.save(torch.jit.script(m),buf)
    buf.seek(0)
    model = torch.jit.load(buf)
    assert not list(model.parameters())
    yield model
    torch.set_num_threads(old)


def pack(m, inputs, pg):
    if isinstance(pg,str):
        key = m.bank.keys[list(library()).index(pg)]
        return frame(m,inputs,key=key)
    return frame(m,inputs,program=pg)


def run(m,h):
    y = m(h)
    fast = m.routed(h)
    torch.testing.assert_close(y,fast,atol=1e-10,rtol=0.)
    valid,x,p = unpack(m,y)
    assert torch.equal(valid,torch.ones_like(valid))
    assert ((p==0)|(p==1)).all()
    assert (x[p==0]==0).all()
    return x.numpy(),p.numpy().astype(bool)


def close(x,y,atol=2e-10):
    np.testing.assert_allclose(x,y,rtol=0,atol=atol)


@pytest.mark.parametrize("n",[1,3,5])
def test_semirings_sparsity_and_mixed_batch(net,n):
    rng = np.random.default_rng(88+n)
    a,b = rng.uniform(-.6,.6,(2,n,n))
    a[0,0] = 0
    p,q = rng.random((2,n,n))>.25
    p[0,0]=q[0,0]=True
    if n>1:
        p[-1]=False
    data = {0:(a,p),1:(b,q)}
    queries = ["plus_times","min_plus","boolean","kernel_fold","intersection",
               [I("mxm",0,0,1,"product",ta=True,tb=True)],
               [I("zip",2,0,1,"forward_v")]]
    h = torch.cat([pack(net,data,k) for k in queries])
    original = {k:v.clone() for k,v in net.state_dict().items()}
    x,s = run(net,h)
    for name,v in net.state_dict().items():
        assert torch.equal(original[name],v)
    valid = p@q
    for i in range(4):
        np.testing.assert_array_equal(s[i,2],valid)
    close(x[0,2],(a*p)@(b*q))
    costs = np.where(p[:,:,None]&q[None,:,:],a[:,:,None]+b[None,:,:],np.inf)
    close(x[1,2],np.where(valid,costs.min(1),0))
    close(x[2,2],((a*p)!=0)@((b*q)!=0))
    heat,wave = laws()["heat"],laws()["wave"]
    expected = np.zeros_like(a)
    for i,j in np.ndindex(n,n):
        for k in np.flatnonzero(p[i]&q[:,j]):
            val = heat(np.array([[a[i,k],b[k,j]]]))[0]
            if k==np.flatnonzero(p[i]&q[:,j])[0]:
                expected[i,j] = val
            else:
                expected[i,j] = wave(np.array([[expected[i,j],val]]))[0]
    close(x[3,2],expected)
    close(x[4,2],np.sin(a*(1+.4*b))*(p&q))
    close(x[5,0],(a*p).T@(b*q).T)
    close(s[5,0],p.T@q.T)
    close(x[6,2],oracle(np.column_stack((a.ravel(),b.ravel())))[:,1].reshape(n,n)*(p&q))


def test_masks_writeback_and_alias(net):
    rng = np.random.default_rng(98)
    a,b,c = rng.uniform(-.5,.5,(3,3,3))
    p,q,mask = rng.random((3,3,3))>.4
    z = rng.integers(0,2,(3,3))
    cases = list(product([True,False], repeat=4))
    batch,expected = [],[]
    for valued, comp, replace, accum in cases:
        inst = I("mxm",0,0,1,"product",mask=2,complement=comp,valued=valued,
                 replace=replace,accum="add" if accum else "set")
        batch.append(pack(net,{0:(a,p),1:(b,q),2:(z,mask)},[inst]))
        take = (mask & (z!=0) if valued else mask)^comp
        result = (a*p)@(b*q) + (a*p if accum else 0)
        exists = (p@q)|(p & accum)
        expected.append((np.where(take,result,0 if replace else a*p),
                         np.where(take,exists,False if replace else p)))
    x,s = run(net,torch.cat(batch))
    for i,(ref,pres) in enumerate(expected):
        close(x[i,0],ref)
        np.testing.assert_array_equal(s[i,0],pres)
    for replace in (True,False):
        x,s = run(net,pack(net,{0:a,1:b,2:c},
                          [I("zip",2,0,1,"add",complement=True,replace=replace)]))
        close(x[0,2],np.zeros_like(c) if replace else c)
        assert s[0,2].all() == (not replace)


def test_closure_shortest_paths_and_sssp(net):
    n=5
    w=np.array([[0,0,6,0,0],[0,0,1,0,0],[0,0,0,2,0],[1,0,0,0,0],[0,0,0,0,0.]])
    mask=w!=0
    mask[0,1]=True
    ref=shortest_path(csr_matrix((w[mask],np.nonzero(mask)),shape=(n,n)),directed=True)
    # Receivers in rows. A stored zero on the diagonal supplies zero-hop paths.
    p=mask.T|np.eye(n,dtype=bool)
    vector=np.zeros_like(w)
    source=np.zeros_like(p)
    source[0]=True
    data={0:(w.T,p),1:(vector,source)}
    first=pack(net,data,"all_pairs")
    second=pack(net,data,"distances")
    third=pack(net,{0:(p,p)},"reachability")
    x,s=run(net,torch.cat([first,second,third]))
    close(x[0,0],np.where(np.isfinite(ref.T),ref.T,0))
    close(s[0,0],np.isfinite(ref.T))
    close(x[1,1,:,0],np.where(np.isfinite(ref[0]),ref[0],0))
    close(s[1,1,:,0],np.isfinite(ref[0]))
    close(x[2,0],np.isfinite(ref.T))
    close(s[2,0],np.isfinite(ref.T))


def test_dense_lu_and_composed_gram(net):
    rng=np.random.default_rng(282)
    a=np.eye(7)*.96+rng.normal(size=(7,7))*.006
    # Different programs in the same forward. Gram output remains in registers.
    x,_=run(net,torch.cat([pack(net,{0:a},"gram_lu"),pack(net,{0:a},"lu")]))
    for factors,target in [(x[0,2],a.T@a),(x[1,0],a)]:
        close((np.tril(factors,-1)+np.eye(len(a)))@np.triu(factors),target)
    # All original matrix pivots are safe, but the second Gram pivot is ~.796.
    outside=np.array([[.95,.1,0],[.2,.92,.1],[0.,.15,.98]])
    h = pack(net,{0:outside},"gram_lu")
    assert torch.equal(net(h),h)


def test_assembled_after_freeze_control_roundtrip(net):
    a=np.eye(4)*.6
    b=np.roll(a,1,0)
    # New series, including a custom fold and a complement write.
    program=[I("zip",2,0,1,"heat"), I("zip",3,2,1,"phase"),
             I("rows",4,3,3,reduce="min")]
    h=pack(net,{0:a,1:b},program)
    h[:,17:net.prefix]=h[:,17:net.prefix].float().double()+.05
    x,_=run(net,h)
    heat=np.exp(-.6*(a*a+b*b)+.32*a*b)
    y=np.sin(1.5*heat)*np.exp(-.25*(heat-.6*b)**2)
    close(x[0,4],y.min(1)[:,None].repeat(4,axis=1))
    h[0,17]=1.5
    assert net(h)[0,16]==0


def test_sparse_layout_matches_masked_dense(net):
    rng=np.random.default_rng(53)
    n,d=13,4
    idx=np.array([rng.choice(n,d,replace=False) for _ in range(n)])
    r=np.arange(n)[:,None]
    val=rng.uniform(-.35,.35,(n,d))
    support=rng.uniform(size=(n,d))>.3
    support[-1]=False
    dense=np.zeros((n,n))
    mask=np.zeros_like(dense,dtype=bool)
    dense[r,idx]=val
    mask[r,idx]=support
    v=rng.uniform(-.35,.35,(n,1))
    full={0:(dense,mask),1:v.repeat(n,1)}
    small={0:(val,support),1:v.repeat(d,1)}
    ids=torch.tensor(idx)
    codes=["survival","nonlinear_walk","row_max"]
    h=torch.cat([pack(net,full,k) for k in codes])
    hs=torch.cat([frame(net,small,key=net.bank.keys[list(library()).index(k)],neighbors=ids)
                  for k in codes])
    x,s=run(net,h)
    ok,z,p=unpack(net,net.sparse(hs,ids.expand(len(codes),-1,-1)),ids)
    assert ok.all()
    close(z[:,1:3,:,0],x[:,1:3,:,0])
    close(p[:,1:3,:,0],s[:,1:3,:,0])
    bad=frame(net,small,key=net.bank.keys[0],neighbors=ids)
    assert net.sparse(bad,ids[None])[0,16]==0


def test_failed_operations_and_bad_cues_do_not_write(net):
    a=torch.eye(4,dtype=torch.double)
    key=net.bank.keys
    bad=[frame(net,{0:a},key=torch.zeros_like(key[0])),
         frame(net,{0:a},key=.7*key[0]+.5*key[1]+.5*key[2]+.1*key[3]),
         frame(net,{0:a,1:a},key=key[0]+key[1]),
         pack(net,{0:a,1:a*5},"plus_times"),
         pack(net,{0:a*.7},"lu"),
         pack(net,{0:a,1:a},[
             I("zip",2,0,1,"add"),I("zip",2,2,1,"product")])]
    h=torch.cat(bad)
    assert torch.equal(net(h),h)
    assert torch.equal(net.routed(h),h)
    noisy=frame(net,{0:a,1:a},key=key[0]+.12*key[7])
    close(run(net,noisy)[0][0,2],a.numpy())


def test_install_new_law_and_program():
    m=build_machine()
    frozen=m.bank.directions.clone()
    old=m.bank.readout.clone()
    replace_law(m,15,lambda z: np.sin(z[:,0]*z[:,1]))
    m.install(14,[I("zip",2,0,1,"long_v")])
    assert torch.equal(frozen,m.bank.directions)
    assert torch.equal(old[:,:15],m.bank.readout[:,:15])
    a=np.eye(4)*.7
    close(run(m,pack(m,{0:a,1:a},"intersection"))[0][0,2],np.sin(a*a))


def test_fused_cpu_same_model(net):
    cpu=accelerated(net,2)
    a=torch.rand((11,11),dtype=torch.double)*.2
    h=torch.cat([pack(net,{0:a,1:a},k) for k in
                 ["plus_times","pendulum","nonlinear_walk","kernel_fold"]])
    torch.testing.assert_close(cpu.routed(h),net(h),atol=2e-10,rtol=0.)



def test_sparse_minimum_no_sentinel_cancellation(net):
    v=np.array([[0.,.12345678901234,0.],[0.,0.,0.],[-.723456789012,0.,0.]])
    p=(v!=0)
    for kind in ["min","max"]:
        x,s=run(net,pack(net,{0:(v,p)},[I("rows",2,0,0,reduce=kind)]))
        np.testing.assert_array_equal(x[0,2,:,0],[v[0,1],0.,v[2,0]])
        np.testing.assert_array_equal(s[0,2,:,0],[True,False,True])


def test_after_freeze_triangle_walks_and_indexing(net):
    # Accumulate two-hop counts only where a closing edge exists, then sum both axes.
    a=np.array([[0,1,1,0],[1,0,1,0],[1,1,0,1],[0,0,1,0.]])
    steps=[I("mxm",1,0,0,"one",mask=0,replace=True),
           I("rows",1,1,1,reduce="add"), I("rows",2,1,1,ta=True)]
    x,_=run(net,pack(net,{0:(a,a)},steps))
    close(x[0,2],np.full_like(a,6.))
    # Row/column selection matrices are supplied through the activation.
    idx=[2,1,1,0]
    left=np.eye(4)[idx]
    vals=np.arange(16.).reshape(4,4)
    steps=[I("mxm",3,1,0,"second"),I("mxm",2,3,1,"first",tb=True)]
    x,_=run(net,pack(net,{0:vals,1:(left,left)},steps))
    close(x[0,2],vals[idx][:,idx])


def test_union_and_controlled_refusal(net):
    x=np.array([[.2,.4],[.3,0.]])
    y=np.array([[.1,.5],[.7,0.]])
    p=np.array([[1,0],[1,0]])
    q=np.array([[0,1],[1,0]])
    values,s=run(net,pack(net,{0:(x,p),1:(y,q)},[I("union",2,0,1,"sub")]))
    close(values[0,2],np.array([[.2,.5],[-.4,0.]]))
    close(s[0,2],p|q)
    with pytest.raises(ValueError):
        pack(net,{0:x},[I("rows",2,0,0,reduce="wave")])
    with pytest.raises(ValueError):
        pack(net,{0:x},[I("zip",2,0,1)]*13)
    with pytest.raises(ValueError):
        pack(net,{0:x},[I("zip",9,0,1)])


def test_stopping_only_advances_the_current_instruction(net):
    # One vector is stationary immediately. The other starts with zero distances
    # and has to propagate support even though no value changes.
    n=6
    adj=np.eye(n,k=-1)
    value=np.zeros_like(adj)
    program=[I("mxv",1,0,1,"add","min",accum="min",repeat=0),
             I("zip",2,1,1,"one")]
    h=[]
    for present in (np.ones_like(adj),np.eye(n)[[0]].T.repeat(n,axis=1)):
        h.append(pack(net,{0:(value,adj),1:(value,present)},program))
    x,p=run(net,torch.cat(h))
    assert p[:,1:3].all()
    assert (x[:,2]==1).all()


def test_range_guard_for_custom_fold_and_scalar_overflow(net):
    a=np.ones((4,4))
    # First term of the fold is 2, outside the next input box.
    invalid=pack(net,{0:a,1:a},[I("mxm",2,0,1,"add","wave")])
    overflow=pack(net,{0:a*50000,1:a*40000},[I("zip",2,0,1,"add")])
    h=torch.cat((invalid,overflow))
    assert torch.equal(net(h),h)
    assert torch.equal(net.routed(h),h)
