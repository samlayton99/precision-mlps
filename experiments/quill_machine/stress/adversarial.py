"""Probe control, domain, and dynamical failures without changing the snapshot."""
import numpy as np
import torch

from .common import I, SEED, load, accelerated, delta, frame, save, unpack
from .workloads import cases


def dynamics(base, fast):
    # The ordinary 12-row tape supplies n repeated applications per row.
    rows=[]
    for n in (2,4,6,7,8,9,10,12):
        program=[I("zip",0,0,1,"flux",repeat=0)]*12
        # x=0 is a true equilibrium for all y, stable for y<0, unstable for y>0.
        attrs=np.broadcast_to(np.linspace(-1,1,n*n).reshape(n,n),(n,n))
        h=torch.cat([frame(base,{0:np.zeros_like(attrs),1:w},program=program)
                     for w in (np.ones_like(attrs),attrs.copy())])
        outcomes={}
        for kind,fn in [("dense",base),("routed",base.routed),("native",fast.routed)]:
            ok,values,_=unpack(base,fn(h))
            z=values[1,0].numpy()
            outcomes[kind]=dict(all_accepted=bool(ok.all()),
                    zero_at_y1=float(values[0,0,-1,-1]), max_over_grid=float(abs(z).max()),
                    above_1e_6=int((abs(z)>1e-6).sum()), above_0_1=int((abs(z)>.1).sum()),
                    stable_max=float(abs(z[attrs<0]).max()))
        # A different legal program, preserving a zero output with a valued
        # write mask. The tradeoff is that "nonzero" also has a dead band.
        masked=[I("zip",0,0,1,"flux",repeat=0,mask=0,valued=True)]*12
        x=np.zeros_like(attrs)
        x[0,0]=1e-12
        h=frame(base,{0:x,1:np.ones_like(x)},program=masked)
        ok,v,_=unpack(base,base.routed(h))
        assert ok.all()
        ref=x.copy()
        for _ in range(12*n):
            ref=np.sin(1.4*ref)
        rows.append(dict(n=n,steps=12*n,paths=outcomes,
                         mask_zero=float(v[0,0,-1,-1]),mask_tiny=float(v[0,0,0,0]),truth_tiny=float(ref[0,0])))
    return rows


def control(base):
    rng=np.random.default_rng(SEED+99)
    x=torch.tensor(rng.standard_normal((100000,16)))
    random=x/torch.linalg.vector_norm(x,dim=1,keepdim=True)
    unknown=int((base.bank.flags(random)[:,:15].sum(1)>0).sum())
    query_ids=np.arange(len(x))%15
    q=base.bank.keys[query_ids]
    recall={}
    for scale in (.12,.25,.5,.75,1.):
        pred=base.bank.flags(q+scale*random)
        silent=int((pred.sum(1)==0).sum())
        right=int((pred.argmax(1)==torch.tensor(query_ids)).logical_and(pred.sum(1)>0).sum())
        recall[str(scale)]=dict(right=right,silent=silent,wrong=len(x)-right-silent)
    # Supplying the original operator number + 1 maps to another valid command.
    h=frame(base,{0:np.full((2,2),.5),1:np.full((2,2),.3)},program=[I("zip",2,0,1,"product")])
    rows=[]
    for eps in (0,.25,.28,.30,.5,.72,1.):
        a=h.clone()
        a[0,17+4]+=eps
        ok,y,_=unpack(base,base(a))
        rows.append(dict(offset=eps,status=float(ok[0]),value=float(y[0,2,0,0])))
    return dict(samples=len(x),unrelated_activations=unknown,noisy=recall,tape=rows)


def semantics(m):
    eps=np.array([0.,1e-12,2.**-32,1.5*2.**-32,2.**-31,1.e-8])
    h=torch.cat([frame(m,{0:np.array([[a]]),1:np.zeros((1,1))},program=[
        I("zip",2,0,1,"gt")]) for a in eps])
    ok,z,_=unpack(m,m(h))
    comparisons=[dict(delta=a,expected=int(a>0),value=float(v),status=float(s))
                 for a,v,s in zip(eps,z[:,2,0,0],ok)]
    # Receiver rows. Reachable negative cycle 0->1->0 has total cost -1.
    neg=np.array([[0.,-2.],[1.,0.]])
    reach=np.array([[1.,1.],[0.,0.]])
    h=frame(m,{0:(neg,neg!=0),1:(np.zeros_like(neg),reach)},key=m.bank.keys[3])
    ok,v,_=unpack(m,m(h))
    cycle=dict(status=float(ok.item()),distances=v[0,1,:,0].tolist())
    # Non-associative QUILL fold. Reversing the inner order leaves the set of pairs intact.
    rng=np.random.default_rng(SEED)
    a,b=rng.uniform(-1,1,(2,6,6))
    q=torch.cat([frame(m,{0:u.copy(),1:v.copy()},key=m.bank.keys[13])
                 for u,v in ((a,b),(a[:,::-1],b[::-1]))])
    status,v,_=unpack(m,m(q))
    assert status.all()
    truth=[]
    for order in (range(6),range(5,-1,-1)):
        prev=None
        for j in order:
            u,w=a[:,j:j+1],b[j:j+1,:]
            y=np.exp(-.6*(u*u+w*w)+.32*u*w)
            prev=y if prev is None else np.cos(1.2*prev*y+.25*y)*np.exp(-.35*(prev*prev+y*y))
        truth.append(prev)
    return dict(comparisons=comparisons,negative_cycle=cycle,
                reorder_difference=delta(v[0,2],v[1,2]),order_specific_error=delta(v[:,2],truth))


def domain(m):
    rng=np.random.default_rng(SEED+2)
    rows=[]
    for n in (2,4,8,16):
        for scale in (.05,.15,.3,.5,1.):
            # Fixed condition number 1: independently rotated 2D blocks.
            h=[]
            for i in range(40):
                angle=rng.uniform(-scale,scale)*np.pi/2
                c,s=np.cos(angle),np.sin(angle)
                x=np.kron(np.eye(n//2),[[c,-s],[s,c]])
                h.append(frame(m,{0:x},key=m.bank.keys[6]))
            batch=torch.cat(h)
            ok,vals,_=unpack(m,m.routed(batch))
            packed=vals[:,0]
            actual=(torch.tril(packed,-1)+torch.eye(n))@torch.triu(packed)
            original=unpack(m,batch)[1][:,0]
            err=torch.linalg.matrix_norm(actual-original)/np.sqrt(n)
            good=ok.bool()
            rows.append(dict(n=n,max_degrees=scale*90,total=len(h),accepted=int(good.sum()),
                             # Last pivot isn't used in a division, so n=2 only needs c>=.8.
                             actual_pivot_domain=int((original[:,0,0]>=(.8 if n==2 else 1/1.2)).sum()),
                             worst_accepted=float(err[good].max()) if good.any() else None))
    # Repeated Chebyshev recurrence on small non-normal matrices. Compare
    # rejections to references that actually send out-of-box operands into QI.
    counts=[]
    for n in (2,4,8,16):
        sample=[list(cases(n,SEED+j,symmetric=False))[-1] for j in range(16)]
        frames=torch.cat([frame(m,t.data,program=t.program) for t in sample])
        ok,v,_=unpack(m,m.routed(frames))
        reference=np.stack([t.answers[4] for t in sample])
        a=np.stack([t.data[0] for t in sample])
        attempted=np.stack([a,2*a@a-np.eye(n),4*a@a@a-3*a])
        exceed=(abs(attempted).max(axis=(0,2,3))>1+1e-9)
        counts.append(dict(n=n,total=len(sample),rejected=int((ok==0).sum()),
                           outside=int(exceed.sum()),accepted_errors=int(((abs(v[:,4].numpy()-reference).max((1,2))>1e-9)&(ok.numpy()==1)).sum())))
    # Dense guardrails and an in-domain ill-conditioned solve surrogate.
    data={}
    for name,a,prog in [
        ("overflow",np.full((3,3),50000.),[I("zip",0,0,0,"add")]),
        ("singular_final",np.diag([1.,1.,0.]),[I("lu",0,0,0,"schur")]),
        ("zero_pivot",np.eye(3)[[1,0,2]],[I("lu",0,0,0,"schur")]),
        ("oversized_fold",np.ones((3,3)),[I("mxm",1,0,0,"add","heat")])]:
        h=frame(m,{0:a},program=prog)
        result=m(h)
        data[name]={"status":float(result[0,16]),"no_payload_change":torch.equal(h[:,m.prefix:],result[:,m.prefix:])}
    return dict(rotation=rows,nonnormal=counts,checks=data)


@torch.inference_mode()
def main():
    base=load()
    fast=accelerated(base)
    stats=dict(dynamics=dynamics(base,fast),control=control(base),semantics=semantics(base),domain=domain(base))
    save("adversarial",**stats)
    print(stats["control"],stats["semantics"],stats["domain"]["nonnormal"])


if __name__=="__main__":
    main()
