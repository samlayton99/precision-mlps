"""Vary tape length alone. Compare stable dynamics with an unstable fixed point."""
import io
import numpy as np
from scipy.special import ellipj
import torch

from .common import I, delta, frame, load, save, timed, unpack
from src.quill_machine import Machine


def steps(t,damped=False):
    seq=[]
    for j in range(t):
        start=2*(j%2)
        stop=2-start
        seq.extend(I("zip",stop+i,start,start+1,("damped" if damped else "forward")+suffix)
                   for i,suffix in enumerate(("_q","_v")))
    return seq


def pendulum(v,steps):
    # q(0)=0, v(0)=v. Parameter m=(v/2)^2. Substitution gives q''=-sin(q).
    sn,cn,_,_=ellipj(.5*steps,(v/2)**2)
    return 2*np.arcsin(v/2*sn),v*cn


def probe(base,length):
    m=Machine(base.bank,capacity=length)
    m.memory.view(16,length,13)[:,:min(length,12)] = base.memory.view(16,12,13)[:,:min(length,12)]
    buf=io.BytesIO()
    torch.jit.save(torch.jit.script(m),buf)
    model_bytes=buf.tell()
    buf.seek(0)
    model=torch.jit.load(buf)
    for name,w in base.bank.state_dict().items():
        assert torch.equal(w,model.bank.state_dict()[name])
    v=np.array([[.13,-.42],[.71,-.27]])
    t=length//2
    pg=steps(t)
    hp=frame(model,{0:np.zeros_like(v),1:v},program=pg)
    # Identical law applied for 'length' steps, in place. Positions are:
    # the mathematical zero fixed point, a nearby orbit, and two stable basins.
    x=np.array([[0.,1e-10],[.2,-.35]])
    hf=frame(model,{0:x,1:np.ones_like(x)},program=[I("zip",0,0,1,"flux")]*length)
    h=torch.cat((hp,hf))
    y,tm=timed(model.routed,h)
    dense=model(h)
    ok,z,p=unpack(model,y)
    assert ok.all()
    observed=z[0,2*(t%2):2*(t%2)+2]
    ref=np.stack(pendulum(v,t))
    # For nonzero entries the reference converges to stable values. At 0 the
    # exact iterate is identically 0 for every step.
    actual=z[1,0].numpy()
    reference=x.copy()
    for _ in range(length):
        reference=np.sin(1.4*reference)
    errors=np.abs(actual-reference)
    return dict(commands=length,bytes=model_bytes,activation_bytes=hp.numel()*8,ms=tm,
                pendulum_steps=t,pendulum_error=delta(observed,ref),
                zero_actual=float(actual[0,0]),zero_strict=float(unpack(model,dense)[1][1,0,0,0]),
                nearby_error=float(errors[0,1]),stable_error=float(errors[1].max()),
                strict_routed_delta=delta(dense,y),status=ok.tolist())


@torch.inference_mode()
def main():
    base=load()
    try:
        frame(base,{0:np.ones((2,2))},program=[I("zip",0,0,0)]*13)
    except ValueError as exc:
        overflow=str(exc)
    else:
        raise AssertionError("13-command tape unexpectedly accepted")
    rows=[]
    for length in (2,12,24,32,48,64,72,80,88,96,112,128,256,512,1024):
        row=probe(base,length)
        rows.append(row)
        print(length, row["pendulum_error"],row["zero_actual"],row["zero_strict"],
              row["stable_error"],row["ms"]["median_ms"],flush=True)
        save("depth",baseline_13=overflow,rows=rows)


if __name__=="__main__":
    main()
