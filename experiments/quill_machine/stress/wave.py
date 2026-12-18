"""Large dense nonlinear contractions. One measured call per size after small warmups."""
from time import perf_counter

import numpy as np
import torch

from .common import I, SEED, load, frame, unpack, accelerated, peak_mib, save, delta


def reference(a,b):
    out=np.zeros((len(a),len(a)))
    for u,v in zip(a.T,b):
        x=u[:,None]
        out+=np.cos(1.2*x*v+.25*v)*np.exp(-.35*(x*x+v*v))
    return out


@torch.inference_mode()
def main():
    model=accelerated(load(),4)
    rows=[]
    for n in (16,16,128,256,512):
        rng=np.random.default_rng(SEED+n)
        a,b=rng.uniform(-.95,.95,(2,n,n))
        h=frame(model,{0:a,1:b},program=[I("mxm",2,0,1,"wave","add")])
        t=perf_counter()
        y=model.routed(h)
        seconds=perf_counter()-t
        ok,x,p=unpack(model,y)
        assert ok.item() and p[0,2].all()
        t=perf_counter()
        ref=reference(a,b)
        ref_seconds=perf_counter()-t
        err=delta(x[0,2],ref)
        assert err<1e-9
        if n>16:
            rows.append(dict(n=n,terms=n**3,seconds=seconds,numpy_seconds=ref_seconds,
                             max_abs=err,bytes=h.numel()*8,peak_mib=peak_mib()))
            print(rows[-1],flush=True)
            save("wave",rows=rows)


if __name__=="__main__":
    main()
