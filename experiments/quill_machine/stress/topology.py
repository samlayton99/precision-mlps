"""Equal edge counts but different propagation distance. Timings exclude packing."""
import numpy as np
import torch
from .common import load, accelerated, timed, frame, unpack, save, delta


@torch.inference_mode()
def main():
    base=load()
    model=accelerated(base)
    out=[]
    for n in (128,512,2048,4096):
        vertices=np.arange(n)
        for name,parent in (("star",np.zeros(n,dtype=int)),("tree",np.maximum(0,(vertices-1)//2)),
                            ("chain",np.maximum(0,vertices-1))):
            valid=torch.ones(n,1,dtype=torch.double)
            valid[0]=0
            idx=torch.tensor(parent[:,None])
            h=frame(base,{0:(torch.ones_like(valid),valid),1:(torch.zeros_like(valid),1-valid)},
                    key=base.bank.keys[3],neighbors=idx)
            if name=="star":
                truth=np.ones(n)
                truth[0]=0
            elif name=="tree":
                truth=np.floor(np.log2(vertices+1))
            else:
                truth=vertices
            y,t=timed(model.sparse,h,idx[None])
            ok,v,p=unpack(base,y,idx)
            error=delta(v[0,1,:,0],truth)
            assert ok.all() and p[0,1].all() and error==0
            out.append(dict(n=n,shape=name,edges=n-1,expected_rounds=int(truth.max())+1,
                            max_abs=error,**t))
            print(n,name,t["median_ms"],flush=True)
        save("topology",rows=out)


if __name__=="__main__":
    main()
