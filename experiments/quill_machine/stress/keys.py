"""Fresh, paired address stress test for a stricter inference-time rejection rule."""
import torch
from torch import Tensor
from torch.nn.functional import relu

from .common import SEED, OUT, save, load
from .catalog import export
from .protected import Protected


class Guarded(Protected):
    @torch.jit.export
    def match(self,q: Tensor) -> Tensor:
        # The codebook has magnitude .25 per component. Any L2 perturbation
        # <=.12 leaves every magnitude >=.13. Penalize ambiguity below .125.
        x=relu(q*8.+1.)-relu(q*8.-1.)-1.
        deficit=relu(.125-relu(q)-relu(-q)).sum(1,True)
        t=x@self.signs.T-13.5-4096.*deficit
        for gain in (131072.,262144.,262144.):
            a=t*gain
            t=relu(a)-relu(a-1.)
        return t


def metrics(model,q,ids):
    # Caller supplies no input data. Score only the program selector.
    flags=torch.cat([model.match(z) for z in q.split(64)])
    assert (flags.sum(1)<=1).all() and ((flags==0)|(flags==1)).all()
    accepted=flags.sum(1)>0
    right=int((accepted & (flags.argmax(1)==ids)).sum()) if ids is not None else 0
    return dict(n=len(q),correct=right,wrong=int(accepted.sum())-right,silent=int((~accepted).sum()))


@torch.inference_mode()
def main():
    base=load()
    old=torch.jit.load(str(OUT/"protected.pt"))
    guarded=Guarded(base,old.dictionary,old.words)
    guarded.signs.copy_(old.signs)
    net,stats=export(guarded,"guarded.pt")
    gen=torch.Generator().manual_seed(SEED+900)
    def random_direction(n):
        r=torch.randn(n,16,dtype=torch.double,generator=gen)
        return r/torch.linalg.vector_norm(r,dim=1,keepdim=True)
    ids=torch.randint(len(net.signs),(4096,),generator=gen)
    clean=net.signs[ids]/4.
    noise=random_direction(len(ids))
    flipped=clean.clone()
    flipped[torch.arange(len(ids)),torch.randint(16,(len(ids),),generator=gen)]*=-1
    missing=clean.clone()
    missing[:,0]=0.
    pairs={str(s):(clean+s*noise,ids) for s in (.12,.25,.5,.75)}
    pairs.update(flip=(flipped,ids),erasure=(missing,ids),null=(random_direction(20000),None))
    stats["paired"]={name:dict(protected=metrics(old,q,ref),guarded=metrics(net,q,ref))
                     for name,(q,ref) in pairs.items()}
    # Complete check on every valid key with every single sign reversed.
    for i in range(16):
        q=net.signs/4.
        q[:,i]*=-1
        assert torch.equal(net.recall(q),net.dictionary[net.words.long()].flatten(1))
    stats["single_bit_correct"]=len(net.signs)*16
    print(stats)
    save("keys",catalog=stats)


if __name__=="__main__":
    main()
