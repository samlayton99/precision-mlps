"""Compare a fully occupied address space with error-detecting and correcting keys."""
import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import relu

from .catalog import Catalog, encode, export, key_stress, synthetic, reference
from .common import I, SEED, delta, load, save, timed, frame, unpack
from .workloads import cases
from src.quill_machine import library


def separated_signs():
    # Length-16 binary words with even parity and XOR of occupied positions = 0.
    # Two codewords cannot differ in one or three bits by parity. Flipping
    # two distinct positions violates the XOR test. Minimum distance is four.
    rows=np.arange(65536)[:,None]
    positions=np.arange(16)
    binary=(rows>>positions)&1
    even=(binary.sum(1)%2)==0
    clean=even & (np.bitwise_xor.reduce(binary*positions,axis=1)==0)
    signs=2*binary[clean]-1
    assert signs.shape==(2048,16)
    return torch.tensor(signs[np.random.default_rng(SEED).permutation(2048)],dtype=torch.double)


class Protected(Catalog):
    @torch.jit.export
    def match(self,q: Tensor) -> Tensor:
        x=relu(q*8.+1.)-relu(q*8.-1.)-1.
        # Full match has score 16, one sign error 14, two errors 12.
        # The threshold rejects two errors. Distances >= 4 ensure uniqueness.
        t=x@self.signs.T-13.5
        for gain in (131072.,262144.,262144.):
            a=t*gain
            t=relu(a)-relu(a-1.)
        return t


@torch.inference_mode()
def main():
    machine=load()
    named=list(cases(4,SEED))
    programs=[*library().values()]+[t.program for t in named]
    labels=list(library())+[t.name for t in named]
    size=2048-len(programs)
    _,digits=synthetic(machine,size)
    ops=("product","heat","wave","flux")
    programs += [[I("zip",0,0,1+i%4,ops[d]) for i,d in enumerate(row)] for row in digits]
    base=encode(machine,programs)
    protected=Protected(machine,base.dictionary,base.words)
    protected.signs.copy_(separated_signs())
    net,stats=export(protected,"protected.pt")
    stats.update(labels=labels,synthetic_count=size)
    clean=net.signs/4.
    assert torch.equal(net.match(clean),torch.eye(len(clean),dtype=torch.double))
    # Check every key in every single-sign direction. Verify that the true
    # tape was restored, not just that an address activated.
    one=two=0
    for start in range(0,len(clean),8):
        idx=torch.arange(start,start+8).repeat_interleave(16)
        a=clean[idx].clone()
        i=torch.arange(len(idx))
        a[i,i%16]*=-1
        target=net.dictionary[net.words[idx].long()].flatten(1)
        assert torch.equal(net.recall(a),target)
        one+=len(idx)
        a[i,(i+1)%16]*=-1
        assert net.match(a).count_nonzero()==0
        two+=len(idx)
    stats.update(single_bit_correct=one,adjacent_two_bit_rejected=two)
    stats["stress"]=key_stress(net)
    # Execute every slot after a sign flip. Named slots are compared with the
    # original direct instruction pathway. Synthetic slots use NumPy references.
    named_frames=[]
    default={0:np.eye(4)*.92,1:np.eye(4)*.8,3:np.eye(4)}
    for j,pg in enumerate(programs[:len(labels)]):
        args=default if j<len(library()) else named[j-len(library())].data
        named_frames.append(frame(machine,args,program=pg))
    h=torch.cat(named_frames)
    target=machine.routed(h)
    assert target[:,16].all()
    h[:,:machine.prefix]=0.
    h[:,:16]=clean[:len(labels)]
    h[:,0]*=-1
    actual=net.routed(h)
    assert torch.equal(actual,target)
    stats["named_replay"]=len(labels)
    stats["ms_recall"]=timed(net.recall,clean[:1],repeats=9)[1]
    data=np.random.default_rng(SEED+25).uniform(-.85,.85,(5,4))
    ref=reference(digits,data)
    frame0=frame(machine,{i:v.reshape(2,2) for i,v in enumerate(data)},key=machine.bank.keys[15])
    outputs=[]
    for q in clean[len(labels):].split(64):
        h=frame0.repeat(len(q),1)
        h[:,:16]=q
        h[:,0]*=-1
        status,y,p=unpack(machine,net.routed(h))
        assert status.all() and p[:,0].all()
        outputs.append(y[:,0].flatten(1).numpy())
    stats["numeric_error"]=delta(np.vstack(outputs),ref)
    assert stats["numeric_error"]<1e-9
    print(stats)
    save("protected",catalog=stats)


if __name__=="__main__":
    main()
