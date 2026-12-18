"""Experimental program ROM in front of the unmodified machine's direct input."""
from time import perf_counter

import numpy as np
import torch
from torch import nn, Tensor
from torch.nn.functional import relu

from .common import I, OUT, SEED, delta, digest, load, save, timed
from src.quill_machine import assemble, frame, unpack


def addresses(count):
    """Use unit vectors with 16 signed coordinates. Shuffle for the occupancy sweep."""
    if not 1 <= count <= 65536:
        raise ValueError("This design uses 16 binary coordinates")
    numbers = np.random.default_rng(SEED).permutation(65536)[:count]
    bits = (numbers[:,None] >> np.arange(16)) & 1
    return torch.tensor(2*bits-1, dtype=torch.double)


class Catalog(nn.Module):
    """Small integer dictionary indices, linear matching and ReLU decoding.

    The wrapper never uses a predicted integer to index program code. The decoded
    program is an ordinary activation. The original 15 keys remain in the child
    but the wrapper always drives its direct input, so they are not counted.
    """
    def __init__(self, machine, dictionary, codes):
        super().__init__()
        self.machine=machine
        self.prefix=machine.prefix
        self.register_buffer("signs",addresses(len(codes)))
        self.register_buffer("words",codes.double())
        self.register_buffer("dictionary",dictionary.double())
        self.register_buffer("levels",torch.arange(len(dictionary),dtype=torch.double))

    @torch.jit.export
    def match(self, q: Tensor) -> Tensor:
        # Within 1/8 in each coordinate the original sign is restored exactly.
        x=relu(q*8.+1.)-relu(q*8.-1.)-1.
        score=x@self.signs.T
        # At most one code can have score >15.5. Reject uncertain directions.
        t=score-15.5
        for gain in (131072.,262144.,262144.):
            a=t*gain
            t=relu(a)-relu(a-1.)
        return t

    @torch.jit.export
    def recall(self, q: Tensor) -> Tensor:
        ids=self.match(q)@self.words
        diff=ids.unsqueeze(-1)-self.levels
        return (relu(1.-relu(diff)-relu(-diff))@self.dictionary).flatten(1)

    @torch.jit.export
    def enter(self, h: Tensor) -> Tensor:
        program=self.recall(h[:,:16])
        direct=self.machine.bank.keys[15:16].expand(h.size(0),-1)
        return torch.cat((direct,h[:,16:17],program,h[:,self.prefix:]),1)

    def forward(self,h: Tensor) -> Tensor:
        return self.machine(self.enter(h))

    @torch.jit.export
    def routed(self,h: Tensor) -> Tensor:
        return self.machine.routed(self.enter(h))


def encode(machine,programs):
    """Compile a dictionary of shared instruction rows. No duplicate programs."""
    pages=torch.stack([assemble(pg,machine.registers,machine.capacity) for pg in programs])
    dictionary, ids=torch.unique(pages.reshape(-1,machine.fields),dim=0,return_inverse=True)
    if dictionary[0].count_nonzero():
        dictionary=torch.cat((torch.zeros_like(dictionary[:1]),dictionary))
        ids+=1
    codes=ids.reshape(len(programs),machine.capacity)
    if len(torch.unique(codes,dim=0))!=len(programs):
        raise ValueError("Duplicate program")
    return Catalog(machine,dictionary,codes)


def export(net,file):
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/file
    torch.jit.script(net.eval()).save(str(path))
    return torch.jit.load(str(path)),dict(bytes=path.stat().st_size,sha256=digest(path))


def synthetic(machine, count):
    # Each of 8 stages applies one of four operators to the previous result
    # and a second register, cycling over registers 1..4. No ignored steps.
    laws=("product","heat","wave","flux")
    pg=[I("zip",0,0,j,fn).encode(machine.registers) for j in range(1,5) for fn in laws]
    dictionary=torch.tensor([[0]*machine.fields]+pg)
    nums=np.random.default_rng(SEED+1).permutation(65536)[:count]
    digits=(nums[:,None] >> (2*np.arange(8))) & 3
    codes=np.zeros((count,machine.capacity),dtype=int)
    codes[:,:8]=1+4*(np.arange(8)%4)+digits
    return Catalog(machine,dictionary,torch.tensor(codes)),digits


def reference(digits, data):
    x=np.broadcast_to(data[0],(len(digits),4))
    for i,d in enumerate(digits.T):
        y=data[1+i%4]
        options=(x*y, np.exp(-.6*(x*x+y*y)+.32*x*y),
                 np.cos(1.2*x*y+.25*y)*np.exp(-.35*(x*x+y*y)),
                 np.sin(x*(1+.4*y)))
        x=np.choose(d[:,None],options)
    return x


def key_stress(model):
    rng=np.random.default_rng(SEED+12)
    n=len(model.signs)
    ids=rng.integers(0,n,512)
    keys=model.signs[ids]/4.
    noise=rng.normal(size=(len(ids),16))
    noise=torch.tensor(noise/np.linalg.norm(noise,axis=1,keepdims=True))
    flip=keys.clone()
    flip[:,0]*=-1
    variants={str(radius):keys+noise*radius for radius in (.12,.25,.5,.75)}
    variants["one_bit_flip"]=flip
    variants["unrelated_unit"]=noise
    out={}
    for name,q in variants.items():
        hits=torch.cat([model.match(part)@model.words for part in q.split(32)])
        silent=int((hits==0).all(1).sum())
        right=int((hits==model.words[ids]).all(1).sum())
        out[name]=dict(samples=len(ids),correct=right,silent=silent,wrong=len(ids)-silent-right)
    return out


def measure(count,machine):
    catalog,digits=synthetic(machine,count)
    raw_size=sum(t.numel()*t.element_size() for t in catalog.buffers())
    net,stats=export(catalog,"capacity.pt")
    stats.update(slots=count,stored_tensor_bytes=raw_size,
                 unique_tapes=int(len(np.unique(digits,axis=0))))
    # The materialized word table, with its 12 slots, contains each command.
    # The validation below uses no Python execution of its instruction codes.
    rng=np.random.default_rng(SEED+25)
    data=rng.uniform(-.85,.85,(5,4))
    ref=reference(digits,data)
    h=frame(machine,{i:v.reshape(2,2) for i,v in enumerate(data)},key=machine.bank.keys[15])
    h[:,:16]=net.signs[0]/4
    _,stats["ms_recall"]=timed(net.recall,h[:,:16],repeats=9)
    _,stats["ms_single"]=timed(net.routed,h,repeats=7)
    stats["stress"]=key_stress(net)
    # Check every stored tape and run it on four numeric pairs (one 2x2 input).
    # A full catalog is expensive to scan. Stream batches to bound workspace.
    start=perf_counter()
    results=[]
    ok_count=0
    for i in range(0,count,64):
        keys=net.signs[i:i+64]/4
        request=h.expand(len(keys),-1).clone()
        request[:,:16]=keys
        entered=net.enter(request)
        expected=net.dictionary[net.words[i:i+len(keys)].long()].flatten(1)
        assert torch.equal(entered[:,17:net.prefix],expected)
        result=net.machine.routed(entered)
        ok,x,p=unpack(machine,result)
        assert p[:,0].all()
        ok_count+=int(ok.sum())
        results.append(x[:,0].flatten(1).numpy())
    stats["all_seconds"]=perf_counter()-start
    stats["accepted"]=ok_count
    res=np.vstack(results)
    row_error=np.max(abs(res-ref),1)
    stats["correct"]=int((row_error<1e-9).sum())
    stats["max_error"]=float(row_error.max())
    stats["unique_outputs"]={str(d):int(len(np.unique(res.round(d),axis=0))) for d in (6,9,12)}
    # A sample goes through the strict path as well.
    ids=np.linspace(0,count-1,min(32,count),dtype=int)
    q=h.repeat(len(ids),1)
    q[:,:16]=net.signs[ids]/4
    valid,x,_=unpack(machine,net(q))
    assert valid.all()
    stats["strict_sample_max"]=delta(x[:,0].flatten(1),ref[ids])
    return stats


@torch.inference_mode()
def main():
    machine=load()
    rows=[]
    for count in [16,256,4096,16384,65536]:
        row=measure(count,machine)
        rows.append(row)
        print(count,row["bytes"],row["all_seconds"],row["accepted"],row["correct"],
              row["max_error"],row["unique_outputs"],flush=True)
        save("capacity",rows=rows)


if __name__=="__main__":
    main()
