"""One activation-programmed recurrent matrix network, strict and sparsely evaluated."""
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn.functional import relu

from .program import FIELDS, FUNCTIONS, assemble, library

# Signed gates are exact on the declared state domain. Their offset is zero
# when enabled, so selecting a small number does not subtract large quantities.
def gate(x: Tensor, b: Tensor) -> Tensor:
    offset = (b-1.) * 1073741824.
    return relu(x+offset)-relu(-x+offset)


def pos(x: Tensor) -> Tensor:
    # Saturate before amplification, even when a long row sum overflowed.
    # The transition band for near-zero comparisons is [2^-32,2^-31].
    t = (relu(x)-relu(x-1.))*4294967296.
    return relu(t-1.)-relu(t-2.)


def bit(x: Tensor) -> Tensor:
    return pos(relu(x)+relu(-x))


def both(x: Tensor, y: Tensor) -> Tensor:
    return relu(x+y-1.)


def either(x: Tensor, y: Tensor) -> Tensor:
    return x+relu(y-x)


def eq(x: Tensor, k: float) -> Tensor:
    # Inputs here are integer codes.
    return relu(1.-relu(x-k)-relu(k-x))


def control(x: Tensor, codes: Tensor) -> Tensor:
    d = x.unsqueeze(-1)-codes
    return relu(1.-relu(d)-relu(-d))


def limit(x: Tensor, radius: float) -> Tensor:
    return x - relu(x-radius) + relu(-x-radius)


def maximum(x: Tensor, p: Tensor) -> Tensor:
    """Carry absent entries separately, so no large sentinel enters a subtraction."""
    while x.size(-1) > 1:
        end = x.size(-1)//2*2
        left, right = x[..., :end:2], x[..., 1:end:2]
        lp, rp = p[..., :end:2], p[..., 1:end:2]
        # Missing payloads are zero. Choose the sole present argument on a mismatch.
        combined = gate(right+relu(left-right),both(lp,rp))
        combined = combined+gate(left,1.-rp)+gate(right,1.-lp)
        x = torch.cat((combined, x[..., end:]), -1)
        p = torch.cat((either(lp,rp), p[..., end:]), -1)
    return x


def read(reg: Tensor, enable: Tensor, transpose: Tensor) -> Tensor:
    x = gate(reg, enable[:, :, None, None]).sum(1)
    if x.size(1) != x.size(2):
        return x
    return gate(x,1.-transpose)+gate(x.transpose(1,2),transpose)


def presence_union(a: Tensor, pa: Tensor, b: Tensor, pb: Tensor, common: Tensor) -> Tensor:
    # a and b have zero payload outside their respective supports.
    return gate(common, both(pa,pb)) + gate(a,1.-pb) + gate(b,1.-pa)


def row_reduce(x: Tensor, p: Tensor, code: Tensor) -> Tuple[Tensor, Tensor]:
    """Fixed reduction circuits with an instruction-selected result."""
    count = p.sum(2, True)
    ok = pos(count)
    extremes = maximum(torch.cat((x,-x),1),torch.cat((p,p),1))
    hi, low = extremes.chunk(2, 1)
    true_count = bit(x).sum(2, True)
    y = (gate(x.sum(2, True), code[:,2:3,None]) - gate(low,code[:,4:5,None])
         + gate(hi,code[:,5:6,None]) + both(1.-pos(count-true_count), code[:,6:7,None])
         + both(pos(true_count), code[:,7:8,None]))
    return gate(y,ok).expand_as(x), ok.expand_as(p)


class Machine(nn.Module):
    """One FP64 state [batch, prefix + 2*registers*n*n]. No task argument.

    forward evaluates all neurons. routed skips only disabled calls to the
    shared function bank. Both use the same stored programs, gates and state.
    """
    def __init__(self, bank, registers=6, capacity=12):
        super().__init__()
        if bank.keys.shape != (16,16) or bank.directions.size(1) != 2 or bank.bound != 8.:
            raise ValueError("Use the two-input 16-channel suite")
        if registers < 4 or capacity < 2:
            raise ValueError("The standard library needs >=4 registers and >=2 steps")
        self.bank = bank
        self.registers = registers
        self.capacity = capacity
        self.fields = FIELDS
        self.prefix = 17 + capacity*FIELDS
        self.register_buffer("memory", torch.zeros(16, capacity*FIELDS, dtype=torch.double))
        self.register_buffer("addresses", torch.arange(registers, dtype=torch.double))
        self.register_buffer("functions", torch.arange(len(FUNCTIONS), dtype=torch.double))
        self.register_buffer("modes", torch.arange(8, dtype=torch.double))
        self.register_buffer("accumulators", torch.arange(6, dtype=torch.double))
        self.register_buffer("limits",torch.tensor([7,registers-1,registers-1,registers-1,
                                                    25,25,5,registers,1,1,1,3,1],dtype=torch.double))
        self.register_buffer("levels",torch.arange(max(26,registers+1),dtype=torch.double))
        for slot, program in enumerate(library().values()):
            self.install(slot, program)

    @torch.jit.unused
    @torch.no_grad()
    def install(self, slot, program):
        if not 0 <= slot < 15:
            raise ValueError("Slot 15 is the direct program input")
        words = assemble(program, self.registers, self.capacity)
        self.memory[slot].copy_(words.flatten())

    def _quill(self, x: Tensor, y: Tensor, use: Tensor, heads: Tensor,
               routed: bool) -> Tuple[Tensor, Tensor]:
        # Bound checking applies only where a QUILL output is consumed.
        u, v = gate(x, use), gate(y, use)
        bad = pos(relu(u-1.)+relu(-1.-u)+relu(v-1.)+relu(-1.-v))
        pts = torch.stack((limit(u,1.),limit(v,1.)), -1).reshape(-1,2)
        if routed:
            # These indices only prune zero contributions. They never select
            # an opcode, an algorithm, a pivot, a weight or a register.
            idx = torch.nonzero(use.reshape(-1)).flatten()
            if idx.numel() == 0:
                return torch.zeros_like(x), bad
            out = self.bank.all_values(pts.index_select(0,idx))
            codes = heads.index_select(0, idx // (x.size(1)*x.size(2)))
            values = self.bank.select(out, codes)
            return torch.zeros_like(x).flatten().index_copy(0,idx,values).reshape_as(x), bad
        all_values = self.bank.all_values(pts).reshape(x.size(0),x.size(1),x.size(2),16)
        result = self.bank.select(all_values, heads[:,None,None,:])
        return gate(result,use), bad

    def _binary(self, x: Tensor, y: Tensor, ok: Tensor, fn: Tensor,
                routed: bool) -> Tuple[Tensor, Tensor]:
        # The two banks of elementary functions and QUILL functions are
        # disjoint. Exactly one output survives on a valid command.
        flags = fn[:, :, None, None]
        d = relu(x-y)
        bx, by = bit(x), bit(y)
        basic = (gate(x,flags[:,0])+gate(y,flags[:,1])+gate(x+y,flags[:,2])
                 +gate(x-y,flags[:,3])+gate(x-d,flags[:,4])+gate(y+d,flags[:,5])
                 +both(both(bx,by),flags[:,6])+both(either(bx,by),flags[:,7])
                 +flags[:,8]+both(pos(x-y),flags[:,9]))
        heads = fn[:,10:]
        use = both(ok,heads.sum(1)[:,None,None])
        value, bad = self._quill(x,y,use,heads,routed)
        return gate(basic,ok)+value, bad

    def _term(self, a: Tensor, pa: Tensor, b: Tensor, pb: Tensor, mode: Tensor,
              fn: Tensor, col: Tensor, below: Tensor, routed: bool) -> Tuple[Tensor,Tensor,Tensor]:
        # One term per lane. col[i,j] marks j=k. below marks i>k.
        union, mm, via, mv, rows, lu = (mode[:,2],mode[:,3],mode[:,4],mode[:,5],mode[:,6],mode[:,7])
        outer = mm+via
        local = mode[:,1]+union+rows
        row = col.transpose(1,2)
        c = gate(a,col).sum(2,True)
        r = gate(b,row).sum(1,True)
        pc = both(pa,col).sum(2,True)
        pr = both(pb,row).sum(1,True)
        left = gate(a,local+mv)+gate(c,outer)
        right = gate(b,local)+gate(r,outer)+gate(b[:, :, :1].transpose(1,2),mv)
        lp = both(pa,local+mv)+both(pc,outer)
        rp = both(pb,local)+both(pr,outer)+both(pb[:, :, :1].transpose(1,2),mv)
        ok = both(lp,rp)
        ok = ok+both(pa,rows)-both(ok,rows)

        # Packed LU uses F((a+b)/2,5*(p-1))-F((a-b)/2,5*(p-1)).
        # A constant 1 in the pivot column gives the multipliers in the same pass.
        active = both(lu, both(below, below.transpose(1,2)+col))
        pivot = gate(c,row).sum(1,True)
        norm = (pivot-1.)*5.
        rb = gate(r,1.-col)+col
        left = left+gate(.5*(c+rb),active)
        right = right+gate(norm,active)
        val, bad = self._binary(left,right,ok+active,fn,routed)
        neg, risk = self._quill(.5*(c-rb),norm.expand_as(a),active,fn[:,10:],routed)
        update = val-neg
        # Replace the pivot column below the diagonal and subtract the trailing update.
        multiplier = both(active,col)
        lu_out = gate(a,1.-multiplier)+gate(update,multiplier)-gate(update,both(active,1.-col))
        bad = either(bad, either(risk, both(1.-pa,lu)))
        val = (gate(val,1.-lu-union)+gate(lu_out,lu)
               +gate(presence_union(a,pa,b,pb,val),union))
        support = gate(ok,1.-union)+both(either(pa,pb),union)+lu
        return val,support,bad

    def _neighbors(self, a: Tensor, pa: Tensor, b: Tensor, pb: Tensor,
                   mode: Tensor, fn: Tensor, index: Tensor) -> Tuple[Tensor,Tensor,Tensor]:
        # Same zip/union/mxv/rows algebra on rectangular, padded edge slots.
        # The incidence array is fixed throughout a call. It never addresses code.
        mv, union = mode[:,5], mode[:,2]
        source = b[:,:,0].gather(1,index.flatten(1)).reshape_as(b)
        present = pb[:,:,0].gather(1,index.flatten(1)).reshape_as(b)
        right = gate(b,1.-mv)+gate(source,mv)
        rp = both(pb,1.-mv)+both(present,mv)
        active = mode[:,1]+union+mv+mode[:,6]
        ok = both(both(pa,rp),active)
        value,risk = self._binary(a,right,ok,fn,True)
        value = gate(value,1.-union)+gate(presence_union(a,pa,b,pb,value),union)
        pattern = both(ok,1.-union)+both(either(pa,pb),union)
        return value,pattern,risk

    def _tick(self, data: Tensor, support: Tensor, words: Tensor, k: Tensor,
              scratch: Tensor, seen: Tensor, axis: Tensor, routed: bool, index: Optional[Tensor]
              ) -> Tuple[Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor]:
        cmd = words[:,0,:]
        mode = control(cmd[:,0],self.modes)[:, :, None,None]
        dst = control(cmd[:,1],self.addresses)
        ra, rb = control(cmd[:,2],self.addresses), control(cmd[:,3],self.addresses)
        fn = control(cmd[:,4],self.functions)
        fold = control(cmd[:,5],self.functions)
        acc = control(cmd[:,6],self.accumulators)[:, :,None,None]
        mask = control(cmd[:,7]-1.,self.addresses)
        tr = cmd[:,11:12,None]
        ta,tb = eq(tr,1.)+eq(tr,3.), eq(tr,2.)+eq(tr,3.)
        a,pa = read(data,ra,ta),read(support,ra,ta)
        b,pb = read(data,rb,tb),read(support,rb,tb)
        zero = torch.zeros_like(k)
        old, po = read(data,dst,zero), read(support,dst,zero)
        mm = mode[:,3]
        if index is None:
            col = relu(1.-relu(axis-k)-relu(k-axis))
            below = (relu(axis-k)-relu(axis-k-1.)).transpose(1,2)
            term, pt, risk = self._term(a,pa,b,pb,mode,fn,col,below,routed)
            # A left fold over increasing k, initialized at first present term.
            combined,bad = self._binary(scratch,term,both(mm,both(seen,pt)),fold,routed)
            partial = presence_union(scratch,seen,term,pt,combined)
            have = either(seen,pt)
        else:
            term,pt,risk = self._neighbors(a,pa,b,pb,mode,fn,index)
            bad = torch.zeros_like(risk)
            partial,have = scratch,seen
        reduce = mode[:,5]+mode[:,6]
        reduced, exists = row_reduce(term,pt,fold)
        value = gate(term,1.-mm-reduce)+gate(partial,mm)+gate(reduced,reduce)
        pv = both(pt,1.-mm-reduce)+both(have,mm)+both(exists,reduce)

        # Sparse accumulation merges the old and new patterns before masking.
        common = (gate(old+value,acc[:,1])+gate(old-relu(old-value),acc[:,2])
                  +gate(value+relu(old-value),acc[:,3])
                  +both(both(bit(old),bit(value)),acc[:,4])
                  +both(either(bit(old),bit(value)),acc[:,5]))
        merged = presence_union(old,po,value,pv,common)
        result = gate(value,acc[:,0])+gate(merged,1.-acc[:,0])
        pattern = pv+both(relu(po-pv),1.-acc[:,0])
        mp,mv = read(support,mask,zero),read(data,mask,zero)
        valued,comp,replace = cmd[:,8:9,None],cmd[:,9:10,None],cmd[:,10:11,None]
        keep = both(mp,1.-valued)+both(bit(mv),valued)+eq(cmd[:,7:8,None],0.)
        keep = relu(keep-comp)+relu(comp-keep)
        preserve = both(1.-keep,1.-replace)
        result = gate(result,keep)+gate(old,preserve)
        pattern = both(pattern,keep)+both(po,preserve)

        # All examples tick together. An mxm commits once, after all terms.
        sweep = cmd[:,12:13,None]
        cont = both(sweep,1.-eq(k,float(data.size(2)-1)))
        if routed:
            # For a repeated local instruction with no k-dependent wiring,
            # equality of the sole write (including support) is a fixed point.
            # Never skip a pivot, a contraction term or a subsequent command.
            same = ((old==result)&(po==pattern)).flatten(1).all(1)[:,None,None]
            stationary = mode[:,1]+mode[:,2]+mode[:,5]+mode[:,6]
            cont = both(cont,1.-both(stationary,same.to(data.dtype)))
        write = both(1.-mode[:,0],1.-both(mm,cont))
        targets = both(dst[:,:,None,None],write.unsqueeze(1))
        data = gate(data,1.-targets)+gate(limit(result,65536.).unsqueeze(1),targets)
        support = both(support,1.-targets)+both(pattern.unsqueeze(1),targets)
        store = both(mm,cont)
        scratch = gate(partial,store)
        seen = both(have,store)
        risk = either(risk,bad)
        risk = either(risk,both(write,pos(relu(result-65536.)+relu(-result-65536.))))
        risk = either(risk,both(store,pos(relu(scratch-65536.)+relu(-scratch-65536.))))
        scratch = limit(scratch,65536.)
        shifted = torch.cat((words[:,1:],torch.zeros_like(words[:,:1])),1)
        words = gate(words,cont)+gate(shifted,1.-cont)
        k = gate(k+1.,cont)
        return data,support,words,k,scratch,seen,risk

    def _run(self, h: Tensor, routed: bool, index: Optional[Tensor]) -> Tensor:
        if h.dim() != 2 or h.size(1) <= self.prefix or h.dtype != torch.float64:
            raise ValueError("Expected a packed double-precision activation")
        batch = h.size(0)
        if index is None:
            n = int(float((h.size(1)-self.prefix)//(2*self.registers))**.5)
            width = n
        else:
            if index.dim()!=3 or index.size(0)!=batch or index.dtype!=torch.long:
                raise ValueError("Expected int64 source indices [batch,n,degree]")
            n, width = index.size(1),index.size(2)
        if n < 1 or width < 1 or width > 4096 or self.prefix+2*self.registers*n*width != h.size(1):
            raise ValueError("Invalid register dimensions")
        keys = self.bank.flags(h[:,:16])
        direct = keys[:,15:16]
        tape = keys@self.memory + gate(h[:,17:self.prefix],direct)
        words = tape.reshape(batch,self.capacity,self.fields)
        # Reconstruct small integer fields with a margin. A damaged word in
        # the transition band rejects the whole call, never a partial update.
        gap = words.unsqueeze(-1)-self.levels
        distance = relu(gap)+relu(-gap)
        hats = relu(2.-4.*distance)-relu(1.-4.*distance)
        flags = relu(4.*hats-2.)-relu(4.*hats-3.)
        nearest = flags@self.levels
        damaged = (relu(1.-hats.sum(-1))+relu(nearest-self.limits)).sum([1,2],True)
        safe = (1.-damaged)-.875
        for gain in (131072.,262144.,262144.):
            t = safe*gain
            safe = relu(t)-relu(t-1.)
        words = gate(nearest,safe)
        original = h[:,self.prefix:].reshape(batch,2,self.registers,n,width)
        data, support = original[:,0],original[:,1]
        axis = torch.arange(width,device=h.device,dtype=h.dtype).reshape(1,1,width)
        scratch = torch.zeros_like(data[:,0])
        seen = torch.zeros_like(scratch)
        k = torch.zeros_like(h[:,:1,None])
        valid = bit(words[:,0:1,0:1])
        if index is not None:
            mode = words[:,:,0]
            bad = eq(mode,3.)+eq(mode,4.)+eq(mode,7.)+bit(words[:,:,11])
            valid = both(valid,1.-pos(bad.sum(1)[:,None,None]))
            words = gate(words,valid)
        for _ in range(self.capacity*n):
            if not bool(torch.any(words[:,0,0])):
                break
            data,support,words,k,scratch,seen,risk = self._tick(
                data,support,words,k,scratch,seen,axis,routed,index)
            valid = both(valid,1.-pos(risk.sum([1,2],True)))
        # Reject off-key requests and failed ranges without writing bad results.
        out = torch.stack((data,support),1).flatten(1)
        ok = valid.flatten(1)
        out = gate(out,ok)+gate(h[:,self.prefix:],1.-ok)
        return torch.cat((h[:,:16],ok,h[:,17:self.prefix],out),1)

    def forward(self, h: Tensor) -> Tensor:
        return self._run(h,False,None)

    @torch.jit.export
    def routed(self, h: Tensor) -> Tensor:
        return self._run(h,True,None)

    @torch.jit.export
    def sparse(self, h: Tensor, index: Tensor) -> Tensor:
        """Only pointwise, row and mxv commands. index[batch,dst,slot] = source ID."""
        return self._run(h,True,index)
