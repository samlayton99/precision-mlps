"""Programmable matrix MLP. Python is used to construct inputs, never to interpret them."""
import torch

from .core import Machine
from .program import Instruction, assemble, library


def frame(net, inputs, *, key=None, program=None, neighbors=None):
    """Pack one example. A tensor denotes a full matrix, (values, support) a sparse one."""
    if (key is None) == (program is None):
        raise ValueError("Choose one stored key or supply an explicit program")
    if not inputs:
        raise ValueError("At least one input matrix is needed")
    data = None
    for reg, x in inputs.items():
        if type(reg) is not int or not 0 <= reg < net.registers:
            raise ValueError("Register out of range")
        a,p = x if isinstance(x,tuple) else (x,None)
        a = torch.as_tensor(a,device=net.memory.device,dtype=torch.double)
        if data is None:
            if a.dim()!=2 or not a.size(0) or not 1 <= a.size(1) <= 4096:
                raise ValueError("Expected a nonempty matrix")
            n, width = a.shape
            if neighbors is None:
                if n != width:
                    raise ValueError("Expected a square input")
            elif (neighbors.shape != a.shape or neighbors.dtype != torch.long or
                  neighbors.min() < 0 or neighbors.max() >= n):
                raise ValueError("Expected one source index per padded slot")
            data = a.new_zeros((2,net.registers,n,width))
        if a.shape != (n,width) or not torch.isfinite(a).all() or a.abs().max() > 65536:
            raise ValueError("Input shape, finiteness or range")
        p = torch.ones_like(a) if p is None else torch.as_tensor(p,device=a.device,dtype=a.dtype)
        if p.shape != a.shape or not ((p==0)|(p==1)).all():
            raise ValueError("Expected binary support")
        data[0,reg] = a.masked_fill(p==0,0.)
        data[1,reg] = p
    prefix = net.memory.new_zeros(net.prefix)
    if program is not None:
        key = net.bank.keys[15]
        prefix[17:] = assemble(program,net.registers,net.capacity).flatten()
    key = torch.as_tensor(key,dtype=prefix.dtype,device=prefix.device)
    if key.shape != (16,) or not torch.isfinite(key).all() or key.norm() > 2:
        raise ValueError("Expected a bounded 16-dimensional key")
    prefix[:16] = key
    return torch.cat((prefix,data.flatten()))[None]


def unpack(net, h, neighbors=None):
    """Return status [B] and values/support [B,R,N,N]."""
    n = int(((h.size(1)-net.prefix)//(2*net.registers))**.5) if neighbors is None else neighbors.size(-2)
    data = h[:,net.prefix:].reshape(len(h),2,net.registers,n,-1)
    return h[:,16],data[:,0],data[:,1]


__all__ = ["Machine","Instruction","assemble","library","frame","unpack"]
