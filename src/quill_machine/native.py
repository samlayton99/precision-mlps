"""Optional CPU backend for just the tanh layer. The portable export needs no plugin."""
import numpy as np
import torch
from torch import Tensor

from src.quill_ops.bank import Bank
from src.quill_ops.fused import _load
from .core import Machine


@torch.library.custom_op("quill_machine::profiles", mutates_args=(), device_types="cpu")
def profiles(x: Tensor, theta: Tensor, centers: Tensor, weights: Tensor,
             bias: Tensor, threads: int) -> Tensor:
    """Snapshot tensors are passed explicitly to the same kernel as FusedCPU."""
    if (theta.dim()!=2 or theta.size(1)!=2 or centers.dim()!=1 or bias.shape!=(16,)
            or weights.shape!=(theta.size(0)*centers.size(0),16)
            or x.dim()!=2 or x.size(1)!=2 or not 1<=threads<=64):
        raise ValueError("Invalid native launch")
    out = np.empty((len(x),16),dtype=np.float64)
    inputs = [a.detach().contiguous().numpy() for a in (x,theta,centers,weights,bias)]
    status = _load()(inputs[0],out,*inputs[1:],len(theta),len(centers),16,len(x),
                     min(threads,max(1,len(x)//512)))
    if status:
        raise RuntimeError("QUILL fused kernel error")
    return torch.from_numpy(out)


class NativeBank(Bank):
    def __init__(self, source, threads):
        super().__init__(source.directions.detach().numpy(), 1., -source.shifts.detach().numpy(),
                         source.readout.detach().numpy(), source.bias.detach().numpy(), bound=source.bound)
        self.keys.copy_(source.keys)
        self.occupied.copy_(source.occupied)
        self.threads = threads
        self.register_buffer("centers",torch.exp(-2.*self.shifts))

    @torch.jit.export
    def all_values(self, x: Tensor) -> Tensor:
        return torch.ops.quill_machine.profiles(x, self.directions, self.centers, self.readout,
                                               self.bias, self.threads)


def accelerated(net, threads=4):
    """Use the existing tensors, including any installed programs. CPU inference only."""
    if net.memory.device.type!="cpu" or not 1<=threads<=64:
        raise ValueError("Expected CPU and 1..64 workers")
    _load()
    fast = Machine(NativeBank(net.bank, threads),net.registers,net.capacity)
    fast.memory.copy_(net.memory)
    return torch.jit.script(fast.eval())
