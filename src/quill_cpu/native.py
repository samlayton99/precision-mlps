"""Optional inference-only CPU substitution for the tanh layer in a wired circuit."""

import copy

import numpy as np
import torch
from torch import Tensor, nn

from src.quill_ops.fused import _load


@torch.library.custom_op("quill_cpu::profiles", mutates_args=(), device_types="cpu")
def profiles(
    x: Tensor, first: Tensor, centers: Tensor, last: Tensor, bias: Tensor, threads: int
) -> Tensor:
    if (
        x.ndim != 2
        or x.size(1) != 2
        or first.ndim != 2
        or first.size(1) != 2
        or centers.ndim != 1
        or bias.ndim != 1
        or bias.numel() not in (1, 2, 4, 8, 16)
        or last.shape != (first.size(0) * centers.numel(), bias.numel())
        or not 1 <= threads <= 64
    ):
        raise ValueError("Invalid dimensions for fused CPU profile evaluation")
    args = [t.detach().contiguous().numpy() for t in (x, first, centers, last, bias)]
    if any(a.dtype != np.float64 for a in args):
        raise ValueError("CPU profiles require FP64")
    result = np.empty((len(x), len(bias)), dtype=np.float64)
    error = _load()(
        args[0],
        result,
        *args[1:],
        len(first),
        len(centers),
        len(bias),
        len(x),
        min(threads, max(1, len(x) // 512)),
    )
    if error:
        raise RuntimeError("Fused profile evaluation failed")
    return torch.from_numpy(result)


class _NativeFeatures(nn.Module):
    def __init__(self, features, threads):
        super().__init__()
        self.threads = threads
        self.register_buffer("first", features.first)
        self.register_buffer("centers", torch.exp(-2.0 * features.shift))
        self.register_buffer("last", features.last.T.contiguous())
        self.register_buffer("bias", features.bias)

    def forward(self, pairs, start=0, end=1):
        # Split arbitrary widths into supported sub-banks, largest first.
        x = pairs.reshape(-1, 2)
        pieces = []
        offset = start
        while offset < end:
            size = min(16, 1 << ((end - offset).bit_length() - 1))
            part = profiles(
                x,
                self.first,
                self.centers,
                self.last[:, offset : offset + size],
                self.bias[offset : offset + size],
                self.threads,
            )
            pieces.append(part)
            offset += size
        return torch.cat(pieces, -1).reshape(*pairs.shape[:-1], end - start)


def fused(model, *, threads=1):
    """Return an independent inference module using v0's C++ kernel on selected heads."""
    if (
        next(model.buffers()).device.type != "cpu"
        or type(threads) is not int
        or not 1 <= threads <= 64
    ):
        raise ValueError("Use CPU and 1..64 workers")
    result = copy.deepcopy(model)
    field = "features" if hasattr(result, "features") else "gate"
    layer = getattr(result, field)
    if layer is not None:
        if not hasattr(layer, "last"):
            raise ValueError("Use a pivot circuit constructed with a machine bank")
        _load()
        setattr(result, field, _NativeFeatures(layer, threads))
    return result.eval()
