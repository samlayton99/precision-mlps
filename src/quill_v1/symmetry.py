"""Enforce known odd symmetry in one variable of a compiled gated map."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contraction import GatedBank


class OddFirst(nn.Module):
    """Fold a symmetric shift grid. Only use when every program is odd in x.

    Project the fitted model onto (f(x,y)-f(-x,y))/2. The constant in
    the first coordinate disappears. Mirrored offsets share one difference.
    Two equal inputs to tanh at x=0 give exact zero, including in FP32.
    """

    def __init__(self, bank: GatedBank):
        super().__init__()
        shift = bank.offsets
        n = len(shift) // 2
        if len(shift) % 2 != 1 or not torch.allclose(
            shift, -shift.flip(0), atol=1e-7, rtol=0
        ):
            raise ValueError("Expected an odd number of symmetric shifts")
        self.slope = bank.slope
        self.register_buffer("offsets", shift)
        self.register_buffer("half_grid", shift[n:].contiguous())
        w = bank.left[..., 1:]
        merged = torch.cat(
            (w[..., n : n + 1], w[..., :n].flip(-1) + w[..., n + 1 :]), -1
        )
        self.register_buffer("left", merged * 0.5)
        self.register_buffer("right", bank.right)
        self.n_programs = bank.n_programs

    def forward(self, pairs: Tensor) -> Tensor:
        x, y = pairs.unbind(-1)
        t = x.unsqueeze(-1) * self.slope
        a = torch.tanh(self.half_grid + t) - torch.tanh(self.half_grid - t)
        b = torch.tanh(self.offsets + self.slope * y.unsqueeze(-1))
        b = torch.cat((torch.ones_like(y.unsqueeze(-1)), b), dim=-1)
        z = F.linear(a, self.left.flatten(0, 1)) * F.linear(b, self.right.flatten(0, 1))
        return z.unflatten(-1, (self.n_programs, self.left.size(1))).sum(-1)
