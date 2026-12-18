"""Fixed composition of three calls to the same installed neural layer."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layer import PivotLayer


class KernelSystem(nn.Module):
    """Gaussian or product-Cauchy kernel ridge prediction with penalty one.

    Dense bounded FP64 inputs are X [batch,n,d], targets Y [batch,n,c]
    and queries Q [batch,q,d], with d,q <= n. A cue chooses the kernel.
    Return dense predictions [batch,q,c] and a per-request validity bit.
    Each sum of log kernel factors must lie in [-1,1].
    """

    def __init__(self, layer: PivotLayer):
        super().__init__()
        self.layer = layer
        self.gaussian = layer.names.index("gaussian")
        self.cauchy = layer.names.index("product_cauchy")
        self.solve = layer.names.index("solve")
        self.matmul = layer.names.index("matmul")

    def forward(self, cue: Tensor, x: Tensor, y: Tensor, query: Tensor):
        batch, n, d = x.shape
        if (
            query.ndim != 3
            or query.size(0) != batch
            or query.size(2) != d
            or not 0 < query.size(1) <= n
            or not 0 < d <= n
            or y.ndim != 3
            or y.shape[:2] != (batch, n)
            or x.dtype != torch.float64
            or query.dtype != x.dtype
            or y.dtype != x.dtype
        ):
            raise ValueError("Expected matching FP64 X, Y, Q with d,q <= n")

        # Zero features add zero to either log kernel. One contraction
        # produces the training Gram matrix and training-query block.
        q = query.size(1)
        right = F.pad(torch.cat((x, query), dim=1), (0, n - d))
        blocks, _, ok = self.layer.products(cue, right[:, :n], right.mT)
        gates = self.layer.reader(cue)
        ok = ok & ((gates[:, self.gaussian] + gates[:, self.cauchy]) == 1)
        ok = ok & (y.abs().amax((1, 2)) <= 1)
        # Both kernels lie in [0,1]. Allow only endpoint rounding slack.
        ok = ok & (blocks.abs().amax((1, 2)) <= 1 + 1e-10)
        gram, cross = blocks.clamp(-1, 1).split((n, q), dim=2)

        # Store alpha/n to keep even multi-output solves in range.
        keys = self.layer.reader.weights
        eye = torch.eye(n, dtype=x.dtype, device=x.device)
        alpha, _, solved = self.layer.pivots(
            keys[self.solve].expand(batch, -1), 0.5 * (gram + eye), y * (0.5 / n)
        )
        result, _, predicted = self.layer.products(
            keys[self.matmul].expand(batch, -1),
            F.pad(cross.mT, (0, 0, 0, n - q)),
            alpha,
        )
        valid = ok & solved & predicted
        return torch.where(valid[:, None, None], n * result[:, :q], 0.0), valid
