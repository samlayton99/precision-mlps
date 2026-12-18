"""Controlled program keys and alternatives for comparing association rules."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def directions(count, dim=64, seed=371):
    """Nested signed Walsh bases. CapReader checks actual pair separation."""
    if count <= 0 or dim < 2 or dim & (dim - 1):
        raise ValueError("Use positive count and a power-of-two dimension")
    h = torch.ones(1, 1, dtype=torch.double)
    while len(h) < dim:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    gen = torch.Generator().manual_seed(seed)
    bases = torch.randint(0, 2, (math.ceil(count / dim), dim), generator=gen) * 2 - 1
    return (h[None] * bases[:, None]).reshape(-1, dim)[:count] / math.sqrt(dim)


class BilinearMemory(nn.Module):
    """Garcia et al., arXiv:2607.10034, Appendix B.2, with one-hot values.

    For fair score comparison remove the common 1/P scaling from raw scores.
    ridge is the dual Gram regularizer (equation 14), not the primal lambda.
    Adding a linear skip to the features is a separate sign-sensitive control.
    """

    def __init__(self, keys, width=512, ridge=None, seed=103, linear_skip=False):
        super().__init__()
        if width < 1 or (ridge is not None and ridge <= 0):
            raise ValueError("Invalid feature width or regularization")
        gen = torch.Generator().manual_seed(seed)
        self.linear_skip = linear_skip
        self.scale = 1 / math.sqrt(width)
        self.register_buffer(
            "project",
            torch.randn(
                (2 * width, keys.size(1)), generator=gen, dtype=torch.double
            ).to(keys.device),
        )
        phi = self.features(keys.double())
        if ridge is not None:
            gram = phi @ phi.T
            gram.diagonal().add_(ridge)
            phi = torch.linalg.solve(gram, phi)
        self.register_buffer("readout", phi.contiguous())
        self.to(dtype=keys.dtype)

    def features(self, q):
        u, v = F.linear(F.normalize(q, dim=-1), self.project).chunk(2, dim=-1)
        z = (u * v) * self.scale
        if self.linear_skip:
            z = torch.cat((F.normalize(q, dim=-1), z), dim=-1)
        return z

    def forward(self, q):
        return F.linear(self.features(q), self.readout)
