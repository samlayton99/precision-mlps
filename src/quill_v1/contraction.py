"""A static sum-of-pairs template. No loop over the reduction dimension at inference."""

import numpy as np
import torch
from torch import Tensor, nn

from .layers import CapReader, ProgramBank


class SumPairs(nn.Module):
    """C[b,i,j] = sum_k f_b(A[b,i,k],B[b,k,j]) for one-hot or zero gates.

    Shapes must agree, including batch. Operands are finite in [-1,1].
    The two feature lifts replace the O(MKN) scalar calls to f. The
    final dense contraction still has O(MKNR) arithmetic for width R.
    """

    def __init__(self, slope, offsets, tables):
        super().__init__()
        self.slope = float(slope)
        self.register_buffer("offsets", offsets)
        self.register_buffer("tables", tables.contiguous())

    def lift(self, x: Tensor) -> Tensor:
        features = torch.tanh(x.unsqueeze(-1) * self.slope + self.offsets)
        return torch.cat((torch.ones_like(x.unsqueeze(-1)), features), dim=-1)

    def forward(self, a: Tensor, b: Tensor, gates: Tensor) -> Tensor:
        batch, rows, inner = a.shape
        width = self.tables.shape[1]
        # Mix whole coefficient matrices with one GEMM. No expert lookup.
        coeff = (gates @ self.tables.flatten(1)).reshape(batch, width, width)
        x = self.lift(a).reshape(batch, rows * inner, width)
        y = self.lift(b.transpose(1, 2)).flatten(2)
        x = torch.bmm(x, coeff).reshape(batch, rows, inner * width)
        return torch.bmm(x, y.transpose(1, 2))


def factor(bank: ProgramBank, width=32, slope=2.8, cutoff=1e-13, grid=65):
    """Re-express already compiled QUILL laws in a tensor product basis.

    For the grid targets Y solve P C P^T ≈ Y, keeping singular products
    above a relative cutoff. Two independent pseudoinverses amplify noise
    when both factors are near singular. No source functions are needed.
    Validate the additional approximation against the original law separately.
    """
    if not 2 < width <= grid or not 0 < cutoff < 1 or slope <= 0:
        raise ValueError("Invalid feature geometry")
    if bank.first.device.type != "cpu" or bank.first.dtype != torch.float64:
        raise ValueError("Factor a CPU float64 bank before any precision conversion")
    t = np.cos(np.linspace(0.0, np.pi, grid))
    xy = np.stack(np.meshgrid(t, t, indexing="ij"), -1)
    y = bank(torch.from_numpy(xy)).numpy().transpose(2, 0, 1)
    return fit_grid(y, t, width, slope, cutoff)


def fit_grid(y, t, width, slope, cutoff):
    """Also used by the ablation fitting the same basis to direct samples."""
    offsets = np.linspace(-1.55, 1.55, width - 1) * slope
    phi = np.column_stack((np.ones(len(t)), np.tanh(t[:, None] * slope + offsets)))
    u, s, vt = np.linalg.svd(phi, full_matrices=False)
    products = np.outer(s, s)
    inv = np.divide(
        1.0,
        products,
        out=np.zeros_like(products),
        where=products > cutoff * products.max(),
    )
    coeff = vt.T @ ((u.T @ y @ u) * inv) @ vt
    return SumPairs(slope, torch.from_numpy(offsets), torch.from_numpy(coeff))


class GatedBank(nn.Module):
    """One feature map and a product of two linear projections per program.

    Each pair uses the same weight tensors. Summing the gated features
    in groups implements a fixed linear output with no attention or lookup.
    """

    def __init__(self, slope, offsets, left, right):
        super().__init__()
        self.n_programs = left.size(0)
        self.slope = float(slope)
        self.register_buffer("offsets", offsets)
        self.register_buffer("left", left.contiguous())  # programs × rank × width
        self.register_buffer("right", right.contiguous())

    def lift(self, x: Tensor) -> Tensor:
        u = x.unsqueeze(-1)
        return torch.cat(
            (torch.ones_like(u), torch.tanh(u * self.slope + self.offsets)), dim=-1
        )

    def forward(self, pairs: Tensor) -> Tensor:
        a, b = self.lift(pairs).unbind(-2)
        x = torch.nn.functional.linear(a, self.left.flatten(0, 1))
        y = torch.nn.functional.linear(b, self.right.flatten(0, 1))
        return (x * y).unflatten(-1, (self.left.size(0), self.left.size(1))).sum(-1)

    def _select(self, gates: Tensor) -> tuple[Tensor, Tensor]:
        batch = gates.size(0)
        r = self.left.size(1)
        d = self.left.size(2)
        left = (gates @ self.left.flatten(1)).reshape(batch, r, d)
        right = (gates @ self.right.flatten(1)).reshape(batch, r, d)
        return left.transpose(1, 2), right.transpose(1, 2)

    @torch.jit.export
    def selected(self, pairs: Tensor, gates: Tensor) -> Tensor:
        """Select the factors once per request rather than all outputs per item."""
        left, right = self._select(gates)
        a, b = self.lift(pairs).unbind(-2)
        return (torch.bmm(a, left) * torch.bmm(b, right)).sum(-1)

    @torch.jit.export
    def contract(self, a: Tensor, b: Tensor, gates: Tensor) -> Tensor:
        # gates are exact one-hot or all zero. Per-input selection is a
        # dense linear layer, before the (potentially very large) item axis.
        batch, m, k = a.shape
        n = b.size(2)
        r = self.left.size(1)
        d = self.left.size(2)
        left, right = self._select(gates)
        x = self.lift(a).reshape(batch, m * k, d)
        y = self.lift(b.transpose(1, 2)).reshape(batch, n * k, d)
        x = torch.bmm(x, left).reshape(batch, m, k * r)
        y = torch.bmm(y, right).reshape(batch, n, k * r)
        return torch.bmm(x, y.transpose(1, 2))


class AddressedBank(nn.Module):
    """Public interface: only a certified hard selector supplies the gates."""

    def __init__(
        self, bank: GatedBank, keys: Tensor, threshold: float = 0.8, domain: float = 1.0
    ):
        super().__init__()
        if len(keys) != bank.n_programs or not 0 < domain <= 1:
            raise ValueError(
                "One key per program and a valid numerical domain required"
            )
        self.bank = bank
        self.reader = CapReader(keys, threshold)
        self.domain = float(domain)

    def forward(self, cue: Tensor, pairs: Tensor) -> tuple[Tensor, Tensor]:
        if (
            cue.dim() != 2
            or pairs.dim() != 3
            or pairs.size(0) != cue.size(0)
            or pairs.size(2) != 2
            or not pairs.size(1)
        ):
            raise ValueError("Expected [B,D] cues and [B,N,2] pairs")
        gates = self.reader(cue)
        ok = (gates.sum(-1) == 1) & (pairs.abs().amax(dim=(-2, -1)) <= self.domain)
        value = self.bank.selected(pairs, gates.to(pairs.dtype))
        return torch.where(ok.unsqueeze(1), value, torch.zeros_like(value)), ok

    @torch.jit.export
    def contract(self, cue: Tensor, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        if (
            cue.dim() != 2
            or a.dim() != 3
            or b.dim() != 3
            or a.size(0) != cue.size(0)
            or b.size(0) != cue.size(0)
            or a.size(2) != b.size(1)
        ):
            raise ValueError("Expected [B,D] cues and [B,M,K] by [B,K,N] operands")
        gates = self.reader(cue)
        ok = (gates.sum(-1) == 1) & (a.abs().amax(dim=(-2, -1)) <= self.domain)
        ok = ok & (b.abs().amax(dim=(-2, -1)) <= self.domain)
        value = self.bank.contract(a, b, gates.to(a.dtype))
        return torch.where(ok[:, None, None], value, torch.zeros_like(value)), ok


def compress(layer: SumPairs, rank=8, grid=65):
    """Truncate in sampled function space, not in ill-conditioned weight space."""
    width = layer.tables.size(-1)
    if not 1 <= rank <= width <= grid or layer.tables.dtype != torch.double:
        raise ValueError("Check width, rank, grid and FP64 input")
    t = torch.cos(torch.arange(grid, dtype=torch.double) * torch.pi / (grid - 1))
    # For Phi=U diag(s) V^T, the grid values are U M U^T.
    # SVD of the small middle matrix M gives the optimal grid truncation.
    _, s, v = torch.linalg.svd(layer.lift(t), full_matrices=False)
    if s.min() <= 1e-14 * s.max():
        raise ValueError("Feature basis too ill-conditioned")
    middle = (s[:, None] * s[None, :]) * (v @ layer.tables @ v.T)
    u, sigma, vt = torch.linalg.svd(middle)
    root = sigma[:, :rank].sqrt().unsqueeze(-1)
    left = (u[:, :, :rank].transpose(1, 2) * root / s) @ v
    right = (vt[:, :rank] * root / s) @ v
    return GatedBank(layer.slope, layer.offsets, left, right)


def extend(bank: GatedBank, extra: GatedBank):
    """Install precompiled additional programs without changing the old factors."""
    if (
        bank.slope != extra.slope
        or bank.left.shape[1:] != extra.left.shape[1:]
        or not torch.equal(bank.offsets, extra.offsets)
        or bank.left.dtype != extra.left.dtype
    ):
        raise ValueError("Use identical lift geometry, rank and dtype")
    return GatedBank(
        bank.slope,
        bank.offsets,
        torch.cat((bank.left, extra.left)),
        torch.cat((bank.right, extra.right)),
    )
