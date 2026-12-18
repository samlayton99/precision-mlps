"""The hot path. No program indexing, data-dependent loops or host callbacks."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CapReader(nn.Module):
    """Disjoint spherical caps. Output is one-hot or all zeros, never a mixture.

    For unit directions k1,k2 a normalized query scoring >= t against
    both would imply 2t <= ||k1+k2|| by Cauchy-Schwarz. Check separation
    once at installation. A lower norm bound prevents tiny cues firing.
    """

    def __init__(self, keys: Tensor, threshold: float = 0.8):
        super().__init__()
        if keys.ndim != 2 or not keys.size(0) or not keys.size(1):
            raise ValueError("Expected a nonempty matrix of key directions")
        if keys.dtype not in (torch.float32, torch.float64) or not 0 < threshold < 1:
            raise ValueError("Use FP32 or FP64 keys and a threshold in (0,1)")
        if not torch.isfinite(keys).all() or (keys.norm(dim=1) < 1e-8).any():
            raise ValueError("Keys must be finite and nonzero")
        normalized = F.normalize(keys.detach().double(), dim=1)
        for start in range(0, len(keys), 256):
            sims = normalized[start : start + 256] @ normalized.T
            sims[:, start:].diagonal().fill_(-1.0)
            if sims.max() >= 2 * threshold**2 - 1.0 - 1e-5:
                raise ValueError(
                    "Overlapping acceptance regions. Separate keys or raise threshold."
                )
        self.register_buffer("weights", normalized.to(keys.dtype).contiguous())
        self.threshold = float(threshold)

    def forward(self, cue: Tensor) -> Tensor:
        length = torch.linalg.vector_norm(cue, dim=-1, keepdim=True)
        scores = F.linear(cue / length.clamp_min(0.25), self.weights)
        return ((scores >= self.threshold) & (length >= 0.25)).to(self.weights.dtype)


class ProgramBank(nn.Module):
    """Two static dense maps and tanh, with one row per compiled program.

    Input [batch, items, 2]. The item axis can be flattened into the GEMM
    batch. The output of each law has the same leading axes as the input.
    """

    def __init__(self, first, shift, readout, bias):
        super().__init__()
        self.n_programs = readout.size(0)
        self.register_buffer("first", first.contiguous())
        self.register_buffer("shift", shift.contiguous())
        self.register_buffer("readout", readout.contiguous())
        self.register_buffer("bias", bias.contiguous())

    def features(self, pairs: Tensor) -> Tensor:
        return torch.tanh(F.linear(pairs, self.first, self.shift))

    def forward(self, pairs: Tensor) -> Tensor:
        return F.linear(self.features(pairs), self.readout, self.bias)

    @torch.jit.export
    def mean(self, pairs: Tensor) -> Tensor:
        # The same affine readout commutes with the mean over items.
        return F.linear(self.features(pairs).mean(-2), self.readout, self.bias)


class SelectedPrograms(nn.Module):
    """One cue per request, shared over its items. Return values and a validity bit.

    Numeric operands use a separate normalized channel. Invalid operands veto
    the whole request. No gradient is claimed through the discrete decision.
    """

    def __init__(self, bank: nn.Module, reader: nn.Module, domain: float = 1.0):
        super().__init__()
        if not 0 < domain <= 1.0:
            raise ValueError("Domain must fit inside the unit box")
        self.domain = float(domain)
        if bank.n_programs != reader.weights.size(0):
            raise ValueError("Program count mismatch")
        self.bank = bank
        self.reader = reader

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
        values = self.bank(pairs)
        selected = (values * gates.unsqueeze(1)).sum(-1)
        return torch.where(ok.unsqueeze(1), selected, torch.zeros_like(selected)), ok
