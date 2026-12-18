"""Inference contains fixed linear maps, ordinary tanh / ReLU, and wiring."""
import math

import torch
from torch import Tensor, nn


class Bank(nn.Module):
    """Shared first layer. Input rows [N,d], cues [1,S] or [N,S].

    S orthogonal keys select scalar output functions. Use keys[i:i+1] to
    address slot i. The payload and fitted outputs must stay in range.
    """
    def __init__(self, directions, gamma, centers, readouts, bias, *, slots=None, bound=8.):
        super().__init__()
        n = len(bias)
        slots = (1 << (n-1).bit_length()) if slots is None else slots
        if slots < n or slots & (slots-1) or not 0 < bound < float("inf"):
            raise ValueError("Use a power-of-two capacity >= outputs and a finite positive bound")
        self.bound = float(bound)
        self.register_buffer("directions", torch.as_tensor(directions, dtype=torch.double)*gamma)
        self.register_buffer("shifts", -gamma*torch.as_tensor(centers, dtype=torch.double))
        self.register_buffer("readout", torch.zeros(len(directions)*len(centers), slots, dtype=torch.double))
        self.register_buffer("bias", torch.zeros(slots, dtype=torch.double))
        self.register_buffer("occupied", torch.zeros(slots, dtype=torch.double))
        self.readout[:, :n] = torch.as_tensor(readouts).reshape(-1, n)
        self.bias[:n] = torch.as_tensor(bias)
        self.occupied[:n] = 1.
        keys = torch.ones((1, 1), dtype=torch.double)
        while keys.shape[0] < slots:
            keys = torch.cat((torch.cat((keys, keys), 1), torch.cat((keys, -keys), 1)), 0)
        self.register_buffer("keys", keys / math.sqrt(slots))
        self.register_buffer("competition", 2*torch.eye(slots, dtype=torch.double)-1.)
        self.tile = max(1, 524288 // self.readout.size(0))

    @torch.jit.export
    def flags(self, cue: Tensor) -> Tensor:
        """Exactly one-hot near unit keys. Use zero for silence. Not an OOD detector."""
        scores = cue @ self.keys.T
        z = torch.relu(8*scores - 5) - torch.relu(8*scores - 6)
        t = z @ self.competition - .75
        for gain in (131072., 262144., 262144.):
            t = t * gain
            t = torch.relu(t)-torch.relu(t-1.)
        return t * self.occupied

    @torch.jit.export
    def block(self, x: Tensor) -> Tensor:
        # One dot product per direction, shared across its entire center grid.
        z = (x @ self.directions.T).unsqueeze(-1) + self.shifts
        return torch.tanh(z).flatten(1) @ self.readout + self.bias

    @torch.jit.export
    def all_values(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.size(1) != self.directions.size(1):
            raise ValueError("Expected [samples, dimension]")
        chunks = torch.jit.annotate(list[Tensor], [])
        for part in x.split(self.tile, 0):
            chunks.append(self.block(part))
        return torch.cat(chunks, 0)

    @torch.jit.export
    def select(self, y: Tensor, flags: Tensor) -> Tensor:
        # Exact binary enable for |y| <= bound, including signed outputs.
        offset = self.bound * (flags - 1.)
        return (torch.relu(y+offset) - torch.relu(-y+offset)).sum(-1)

    def forward(self, x: Tensor, cue: Tensor) -> Tensor:
        return self.select(self.all_values(x), self.flags(cue))
