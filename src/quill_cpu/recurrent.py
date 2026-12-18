"""Cue-selected v0 tapes on one shared recurrent cell.

Installation is offline. A query projects onto disjoint spherical caps, then two
linear maps separated by triangular hats expand its tape. No cue-derived integer
addresses code. Only the routed methods prune inactive examples or scalar lanes.
"""

from collections.abc import Mapping

import numpy as np
import torch
from torch import Tensor, nn

from src.quill_machine import Machine, assemble
from src.quill_machine.core import bit, both, control, eq, gate, pos
from src.quill_v1.layers import CapReader
from src.quill_v1.memory import directions

from .laws import encode


def _legacy_signs(count):
    # The published 41-key catalog's permutation. Preserve its addresses on append.
    ids = np.random.default_rng(20261217).permutation(65536)[:count]
    return torch.tensor(
        2 * ((ids[:, None] >> np.arange(16)) & 1) - 1, dtype=torch.double
    )


class RecurrentCPU(nn.Module):
    """Use frame(cpu.machine, ..., key=cpu.machine.bank.keys[15]) to pack h.

    The separate cue overrides the entire control prefix. The result records
    the direct key, status, recalled tape and value/support registers. Use
    .machine directly for v0's original 15 keys and arbitrary direct programs.
    """

    def __init__(self, machine: Machine, programs, *, threshold=0.8):
        super().__init__()
        self.machine = machine
        self.prefix = machine.prefix
        self.threshold = float(threshold)
        if isinstance(programs, Mapping):
            programs = programs.values()
        pages = [self._page(p) for p in programs]
        if not pages:
            raise ValueError("Empty program library")
        self._install(torch.stack(pages))

    @torch.jit.unused
    def _page(self, program):
        m = self.machine
        if hasattr(m, "extra_names"):
            return encode(m, [program], ()).reshape(m.capacity, m.fields).cpu()
        return assemble(program, m.registers, m.capacity)

    @torch.jit.unused
    def _install(self, pages):
        m = self.machine
        if len(pages) > 65536:
            raise ValueError("Legacy catalog limit is 65536")
        # Always include zero, even if every tape uses all available slots.
        rows = torch.cat((pages.new_zeros(1, m.fields), pages.flatten(0, 1)))
        dictionary, ids = torch.unique(rows, sorted=True, dim=0, return_inverse=True)
        codes = ids[1:].reshape(len(pages), m.capacity)
        if len(torch.unique(codes, dim=0)) != len(pages):
            raise ValueError("Duplicate program")
        device = m.memory.device
        reader = CapReader(directions(len(pages)), self.threshold).to(device)
        # Each command costs either one tick or n ticks. Store distinct
        # affine costs only. The schedule never depends on a runtime cue.
        sweeps = pages[:, :, 12].sum(1).long()
        local = (pages[:, :, 0] != 0).sum(1) - sweeps
        self.costs = sorted(set(zip(local.tolist(), sweeps.tolist())))
        self.reader = reader
        self.register_buffer("legacy_signs", _legacy_signs(len(pages)).to(device))
        self.register_buffer("codes", codes.to(device=device, dtype=torch.double))
        self.register_buffer("dictionary", dictionary.to(device))
        self.register_buffer(
            "levels", torch.arange(len(dictionary), device=device, dtype=torch.double)
        )

    @torch.jit.unused
    def append(self, program):
        """Install in eager mode before scripting. Old cues and the cell stay fixed."""
        new = self._page(program)
        pages = self.dictionary[self.codes.long()].cpu()
        self._install(torch.cat((pages, new.unsqueeze(0))))
        return self.reader.weights[-1].clone()

    @torch.jit.export
    def ticks(self, n: int) -> int:
        steps = 0
        for local, sweeps in self.costs:
            steps = max(steps, local + sweeps * n)
        return steps

    def _decode(self, flags: Tensor) -> Tensor:
        hats = control(flags @ self.codes, self.levels)
        return (hats @ self.dictionary).flatten(1)

    @torch.jit.export
    def recall(self, cue: Tensor) -> Tensor:
        if (
            cue.dim() != 2
            or cue.size(1) != self.reader.weights.size(1)
            or cue.dtype != torch.double
        ):
            raise ValueError("Expected FP64 cues [batch,64]")
        return self._decode(self.reader(cue))

    def _header(self, tape: Tensor, h: Tensor) -> Tensor:
        if (
            h.dim() != 2
            or h.size(0) != tape.size(0)
            or h.size(0) == 0
            or h.size(1) <= self.prefix
            or h.dtype != torch.double
        ):
            raise ValueError("Expected one packed FP64 frame per cue")
        direct = self.machine.bank.keys[15:16].expand(h.size(0), -1)
        return torch.cat((direct, h[:, 16:17], tape, h[:, self.prefix :]), 1)

    @torch.jit.export
    def enter(self, cue: Tensor, h: Tensor) -> Tensor:
        return self._header(self.recall(cue), h)

    @torch.jit.export
    def legacy_enter(self, h: Tensor) -> Tensor:
        """Reproduce v0 catalog matching, including its transition band."""
        q = h[:, :16]
        x = torch.relu(q * 8.0 + 1.0) - torch.relu(q * 8.0 - 1.0) - 1.0
        t = x @ self.legacy_signs.T - 15.5
        for gain in (131072.0, 262144.0, 262144.0):
            a = t * gain
            t = torch.relu(a) - torch.relu(a - 1.0)
        return self._header(self._decode(t), h)

    @torch.jit.export
    def legacy(self, h: Tensor) -> Tensor:
        return self.machine(self.legacy_enter(h))

    @torch.jit.export
    def legacy_routed(self, h: Tensor) -> Tensor:
        return self.machine.routed(self.legacy_enter(h))

    def _run(self, h: Tensor, routed: bool, index: Tensor | None) -> Tensor:
        m = self.machine
        batch = h.size(0)
        if index is None:
            n = int(float((h.size(1) - self.prefix) // (2 * m.registers)) ** 0.5)
            width = n
        else:
            if index.dim() != 3 or index.size(0) != batch or index.dtype != torch.long:
                raise ValueError("Expected int64 source indices [batch,n,degree]")
            n, width = index.size(1), index.size(2)
        if (
            n < 1
            or not 1 <= width <= 4096
            or self.prefix + 2 * m.registers * n * width != h.size(1)
        ):
            raise ValueError("Invalid register dimensions")

        # Trusted integer tapes already passed assemble at installation.
        words = h[:, 17 : self.prefix].reshape(batch, m.capacity, m.fields)
        valid = bit(words[:, 0:1, 0:1])
        if index is not None:
            mode = words[:, :, 0]
            bad = eq(mode, 3.0) + eq(mode, 4.0) + eq(mode, 7.0) + bit(words[:, :, 11])
            valid = both(valid, 1.0 - pos(bad.sum(1)[:, None, None]))
        initial = h[:, self.prefix :].reshape(batch, 2, m.registers, n, width)
        data, support = initial[:, 0], initial[:, 1]
        axis = torch.arange(width, device=h.device, dtype=h.dtype).reshape(1, 1, width)
        scratch = torch.zeros_like(data[:, 0])
        seen = torch.zeros_like(scratch)
        k = torch.zeros_like(h[:, :1, None])

        if routed:
            # Indices here refer only to examples. Retire stopped rows before
            # the next tick and restore the original order at writeback.
            ids = torch.arange(batch, device=h.device)
            result = initial.clone()
            status = torch.zeros_like(valid)
            for _ in range(self.ticks(n) + 1):
                live = (words[:, 0, 0] != 0) & (valid[:, 0, 0] != 0)
                keep = torch.nonzero(live).flatten()
                if keep.numel() != ids.numel():
                    done = torch.nonzero(~live).flatten()
                    rows = ids.index_select(0, done)
                    result.index_copy_(
                        0,
                        rows,
                        torch.stack(
                            (data.index_select(0, done), support.index_select(0, done)),
                            1,
                        ),
                    )
                    status.index_copy_(0, rows, valid.index_select(0, done))
                    if keep.numel() == 0:
                        break
                    ids = ids.index_select(0, keep)
                    data, support = (
                        data.index_select(0, keep),
                        support.index_select(0, keep),
                    )
                    words, k = words.index_select(0, keep), k.index_select(0, keep)
                    scratch, seen = (
                        scratch.index_select(0, keep),
                        seen.index_select(0, keep),
                    )
                    valid = valid.index_select(0, keep)
                    if index is not None:
                        index = index.index_select(0, keep)
                data, support, words, k, scratch, seen, risk = m._tick(
                    data, support, words, k, scratch, seen, axis, True, index
                )
                valid = both(valid, 1.0 - pos(risk.sum([1, 2], True)))
            valid = status
        else:
            # All rows, all scalar heads and every scheduled tick. Padding
            # has mode zero, so completed examples cannot write again.
            for _ in range(self.ticks(n)):
                data, support, words, k, scratch, seen, risk = m._tick(
                    data, support, words, k, scratch, seen, axis, False, None
                )
                valid = both(valid, 1.0 - pos(risk.sum([1, 2], True)))
            result = torch.stack((data, support), 1)

        ok = valid.flatten(1)
        payload = gate(result.flatten(1), ok) + gate(h[:, self.prefix :], 1.0 - ok)
        return torch.cat((h[:, :16], ok, h[:, 17 : self.prefix], payload), 1)

    def forward(self, cue: Tensor, h: Tensor) -> Tensor:
        return self._run(self.enter(cue, h), False, None)

    @torch.jit.export
    def guarded(self, cue: Tensor, h: Tensor) -> Tensor:
        """Optional noisy support channel. No rounding of present values.

        Recover each presence bit within .25 of 0 or 1. A single ambiguous
        bit rejects the entire example. Preserve raw operands on rejection.
        """
        if (
            cue.ndim != 2
            or h.ndim != 2
            or cue.size(0) != h.size(0)
            or h.size(1) <= self.prefix
            or (h.size(1) - self.prefix) % 2
        ):
            raise ValueError("Expected one complete packed frame per cue")
        raw = h[:, self.prefix :]
        values, marks = raw.chunk(2, 1)
        present = (marks - 1.0).abs() <= 0.25
        valid = (present | (marks.abs() <= 0.25)).all(1, True)
        clean = torch.where(present, values, 0.0)
        valid = valid & (clean.abs() <= 65536.0).all(1, True)
        payload = torch.cat((torch.where(valid, clean, 0.0), present.to(h.dtype)), 1)
        out = self.forward(
            torch.where(valid, cue, 0.0), torch.cat((h[:, : self.prefix], payload), 1)
        )
        result = torch.where(out[:, 16:17] == 1.0, out[:, self.prefix :], raw)
        return torch.cat((out[:, : self.prefix], result), 1)

    @torch.jit.export
    def routed(self, cue: Tensor, h: Tensor) -> Tensor:
        return self._run(self.enter(cue, h), True, None)

    @torch.jit.export
    def sparse(self, cue: Tensor, h: Tensor, index: Tensor) -> Tensor:
        return self._run(self.enter(cue, h), True, index)
