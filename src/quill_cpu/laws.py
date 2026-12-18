"""Offline extension of the v0 vocabulary for specialized circuits."""

from dataclasses import replace

import torch

from src.quill_machine import Machine, assemble
from src.quill_machine.core import gate, limit, pos
from src.quill_machine.program import FUNCTIONS
from src.quill_ops.bank import Bank


def encode(machine, programs, names):
    """Keep old IDs and assign extra pair laws consecutive IDs after v0."""
    names = (*getattr(machine, "extra_names", ()), *names)
    if len(set(names)) != len(names) or any(
        not isinstance(name, str) or not name or name in FUNCTIONS for name in names
    ):
        raise ValueError("Extra laws require new, nonempty names")
    codes = {name: len(FUNCTIONS) + i for i, name in enumerate(names)}
    pages = []
    for program in programs:
        program = tuple(program)
        # Substitution is only for the original assembler's type checking.
        # It disallows a custom LU law or an ordered fold on a tree reduction.
        checked = [
            replace(
                cmd,
                fn="product" if cmd.fn in codes else cmd.fn,
                reduce="product" if cmd.reduce in codes else cmd.reduce,
            )
            for cmd in program
        ]
        page = assemble(checked, machine.registers, machine.capacity)
        for i, cmd in enumerate(program):
            if cmd.fn in codes:
                page[i, 4] = codes[cmd.fn]
            if cmd.reduce in codes:
                page[i, 5] = codes[cmd.reduce]
        pages.append(page.flatten())
    return torch.stack(pages).to(machine.memory.device)


def extra_columns(bank, laws, tolerance):
    """Compile pure QI weights, matching the existing profile grid if compact."""
    from src.quill_machine.compact import compact
    from src.quill_ops.compiler import box_points, build

    source, _ = build(laws, tolerance=tolerance)
    if bank.shifts.numel() == 32:
        source = compact(source)
    if not (
        torch.equal(source.directions, bank.directions.cpu())
        and torch.equal(source.shifts, bank.shifts.cpu())
    ):
        raise ValueError("Incompatible QI bank geometry")
    z = box_points(2, power=12, seed=773)
    got = source.all_values(torch.from_numpy(z))[:, : len(laws)]
    for (name, fn), values in zip(laws.items(), got.T, strict=True):
        error = (values - torch.as_tensor(fn(z))).abs().max()
        if not (error <= tolerance and values.abs().max() < bank.bound):
            raise ValueError(f"{name} failed sampled tolerance or selector range")
    return source.readout[:, : len(laws)].T.to(bank.bias.device), source.bias[
        : len(laws)
    ].to(bank.bias.device)


class _WideBank(Bank):
    """The legacy key interface addresses the first 16 scalar laws."""

    def forward(self, x: torch.Tensor, cue: torch.Tensor) -> torch.Tensor:
        return self.select(self.all_values(x)[:, :16], self.flags(cue))


class ExtendedMachine(Machine):
    """Keep the original 16 program keys and widen the local law readout.

    The inherited register cell, program capacity, mask semantics, v0 head
    numbers and direct-input protocol stay fixed. Only the number of scalar
    outputs was hard-coded to 16 in Machine._quill.
    """

    def __init__(self, machine, laws, *, tolerance=1e-10):
        if not laws or hasattr(machine, "extra_names"):
            raise ValueError("Supply the original machine and a nonempty extension")
        b = machine.bank
        bank = _WideBank(
            b.directions.cpu(),
            1.0,
            -b.shifts.cpu(),
            b.readout.cpu(),
            b.bias.cpu(),
            bound=b.bound,
        )
        super().__init__(bank, machine.registers, machine.capacity)
        self.to(machine.memory.device)
        self.load_state_dict(machine.state_dict())
        self.extra_names = tuple(laws)
        if any(not isinstance(s, str) or not s or s in FUNCTIONS for s in laws):
            raise ValueError("Extra laws require new, nonempty names")
        readout, bias = extra_columns(self.bank, laws, tolerance)
        self.bank.readout = torch.cat((self.bank.readout, readout.T), 1)
        self.bank.bias = torch.cat((self.bank.bias, bias))
        count = len(FUNCTIONS) + len(laws)
        self.functions = torch.arange(
            count, dtype=torch.double, device=self.memory.device
        )
        self.levels = torch.arange(
            max(count, self.registers + 1),
            dtype=torch.double,
            device=self.memory.device,
        )
        self.limits[4:6] = count - 1

    def _quill(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        use: torch.Tensor,
        heads: torch.Tensor,
        routed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u, v = gate(x, use), gate(y, use)
        bad = pos(
            torch.relu(u - 1.0)
            + torch.relu(-1.0 - u)
            + torch.relu(v - 1.0)
            + torch.relu(-1.0 - v)
        )
        points = torch.stack((limit(u, 1.0), limit(v, 1.0)), -1).reshape(-1, 2)
        if routed:
            ids = torch.nonzero(use.reshape(-1)).flatten()
            if not ids.numel():
                return torch.zeros_like(x), bad
            all_heads = self.bank.all_values(points.index_select(0, ids))
            chosen = heads.index_select(0, ids // (x.size(1) * x.size(2)))
            z = self.bank.select(all_heads, chosen)
            return torch.zeros_like(x).flatten().index_copy(0, ids, z).reshape_as(
                x
            ), bad
        out = self.bank.all_values(points).reshape(
            x.size(0), x.size(1), x.size(2), heads.size(1)
        )
        return gate(self.bank.select(out, heads[:, None, None, :]), use), bad
