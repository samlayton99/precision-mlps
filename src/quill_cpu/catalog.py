"""Recover the exact weights and stored instructions of the v0 release."""

import json
from pathlib import Path

import torch

from src.quill_machine import Instruction, Machine, assemble
from src.quill_machine.program import ACCUM, FUNCTIONS, LAYOUT
from src.quill_ops.bank import Bank

ROOT = Path(__file__).resolve().parents[2] / "results/quill_machine"


def frozen_machine() -> Machine:
    frozen = torch.jit.load(str(ROOT / "matrix_machine.pt"), map_location="cpu")
    b = frozen.bank
    bank = Bank(b.directions, 1.0, -b.shifts, b.readout, b.bias, bound=b.bound)
    model = Machine(bank, frozen.registers, frozen.capacity)
    model.load_state_dict(frozen.state_dict(), strict=True)
    return model.eval()


def resident() -> dict[str, list[Instruction]]:
    folder = ROOT / "stress"
    names = json.loads((folder / "workloads.json").read_text())["catalog"]["names"]
    saved = torch.jit.load(str(folder / "workloads.pt"), map_location="cpu")
    pages = saved.dictionary[saved.words.long()]
    programs = {}
    for name, page in zip(names, pages, strict=True):
        program = []
        for row in page.long().tolist():
            mode, dst, a, b, fn, fold, acc, mask, valued, comp, replace, tr, sweep = row
            if not mode:
                break
            layout = LAYOUT[mode]
            program.append(
                Instruction(
                    layout,
                    dst,
                    a,
                    b,
                    FUNCTIONS[fn],
                    FUNCTIONS[fold],
                    ACCUM[acc],
                    mask - 1 if mask else None,
                    bool(valued),
                    bool(comp),
                    bool(replace),
                    bool(tr & 1),
                    bool(tr & 2),
                    0 if sweep and layout not in ("via", "mxm", "lu") else 1,
                )
            )
        if not torch.equal(assemble(program), page):
            raise ValueError(f"Invalid v0 program {name}")
        programs[name] = program
    return programs
