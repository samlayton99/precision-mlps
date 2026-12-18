"""Offline assembly and example key bindings. No numerical inputs are inspected."""
from dataclasses import dataclass

import torch

# Code zero in the first field is a stop. Each field has its own coordinate.
LAYOUT = ("stop", "zip", "union", "mxm", "via", "mxv", "rows", "lu")
BASIC = ("first", "second", "add", "sub", "min", "max", "and", "or", "one", "gt")
LAWS = ("product", "schur", "diffusion", "phase", "heat", "wave", "log_survival", "flux",
        "forward_q", "forward_v", "damped_q", "damped_v", "reverse_q", "reverse_v",
        "long_q", "long_v")
FUNCTIONS = BASIC + LAWS
REDUCTIONS = ("add", "min", "max", "and", "or")
ACCUM = ("set", "add", "min", "max", "and", "or")
FIELDS = 13


@dataclass(frozen=True)
class Instruction:
    """References to numbered value/support planes. No runtime function callbacks.

    repeat=0 repeats for the matrix side length. mxm, via and lu implicitly
    sweep that many inner indices. Rows and mxv broadcast their reduced result.
    """
    layout: str
    dst: int
    a: int
    b: int
    fn: str = "first"
    reduce: str = "add"
    accum: str = "set"
    mask: int | None = None
    valued: bool = False
    complement: bool = False
    replace: bool = False
    ta: bool = False
    tb: bool = False
    repeat: int = 1

    def encode(self, registers):
        mode = LAYOUT.index(self.layout)
        if not mode:
            raise ValueError("Padding is reserved for stop")
        for r in (self.dst, self.a, self.b, 0 if self.mask is None else self.mask):
            if type(r) is not int or not 0 <= r < registers:
                raise ValueError("Register out of range")
        if any(type(v) is not bool for v in (self.valued,self.complement,self.replace,self.ta,self.tb)):
            raise ValueError("Mask and transpose flags must be Boolean")
        if self.repeat not in (0, 1):
            raise ValueError("Use repeat=1 or repeat=0 (one sweep)")
        if self.layout in ("rows", "mxv") and self.reduce not in REDUCTIONS:
            raise ValueError("Tree reductions support add/min/max/and/or. Use mxm for custom folds.")
        if self.layout not in ("rows", "mxv", "mxm") and self.reduce != "add":
            raise ValueError("Reduction requires rows, mxv or mxm")
        if self.layout == "lu" and (self.fn != "schur" or self.dst != self.a
                or self.b != self.a or self.ta or self.tb or self.mask is not None
                or self.complement or self.accum != "set"):
            raise ValueError("LU requires in-place, unmasked Schur updates")
        if self.layout == "rows" and (self.fn != "first" or self.b != self.a or self.tb):
            raise ValueError("rows reduces a single input, set b=a and fn=first")
        sweep = self.layout in ("mxm", "via", "lu") or self.repeat == 0
        return (mode, self.dst, self.a, self.b, FUNCTIONS.index(self.fn),
                FUNCTIONS.index(self.reduce), ACCUM.index(self.accum),
                0 if self.mask is None else self.mask+1, int(self.valued),
                int(self.complement), int(self.replace), int(self.ta)+2*int(self.tb), int(sweep))


def assemble(program, registers=6, capacity=12):
    """Dense small control record, exact even when round-tripped through FP32."""
    rows = [i.encode(registers) for i in program]
    if not 1 <= len(rows) <= capacity:
        raise ValueError("Empty program or instruction budget exceeded")
    words = torch.zeros((capacity, FIELDS), dtype=torch.float64)
    words[:len(rows)] = torch.tensor(rows)
    return words


def library():
    """The 16th key is reserved for a new program supplied in the activation."""
    I = Instruction
    return {
        "plus_times": [I("mxm", 2, 0, 1, "product")],
        "min_plus": [I("mxm", 2, 0, 1, "add", "min")],
        "boolean": [I("mxm", 2, 0, 1, "and", "or")],
        "distances": [I("mxv", 1, 0, 1, "add", "min", accum="min", repeat=0)],
        "reachability": [I("via", 0, 0, 0, "and", accum="or")],
        "all_pairs": [I("via", 0, 0, 0, "add", accum="min")],
        "lu": [I("lu", 0, 0, 0, "schur")],
        "masked_wave": [I("mxm", 2, 0, 1, "wave", mask=3, replace=True)],
        "survival": [I("mxv", 2, 0, 1, "log_survival")],
        "nonlinear_walk": [I("mxv", 2, 0, 1, "diffusion", "max"),
                           I("mxv", 1, 0, 2, "phase", "min")],
        "gram_lu": [I("mxm", 2, 0, 0, "product", ta=True),
                    I("lu", 2, 2, 2, "schur")],
        "pendulum": [I("zip", 2, 0, 1, "forward_q"), I("zip", 3, 0, 1, "forward_v")],
        "row_max": [I("rows", 2, 0, 0, reduce="max")],
        "kernel_fold": [I("mxm", 2, 0, 1, "heat", "wave")],
        "intersection": [I("zip", 2, 0, 1, "flux")],
    }
