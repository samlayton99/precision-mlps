"""Unseen compiled programs compared with the released v0 direct input."""

from itertools import product

import pytest
import torch

from src.quill_cpu.catalog import ROOT, frozen_machine
from src.quill_cpu.circuit import Circuit
from src.quill_machine import Instruction as I
from src.quill_machine import frame, unpack
from src.quill_machine.program import ACCUM, BASIC, LAWS, REDUCTIONS


@pytest.fixture(scope="module")
def machines():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        release = torch.jit.load(str(ROOT / "matrix_machine.pt"), map_location="cpu")
        yield frozen_machine(), release
    finally:
        torch.set_num_threads(before)


def compare(machines, program, examples, *, expected=None, atol=0.0):
    machine, release = machines
    h = torch.cat([frame(machine, inputs, program=program) for inputs in examples])
    before = h.clone()
    oracle = release.routed(h)
    actual = Circuit(machine, program)(h)
    assert torch.equal(h, before)
    assert torch.equal(actual[:, : machine.prefix], oracle[:, : machine.prefix]), (
        program
    )
    ok, x, support = unpack(machine, actual)
    ok0, ref, support0 = unpack(machine, oracle)
    expected = [1] * len(examples) if expected is None else expected
    assert ok0.tolist() == ok.tolist() == expected, program
    assert torch.equal(support, support0), program
    assert (x[support == 0.0] == 0.0).all()
    assert torch.equal(actual[ok == 0.0], before[ok == 0.0]), program
    torch.testing.assert_close(x, ref, atol=atol, rtol=0.0)
    return x, support


def dyadic(n):
    # Small exact inputs keep all Boolean comparisons away from the v0
    # transition band. Stored zeros and absent entries occur independently.
    g = torch.Generator().manual_seed(6203 + n)
    for _ in range(3):
        data = {}
        for r in range(6):
            x = torch.randint(-4, 5, (n, n), generator=g).double() / 16.0
            p = torch.rand((n, n), generator=g) > 0.3
            x[0, 0], p[0, 0] = 0.0, True
            if n > 1:
                p[-1, :] = False
            data[r] = x, p
        yield data


def test_masks_transposes_all_accumulators_and_overlapping_reads(machines):
    inputs = list(dyadic(4))
    layouts = ("zip", "union", "mxm", "via", "mxv", "rows")
    flags = product((False, True), repeat=5)
    for j, (ta, tb, valued, complement, replace) in enumerate(flags):
        program = []
        # Touch each destination once. Source and mask aliases force the
        # circuit to read pre-write planes while seeing earlier commands.
        for r, layout in enumerate(layouts):
            mask = (r, (r + 1) % 6, None)[(j + r) % 3]
            b = r if layout == "rows" else (r + 1) % 6
            fn = "first" if layout == "rows" else BASIC[(j + r) % len(BASIC)]
            fold = (
                REDUCTIONS[j % len(REDUCTIONS)]
                if layout in ("rows", "mxv", "mxm")
                else "add"
            )
            program.append(
                I(
                    layout,
                    r,
                    r,
                    b,
                    fn,
                    fold,
                    ACCUM[(j + r) % len(ACCUM)],
                    mask,
                    valued,
                    complement,
                    replace,
                    ta,
                    tb and layout != "rows",
                    repeat=(j + r) % 2,
                )
            )
        compare(machines, program, inputs)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_nonassociative_folds_singletons_and_skipped_terms(machines, n):
    data = list(dyadic(n))
    x = torch.linspace(-0.54, 0.76, n, dtype=torch.double).repeat(n, 1)
    p = torch.ones_like(x, dtype=torch.bool)
    p[:, 0] = False
    p[-1, 0] = True
    if n > 2:
        p[:, 2] = False
    q = torch.ones_like(p)
    q[1:, -1] = False
    data.extend([{0: (v, p), 1: (x, q)} for v in (x, x.flip(1))])
    program = [
        I("mxm", 2, 0, 1, "first", "wave"),
        I("mxm", 3, 0, 1, "heat", "phase", ta=True, tb=True),
        I("mxm", 4, 0, 1, "first", "or"),
        I("mxm", 0, 1, 0, "sub", "sub", tb=True, repeat=0),
    ]
    values, support = compare(machines, program, data, atol=1e-10)
    # The only contributing term in the bottom right survives the Boolean
    # fold unchanged. Reverse operands change the ordered wave calculation.
    assert support[-2, 4, -1, -1]
    assert values[-2, 4, -1, -1] == x[-1, 0]
    if n == 5:
        assert abs(values[-2, 2, -1, 0] - values[-1, 2, -1, 0]) > 1e-3


def test_every_scalar_head_as_a_custom_fold(machines):
    # Exactly two terms, so a law's result never re-enters its domain.
    g = torch.Generator().manual_seed(357)
    samples = [
        {j: torch.rand(2, 2, generator=g, dtype=torch.double) - 0.5 for j in (0, 1)}
        for _ in range(3)
    ]
    for i in range(0, len(LAWS), 4):
        program = [
            I("mxm", 2 + j, 0, 1, "product", law)
            for j, law in enumerate(LAWS[i : i + 4])
        ]
        compare(machines, program, samples, atol=1e-10)


def test_late_failure_rolls_back_all_registers(machines):
    x = torch.ones((3, 3), dtype=torch.double)
    empty = torch.zeros_like(x)
    # Input domain checks apply where both operands are present even if
    # a later mask hides all results. A missing operand disables the check.
    program = [
        I("zip", 4, 0, 1, "add"),
        I("zip", 0, 4, 1, "heat", mask=3, replace=True),
    ]
    compare(
        machines,
        program,
        [{0: 0.6 * x, 1: 0.6 * x}, {0: 0.3 * x, 1: 0.4 * x}, {0: 3 * x, 1: (x, empty)}],
        expected=[0, 1, 1],
        atol=1e-10,
    )

    # A masked output cannot undo overflow in the live prefix of a fold.
    program = [I("zip", 3, 1, 1, "one"), I("mxm", 0, 0, 1, "first", mask=2)]
    high = torch.tensor([40000.0, 40000.0, -40000.0]).repeat(3, 1)
    compare(
        machines,
        program,
        [{0: a, 1: x} for a in (high, high.roll(1, 1))],
        expected=[0, 1],
    )

    # Custom folds require both arguments in range, except for the initial
    # value when it is the sole present term.
    program = [I("zip", 3, 0, 1, "one"), I("mxm", 0, 0, 1, "add", "wave")]
    compare(
        machines, program, [{0: x, 1: x}, {0: x, 1: (x, torch.eye(3))}], expected=[0, 1]
    )


def test_packed_lu_alias_and_rejection(machines):
    a = torch.eye(3, dtype=torch.double) * 0.94
    a[2, 0], a[0, 1] = 0.04, -0.03
    b = a.clone()
    b[1, 1] = 0.65
    support = torch.ones_like(a)
    support[2, 0] = 0.0
    program = [
        I("zip", 2, 0, 0, "first", ta=True, tb=True),
        I("lu", 2, 2, 2, "schur"),
        I("union", 2, 2, 0, "sub", ta=True),
    ]
    compare(
        machines,
        program,
        [{0: a}, {0: b}, {0: (a, support)}],
        expected=[1, 0, 0],
        atol=1e-10,
    )


def test_comparison_band_is_inherited_from_v0(machines):
    # These are controller outputs, including a fractional gate in the
    # transition interval. Acceptance alone does not imply exact ordering.
    samples = [
        {0: [[gap]], 1: [[0.0]]} for gap in (1e-12, 2.0**-32, 1.5 * 2.0**-32, 2.0**-31)
    ]
    x, _ = compare(machines, [I("zip", 2, 0, 1, "gt")], samples)
    assert x[:, 2, 0, 0].tolist() == [0.0, 0.0, 0.5, 1.0]
