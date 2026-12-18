"""Construction-time choices for a single shared pivot recurrence."""

from dataclasses import dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class Program:
    """One row of coefficients, independent of the matrix size and step count.

    product starts with [A, 0] and folds terms from A[:, k] and an external
    row of the right operand. closure starts with [A, R], using the internal
    row of that same state. solve also uses the internal row and normalizes
    it by the current pivot. Its optional transition coefficient g makes the
    system I - g A. The right operand defaults to B, or I for closure.
    identity is the supported diagonal value of the optional identity RHS.
    """

    name: str
    pair: str = "product"
    reduce: str = "add"
    finish: str = "identity"
    geometry: str = "product"
    identity: float = 1.0
    check: str = "box"
    transpose: bool = False
    rhs: str = "auto"
    transition: float | None = None
    output_scale: float = 1.0


def catalog() -> tuple[Program, ...]:
    return (
        Program("matmul"),
        Program("transpose_matmul", transpose=True),
        Program("gram", transpose=True, rhs="a"),
        Program("min_plus", "add", "min"),
        Program("max_plus", "add", "max"),
        Program("max_min", "min", "max"),
        Program("max_times", "product", "max"),
        Program("boolean", "and", "max"),
        Program(
            "two_hop", "log_survival", finish="failure_complement", check="nonnegative"
        ),
        Program("product_cauchy", "log_cauchy", finish="exp"),
        Program("gaussian", "log_rbf", finish="exp"),
        Program("exponential_dot", finish="exp"),
        Program("js", "js"),
        Program("ordered_difference", reduce="sub"),
        Program("row_max", "first", "max", rhs="ones"),
        Program(
            "apsp",
            "add",
            "min",
            geometry="closure",
            identity=0.0,
            check="nonnegative_a",
        ),
        Program("widest", "min", "max", geometry="closure", check="nonnegative_a"),
        Program("reachability", "one", "max", geometry="closure"),
        Program(
            "reliable", "product", "max", geometry="closure", check="nonnegative_a"
        ),
        Program("solve", geometry="solve"),
        Program("transpose_solve", geometry="solve", transpose=True),
        Program("inverse", geometry="solve", rhs="identity"),
        Program("absorption", geometry="solve", transition=1.0, check="exits"),
        Program(
            "expected_time", geometry="solve", transition=1.0, rhs="ones", check="exits"
        ),
        Program("discounted", geometry="solve", transition=0.4, check="stochastic"),
        Program("logdet", geometry="solve", rhs="zero", finish="logdet"),
        Program("lu", geometry="solve", rhs="zero", finish="lu"),
        Program(
            "terminal_kernel",
            "add",
            "min",
            geometry="closure",
            rhs="b",
            check="nonnegative",
            output_scale=-1.0,
            finish="exp",
        ),
    )


def coefficients(program: Program, pairs: tuple[str, ...], scalars: tuple[str, ...]):
    """Expand a declarative program to affine weights and binary gates."""
    p = program
    solve = p.geometry == "solve"
    product = p.geometry == "product"
    native = ("add", "min", "max", "and", "one", "first")
    if set(native).intersection(pairs):
        raise ValueError("Native pair names are reserved")
    if not isinstance(p.name, str) or not p.name:
        raise ValueError("Programs require a nonempty name")
    if (
        p.geometry not in ("product", "closure", "solve")
        or type(p.transpose) is not bool
    ):
        raise ValueError("Invalid geometry or transpose")
    if p.pair not in (*pairs, *native) or p.reduce not in ("add", "min", "max", "sub"):
        raise ValueError("Unknown pair law or reduction")
    if p.finish not in (*scalars, "identity", "logdet", "lu"):
        raise ValueError("Unknown finish law")
    if p.check not in ("box", "nonnegative", "nonnegative_a", "exits", "stochastic"):
        raise ValueError("Unknown input constraints")
    if solve and (p.pair != "product" or p.reduce != "add"):
        raise ValueError("Numerical elimination requires product and addition")
    if p.finish in ("logdet", "lu") and not solve:
        raise ValueError("Pivot readouts require numerical elimination")
    if p.transition is not None and (not solve or not 0.0 <= p.transition <= 1.0):
        raise ValueError("Only a solve can form I - g A with g in [0,1]")
    if not isfinite(p.identity) or abs(p.identity) > 1.0:
        raise ValueError("Invalid identity value")
    if not isfinite(p.output_scale):
        raise ValueError("Expected a finite output scale")
    rhs = p.rhs
    if rhs == "auto":
        rhs = "identity" if p.geometry == "closure" else "b"
    if rhs not in ("a", "b", "identity", "ones", "zero"):
        raise ValueError("Unknown right operand")

    # The order matches the single affine control projection in the layer.
    wiring = (
        product,
        solve,
        p.transpose,
        rhs == "a",
        rhs == "identity",
        rhs == "ones",
        rhs == "zero",
        p.identity,
        p.transition is not None,
        1.0 if p.transition is None else -p.transition,
        p.check != "box",
        p.check in ("nonnegative", "exits"),
        p.check == "exits",
        p.check == "stochastic",
        p.finish == "logdet",
        p.finish == "lu",
        p.output_scale,
        p.finish in scalars,
        p.pair in pairs,
        *(p.pair == name for name in native),
        p.reduce == "min",
        p.reduce == "max",
        p.reduce == "sub",
    )
    return (
        *wiring,
        *(p.pair == name for name in pairs),
        *(p.finish == name for name in scalars),
    )


def install(programs, pairs, scalars):
    names = tuple(p.name for p in programs)
    if not names or len(set(names)) != len(names):
        raise ValueError("Install a nonempty set of uniquely named programs")
    rows = [coefficients(p, pairs, scalars) for p in programs]
    return names, torch.tensor(rows, dtype=torch.float64)
