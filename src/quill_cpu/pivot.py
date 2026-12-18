"""Fixed-order elimination with one shared, uncompressed QI–Radon MLP."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.quill_v1.layers import CapReader, ProgramBank
from src.quill_v1.memory import directions


def _schur_gate() -> ProgramBank:
    # Import the compiler only when constructing a circuit. No compact refit.
    from src.quill_ops.compiler import build
    from src.quill_ops.examples import laws

    bank, _ = build({"schur": laws()["schur"]}, tolerance=1e-10)
    return ProgramBank(
        bank.directions.repeat_interleave(len(bank.shifts), dim=0),
        bank.shifts.repeat(len(bank.directions)),
        bank.readout.T,
        bank.bias,
    )


class PivotCircuit(nn.Module):
    """Batched FP64 systems with a separate program cue for each batch row.

    Call with shapes [batch,64], [batch,n,n], [batch,n,rhs]. Returns the
    solution [batch,n,rhs], system determinant [batch] and validity [batch].
    Both numeric outputs are zero on rejection. The same fixed schedule
    applies to every row. In order, the (system, right hand side) pairs are

    * solve              (A, B)
    * transpose_solve    (A.T, B)
    * inverse_columns    (A, rectangular identity of shape n by rhs)
    * absorb             (I - A, B)
    * expected_time      (I - A, ones), repeated across rhs
    * discounted_reward  (I - gamma A, B)

    For absorb and expected_time, A contains transient transitions and B
    immediate exit probabilities. For discounted_reward A is a transition
    matrix and B holds signed reward columns. Probability rows must be
    nonnegative with mass within 1e-12 of one. All A and B entries, including
    unused ones, must have magnitude <= 1.02 and <= 1 respectively.

    There is no pivoting. The *computed* pivots must stay in [0.68,1.02]
    and polarized coordinates in [-1,1]. This rejects zero or small pivots
    even in invertible systems. Validity checks the numerical domain, without
    certifying conditioning or bounding the final approximation error.
    """

    names = (
        "solve",
        "transpose_solve",
        "inverse_columns",
        "absorb",
        "expected_time",
        "discounted_reward",
    )

    def __init__(self, n: int, rhs: int = 2, *, gamma: float = 0.3, machine=None):
        super().__init__()
        if any(type(size) is not int or not 1 <= size <= 4096 for size in (n, rhs)):
            raise ValueError("n and rhs must be integers from 1 to 4096")
        if not 0 <= gamma < 1:
            raise ValueError("Expected discount in [0,1)")
        self.n, self.rhs = n, rhs
        self.reader = CapReader(directions(len(self.names), seed=2351))
        self.register_buffer("eye", torch.eye(n, dtype=torch.float64))
        self.register_buffer("columns", torch.eye(n, rhs, dtype=torch.float64))
        self.register_buffer("discount", torch.tensor([[gamma]], dtype=torch.float64))
        self.expanded = machine is None
        if machine is None:
            self.gate = _schur_gate()
        else:
            from src.quill_machine.program import LAWS

            from .circuit import Features

            self.gate = Features(machine.bank, [LAWS.index("schur")], {}, 0.0)
            self.to(machine.memory.device)

    @property
    def keys(self) -> Tensor:
        # A cue passed to torch.export must not alias the decoder weight.
        return self.reader.weights.clone()

    def _quotient(self, a: Tensor, b: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        # S(t,u) = t^2 / (1 + .2u). Polarization gives ab/p with one
        # parallel MLP call for both signs at every remaining position.
        t = torch.stack((a + b, a - b), dim=-1) * 0.5
        u = ((p - 0.85) * (1 / 0.17)).unsqueeze(-1).expand_as(t)
        ok = ((p >= 0.68) & (p <= 1.02)).flatten(1).all(1)
        ok = ok & (t.abs().flatten(1).amax(1) <= 1)
        # Check before clipping. This keeps invalid requests out of the
        # extrapolation region and handles rounding at the pivot endpoints.
        coords = torch.stack((t, u), dim=-1).clamp(-1, 1)
        if self.expanded and coords.numel() > 8192:
            # Limit the expanded 3825-neuron hidden layer to 4096 pairs
            # at a time. The directional implementation tiles internally.
            chunks = [self.gate(x) for x in coords.reshape(-1, 2).split(4096)]
            y = torch.cat(chunks, 0).reshape_as(t)
        else:
            y = self.gate(coords).squeeze(-1)
        return (y[..., 0] - y[..., 1]) * (1 / 0.85), ok

    def forward(
        self, cue: Tensor, A: Tensor, B: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        if (
            cue.ndim != 2
            or cue.size(0) == 0
            or cue.size(1) != self.reader.weights.size(1)
            or A.shape != (cue.size(0), self.n, self.n)
            or B.shape != (cue.size(0), self.n, self.rhs)
            or any(t.dtype != torch.float64 for t in (cue, A, B))
        ):
            raise ValueError("Expected FP64 [batch,64], [batch,n,n], [batch,n,rhs]")

        flags = self.reader(cue)
        ok = (flags.sum(1) == 1) & torch.isfinite(cue).all(1)
        ok = ok & (A.abs().amax((1, 2)) <= 1.02) & (B.abs().amax((1, 2)) <= 1)
        A = torch.where(ok[:, None, None], A, self.eye)
        B = torch.where(ok[:, None, None], B, 0.0)

        # The one-hot control gates select affine input wiring. No problem
        # index, host switch, or branch on the values of the cues or data.
        _, trans, inverse, absorb, time, reward = (flags > 0).unbind(1)
        exits = absorb | time
        mass = A.sum(-1)
        nonnegative = A.amin((1, 2)) >= 0
        stochastic = (mass - 1).abs().amax(1) <= 1e-12
        complete = (mass + B.sum(-1) - 1).abs().amax(1) <= 1e-12
        ok = ok & (~reward | (nonnegative & stochastic))
        ok = ok & (~exits | (nonnegative & (B.amin((1, 2)) >= 0) & complete))

        system = torch.where(trans[:, None, None], A.mT, A)
        system = torch.where(exits[:, None, None], self.eye - A, system)
        discounted = F.linear(A.unsqueeze(-1), self.discount).squeeze(-1)
        system = torch.where(reward[:, None, None], self.eye - discounted, system)
        rhs = torch.where(inverse[:, None, None], self.columns, B)
        rhs = torch.where(time[:, None, None], 1.0, rhs)

        # The Schur complement of M in [[M, R/2], [-I/2, 0]] is M^-1 R/4.
        # Scaling gives room for rows of ones and for propagated RHS values.
        z = torch.cat((system, rhs * 0.5), dim=-1)
        pivots = []
        for _ in range(self.n):
            p = z[:, :1, :1]
            pivots.append(p.flatten(1))
            # In the lower block, future identity rows have zero in every
            # column eliminated so far. Introduce exactly one row per step.
            # This keeps n active rows and eliminates zero outer products.
            left = torch.cat((z[:, 1:, :1], torch.full_like(p, -0.5)), 1)
            right = z[:, :1, 1:]
            delta, valid = self._quotient(left, right, p)
            ok = ok & valid
            z = torch.cat((z[:, 1:, 1:], torch.zeros_like(right)), 1) - delta
        solution = z * 4

        # Normalize pivots so products stay in the box. An unpaired entry
        # passes intact to the next level of this fixed balanced tree.
        x = torch.cat(pivots, dim=1) * (1 / 1.02)
        width = self.n
        for _ in range((self.n - 1).bit_length()):
            end = width - width % 2
            left, right = x[:, :end:2], x[:, 1:end:2]
            product, valid = self._quotient(left, right, torch.ones_like(left))
            ok = ok & valid
            x = torch.cat((product, x[:, end:]), dim=1)
            width = (width + 1) // 2
        determinant = x[:, 0] * (1.02**self.n)
        ok = ok & torch.isfinite(solution).all((1, 2)) & torch.isfinite(determinant)
        return (
            torch.where(ok[:, None, None], solution, 0.0),
            torch.where(ok, determinant, 0.0),
            ok,
        )
