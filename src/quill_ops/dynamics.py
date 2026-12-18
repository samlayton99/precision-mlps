"""Offline flow data and a pure neural deployment for a family of pendulums."""
import numpy as np
from scipy.integrate import solve_ivp
import torch
from torch import Tensor, nn

from .compiler import build_vector, Geometry
from .examples import laws
from .layers import PairPrograms

# duration, damping, acceleration coefficient. Units are nondimensional.
SCENARIOS = ((.5, 0., 1.), (.5, .3, 1.), (-.5, 0., 1.), (1., 0., 1.))


def oracle(z, scenario=0):
    """Reference only. Each input row is an initial (angle, angular velocity)."""
    duration, drag, gravity = SCENARIOS[scenario]

    def rhs(_, y):
        q, v = y.reshape(2, -1)
        return np.stack((v, -gravity*np.sin(q) - drag*v)).ravel()

    result = solve_ivp(rhs, (0., duration), z.T.ravel(), t_eval=[duration],
                       rtol=3.e-14, atol=1.e-15, method="DOP853")
    if not result.success:
        raise ArithmeticError(result.message)
    return result.y[:, -1].reshape(2, -1).T


def flow_targets(x):
    return np.column_stack([oracle(x, j) for j in range(len(SCENARIOS))])


def suite(geometry=Geometry(), tolerance=1e-10):
    funcs = laws()
    names = list(funcs)+[f"flow{j}_{coordinate}" for j in range(4) for coordinate in ("q", "v")]

    def fields(x):
        return np.column_stack([f(x) for f in funcs.values()]+[flow_targets(x)])

    bank, info = build_vector(fields, names, geometry, tolerance=tolerance)
    return Engine(bank), info


class Engine(nn.Module):
    """One bank for paired fields, graph messages, matrix programs and flow maps.

    forward uses a 32-D synthetic interface. Local laws, contract and lu are
    exported via the nested pair module. No source functions survive scripting.
    """
    def __init__(self, bank, half_kick=.0125):
        super().__init__()
        if bank.keys.shape != (16, 16):
            raise ValueError("Expected the 16-column suite")
        self.pair = PairPrograms(bank)
        self.half_kick = float(half_kick)
        base = torch.ones((1, 1), dtype=torch.double)
        for _ in range(5):
            base = torch.cat((torch.cat((base, base), 1), torch.cat((base, -base), 1)), 0)
        base = base/np.sqrt(32.)
        self.register_buffer("reader", base[:2])
        self.register_buffer("query", base[2:18])
        self.register_buffer("writer", base[18:20])

    @torch.jit.export
    def flow(self, state: Tensor, cue: Tensor) -> Tensor:
        """Keys 8, 10, 12 and 14 select two adjacent readout columns."""
        flags = self.pair.bank.flags(cue)[:, 8::2]
        y = self.pair.bank.all_values(state)
        q = self.pair.bank.select(y[:, 8::2], flags)
        v = self.pair.bank.select(y[:, 9::2], flags)
        return torch.stack((q, v), 1)

    def forward(self, h: Tensor) -> Tensor:
        state, cue = h @ self.reader.T, h @ self.query.T
        return h + self.flow(state, cue) @ self.writer

    @torch.jit.export
    def evolve(self, state: Tensor, program: Tensor) -> Tensor:
        """Execute a supplied time schedule. Stay in the box at each input."""
        for i in range(program.size(0)):
            state = self.flow(state, program[i:i+1])
        return state

    @torch.jit.export
    def ring(self, state: Tensor, program: Tensor) -> Tensor:
        """Spring-coupled pendulums with a symmetric split, fixed half kick.

        For forward duration 0.5 and spring constant k use half_kick=0.25*k.
        The two neighbor operations are affine with periodic boundaries.
        """
        for i in range(program.size(0)):
            state = self._kick(state, self.half_kick)
            state = self.flow(state, program[i:i+1])
            state = self._kick(state, self.half_kick)
        return state

    def _kick(self, state: Tensor, coefficient: float) -> Tensor:
        q, v = state[:, 0], state[:, 1]
        lap = torch.roll(q, 1, 0) + torch.roll(q, -1, 0) - 2.*q
        return torch.stack((q, v + coefficient*lap), 1)
