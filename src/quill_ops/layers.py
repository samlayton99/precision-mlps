"""Repeated *wiring* around a frozen QI bank. No calls to source functions here."""
import torch
from torch import Tensor, nn
from .bank import Bank


class PairPrograms(nn.Module):
    """Two-input laws with local, contraction, graph and pivot wiring.

    All matrix arguments are rank two. A single query [1, slots] selects a
    function for an entire operation. Loops depend on shapes, not on values.
    """
    def __init__(self, bank: Bank, tile=32):
        super().__init__()
        if bank.directions.size(1) != 2 or tile <= 0:
            raise ValueError("Need two-input functions and a positive tile")
        self.bank = bank
        self.tile = tile

    def forward(self, pairs: Tensor, cue: Tensor) -> Tensor:
        return self.bank(pairs, cue)

    def _one(self, cue: Tensor) -> Tensor:
        if cue.ndim != 2 or cue.size(0) != 1:
            raise ValueError("Use one row of cue coordinates")
        return self.bank.flags(cue)

    def _pairs(self, a: Tensor, b: Tensor, flags: Tensor) -> Tensor:
        z = torch.stack((a, b), -1).reshape(-1, 2)
        return self.bank.select(self.bank.all_values(z), flags).reshape_as(a)

    @torch.jit.export
    def contract(self, a: Tensor, b: Tensor, cue: Tensor, reduction: str = "sum") -> Tensor:
        """C[i,j] = reduce_k F(a[i,k], b[k,j]); fixed affine / ReLU reduction."""
        if a.dim() != 2 or b.dim() != 2 or a.size(1) != b.size(0) or a.size(1) == 0:
            raise ValueError("Expected [m,k], [k,n], k positive")
        if reduction != "sum" and reduction != "min" and reduction != "max":
            raise ValueError("Unsupported reduction")
        flags = self._one(cue)
        rows = torch.jit.annotate(list[Tensor], [])
        for x in a.split(self.tile, 0):
            cols = torch.jit.annotate(list[Tensor], [])
            for y in b.split(self.tile, 1):
                left, right = torch.broadcast_tensors(x[:, None, :], y.T[None, :, :])
                v = self._pairs(left, right, flags)
                if reduction == "sum":
                    out = v.sum(-1)
                else:
                    while v.size(-1) > 1:
                        even = 2*(v.size(-1)//2)
                        x0, x1 = v[..., :even:2], v[..., 1:even:2]
                        delta = torch.relu(x0-x1)
                        merged = x0-delta if reduction == "min" else x1+delta
                        v = torch.cat((merged, v[..., even:]), -1)
                    out = v[..., 0]
                cols.append(out)
            rows.append(torch.cat(cols, 1))
        return torch.cat(rows, 0)

    @torch.jit.export
    def chain(self, matrix: Tensor, state: Tensor, cues: Tensor) -> Tensor:
        """Repeated dense message passing. One cue selects the pair function per step.

        X'[i,j] = mean_k F(A[i,k], X[k,j]). Columns are independent signals.
        Normalization uses the fixed fan-in. Zero entries of A are values.
        """
        if (matrix.dim() != 2 or matrix.size(0) != matrix.size(1)
                or matrix.size(0) == 0 or state.dim() != 2
                or state.size(0) != matrix.size(1) or cues.dim() != 2):
            raise ValueError("Expected [n,n], [n,channels], [steps,slots]")
        for t in range(cues.size(0)):
            state = self.contract(matrix, state, cues[t:t+1], "sum") * (1./matrix.size(1))
        return state

    @torch.jit.export
    def messages(self, edge: Tensor, present: Tensor, source: Tensor, cue: Tensor) -> Tensor:
        """One row per receiver, explicit support even for zero weights."""
        if edge.dim() != 2 or edge.shape != present.shape or source.dim() != 1 or source.numel() != edge.size(1):
            raise ValueError("Need equally shaped edge/mask matrices and one source per column")
        flags = self._one(cue)
        value = self._pairs(edge, source.expand_as(edge), flags)
        offset = self.bank.bound * (present - 1.)
        return (torch.relu(value+offset) - torch.relu(-value+offset)).sum(1)

    @torch.jit.export
    def pivot(self, x: Tensor, column: Tensor, row: Tensor, p: Tensor, cue: Tensor) -> Tensor:
        """X' = X - [F((a+b)/2, normalized p) - F((a-b)/2, normalized p)]."""
        flags = self._one(cue)
        return x - self._polarize(column[:, None], row[None, :], (p-1.)*5., flags)

    def _polarize(self, a: Tensor, b: Tensor, t: Tensor, flags: Tensor) -> Tensor:
        plus = (a+b)*.5
        minus = (a-b)*.5
        z = torch.stack((plus, minus))
        values = self._pairs(z, t.expand_as(z), flags)
        return values[0]-values[1]

    @torch.jit.export
    def lu(self, a: Tensor, cue: Tensor) -> tuple[Tensor, Tensor]:
        """Fixed-order LU when F(z,t)=z²/(1+.2t). Caller must ensure range.

        Only constant gathers, affine maps and the bank process the data.
        Every trailing update and every multiplier uses the same local network.
        """
        if a.dim() != 2 or a.size(0) != a.size(1) or a.size(0) < 1:
            raise ValueError("Expected a nonempty square matrix")
        flags = self._one(cue)
        x = a
        lower = torch.jit.annotate(list[Tensor], [])
        upper = torch.jit.annotate(list[Tensor], [])
        for k in range(a.size(0)):
            upper.append(torch.cat((x.new_zeros((k,)), x[0])))
            if k+1 < a.size(0):
                col = x[1:, 0:1]
                # Appending a constant 1 computes multipliers and update together.
                row = torch.cat((x.new_ones((1,)), x[0, 1:]))[None, :]
                z = self._polarize(col, row, (x[0, 0]-1.)*5., flags)
                lower.append(torch.cat((x.new_zeros((k,)), x.new_ones((1,)), z[:, 0])))
                x = x[1:, 1:] - z[:, 1:]
            else:
                lower.append(torch.cat((x.new_zeros((k,)), x.new_ones((1,)))))
        return torch.stack(lower, 1), torch.stack(upper)


class Pivot4(nn.Module):
    """An unrestricted four-input local law in a fixed pivot sweep."""
    def __init__(self, bank: Bank):
        super().__init__()
        if bank.directions.size(1) != 4:
            raise ValueError("Expected F(x,a,b,p)")
        self.bank = bank

    def forward(self, x: Tensor, a: Tensor, b: Tensor, p: Tensor, cue: Tensor) -> Tensor:
        if cue.dim() != 2 or cue.size(0) != 1:
            raise ValueError("Expected a single cue row")
        v = torch.stack((x, a[:, None].expand_as(x), b[None, :].expand_as(x), p.expand_as(x)), -1)
        return self.bank(v.reshape(-1, 4), cue).reshape_as(x)

    @torch.jit.export
    def sweep(self, x: Tensor, cues: Tensor) -> Tensor:
        """One simultaneous full-matrix update per pivot, with a supplied cue per step."""
        if x.dim() != 2 or x.size(0) != x.size(1) or cues.size(0) != x.size(0):
            raise ValueError("Use one key per pivot of a square matrix")
        for k in range(x.size(0)):
            x = self.forward(x, x[:, k], x[k, :], x[k, k], cues[k:k+1])
        return x


class GraphFlow(nn.Module):
    """One fixed graph, vertex values and edge attributes supplied at inference.

    The endpoint indices encode a fixed sparse linear map. Only active edges
    appear, so the number of local network evaluations is O(edges) per step.
    """
    def __init__(self, bank: Bank, src: Tensor, dst: Tensor, vertices: int, rate: float):
        super().__init__()
        if bank.directions.size(1) != 2 or src.shape != dst.shape or src.ndim != 1:
            raise ValueError("Expected a pair bank and equally long vectors")
        if vertices < 1 or src.dtype != torch.long or dst.dtype != torch.long:
            raise ValueError("Expected long indices and a positive vertex count")
        for ids in (src, dst):
            if ((ids < 0) | (ids >= vertices)).any():
                raise ValueError("Endpoint outside graph")
        self.bank = bank
        self.register_buffer("src", src.clone())
        self.register_buffer("dst", dst.clone())
        self.vertices = vertices
        self.rate = float(rate)

    def forward(self, state: Tensor, edge: Tensor, cues: Tensor) -> Tensor:
        """One row of cues per iteration, so the activation specifies the schedule."""
        if state.shape != [self.vertices] or edge.shape != self.src.shape or cues.dim() != 2:
            raise ValueError("Expected vertex vector, edge vector, and cue matrix")
        for t in range(cues.size(0)):
            diff = (state[self.src]-state[self.dst])*.5
            message = self.bank(torch.stack((diff, edge), 1), cues[t:t+1])
            state = state + self.rate*torch.zeros_like(state).index_add(0, self.dst, message)
        return state
