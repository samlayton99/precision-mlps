"""One fixed neural pivot cell acting on a shrinking matrix and support."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.quill_v1.layers import CapReader
from src.quill_v1.memory import directions

from .primitives import PairBank, ScalarBank, build_banks
from .programs import Program, catalog, install


def _bits(x: Tensor) -> tuple[Tensor, Tensor]:
    """Decode an optional noisy support plane and return per-example status."""
    if x.dtype == torch.bool:
        return x, torch.ones_like(x[:, 0, 0])
    if not x.is_floating_point():
        if x.is_complex():
            raise ValueError("Support must be real")
        # Signed integer minima overflow in abs(). Convert before decoding.
        x = x.to(torch.float64)
    one = (x - 1.0).abs() <= 0.25
    valid = (x.abs() <= 0.25) | one
    return one, valid.all((1, 2))


def _operand(x: Tensor, support: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
    if support is None:
        present = torch.ones_like(x, dtype=torch.bool)
        ok = present[:, 0, 0]
    else:
        if support.shape != x.shape:
            raise ValueError("Support must match its operand")
        present, ok = _bits(support)
        x = torch.where(present, x, 0.0)
    ok = ok & (x.abs().amax((1, 2)) <= 1.0)
    return torch.where(ok[:, None, None], x, 0.0), present, ok


def _within(x: Tensor) -> Tensor:
    # Intermediates may hit a box endpoint to within the QUILL fitting error.
    return x.abs().amax((1, 2)) <= 1.0 + 1e-10


_ROW_SHIFTS = (64, 32, 16, 8, 4)


def _expand_small(y: Tensor, normalize: Tensor) -> tuple[Tensor, list[Tensor]]:
    """Condition the polarization identity for small numerical pivot rows.

    A tiny y can vanish in x ± y. Product is linear in y, so five fixed
    threshold gates bring 2^-124 <= |y| <= 1 into [1/16, 1] and allow us
    to undo these exact dyadic shifts after multiplication. This is only
    for numerical pivots. General pair functions need the original input.
    """
    shifts = []
    for e in _ROW_SHIFTS:
        small = normalize & (y.abs() <= 2.0 ** (-e))
        y = torch.where(small, y * (2.0**e), y)
        shifts.append(small)
    return y, shifts


def _undo_expansion(term: Tensor, shifts: list[Tensor]) -> Tensor:
    for e, small in zip(_ROW_SHIFTS, shifts):
        term = torch.where(small, term * (2.0 ** (-e)), term)
    return term


class PivotLayer(nn.Module):
    """Use signed Walsh cues and FP64 operands [B,n,n] and [B,n,r].

    Each invocation returns (value, support, ok) with shapes [B,n,r],
    [B,n,r] and [B]. Initially Z = [M, C]. Each step removes its leading
    column, broadcasting it against one row. Row k of the evolving matrix
    is used for closures and numerical elimination. For ordinary products
    the row comes from the right operand with absent left padding. A pivot
    scales the same column before the pair law. Neither the feature bank
    nor the loop bounds depend on the cue.

    All supplied values on support are in [-1,1]. Support and mask accept
    booleans or values within 0.25 of a bit. Absent input values are ignored.
    mask restricts the final output only. Any error clears the whole request.
    """

    def __init__(
        self,
        programs: Iterable[Program],
        scalar: ScalarBank,
        pair: PairBank,
        *,
        key_dim: int = 64,
    ):
        super().__init__()
        self.names, controls = install(tuple(programs), pair.names, scalar.names)
        self.reader = CapReader(directions(len(self.names), key_dim))
        self.register_buffer("controls", controls)
        self.scalar = scalar
        self.pair = pair
        self.reciprocal = scalar.names.index("reciprocal")
        self.log_pivot = scalar.names.index("log_pivot")
        self.product = pair.names.index("product")

    @property
    def keys(self) -> Tensor:
        return self.reader.weights.clone()

    def forward(
        self,
        cue: Tensor,
        a: Tensor,
        b: Tensor,
        a_support: Tensor | None = None,
        b_support: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self._compute(cue, a, b, a_support, b_support, mask, "mixed")

    def compact(
        self,
        cue: Tensor,
        a: Tensor,
        b: Tensor,
        a_support: Tensor | None = None,
        b_support: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Mixed rows without optional 2D spokes. Reject laws needing them."""
        return self._compute(cue, a, b, a_support, b_support, mask, "compact")

    def products(
        self,
        cue: Tensor,
        a: Tensor,
        b: Tensor,
        a_support: Tensor | None = None,
        b_support: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Parallel external-row contractions. Reject internal-row requests."""
        return self._compute(cue, a, b, a_support, b_support, mask, "products")

    def pivots(
        self,
        cue: Tensor,
        a: Tensor,
        b: Tensor,
        a_support: Tensor | None = None,
        b_support: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Internal rows with native or QUILL product terms. Reject other laws."""
        return self._compute(cue, a, b, a_support, b_support, mask, "pivots")

    def _compute(self, cue, a, b, a_support, b_support, mask, schedule):
        if (
            a.ndim != 3
            or b.ndim != 3
            or not a.numel()
            or not b.numel()
            or a.shape[1] != a.shape[2]
            or b.shape[:2] != a.shape[:2]
            or cue.shape != (a.size(0), self.reader.weights.size(1))
            or any(t.dtype != torch.float64 for t in (cue, a, b))
        ):
            raise ValueError("Expected FP64 [batch,d], [batch,n,n], [batch,n,r]")
        n, r = a.size(1), b.size(2)
        gates = self.reader(cue)
        ok = (gates.sum(1) == 1) & torch.isfinite(cue).all(1)
        a, pa, good_a = _operand(a, a_support)
        b, pb, good_b = _operand(b, b_support)
        ok = ok & good_a & good_b
        if mask is None:
            allow = torch.ones_like(pb)
        else:
            if mask.shape != b.shape:
                raise ValueError("Output mask must match B")
            allow, good_mask = _bits(mask)
            ok = ok & good_mask

        # A single linear map sets every boundary and local law once. Even
        # for a mixed batch, no data-dependent indices select code or weights.
        control = gates @ self.controls
        n_pair, n_scalar = len(self.pair.names), len(self.scalar.names)
        wiring, pair_w, finish_w = control.split(
            (control.size(1) - n_pair - n_scalar, n_pair, n_scalar), dim=1
        )
        (
            external,
            normalize,
            transpose,
            use_a,
            use_eye,
            use_ones,
            use_zero,
            identity,
            shifted,
            scale,
            nonnegative_a,
            nonnegative_b,
            exits,
            stochastic,
            logdet,
            lu,
            output_scale,
            finish,
            neural,
            plus,
            minimum,
            maximum,
            both,
            one,
            first,
            fold_min,
            fold_max,
            fold_sub,
        ) = wiring[:, :, None, None].unbind(1)
        external, normalize = external.bool(), normalize.bool()
        active = neural.bool().flatten()
        native = (
            plus.bool(),
            minimum.bool(),
            maximum.bool(),
            both.bool(),
            one.bool(),
            first.bool(),
        )
        fold = (fold_min.bool(), fold_max.bool(), fold_sub.bool())
        if schedule == "products":
            ok = ok & external.flatten()
        elif schedule == "pivots":
            ok = ok & ~external.flatten() & (~active | (pair_w[:, self.product] == 1))
        elif schedule == "compact":
            ok = ok & self.pair.supported(pair_w)
        ok = ok & (~nonnegative_a.bool().flatten() | (a.amin((1, 2)) >= 0))
        ok = ok & (~nonnegative_b.bool().flatten() | (b.amin((1, 2)) >= 0))
        mass = a.sum(-1)
        ok = ok & (
            ~exits.bool().flatten() | ((mass + b.sum(-1) - 1).abs().amax(1) <= 1e-12)
        )
        ok = ok & (~stochastic.bool().flatten() | ((mass - 1).abs().amax(1) <= 1e-12))

        # The only geometry-dependent initialization is affine and gated.
        index = torch.arange(n, device=a.device)
        diag = index[:, None] == index[None, :]
        basis = index[:, None] == torch.arange(r, device=a.device)[None, :]
        m = torch.where(transpose.bool(), a.mT, a) * scale + (shifted.bool() & diag).to(
            a
        )
        pm = torch.where(transpose.bool(), pa.mT, pa) | (shifted.bool() & diag)
        if r == n:
            b = torch.where(use_a.bool(), a, b)
            pb = torch.where(use_a.bool(), pa, pb)
        else:
            ok = ok & ~(use_a.bool() | lu.bool()).flatten()
        rhs = torch.where(use_eye.bool(), identity * basis, b)
        pr = torch.where(use_eye.bool(), basis, pb)
        rhs = torch.where(use_ones.bool(), 1.0, rhs)
        rhs = torch.where(use_zero.bool(), 0.0, rhs)
        pr = (pr | use_ones.bool()) & ~use_zero.bool()
        if schedule == "products":
            z, present = self._products(m, pm, rhs, pr, pair_w, native, fold)
        else:
            # Leave headroom for propagated numerical RHS values. Exact inverse
            # scaling is applied once at the output.
            c = torch.where(external, 0.0, torch.where(normalize, rhs * 0.25, rhs))
            z = torch.cat((m, c), -1)
            present = torch.cat((pm, pr & ~external), -1)
            logs = torch.zeros_like(z[:, :1, :1])
            upper, lower, upper_support, lower_support = [], [], [], []

            for k in range(n):
                # Every active position uses the same source column and row.
                x, px = z[:, :, :1], present[:, :, :1]
                old, keep = z[:, :, 1:], present[:, :, 1:]
                row, has_row = old[:, k : k + 1], keep[:, k : k + 1]
                y, py = row, has_row
                if schedule != "pivots":
                    border = F.pad(rhs[:, k : k + 1], (n - k - 1, 0))
                    border_mask = F.pad(pr[:, k : k + 1], (n - k - 1, 0))
                    y = torch.where(external, border, row)
                    py = torch.where(external, border_mask, has_row)

                # Gauss-Jordan's pivot row is the very same update as all other
                # rows with the old accumulator cleared and x_k set to -1.
                reset = normalize & (index[:, None] == k)
                pivot = torch.where(normalize, x[:, k : k + 1], 1.0)
                t = 2.0 * (pivot - 1.0)
                valid_p = _within(t)
                values = self.scalar(t.clamp(-1.0, 1.0))
                inv = values[..., self.reciprocal]
                logs = logs + values[..., self.log_pivot]
                x = torch.where(reset, -1.0, x)
                ok = ok & valid_p & (~active | (_within(x) & _within(y)))
                bounded_x = x.clamp(-1.0, 1.0)
                scaled = self.pair.product(bounded_x, (0.5 * inv).clamp(-1.0, 1.0))
                if r == n:
                    # LU needs only the primal pivot row and the multipliers
                    # already used below it. Capture O(n²) entries, no new laws.
                    upper.append(F.pad(z[:, k : k + 1, : n - k], (k, 0)))
                    upper_support.append(F.pad(present[:, k : k + 1, : n - k], (k, 0)))
                    lower.append(scaled)
                    lower_support.append(px.clone())
                u = torch.where(normalize, scaled, bounded_x)
                u, v = u.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0)
                v, shifts = _expand_small(v, normalize)
                if schedule == "pivots":
                    term = self.pair.product(u, v)
                elif schedule == "compact":
                    term = self.pair.select_compact(u, v, pair_w)
                else:
                    term = self.pair.select(u, v, pair_w)
                term = torch.where(normalize, -2.0 * term, term)
                term = _undo_expansion(term, shifts)
                term = _native(term, x, y, native)
                update = _combine(old, term, fold)
                take = (px | reset) & py
                keep = keep & ~reset
                present = keep | take
                z = torch.where(
                    take, torch.where(keep, update, term), torch.where(keep, old, 0.0)
                )

        z = torch.where(normalize, 4.0 * z, z) * output_scale
        ok = ok & (~finish.bool().flatten() | _within(z))
        mapped = self.scalar.select(z.clamp(-1.0, 1.0), finish_w)
        z = torch.where(finish.bool(), mapped, z)
        if schedule != "products":
            first_cell = (index[:, None] == 0) & (
                torch.arange(r, device=a.device)[None, :] == 0
            )
            z = torch.where(logdet.bool(), logs, z)
            present = torch.where(logdet.bool(), first_cell, present)
            if r == n:
                below = index[:, None] > index[None, :]
                packed = torch.where(
                    below, 2.0 * torch.cat(lower, 2), torch.cat(upper, 1)
                )
                packed_support = torch.where(
                    below, torch.cat(lower_support, 2), torch.cat(upper_support, 1)
                )
                z = torch.where(lu.bool(), packed, z)
                present = torch.where(lu.bool(), packed_support, present)
        ok = ok & torch.isfinite(z).all((1, 2))
        present = present & allow & ok[:, None, None]
        return torch.where(present, z, 0.0), present, ok

    def _products(self, m, pm, rhs, pr, pair_w, native, fold):
        """Evaluate independent pivot terms in parallel up to a memory budget.

        Only the first present term in an ordered left subtraction has
        positive sign. A prefix count finds that term, even across tiles.
        """
        batch, n, r = rhs.shape
        width = max(1, 16384 // (batch * n * r))
        native4 = tuple(flag.unsqueeze(-1) for flag in native)
        fold_min, fold_max, fold_sub = fold
        z = torch.zeros_like(rhs)
        present = torch.zeros_like(pr)
        for start in range(0, n, width):
            stop = start + width
            x = m[:, :, start:stop, None]
            y = rhs[:, None, start:stop, :]
            take = pm[:, :, start:stop, None] & pr[:, None, start:stop, :]
            term = _native(self.pair.select(x, y, pair_w), x, y, native4)
            first = (take.cumsum(2) == 1) & ~present.unsqueeze(2)
            negative = fold_sub.unsqueeze(2) & ~first
            total = torch.where(take, torch.where(negative, -term, term), 0.0).sum(2)
            small = torch.where(take, term, torch.inf).amin(2)
            large = torch.where(take, term, -torch.inf).amax(2)
            small = torch.where(present, torch.minimum(z, small), small)
            large = torch.where(present, torch.maximum(z, large), large)
            present = present | take.any(2)
            z = torch.where(fold_min, small, torch.where(fold_max, large, z + total))
            z = torch.where(present, z, 0.0)
        return z, present


def _native(term, x, y, flags):
    plus, minimum, maximum, both, one, first = flags
    term = torch.where(plus, x + y, term)
    term = torch.where(minimum, torch.minimum(x, y), term)
    term = torch.where(maximum, torch.maximum(x, y), term)
    term = torch.where(both, ((x > 0) & (y > 0)).to(x), term)
    term = torch.where(one, 1.0, term)
    return torch.where(first, x, term)


def _combine(old, term, fold):
    fold_min, fold_max, fold_sub = fold
    update = old + torch.where(fold_sub, -term, term)
    update = torch.where(fold_min, torch.minimum(old, term), update)
    return torch.where(fold_max, torch.maximum(old, term), update)


def build_layer(
    extra: Iterable[Program] = (),
    *,
    banks: tuple[ScalarBank, PairBank] | None = None,
    key_dim: int = 64,
) -> PivotLayer:
    """Offline installation. Forward needs only frozen weights and tensors."""
    scalar, pair = build_banks() if banks is None else banks
    return PivotLayer((*catalog(), *extra), scalar, pair, key_dim=key_dim).eval()
