"""Specialize a v0 program to fixed neural wiring before inference.

Python loops below describe topology. Export at a fixed shape removes them,
including the choice of operations and registers. A packed input supplies only
the operand planes. The returned prefix identifies the compiled program.
"""

import math
from dataclasses import replace

import torch
from torch import nn
from torch.nn.functional import linear, relu

from src.quill_machine.core import (
    bit,
    both,
    either,
    gate,
    limit,
    maximum,
    pos,
    presence_union,
)
from src.quill_machine.program import BASIC, LAWS
from src.quill_v1.layers import CapReader
from src.quill_v1.memory import directions

from .laws import encode, extra_columns


def _overflow(x):
    return pos(relu(x - 65536.0) + relu(-x - 65536.0))


def _failed(risk):
    return pos(risk.flatten(1).sum(1, True))


def _basic(x, y, op):
    if op == "first":
        return x
    if op == "second":
        return y
    if op == "add":
        return x + y
    if op == "sub":
        return x - y
    if op == "min":
        return x - relu(x - y)
    if op == "max":
        return y + relu(x - y)
    if op == "and":
        return both(bit(x), bit(y))
    if op == "or":
        return either(bit(x), bit(y))
    if op == "gt":
        return pos(x - y)
    if op == "one":
        return torch.ones_like(x)
    raise ValueError(op)


def _reduce_rows(x, p, op):
    count = p.sum(2, True)
    exists = pos(count)
    if op == "add":
        y = x.sum(2, True)
    elif op == "max":
        y = maximum(x, p)
    elif op == "min":
        y = -maximum(-x, p)
    elif op == "or":
        y = pos(bit(x).sum(2, True))
    else:
        y = 1.0 - pos(count - bit(x).sum(2, True))
    return gate(y, exists).expand_as(x), exists.expand_as(p)


class Features(nn.Module):
    """Shared directional projections and tanh centers with selected output columns."""

    def __init__(self, bank, columns, extra, tolerance):
        super().__init__()
        self.tile = bank.tile
        self.register_buffer("first", bank.directions.detach().clone())
        self.register_buffer("shift", bank.shifts.detach().clone())
        weights, bias = bank.readout[:, columns].T, bank.bias[columns]
        if extra:
            w, b = extra_columns(bank, extra, tolerance)
            weights, bias = torch.cat((weights, w)), torch.cat((bias, b))
        self.register_buffer("last", weights.detach().contiguous())
        self.register_buffer("bias", bias.detach().clone())

    def forward(self, pairs, start=0, end=1):
        chunks = []
        for part in pairs.reshape(-1, 2).split(self.tile):
            projected = linear(part, self.first).unsqueeze(-1) + self.shift
            hidden = torch.tanh(projected).flatten(1)
            chunks.append(linear(hidden, self.last[start:end], self.bias[start:end]))
        return torch.cat(chunks).reshape(*pairs.shape[:-1], end - start)


def _outer(a, b):
    """All (i,k),(k,j) pair lanes, with k last for an ordered reduction."""
    return a.unsqueeze(2), b.transpose(1, 2).unsqueeze(1)


def _coordinates(x, y, active):
    u, v = gate(x, active), gate(y, active)
    bad = pos(relu(u - 1.0) + relu(-1.0 - u) + relu(v - 1.0) + relu(-1.0 - v))
    return torch.stack((limit(u, 1.0), limit(v, 1.0)), -1), bad


class Circuit(nn.Module):
    """Offline specialization of one arbitrary v0 program for dense storage.

    Supports structural sparsity in the planes. For externally supplied
    adjacency indices use RecurrentCPU.sparse. Input values must follow frame().
    """

    def __init__(self, machine, program, *, laws=None, tolerance=1e-10, odd=()):
        super().__init__()
        self._compile(machine, [tuple(program)], laws or {}, tolerance, odd)

    def _compile(self, machine, programs, laws, tolerance, odd):
        self.program = programs[0]
        self.registers = machine.registers
        self.prefix = machine.prefix
        self.register_buffer("words", encode(machine, programs, laws))
        self.register_buffer("direct", machine.bank.keys[15:16].clone())
        used = {
            name
            for p in programs
            for i in p
            for name in (i.fn, i.reduce)
            if name not in BASIC
        }
        source = (*LAWS, *getattr(machine, "extra_names", ()))
        columns = [j for j, law in enumerate(source) if law in used]
        extra = {name: fn for name, fn in laws.items() if name in used}
        self.head = {
            name: i for i, name in enumerate([source[j] for j in columns] + list(extra))
        }
        self.features = (
            Features(machine.bank, columns, extra, tolerance) if used else None
        )
        # A declared odd-in-x law can enforce its zero equilibrium exactly
        # by antisymmetrizing two simultaneous evaluations of the same MLP.
        self.odd = tuple(odd)
        if any(name not in used or name == "schur" for name in self.odd):
            raise ValueError("Declare only used, odd-in-first-coordinate pair laws")

    def _evaluate(self, points, start, end):
        if not self.odd:
            return self.features(points, start, end)
        mirror = torch.stack((-points[..., 0], points[..., 1]), -1)
        values = self.features(torch.stack((points, mirror), -2), start, end)
        outputs = []
        for name, j in self.head.items():
            if start <= j < end:
                x = values[..., 0, j - start]
                if name in self.odd:
                    x = (x - values[..., 1, j - start]) * 0.5
                outputs.append(x)
        return torch.stack(outputs, -1)

    def _binary(self, x, y, present, law):
        if isinstance(law, dict):
            # A mixed batch uses one hidden projection across all learned
            # alternatives. Disabled laws cannot trigger the range guard.
            value = torch.zeros_like(present)
            use = torch.zeros_like(present)
            heads = []
            for op, flag in law.items():
                enabled = flag.reshape(-1, *([1] * (present.ndim - 1)))
                if op in BASIC:
                    value = value + gate(_basic(x, y, op), both(present, enabled))
                else:
                    use = use + both(present, enabled)
                    heads.append((self.head[op], enabled))
            if not heads:
                return value, use
            points, bad = _coordinates(x, y, use)
            # Slice a fixed interval of columns for this stage. For the
            # default two-stage family these are disjoint 4- and 2-head
            # maps, both evaluated on the same directional feature basis.
            start = min(j for j, _ in heads)
            end = max(j for j, _ in heads) + 1
            out = self._evaluate(points, start, end)
            for j, enabled in heads:
                value = value + gate(out[..., j - start], both(use, enabled))
            return value, bad
        if law in BASIC:
            return gate(_basic(x, y, law), present), torch.zeros_like(present)
        points, bad = _coordinates(x, y, present)
        head = self.head[law]
        z = self._evaluate(points, head, head + 1).squeeze(-1)
        return gate(z, present), bad

    def _contract(self, a, pa, b, pb, fn, fold):
        # Bound intermediate memory by subdividing *output rows*, never
        # the reduction axis. A tile holds at most this many pair lanes
        # or one full output row per example, whichever is larger.
        rows = max(1, 262144 // (int(a.size(0)) * int(a.size(2)) ** 2))
        if rows >= a.size(1):
            return self._tile(a, pa, b, pb, fn, fold)
        values, patterns = [], []
        bad = a.new_zeros((a.size(0), 1))
        for part, support in zip(a.split(rows, 1), pa.split(rows, 1), strict=True):
            value, pattern, risk = self._tile(part, support, b, pb, fn, fold)
            values.append(value)
            patterns.append(pattern)
            bad = either(bad, risk)
        return torch.cat(values, 1), torch.cat(patterns, 1), bad

    def _tile(self, a, pa, b, pb, fn, fold):
        # One parallel pair layer. The activations carry all k lanes.
        present = both(*_outer(pa, pb))
        terms, risk = self._binary(*_outer(a, b), present, fn)
        bad = _failed(risk)
        choices = tuple(fn) if isinstance(fn, dict) else (fn,)
        if fold == "add" and not any(
            op in ("first", "second", "add", "sub", "min", "max") for op in choices
        ):
            # Boolean outputs and in-domain QUILL heads have magnitude
            # <=8. Even 4096 terms cannot reach the scratch clip. Other
            # additive folds must clip each prefix, including tiny overshoots.
            prefix = terms.cumsum(-1)
            bad = either(bad, _failed(_overflow(prefix[..., :-1])))
            return prefix[..., -1], pos(present.sum(-1)), bad
        # A singleton is its original numeric value, even in Boolean folds.
        # Keep FP order and the first-present rule for every custom fold.
        s, seen = terms[..., 0], present[..., 0]
        for k in range(1, a.size(2)):
            bad = either(bad, _failed(_overflow(s)))
            s = limit(s, 65536.0)
            t, p = terms[..., k], present[..., k]
            common, risk = self._binary(s, t, both(seen, p), fold)
            bad = either(bad, _failed(risk))
            s, seen = presence_union(s, seen, t, p, common), either(seen, p)
        return s, seen, bad

    def _lu(self, a, pa, k):
        # One outer update of the trailing rectangle. Both signs share
        # a single tanh layer. The extra column computes the multipliers.
        bad = _failed(1.0 - pa)
        if k == a.size(1) - 1:
            return a, torch.ones_like(pa), bad
        tail = a[:, k + 1 :, k:]
        left = tail[:, :, :1]
        pivot = a[:, k : k + 1, k : k + 1]
        right = torch.cat((torch.ones_like(pivot), a[:, k : k + 1, k + 1 :]), 2)
        u = torch.stack((left + right, left - right), -1) * 0.5
        v = ((pivot - 1.0) * 5.0).unsqueeze(-1).expand_as(u)
        out, risk = self._binary(u, v, torch.ones_like(u), "schur")
        delta = out[..., 0] - out[..., 1]
        lower = torch.cat(
            (a[:, k + 1 :, :k], delta[:, :, :1], tail[:, :, 1:] - delta[:, :, 1:]), 2
        )
        return (
            torch.cat((a[:, : k + 1], lower), 1),
            torch.ones_like(pa),
            either(bad, _failed(risk)),
        )

    def _step(self, a, pa, b, pb, layout, fn, fold, k):
        if layout == "mxm":
            return self._contract(a, pa, b, pb, fn, fold)
        if layout == "lu":
            return self._lu(a, pa, k)
        if layout == "via":
            a, pa = a[:, :, k : k + 1], pa[:, :, k : k + 1]
            b, pb = b[:, k : k + 1, :], pb[:, k : k + 1, :]
        if layout == "mxv":
            b, pb = b[:, :, :1].transpose(1, 2), pb[:, :, :1].transpose(1, 2)
        p = pa if layout == "rows" else both(pa, pb)
        x, risk = self._binary(a, b, p, fn)
        if layout == "union":
            x, p = presence_union(a, pa, b, pb, x), either(pa, pb)
        if layout in ("mxv", "rows"):
            if isinstance(fold, dict):
                total = torch.zeros_like(x)
                for name, flag in fold.items():
                    out, exists = _reduce_rows(x, p, name)
                    total = total + gate(out, flag[:, None, None])
                x, p = total, exists
            else:
                x, p = _reduce_rows(x, p, fold)
        return x, p, _failed(risk)

    def forward(self, h):
        ops = [(c.fn, c.reduce, c.accum) for c in self.program]
        return self._run(h, ops, h.new_ones((h.shape[0], 1)), self.words)

    def _run(self, h, ops, ok, words):
        if h.ndim != 2 or not h.size(0) or h.size(1) <= self.prefix:
            raise ValueError("Expected a nonempty batched frame")
        n = math.isqrt((h.shape[1] - self.prefix) // (2 * self.registers))
        if (
            h.dtype != torch.double
            or not 1 <= n <= 4096
            or h.shape[1] != self.prefix + 2 * self.registers * n * n
        ):
            raise ValueError("Expected a packed square FP64 frame")
        payload = h[:, self.prefix :]
        planes = payload.reshape(h.shape[0], 2, self.registers, n, n)
        data, support = list(planes[:, 0].unbind(1)), list(planes[:, 1].unbind(1))
        for cmd, (fn, fold, accum) in zip(self.program, ops, strict=True):
            sweep = cmd.layout in ("via", "lu") or (
                cmd.repeat == 0 and cmd.layout != "mxm"
            )
            for k in range(n if sweep else 1):
                # All reads (including mask and old destination) precede any write.
                a, pa = data[cmd.a], support[cmd.a]
                b, pb = data[cmd.b], support[cmd.b]
                old, po = data[cmd.dst], support[cmd.dst]
                if cmd.ta:
                    a, pa = a.mT, pa.mT
                if cmd.tb:
                    b, pb = b.mT, pb.mT
                x, p, bad = self._step(a, pa, b, pb, cmd.layout, fn, fold, k)
                if isinstance(accum, dict):
                    total, pattern = torch.zeros_like(old), torch.zeros_like(po)
                    for op, flag in accum.items():
                        enabled = flag[:, None, None]
                        y, q = x, p
                        if op != "set":
                            y = presence_union(old, po, x, p, _basic(old, x, op))
                            q = either(po, p)
                        total, pattern = (
                            total + gate(y, enabled),
                            pattern + both(q, enabled),
                        )
                    x, p = total, pattern
                elif accum != "set":
                    common = _basic(old, x, accum)
                    x, p = presence_union(old, po, x, p, common), either(po, p)
                if cmd.mask is not None or cmd.complement:
                    keep = torch.ones_like(po)
                    if cmd.mask is not None:
                        keep = bit(data[cmd.mask]) if cmd.valued else support[cmd.mask]
                    if cmd.complement:
                        keep = 1.0 - keep
                    x, p = gate(x, keep), both(p, keep)
                    if not cmd.replace:
                        x, p = x + gate(old, 1.0 - keep), p + both(po, 1.0 - keep)
                ok = both(ok, 1.0 - either(bad, _failed(_overflow(x))))
                data[cmd.dst], support[cmd.dst] = limit(x, 65536.0), p
        result = torch.stack(
            (torch.stack(data, 1), torch.stack(support, 1)), 1
        ).flatten(1)
        out = gate(result, ok) + gate(payload, 1.0 - ok)
        return torch.cat(
            (
                self.direct.expand_as(h[:, :16]),
                ok,
                words.expand_as(h[:, 17 : self.prefix]),
                out,
            ),
            1,
        )


class Family(Circuit):
    """Compile compatible tapes together. Only the algebra varies with the cue.

    Per step, layouts, registers, masks and repeats must agree. Pair laws,
    folds and accumulators may vary independently. Control weights are
    generated offline. At inference there is no address into program memory.
    """

    def __init__(
        self, machine, programs, *, threshold=0.8, laws=None, tolerance=1e-10, odd=()
    ):
        nn.Module.__init__(self)
        self.names = tuple(programs)
        pages = [tuple(p) for p in programs.values()]
        if not pages or len(set(pages)) != len(pages):
            raise ValueError("Expected distinct nonempty programs")
        self._compile(machine, pages, laws or {}, tolerance, odd)
        self.reader = CapReader(directions(len(pages), seed=9127), threshold).to(
            machine.memory.device
        )
        self.plan = []
        selectors = {}
        for group in zip(*pages, strict=True):
            base = group[0]
            if any(
                replace(c, fn=base.fn, reduce=base.reduce, accum=base.accum) != base
                for c in group
            ):
                raise ValueError(
                    "Different wiring requires RecurrentCPU or separate families"
                )
            fields = []
            for field in ("fn", "reduce", "accum"):
                names = tuple(getattr(c, field) for c in group)
                if len(set(names)) == 1:
                    fields.append(names[0])
                    continue
                ids = {}
                for op in dict.fromkeys(names):
                    column = tuple(float(s == op) for s in names)
                    ids[op] = selectors.setdefault(column, len(selectors))
                fields.append(ids)
            self.plan.append(fields)
        self.register_buffer(
            "routing",
            machine.memory.new_tensor(list(selectors)).reshape(-1, len(pages)),
        )

    @classmethod
    def from_cpu(cls, cpu, programs, *, odd=()):
        """Specialize an installed subset without changing its cue addresses."""
        net = cls(cpu.machine, programs, threshold=cpu.reader.threshold, odd=odd)
        installed = cpu.dictionary[cpu.codes.long()].flatten(1)
        rows = []
        for page in net.words:
            matches = torch.nonzero((installed == page).all(1)).flatten()
            if matches.numel() != 1:
                raise ValueError("A selected program is absent from this CPU")
            rows.append(cpu.reader.weights[matches[0]])
        net.reader = CapReader(torch.stack(rows), cpu.reader.threshold)
        return net.eval()

    @property
    def keys(self):
        return self.reader.weights.clone()

    def forward(self, cue, h):
        if (
            cue.shape != (h.shape[0], self.reader.weights.size(1))
            or cue.dtype != torch.double
        ):
            raise ValueError("Expected FP64 cue per example")
        active = self.reader(cue)
        routes = linear(active, self.routing)
        ops = [
            [
                {op: routes[:, j] for op, j in slot.items()}
                if isinstance(slot, dict)
                else slot
                for slot in fields
            ]
            for fields in self.plan
        ]
        return self._run(h, ops, active.sum(1, True), active @ self.words)
