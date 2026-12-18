"""Generate raw operand planes. No model code is needed to compute any answer."""

import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

SEED = 20261218
TOL = 1e-9
PAIRS = ("two_hop", "product_cauchy", "gaussian", "exponential_dot")
SYSTEMS = (
    "solve",
    "transpose_solve",
    "inverse",
    "absorption",
    "expected_time",
    "discounted",
)
PATHS = ("apsp", "reachability", "widest", "minimax", "reliable")
DT = torch.float64


def make(name, n, rng, *, sparse=True):
    def rand():
        return torch.rand((n, n), dtype=DT, generator=rng)

    eye = torch.eye(n, dtype=DT)
    p, q = torch.ones_like(eye), torch.ones_like(eye)
    a, b = (rand() * 2 - 1) * (0.85 / n**0.5), (rand() * 2 - 1) * (0.85 / n**0.5)
    if name in SYSTEMS or name in ("lu", "logdet"):
        a = 0.92 * eye + (rand() - 0.5) * (0.12 / n)
        b = rand() * 0.6 - 0.3
        if name in ("absorption", "expected_time", "discounted"):
            a = rand() * (rand() < 0.5) + 0.05 * eye
            a /= a.sum(1, keepdim=True)
            if name != "discounted":
                mass = 0.1 + 0.2 * rand()[:, :1]
                a *= mass
                b = rand()
                b = (1 - mass) * (b / b.sum(1, keepdim=True))
    elif name in PATHS or name == "terminal_kernel":
        p = (rand() < 0.38).double()
        # Quantize capacities so there are ties, missing edges and stored zeros.
        a = (8 * rand()).floor() / 8
        if name == "reliable":
            a = a * 0.75 + 0.25
        if name == "reachability":
            a = p.clone()
        # v0 needs explicit identity seeds for its non-reflexive closures.
        p.fill_diagonal_(1)
        a.fill_diagonal_(0 if name in ("apsp", "minimax", "terminal_kernel") else 1)
        if name == "terminal_kernel":
            b = rand() * 0.95
    elif name == "js":
        # Center by row/column for valid probability distributions.
        a, b = 0.9 * rand(), 0.9 * rand()
        a -= a.mean(1, keepdim=True)
        b -= b.mean(0, keepdim=True)
    else:
        if name in ("two_hop", "survival"):
            a, b = a.abs(), b.abs()
        if name == "periodic":
            a, b = a * 0.6, b * 0.6
        if name == "boolean":
            a, b = (a > 0).double(), (b > 0).double()
        if sparse:
            p, q = (rand() < 0.65).double(), (rand() < 0.65).double()
            # Preserve a stored zero even when the row has no other entries.
            p[0, 0], q[0, 0], a[0, 0] = 1, 1, 0
            if n > 1:
                p[-1] = 0
    return a, b, p, q


def inputs(names, n, seed, *, sparse=True):
    rng = torch.Generator().manual_seed(seed)
    cases = [make(name, n, rng, sparse=sparse) for name in names]
    return tuple(map(torch.stack, zip(*cases, strict=True)))


def keys(model, names):
    return model.keys[[model.names.index(k) for k in names]].clone()


def _paths(name, a, p):
    """Use Dijkstra or a sequence of threshold reachability problems."""

    def distances(cost, mask):
        ij = torch.where(mask)
        graph = csr_matrix((cost[ij].numpy(), ij), shape=tuple(a.shape))
        return torch.from_numpy(shortest_path(graph, directed=True, method="D"))

    if name == "reliable":
        # A reachable probability-zero path has infinite transformed cost
        # and a present zero. Determine reachability on the original graph.
        positive = p & (a > 0)
        dist = distances(-a.masked_fill(~positive, 1).log(), positive)
        valid = distances(torch.ones_like(a), p).isfinite()
        return (-dist).exp(), valid
    dist = distances(a, p)
    valid = dist.isfinite()
    if name == "apsp":
        return torch.where(valid, dist, 0), valid
    if name == "reachability":
        return valid.double(), valid
    y = torch.zeros_like(a)
    thresholds = a[p].unique(sorted=True)
    if name == "minimax":
        thresholds = thresholds.flip(0)
    for level in thresholds:
        edges = (a <= level) if name == "minimax" else (a >= level)
        y[distances(torch.ones_like(a), p & edges).isfinite()] = level
    y.fill_diagonal_(0 if name == "minimax" else 1)
    return y, valid


def system(name, a, b):
    eye = torch.eye(len(a), dtype=a.dtype)
    if name == "absorption":
        return eye - a, b
    if name == "expected_time":
        return eye - a, torch.ones_like(b)
    if name == "discounted":
        return eye - 0.4 * a, b
    if name == "inverse":
        return a, torch.eye(len(a), b.shape[1], dtype=a.dtype)
    return a.T if name == "transpose_solve" else a, b


def _factors(a, p):
    """Independent Schur complements of leading blocks, without row swaps."""
    packed, support = torch.zeros_like(a), p.clone()
    for k in range(len(a)):
        tail = a[k:, k:]
        if k:
            tail = tail - a[k:, :k] @ torch.linalg.solve(a[:k, :k], a[:k, k:])
        packed[k, k:] = tail[0]
        packed[k + 1 :, k] = tail[1:, 0] / tail[0, 0]
        # Symbolic fill is independent of numerical cancellations.
        support[k + 1 :, k + 1 :] |= (
            support[k + 1 :, k : k + 1] & support[k : k + 1, k + 1 :]
        )
    return packed.masked_fill(~support, 0), support


def reference(name, a, b, p, q):
    """Value and support for *one* accepted example. Exact bits are checked."""
    p, q = p > 0.5, q > 0.5
    a = torch.where(p, a, 0)
    b = torch.where(q, b, 0)
    if name == "terminal_kernel":
        d, valid = _paths("apsp", a, p)
        cost = (
            d.masked_fill(~valid, torch.inf)[:, :, None]
            + b.masked_fill(~q, torch.inf)[None]
        )
        cost = cost.amin(1)
        return (-cost).exp(), cost.isfinite()
    if name in PATHS:
        y, s = _paths(name, a, p)
        r = b.shape[1]
        result, support = torch.zeros_like(b), torch.zeros_like(q)
        result[:, : len(a)], support[:, : len(a)] = y[:, :r], s[:, :r]
        return result, support
    if name in SYSTEMS:
        matrix, rhs = system(name, a, b)
        if name == "inverse":
            q = rhs.bool()
        if name == "expected_time":
            q = torch.ones_like(q)
        if name == "transpose_solve":
            p = p.T
        # Symbolic inverse support is reflexive reachability for valid
        # diagonal pivot orders. A structurally present zero still counts.
        reachable, _ = _paths("reachability", torch.ones_like(a), p)
        support = reachable @ q.double() > 0
        return torch.linalg.solve(matrix, rhs).masked_fill(~support, 0), support
    if name == "lu":
        return _factors(a, p)
    if name == "row_max":
        y = a.masked_fill(~p, -torch.inf).amax(1, keepdim=True)
        valid = p.any(1, keepdim=True).expand_as(q)
        return torch.where(valid, y, 0), valid
    if name == "logdet":
        support = torch.zeros_like(q)
        support[0, 0] = True
        return torch.where(support, torch.logdet(a), 0), support
    if name == "transpose_matmul":
        a, p = a.T, p.T
    if name == "gram":
        a, b, p, q = a.T, a, p.T, p
    u, v = a[:, :, None], b[None, :, :]
    active = p[:, :, None] & q[None, :, :]
    valid = active.any(1)
    if name in ("matmul", "gram", "transpose_matmul"):
        y = a @ b
    elif name == "boolean":
        y = ((a > 0).double() @ (b > 0).double() > 0).double()
    elif name == "min_plus":
        y = (u + v).masked_fill(~active, torch.inf).amin(1)
    elif name == "max_min":
        y = torch.minimum(u, v).masked_fill(~active, -torch.inf).amax(1)
    elif name == "max_plus":
        y = (u + v).masked_fill(~active, -torch.inf).amax(1)
    elif name == "max_times":
        y = (u * v).masked_fill(~active, -torch.inf).amax(1)
    elif name == "ordered_difference":
        first = active & (active.cumsum(1) == 1)
        y = torch.where(first, u * v, -u * v).sum(1)
    elif name in ("two_hop", "survival"):
        survival = (1 - 0.2 * u * v).prod(1)
        y = 1 - survival if name == "two_hop" else survival
    elif name == "product_cauchy":
        y = (1 + 0.16 * (u - v).square()).masked_fill(~active, 1).prod(1).reciprocal()
    elif name == "gaussian":
        y = (-0.2 * (u - v).square().masked_fill(~active, 0).sum(1)).exp()
    elif name == "exponential_dot":
        y = (a @ b).exp()
    elif name == "js":
        x, z = (1 + 0.5 * u) / len(a), (1 + 0.5 * v) / len(a)
        mean = (x + z) / 2
        terms = x * (x / mean).log() + z * (z / mean).log()
        y = len(a) * 0.5 * terms.masked_fill(~active, 0).sum(1)
    elif name == "periodic":
        # 1 - cos(t) = 2 sin²(t/2).
        y = (
            -0.2
            * (torch.pi / 2 * (u - v)).sin().square().masked_fill(~active, 0).sum(1)
        ).exp()
    else:
        raise KeyError(name)
    return torch.where(valid, y, 0), valid


def truth(names, data):
    rows = [reference(*example) for example in zip(names, *data, strict=True)]
    return tuple(map(torch.stack, zip(*rows, strict=True)))


def check(result, expected):
    y, support, ok = result
    reference_y, reference_support = expected
    assert ok.all(), (~ok).nonzero().tolist()
    assert torch.equal(support, reference_support)
    assert (y[~support] == 0).all()
    torch.testing.assert_close(y, reference_y, rtol=0, atol=TOL)
    return (y - reference_y).abs().flatten(1).amax(1).tolist()
