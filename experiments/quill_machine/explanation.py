"""QUILL CPU v0 single-example reconstruction from The Explanation.

Run from the repository root with python -m experiments.quill_machine.explanation.
The checkpoint supplies all weights. The standalone functions below reproduce
the square-matrix forward path and compare it with the saved program.
"""
import numpy as np
import torch
from torch import relu as R

net = torch.jit.load(
    "results/quill_machine/stress/workloads.pt"
).eval()

M = net.machine
F = M.bank


def heat(x, y):
    return np.exp(
        -.6 * (x*x + y*y) + .32*x*y
    )

def wave(x, y):
    return (
        np.cos(1.2*x*y + .25*y)
        * np.exp(-.35*(x*x + y*y))
    )

def reference(A, B):

    C = np.zeros_like(A)

    for i in range(2):
        for j in range(2):

            u = heat(A[i,0], B[0,j])
            v = heat(A[i,1], B[1,j])

            C[i,j] = wave(u, v)

    return C


def bank(xy):

    z = (
        (xy @ F.directions.T).unsqueeze(-1)
        + F.shifts
    )

    return (
        torch.tanh(z).flatten(1)
        @ F.readout
        + F.bias
    )


def gate(x, b, bound=2**30):
    d = (b-1.) * bound
    return R(x+d) - R(-x+d)


def both(x, y):
    return R(x+y-1.)

def either(x, y):
    return x + R(y-x)

def eq(x, k):
    return R(1. - R(x-k) - R(k-x))

def clip(x, r):
    return x - R(x-r) + R(-x-r)

def pos(x):
    t = (R(x) - R(x-1.)) * 2**32
    return R(t-1.) - R(t-2.)

def bit(x):
    return pos(R(x) + R(-x))

def select(x, codes):
    d = x - codes
    return R(1. - R(d) - R(-d))

def sharpen(t):
    for g in (131072., 262144., 262144.):
        a = t * g
        t = R(a) - R(a-1.)
    return t


def enter(h):

    q = h[:16]

    x = R(8*q+1.) - R(8*q-1.) - 1.

    hit = sharpen(
        x @ net.signs.T - 15.5
    )

    ids = hit @ net.words

    row = (
        select(ids[:, None], net.levels)
        @ net.dictionary
    )

    return torch.cat([
        F.keys[15],
        h[16:17],
        row.flatten(),
        h[173:]
    ])


def decode(h):

    s = h[:16] @ F.keys.T

    z = R(8*s-5) - R(8*s-6)

    keys = sharpen(
        z @ F.competition - .75
    ) * F.occupied

    tape = (
        keys @ M.memory
        + gate(h[17:173], keys[15])
    )

    d = tape.reshape(12, 13, 1) - M.levels

    dist = R(d) + R(-d)

    hats = (
        R(2.-4.*dist)
        - R(1.-4.*dist)
    )

    flags = (
        R(4.*hats-2.)
        - R(4.*hats-3.)
    )

    nearest = flags @ M.levels

    damage = (
        R(1.-hats.sum(-1))
        + R(nearest-M.limits)
    ).sum()

    return gate(
        nearest,
        sharpen((1.-damage)-.875)
    )


def step(D, P, W, k, S, E, axis):

    # 5.1 Decode the instruction

    cmd = W[0]

    m, dst, ra, rb, f, g, acc, mask, ta, tb = (
        controls(cmd)
    )

    # 5.2 Read registers

    a, pa = read(D, ra, ta), read(P, ra, ta)
    b, pb = read(D, rb, tb), read(P, rb, tb)

    zero = torch.zeros_like(k)

    old, po = (
        read(D, dst, zero),
        read(P, dst, zero)
    )

    # 5.3 Arrange operands
    # 5.4 Compute mathematical terms

    col = R(1. - R(axis-k) - R(k-axis))

    below = (
        R(axis-k) - R(axis-k-1.)
    ).T

    term, pt, risk = terms(
        a, pa, b, pb, m, f, col, below
    )

    # 5.5 Combine intermediate results

    value, pv, partial, have, bad = combine(
        term, pt, S, E, m, g
    )

    # 5.6 Accumulate and mask

    result, pattern = destination(
        D, P, old, po, value, pv,
        acc, mask, cmd, zero
    )

    # 5.7 Write, validate and advance

    return commit(
        D, P, W, k, m, dst, cmd[12],
        result, pattern, partial, have,
        risk, bad
    )


def controls(cmd):

    m = select(cmd[0], M.modes)

    dst, ra, rb = [
        select(i, M.addresses)
        for i in cmd[1:4]
    ]

    f, g = [
        select(i, M.functions)
        for i in cmd[4:6]
    ]

    acc = select(
        cmd[6], M.accumulators
    )

    mask = select(
        cmd[7]-1., M.addresses
    )

    tr = cmd[11]

    ta = eq(tr, 1.) + eq(tr, 3.)
    tb = eq(tr, 2.) + eq(tr, 3.)

    return m, dst, ra, rb, f, g, acc, mask, ta, tb


def read(X, r, t):

    x = gate(
        X, r[:, None, None]
    ).sum(0)

    return (
        gate(x, 1.-t)
        + gate(x.T, t)
    )


def quill(x, y, use, heads):

    u = gate(x, use)
    v = gate(y, use)

    bad = pos(
        R(u-1.) + R(-1.-u)
        + R(v-1.) + R(-1.-v)
    )

    xy = torch.stack([
        clip(u, 1.),
        clip(v, 1.)
    ], -1).reshape(-1, 2)

    Y = bank(xy).reshape(*use.shape, 16)

    chosen = gate(Y, heads, 8.).sum(-1)

    return gate(chosen, use), bad


def binary(x, y, p, f):

    d = R(x-y)

    u = bit(x)
    v = bit(y)

    basic = (
        gate(x, f[0])
        + gate(y, f[1])
        + gate(x+y, f[2])
        + gate(x-y, f[3])
        + gate(x-d, f[4])
        + gate(y+d, f[5])
        + both(both(u,v), f[6])
        + both(either(u,v), f[7])
        + f[8]
        + both(pos(x-y), f[9])
    )

    use = both(p, f[10:].sum())

    val, bad = quill(
        x, y, use, f[10:]
    )

    return gate(basic, p) + val, bad


def merge(x, px, y, py, z):

    return (
        gate(z, both(px, py))
        + gate(x, 1.-py)
        + gate(y, 1.-px)
    )


def terms(a, pa, b, pb, m, f, col, below):

    # Determine operand layout.

    union, mm, via, mv, rows, lu = m[2:]

    outer = mm + via
    local = m[1] + union + rows

    row = col.T

    # Extract current column and row.

    c = gate(a, col).sum(1, True)
    r = gate(b, row).sum(0, True)

    pc = both(pa, col).sum(1, True)
    pr = both(pb, row).sum(0, True)

    # Construct numerical operands.

    left = (
        gate(a, local+mv)
        + gate(c, outer)
    )

    right = (
        gate(b, local)
        + gate(r, outer)
        + gate(b[:, :1].T, mv)
    )

    # Construct operand presence.

    lp = (
        both(pa, local+mv)
        + both(pc, outer)
    )

    rp = (
        both(pb, local)
        + both(pr, outer)
        + both(pb[:, :1].T, mv)
    )

    ok = both(lp, rp)
    ok = ok + both(pa, rows) - both(ok, rows)

    # Additional LU operands.

    active = both(
        lu,
        both(below, below.T+col)
    )

    pivot = gate(c, row).sum(0, True)

    norm = (pivot-1.) * 5.

    rb = gate(r, 1.-col) + col

    left = left + gate(.5*(c+rb), active)
    right = right + gate(norm, active)

    # Main mathematical evaluation.

    val, bad = binary(
        left, right, ok+active, f
    )

    # Additional LU evaluation.

    neg, risk = quill(
        .5*(c-rb),
        norm.expand_as(a),
        active,
        f[10:]
    )

    update = val - neg

    mult = both(active, col)

    luval = (
        gate(a, 1.-mult)
        + gate(update, mult)
        - gate(update, both(active, 1.-col))
    )

    bad = either(
        bad, either(risk, both(1.-pa, lu))
    )

    # Choose the appropriate layout result.

    val = (
        gate(val, 1.-lu-union)
        + gate(luval, lu)
        + gate(merge(a, pa, b, pb, val), union)
    )

    present = (
        gate(ok, 1.-union)
        + both(either(pa, pb), union)
        + lu
    )

    return val, present, bad


def maximum(x, p):

    while x.shape[1] > 1:

        end = x.shape[1] // 2 * 2

        a = x[:, :end:2]
        b = x[:, 1:end:2]

        u = p[:, :end:2]
        v = p[:, 1:end:2]

        z = (
            gate(b+R(a-b), both(u,v))
            + gate(a, 1.-v)
            + gate(b, 1.-u)
        )

        x = torch.cat([
            z, x[:, end:]
        ], 1)

        p = torch.cat([
            either(u,v), p[:, end:]
        ], 1)

    return x


def reduce_rows(x, p, f):

    count = p.sum(1, True)

    ok = pos(count)

    hi, lo = maximum(
        torch.cat([x, -x]),
        torch.cat([p, p])
    ).chunk(2)

    nz = bit(x).sum(1, True)

    y = (
        gate(x.sum(1, True), f[2])
        - gate(lo, f[4])
        + gate(hi, f[5])
        + both(
            1.-pos(count-nz), f[6]
        )
        + both(pos(nz), f[7])
    )

    return (
        gate(y, ok).expand_as(x),
        ok.expand_as(p)
    )


def combine(term, pt, S, E, m, g):

    mm = m[3]

    # Matrix-matrix fold.

    comb, bad = binary(
        S,
        term,
        both(mm, both(E, pt)),
        g
    )

    partial = merge(
        S, E, term, pt, comb
    )

    have = either(E, pt)

    # Alternative row reduction.

    red = m[5] + m[6]

    reduced, exists = reduce_rows(
        term, pt, g
    )

    # Select the requested result.

    value = (
        gate(term, 1.-mm-red)
        + gate(partial, mm)
        + gate(reduced, red)
    )

    pv = (
        both(pt, 1.-mm-red)
        + both(have, mm)
        + both(exists, red)
    )

    return value, pv, partial, have, bad


def destination(
    D, P, old, po, value, pv,
    acc, mask, cmd, zero
):

    valued, comp, replace = cmd[8:11]

    # Candidate accumulation results.

    common = (
        gate(old+value, acc[1])
        + gate(old-R(old-value), acc[2])
        + gate(value+R(old-value), acc[3])
        + both(
            both(bit(old), bit(value)),
            acc[4]
        )
        + both(
            either(bit(old), bit(value)),
            acc[5]
        )
    )

    merged = merge(
        old, po, value, pv, common
    )

    result = (
        gate(value, acc[0])
        + gate(merged, 1.-acc[0])
    )

    pattern = pv + both(
        R(po-pv), 1.-acc[0]
    )

    # Read the optional mask.

    mp = read(P, mask, zero)
    mv = read(D, mask, zero)

    keep = (
        both(mp, 1.-valued)
        + both(bit(mv), valued)
        + eq(cmd[7], 0.)
    )

    # Optional complement.

    keep = R(keep-comp) + R(comp-keep)

    # Preserve or erase unselected entries.

    preserve = both(
        1.-keep, 1.-replace
    )

    result = (
        gate(result, keep)
        + gate(old, preserve)
    )

    pattern = (
        both(pattern, keep)
        + both(po, preserve)
    )

    return result, pattern


def commit(
    D, P, W, k, m, dst, sweep,
    result, pattern, partial, have,
    risk, bad
):

    mm = m[3]

    # Continue the current instruction?

    cont = both(
        sweep,
        1.-eq(k, float(D.shape[1]-1))
    )

    # Determine which register may be written.

    write = both(
        1.-m[0],
        1.-both(mm, cont)
    )

    targets = both(
        dst[:, None, None],
        write
    )

    # Update value and presence registers.

    D = (
        gate(D, 1.-targets)
        + gate(clip(result, 65536.), targets)
    )

    P = (
        both(P, 1.-targets)
        + both(pattern, targets)
    )

    # Keep the partial answer if needed.

    store = both(mm, cont)

    S = gate(partial, store)
    E = both(have, store)

    # Combine numerical error signals.

    risk = either(risk, bad)

    risk = either(
        risk,
        both(
            write,
            pos(
                R(result-65536.)
                + R(-result-65536.)
            )
        )
    )

    risk = either(
        risk,
        both(
            store,
            pos(
                R(S-65536.)
                + R(-S-65536.)
            )
        )
    )

    S = clip(S, 65536.)

    # Prepare the next instruction sequence.

    shifted = torch.cat([
        W[1:],
        torch.zeros_like(W[:1])
    ])

    # Select retained or advanced instructions.

    W = (
        gate(W, cont)
        + gate(shifted, 1.-cont)
    )

    # Increment or reset the inner index.

    k = gate(k+1., cont)

    return D, P, W, k, S, E, risk


def run(h, n):

    # Retrieve the stored program.

    h = enter(h)

    # Decode and validate instructions.

    W = decode(h)

    # Unpack registers.

    D, P = h[173:].reshape(
        2, 6, n, n
    )

    # Initialize working memory.

    axis = torch.arange(
        n, dtype=h.dtype
    )[None, :]

    S = torch.zeros_like(D[0])
    E = torch.zeros_like(S)

    k = h.new_zeros(())

    valid = bit(W[0, 0])

    # Execute processor steps.

    for _ in range(12*n):

        if not bool(torch.any(W[0, 0])):
            break

        D, P, W, k, S, E, risk = step(
            D, P, W, k, S, E, axis
        )

        valid = both(
            valid,
            1.-pos(risk.sum())
        )

    # Package the result.

    out = torch.stack([D, P]).flatten()

    # Restore original data if execution failed.

    out = (
        gate(out, valid)
        + gate(h[173:], 1.-valid)
    )

    return torch.cat([
        h[:16],
        valid[None],
        h[17:173],
        out
    ])


if __name__ == "__main__":
    n = 2

    a, b = np.random.default_rng(20261218).uniform(
        -.95, .95, (2, 16, 16)
    )

    A = torch.tensor(a[:n, :n])
    B = torch.tensor(b[:n, :n])

    planes = torch.zeros(
        2, 6, n, n,
        dtype=torch.float64
    )

    planes[0, 0] = A
    planes[0, 1] = B

    planes[1, :2] = 1

    q = net.signs[13] / 4

    h = torch.cat([
        q,
        q.new_zeros(157),
        planes.flatten()
    ])

    output = run(h, n)
    status = output[16]
    C = output[173:].reshape(2, 6, n, n)[0, 2]
    assert status.item() == 1
    torch.testing.assert_close(output, net(h[None])[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(C.numpy(), reference(A.numpy(), B.numpy()), rtol=0, atol=1e-12)
    print(C)
