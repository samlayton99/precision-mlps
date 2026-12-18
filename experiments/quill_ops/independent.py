"""Cross-check the deployed time maps without the construction solver.

Integrate q'=v, v'=-sin(q)-d*v, s'=v*c, c'=-v*s for s=sin(q), c=cos(q).
Truncated Taylor series use ordinary coefficient convolutions at 50 digits.
This is a convergence check on selected points, not interval arithmetic.
"""
import json
from pathlib import Path

import mpmath as mp
import numpy as np
import torch


def integrate(q0, v0, duration, drag, steps, order=36):
    h, damping = mp.mpf(duration)/steps, mp.mpf(drag)
    q, v = mp.mpf(float(q0)), mp.mpf(float(v0))
    for _ in range(steps):
        V, S, C = [v], [mp.sin(q)], [mp.cos(q)]
        Q = [q]
        for n in range(order):
            Q.append(V[n]/(n+1))
            V.append((-S[n]-damping*V[n])/(n+1))
            S.append(sum(V[i]*C[n-i] for i in range(n+1))/(n+1))
            C.append(-sum(V[i]*S[n-i] for i in range(n+1))/(n+1))
        q, v = mp.polyval(Q[::-1], h), mp.polyval(V[::-1], h)
    return q, v


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    base = Path(__file__).resolve().parents[2]/"results/quill_ops"
    bank = torch.jit.load(str(base/"engine.pt"), map_location="cpu").pair.bank
    points = np.vstack(([[1., 1.], [-1., 1.], [.7, -.1], [0., 0.]],
                        np.random.default_rng(432).uniform(-1, 1, (12, 2))))
    outputs = bank.all_values(torch.tensor(points)).numpy()[:, 8:].reshape(-1,4,2)
    scenarios = [(".5", "0"), (".5", ".3"), ("-.5", "0"), ("1", "0")]
    error, change = 0., 0.
    with mp.workdps(50):
        for j, (q, v) in enumerate(points):
            for k, (duration, drag) in enumerate(scenarios):
                coarse = integrate(q,v,duration,drag,4)
                fine = integrate(q,v,duration,drag,8)
                for actual, a, b in zip(outputs[j, k], coarse, fine):
                    change = max(change, float(abs(a-b)))
                    error = max(error, float(abs(mp.mpf(float(actual))-b)))
    assert change < 1e-20 and error < 2e-12
    stats = dict(inputs=len(points), scenarios=4, scalar_outputs=outputs.size,
                 precision_digits=50, max_reference_change=change, max_abs=error)
    print(stats)
    (base/"independent.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
