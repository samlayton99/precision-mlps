"""Portable demo. Imports only PyTorch and Python's standard library."""
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2] / "results/quill_ops"
    net = torch.jit.load(str(root/"engine.pt"), map_location="cpu")
    keys = net.pair.bank.keys
    initial = torch.tensor([[.7, -.1]], dtype=torch.double)
    # Encode identical operands with four different procedure cues in one batch.
    h = initial @ net.reader + keys[[8, 10, 12, 14]] @ net.query
    y = (net(h)-h) @ net.writer.T
    print("Four (angle, velocity) outputs for [.7, -.1]")
    for label, row in zip(["forward", "damped", "reverse", "longer"], y):
        print(label, row.tolist())
    back = net.evolve(initial, keys[[8, 12]])
    torch.testing.assert_close(back, initial, rtol=0., atol=1e-12)
    print("Forward/reverse error", (initial-back).abs().max().item())
    # The order of the same two local laws is now part of the activation.
    a = torch.tensor([[.2, .4], [-.3, .1]], dtype=torch.double)
    x = torch.tensor([[.1], [.6]], dtype=torch.double)
    for program in ([0, 4], [4, 0]):
        print("Matrix program", program, net.pair.chain(a, x, keys[program]).flatten().tolist())
    print("Dense product", net.pair.contract(a, a, keys[0:1]))
    l, u = net.pair.lu(torch.eye(2)+a*.25, keys[1:2])
    print("LU residual", torch.linalg.norm(l@u-(torch.eye(2)+a*.25)).item())
    four = torch.jit.load(str(root/"pivot4.pt"), map_location="cpu")
    print("4-input pivot sweep", four.sweep(a, four.bank.keys[[0,1]]))


if __name__ == "__main__":
    main()
