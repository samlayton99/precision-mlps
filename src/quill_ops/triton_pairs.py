"""Optional CUDA path for Bank.all_values on the 16-output FP64 suite.

Call prepare(bank) once, then reuse the returned callable. Run this module
directly with python -m src.quill_ops.triton_pairs to check BEFORE benchmarking.
"""
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _pairs(X, D, C, W, B, Out, N, ND: tl.constexpr, NC: tl.constexpr,
           M: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0)*M + tl.arange(0, M)
    j = tl.arange(0, 16)
    x = tl.load(X + 2*i, i < N, 0.)
    y = tl.load(X + 2*i+1, i < N, 0.)
    acc = tl.full((M, 16), 0., tl.float64)
    for d in range(ND):
        u = x*tl.load(D+2*d) + y*tl.load(D+2*d+1)
        e = tl.exp(2.*u)
        for part in range(tl.cdiv(NC, K)):
            k = part*K + tl.arange(0, K)
            c = tl.load(C+k, k < NC, 1.)
            z = (e[:, None]-c[None, :])/(e[:, None]+c[None, :])
            w = tl.load(W + (d*NC+k[:, None])*16 + j[None, :], k[:, None] < NC, 0.)
            acc = tl.dot(z, w, acc, out_dtype=tl.float64)
    out = acc + tl.load(B+j)[None, :]
    tl.store(Out+i[:, None]*16+j[None, :], out, i[:, None] < N)


def prepare(bank, device="cuda"):
    """Snapshot the bank. Inputs must already be in the compiled box."""
    d, shifts, w, bias = [a.detach().to(device=device, dtype=torch.double).contiguous().clone()
                          for a in (bank.directions, bank.shifts, bank.readout, bank.bias)]
    if (not d.is_cuda or d.ndim != 2 or d.size(1) != 2 or shifts.ndim != 1
            or w.shape != (len(d)*len(shifts), 16) or bias.shape != (16,)):
        raise ValueError("Expected the 2D, 16-channel bank on CUDA")
    if shifts.abs().max() > 340 or d.abs().sum(1).max() > 340:
        raise ValueError("Slopes out of range for exp form")
    centers = torch.exp(-2*shifts)

    def run(x):
        if (x.device != d.device or x.dtype != torch.double or not x.is_contiguous()
                or x.ndim != 2 or x.size(1) != 2):
            raise ValueError("Expected contiguous CUDA float64 [N,2] on the same device")
        out = x.new_empty((len(x), 16))
        if len(x):
            with torch.cuda.device(x.device):
                _pairs[(triton.cdiv(len(x), 32),)](x, d, centers, w, bias, out, len(x),
                                                   len(d), len(centers), 32, 32, num_warps=4)
        return out
    return run


@torch.inference_mode()
def main():
    path = Path(__file__).resolve().parents[2]/"results/quill_ops/engine.pt"
    bank = torch.jit.load(str(path), map_location="cpu").pair.bank
    run = prepare(bank)
    gen = torch.Generator().manual_seed(90)
    for size in (1, 31, 32, 33, 4097):
        x = 2*torch.rand((size, 2), generator=gen, dtype=torch.double)-1
        x[0] = torch.tensor([1., -1.])
        actual = run(x.cuda()).cpu()
        torch.testing.assert_close(actual, bank.all_values(x), rtol=0., atol=2e-11)
    x = torch.rand((65536, 2), dtype=torch.double, device="cuda")
    print(torch.cuda.get_device_name(), "65536 rows, all 16 channels, median ms",
          triton.testing.do_bench(lambda: run(x), return_mode="median"))


if __name__ == "__main__":
    main()
