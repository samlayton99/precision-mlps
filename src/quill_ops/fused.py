"""Optional CPU implementation of Bank.all_values. The PyTorch model stands alone."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _load():
    with tempfile.TemporaryDirectory(prefix="quill-pairs-") as tmp:
        path = Path(tmp)/"pairs.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-fno-math-errno", "-ffp-contract=fast",
                        "-fPIC", "-shared", "-pthread", str(Path(__file__).with_suffix(".cpp")),
                        "-o", str(path)], check=True)
        fn = ct.CDLL(str(path)).quill_pairs
    buf = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [buf]*6 + [ct.c_int]*3 + [ct.c_int64, ct.c_int]
    fn.restype = ct.c_int
    return fn


class FusedCPU:
    """Freeze a snapshot after installation. Supports 1,2,4,8,16 output slots."""
    def __init__(self, bank, workers=1):
        self.angle, shifts, self.w, self.b = [
            np.array(t.detach().cpu().numpy(), dtype=np.float64, order="C", copy=True)
            for t in (bank.directions, bank.shifts, bank.readout, bank.bias)]
        if (self.angle.ndim != 2 or self.angle.shape[1] != 2 or shifts.ndim != 1
                or self.b.shape not in ((1,), (2,), (4,), (8,), (16,))
                or self.w.shape != (len(self.angle)*len(shifts), len(self.b))):
            raise ValueError("Invalid two-dimensional bank or unsupported slot count")
        if (np.max(np.abs(shifts)) > 340 or np.max(np.abs(self.angle).sum(1)) > 340):
            raise ValueError("Use the torch tanh implementation for these slopes")
        if type(workers) is not int or not 1 <= workers <= 64:
            raise ValueError("Use 1..64 workers")
        self.workers = workers
        self.centers = np.exp(-2*shifts)
        self.kernel = _load()

    def __call__(self, x):
        points = np.require(x, dtype=np.float64, requirements=["C", "A"])
        if points.ndim != 2 or points.shape[1] != 2 or not (np.abs(points) <= 1.).all():
            raise ValueError("Expected finite [N,2] points in the compiled box")
        out = np.empty((len(points), len(self.b)))
        status = self.kernel(points, out, self.angle, self.centers, self.w, self.b,
                             len(self.angle), len(self.centers), len(self.b),
                             len(points), self.workers)
        if status:
            raise RuntimeError(f"Fused kernel failed ({status})")
        return out

    def contract(self, a, b, tile=64):
        """Sum all output channels over k. Stream the pair grid in bounded tiles."""
        a, b = np.asarray(a), np.asarray(b)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or tile < 1:
            raise ValueError("Expected compatible matrices and positive tile")
        m, k, n = len(a), len(b), b.shape[1]
        out = np.zeros((m, n, len(self.b)))
        for i in range(0, m, tile):
            for j in range(0, n, tile):
                for t in range(0, k, tile):
                    u, v = np.broadcast_arrays(a[i:i+tile, None, t:t+tile],
                                               b[t:t+tile, j:j+tile].T[None])
                    pairs = np.stack((u, v), -1).reshape(-1, 2)
                    values = self(pairs).reshape(*u.shape, len(self.b))
                    out[i:i+tile, j:j+tile] += values.sum(2)
        return out
