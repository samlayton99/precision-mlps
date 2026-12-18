from pathlib import Path
import hashlib
import json
import os
import resource
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

from src.quill_machine import Instruction as I, frame, unpack
from src.quill_machine.native import accelerated

ROOT = Path(__file__).resolve().parents[3]
SNAP = ROOT/"results/quill_machine/matrix_machine.pt"
OUT = SNAP.parent/"stress"
SEED = 20261217


def load():
    torch.set_num_threads(1)
    return torch.jit.load(str(SNAP), map_location="cpu").eval()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**(20 if sys.platform=="darwin" else 10))


def save(name, **data):
    OUT.mkdir(parents=True, exist_ok=True)
    raw = dict(sha256=digest(SNAP), torch=torch.__version__, numpy=np.__version__,
               seed=SEED, peak_mib=peak_mib(), **data)
    content = json.dumps(raw, allow_nan=False, indent=2)+"\n"
    target = OUT/(name+".json")
    tmp = OUT/(name+"."+str(os.getpid())+".tmp")
    tmp.write_text(content)
    tmp.replace(target)


def timed(fn, *args, repeats=3):
    fn(*args)
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        result = fn(*args)
        elapsed.append((perf_counter()-start)*1000)
    return result, {"median_ms": median(elapsed), "calls_ms": elapsed}


def delta(x, ref):
    return float(np.max(np.abs(np.asarray(x,dtype=float)-np.asarray(ref,dtype=float))))
