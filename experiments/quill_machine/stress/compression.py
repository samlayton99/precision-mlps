"""Validate compact candidate banks against the complete named workload."""
from collections import Counter
import torch

from src.quill_machine import Machine
from src.quill_machine.compact import build_machine, compact
from .common import frame, load, unpack, save
from .suite import check, batches
from .workloads import cases


@torch.inference_mode()
def main():
    original = load()
    full = build_machine(full=True)
    models = {n*25: torch.jit.script(Machine(compact(full.bank,centers=n)).eval())
              for n in (24,28)}
    models[800] = original
    records = {units:[] for units in models}
    for n, seeds in batches():
        for seed in seeds:
            tasks = list(cases(n,seed))
            h = torch.cat([frame(original,t.data,program=t.program) for t in tasks])
            for units, model in models.items():
                y = model.routed(h)
                assert torch.isfinite(y).all()
                ok,x,p = unpack(model,y)
                for i,t in enumerate(tasks):
                    status,err = check(t,bool(ok[i]),x[i],p[i])
                    records[units].append(dict(n=n,seed=seed,algorithm=t.name,
                                               status=status,max_abs=err))
        print(n, flush=True)
    for units,rows in records.items():
        errors = [row for row in rows if row["max_abs"] is not None]
        print(units, Counter(row["status"] for row in rows),
              max(errors,key=lambda r:r["max_abs"]),
              Counter(r["algorithm"] for r in rows if r["status"]!="correct"))
    save("compression",rows=records)


if __name__ == "__main__":
    main()
