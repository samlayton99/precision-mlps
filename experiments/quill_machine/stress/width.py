"""Which workloads depend on the readouts? How small can the bank be here?"""
import io
import torch

from src.quill_machine import Machine
from src.quill_machine.compact import build_machine, compact
from .common import SEED, frame, load, unpack, save, timed
from .suite import check
from .workloads import cases


def measure(label, model, tasks, h):
    archive = io.BytesIO()
    torch.jit.save(model, archive)
    result, timing = timed(model.routed, h)
    assert torch.isfinite(result).all()
    ok, values, support = unpack(model, result)
    results = [check(task, bool(ok[i]), values[i], support[i]) for i, task in enumerate(tasks)]
    passed = [name for name in dict.fromkeys(t.name for t in tasks) if all(
        result[0] == "correct" for task, result in zip(tasks, results) if task.name == name)]
    errors = [err for status, err in results if err is not None]
    return dict(label=label, units=model.bank.readout.size(0), bytes=archive.tell(),
                cases=len(results), correct=sum(s=="correct" for s,e in results),
                rejected=int((ok==0).sum()), worst_accepted=max(errors), timing=timing,
                passing_programs=passed)


@torch.inference_mode()
def main():
    net = load()
    tasks = [t for j in range(6) for t in cases(5, SEED+3100+j)]
    h = torch.cat([frame(net, t.data, program=t.program) for t in tasks])
    results = []
    def record(name, m):
        row = measure(name, m, tasks, h)
        print(name, row["correct"], row["rejected"], row["worst_accepted"],
              row["bytes"], row["timing"]["median_ms"], flush=True)
        results.append(row)

    record("snapshot", net)
    # Only change copies. The product head lives in column 0.
    for mode, start in [("all QUILL outputs disabled",0), ("only product retained",1)]:
        copy = load()
        copy.bank.readout[:,start:].zero_()
        copy.bank.bias[start:].zero_()
        record(mode, copy)
    full = build_machine(full=True)
    for width in (8, 12, 16, 20, 24, 28, 32):
        reduced = Machine(compact(full.bank, centers=width))
        record(f"{width} centers", torch.jit.script(reduced.eval()))
    record("original 153 centers", torch.jit.script(full.eval()))
    save("width", n=5, seeds=[SEED+3100+j for j in range(6)], rows=results)


if __name__ == "__main__":
    main()
