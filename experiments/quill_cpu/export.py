"""Save and reopen the portable models. No C++ extension is needed to load them."""

import json

import torch

from src.quill_cpu import Family, PivotCircuit, build_cpu, pair_programs, programs
from src.quill_machine import unpack

from .families import audit, pair_inputs
from .parity import OUT
from .pivots import batch


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    cpu = build_cpu()
    torch.jit.save(torch.jit.script(cpu), str(OUT / "cpu.pt"))
    general = torch.jit.load(str(OUT / "cpu.pt"))
    family = Family.from_cpu(cpu, pair_programs())
    pivot = PivotCircuit(8, machine=cpu.machine)
    catalog = {"cpu.pt": list(programs())}
    for name, model, args in [
        ("pairs8.pt2", family, pair_inputs(family, cpu.machine, 8, 403)[0]),
        ("pivots8.pt2", pivot, batch(pivot, torch.Generator().manual_seed(405))[0]),
    ]:
        graph = torch.export.export(model, args)
        torch.export.save(graph, OUT / name)
        restored = torch.export.load(OUT / name)
        stats = audit(restored)
        run = restored.module()
        catalog[name] = list(model.names)
        if name == "pairs8.pt2":
            (q, h), expected = pair_inputs(family, cpu.machine, 8, 775)
            q = q.flip(0)
            out = run(q, h)
            torch.testing.assert_close(out, general.routed(q, h), atol=1e-10, rtol=0)
            ok, x, _ = unpack(cpu.machine, out)
            assert ok.all()
            torch.testing.assert_close(x[:, 3], expected.flip(0), atol=1e-10, rtol=0)
        else:
            args, m, r = batch(pivot, torch.Generator().manual_seed(752))
            x, det, ok = run(*args)
            assert ok.all()
            torch.testing.assert_close(x, torch.linalg.solve(m, r), atol=1e-10, rtol=0)
            torch.testing.assert_close(det, torch.linalg.det(m), atol=1e-10, rtol=0)
        print(name, (OUT / name).stat().st_size, stats["max_tanh_depth"])
    (OUT / "models.json").write_text(json.dumps(catalog, indent=2) + "\n")


if __name__ == "__main__":
    main()
