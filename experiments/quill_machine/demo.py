"""Pure PyTorch deployment. No constructor, operation callbacks or external interpreter."""
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model = torch.jit.load(str(Path(__file__).resolve().parents[2] /
                               "results/quill_machine/matrix_machine.pt"))
    # All examples share registers A and B. Only the 16 cue coordinates change
    # for stored programs. The last row also carries a previously unseen tape.
    a = torch.tensor([[.95, .1], [.2, .94]], dtype=torch.double)
    b = torch.tensor([[.2, .4], [.3, -.1]], dtype=torch.double)
    slots = [0, 1, 2, 6, 11, 13, 15]
    h = torch.zeros(len(slots), model.prefix+2*model.registers*4, dtype=torch.double)
    h[:, :16] = model.bank.keys[slots]
    regs = h[:, model.prefix:].reshape(len(slots),2,model.registers,2,2)
    regs[:,0,0] = a
    regs[:,0,1] = b
    regs[:,1,:2] = 1  # Fully present, including any numerical zeros.
    # Direct instruction fields in declaration order. Heat(A,B) -> R4.
    # Then combine R4 and B using the phase function -> R2.
    h[-1,17:43] = torch.tensor([1,4,0,1,14,2,0,0,0,0,0,0,0,
                                 1,2,4,1,13,2,0,0,0,0,0,0,0])
    y = model(h)
    torch.testing.assert_close(model.routed(h), y, rtol=0, atol=1e-10)
    assert y[:,16].all()
    values = y[:,model.prefix:].reshape_as(regs)[:,0]
    for name, value in zip(("Product","Min-plus","Boolean","Packed LU","Pendulum angle",
                             "Heat with wave fold","New heat/phase program"),values):
        print(name, value[0 if name=="Packed LU" else 2])
    torch.testing.assert_close(values[0,2], a@b, atol=1e-10, rtol=0)
    heat = torch.exp(-.6*(a*a+b*b)+.32*a*b)
    expected = torch.sin(1.5*heat)*torch.exp(-.25*(heat-.6*b)**2)
    torch.testing.assert_close(values[-1,2], expected, atol=1e-10, rtol=0)


if __name__ == "__main__":
    main()
