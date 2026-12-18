"""A fixed observation sequence can drive different recurrent laws in one batch."""

import pytest
import torch

from experiments.quill_layer.temporal import check, data, reference
from experiments.quill_layer.verify import noisy
from src.quill_layer import build_layer
from src.quill_layer.temporal import Temporal


@pytest.fixture(scope="module")
def sequence():
    return Temporal(build_layer())


@pytest.mark.parametrize("steps", [1, 4, 9])
def test_mixed_recurrence_uses_only_checkpoint_weights(sequence, steps):
    args = data(5, steps, seed=218 + steps, rhs=2)
    expected = reference(*args)
    noisy_result = sequence(noisy(sequence.keys, 0.599), *args)
    check(noisy_result, expected)
    clean = sequence(sequence.keys, *args)
    for x, y in zip(clean, noisy_result, strict=True):
        assert torch.equal(x, y)
    parent = sequence.layer.state_dict()
    tied = sequence.state_dict()
    assert set(tied) == {"layer." + name for name in parent}
    assert all(
        x.data_ptr() == tied["layer." + name].data_ptr() for name, x in parent.items()
    )


def test_sign_separation_and_explicit_rejections(sequence):
    args = data(4, 3, seed=104)
    ordinary = -sequence.keys
    unused = -sequence.layer.keys[sequence.layer.names.index("gram")]
    for bad in (ordinary, unused.expand_as(ordinary), noisy(sequence.keys, 0.6001)):
        out, support, ok = sequence(bad, *args)
        assert not ok.any() and not out.any() and not support.any()
    # The temporal keys also abstain when used on the underlying layer.
    assert not sequence.layer(sequence.keys, args[0], args[1])[-1].any()
    a, h, e = args
    a[0, 0, 0] *= 0.9
    e[1, 0, 0, 0] = -0.1
    e[2, 1, 1, 0] = float("nan")
    h[3, 0, 0] = -0.1
    out, support, ok = sequence(sequence.keys, a, h, e)
    assert ok.tolist() == [False, False, False, False, True]
    assert not out[~ok].any() and not support[~ok].any()


def test_distances_propagate_one_edge_per_step_and_keep_zeros(sequence):
    # Graph is 0 -> 1 -> 2, with weight zero on the second edge.
    a = torch.zeros(1, 4, 4, dtype=torch.float64)
    h = torch.zeros(1, 4, 1, dtype=torch.float64)
    a[0, 1, 0] = 0.3
    pa = a.bool()
    pa[0, 2, 1] = True
    ph = torch.zeros_like(h)
    ph[0, 0] = 1
    cue = sequence.keys[3:4]
    for steps in (1, 2, 4):
        out, support, ok = sequence(
            cue, a, h, h[:, None].expand(1, steps, 4, 1), pa, ph
        )
        assert ok.all()
        assert support.flatten().tolist() == [True, True, steps >= 2, False]
        assert out.flatten().tolist() == [0.0, 0.3, 0.3 if steps >= 2 else 0.0, 0.0]


def test_export_runs_fresh_mixed_events_and_permuted_cues(sequence):
    example = (sequence.keys, *data(4, 3, seed=907))
    exported = torch.export.export(sequence, example).module()
    fresh = data(4, 3, seed=908)
    perm = [2, 4, 1, 3, 0]
    result = exported(noisy(sequence.keys, 0.55)[perm], *(item[perm] for item in fresh))
    check(result, reference(*fresh)[perm])
