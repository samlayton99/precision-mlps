"""Sequence composition using only a PivotLayer's existing numerical weights."""

import torch
from torch import Tensor, nn

from .layer import PivotLayer, _operand


class Temporal(nn.Module):
    """Repeat one contraction and one pointwise update for T observations.

    Inputs are cue [B,64], matrix [B,n,n], initial [B,n,r] and events
    [B,T,n,r]. Optional support matches matrix and initial. The result
    is the final [B,n,r] state, its support and [B] acceptance flags.

    Temporal addresses are the *negative* of the five parent addresses.
    Ordinary positive layer keys do not activate this module. The same
    noisy cue specifies every step. No extra controller weights are stored.
    """

    names = ("forward", "viterbi", "affine", "distances", "exposure")
    contractions = ("matmul", "max_times", "transpose_matmul", "min_plus", "two_hop")

    def __init__(self, layer: PivotLayer):
        super().__init__()
        self.layer = layer
        self.indices = tuple(layer.names.index(k) for k in self.contractions)
        if len(layer.names) > layer.reader.weights.size(1):
            raise ValueError("Temporal addresses require a single orthogonal basis")

    @property
    def keys(self) -> Tensor:
        return -self.layer.keys[list(self.indices)]

    def forward(
        self,
        cue: Tensor,
        matrix: Tensor,
        initial: Tensor,
        events: Tensor,
        matrix_support: Tensor | None = None,
        initial_support: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if (
            initial.ndim != 3
            or events.ndim != 4
            or not events.numel()
            or initial.shape != events[:, 0].shape
            or matrix.shape != (*initial.shape[:2], initial.size(1))
            or cue.shape != (initial.size(0), self.layer.reader.weights.size(1))
            or any(t.dtype != torch.float64 for t in (cue, matrix, initial, events))
        ):
            raise ValueError("Expected FP64 [B,d], [B,n,n], [B,n,r], [B,T,n,r]")

        # Decode the same parent cue used by all contractions. The fixed
        # wiring determines only how one new message enters the state.
        parent_cue = -cue
        flags = self.layer.reader(parent_cue)
        forward, viterbi, affine, distances, exposure = (
            flags[:, i].bool() for i in self.indices
        )
        probability = forward | viterbi | exposure
        valid = probability | affine | distances
        matrix, pm, good_m = _operand(matrix, matrix_support)
        state, present, good_h = _operand(initial, initial_support)
        valid = valid & good_m & good_h & (events.abs().amax((1, 2, 3)) <= 1.0)
        positive = (
            (matrix.amin((1, 2)) >= 0)
            & (state.amin((1, 2)) >= 0)
            & (events.amin((1, 2, 3)) >= 0)
        )
        mass = ((matrix.sum(1) - 1).abs().amax(1) <= 1e-12) & (
            (state.sum(1) - 1).abs().amax(1) <= 1e-12
        )
        valid = valid & (~probability | positive) & (~(forward | viterbi) | mass)
        valid = valid & (
            ~distances | ((matrix >= 0).all((1, 2)) & (state >= 0).all((1, 2)))
        )
        prob = probability[:, None, None]
        relax = distances[:, None, None]

        for step in range(events.size(1)):
            event = torch.where(valid[:, None, None], events[:, step], 0.0)
            message, connected, step_ok = self.layer.products(
                parent_cue, matrix, state, pm, present
            )
            valid = (
                valid
                & step_ok
                & (
                    ~probability
                    | ((message >= -1e-10) & (message <= 1.0 + 1e-10)).all((1, 2))
                )
            )
            product = self.layer.pair.product(message.clamp(0.0, 1.0), event)
            # Product for emissions, sum for affine forcing and inclusion-
            # exclusion for independent external and transmitted events.
            total = message + event
            forced = torch.where(exposure[:, None, None], total - product, total)
            next_state = torch.where(
                (forward | viterbi)[:, None, None], product, forced
            )
            next_state = torch.where(prob, next_state.clamp(0.0, 1.0), next_state)

            # A distance relaxation retains the current value on missing
            # edges. On a new path it takes the first cost, including zero.
            best = torch.where(present, torch.minimum(state, message), message)
            best = torch.where(connected, best, state)
            state = torch.where(relax, best, next_state)
            present = connected | (relax & present) | (affine | exposure)[:, None, None]
            state = torch.where(present, state, 0.0)

        valid = valid & torch.isfinite(state).all((1, 2))
        present = present & valid[:, None, None]
        return torch.where(present, state, 0.0), present, valid
