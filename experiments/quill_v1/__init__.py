"""Experiments for QUILL CPU v1. The v0 tag and artifacts are read-only here."""

from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results/quill_v1"
LABELS = (
    "probability",
    "variance",
    "predictive_entropy",
    "conditional_entropy",
    "information_gain",
    "expected_loss",
    "angle",
    "velocity",
)
