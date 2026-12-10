"""Sampling solvers sharing a single shape-agnostic interface."""

from paraflow.solvers.paradigms_sync import paradigms_sync_sample
from paraflow.solvers.sequential import SampleResult, sequential_sample

__all__ = [
    "SampleResult",
    "sequential_sample",
    "paradigms_sync_sample",
]
