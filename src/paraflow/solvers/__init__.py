"""Sampling solvers sharing a single shape-agnostic interface."""

from paraflow.solvers.paradigms_mp import (
    MPParaDiGMSPool,
    MPSampleResult,
    init_ddpm_unet,
    init_dit,
    init_pickled_model,
    paradigms_mp_sample,
)
from paraflow.solvers.paradigms_sync import paradigms_sync_sample
from paraflow.solvers.sequential import SampleResult, sequential_sample

__all__ = [
    "SampleResult",
    "MPSampleResult",
    "MPParaDiGMSPool",
    "sequential_sample",
    "paradigms_sync_sample",
    "paradigms_mp_sample",
    "init_ddpm_unet",
    "init_dit",
    "init_pickled_model",
]
