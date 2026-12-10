"""Ground-truth sequential sampler matching standard DDPM / DDIM / Euler-Maruyama."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import torch

from paraflow.dynamics import Schedule


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@dataclass
class SampleResult:
    """Output container returned by every sampler."""

    samples: torch.Tensor
    passes: int
    nfe: int
    wall_time_ms: float
    host_syncs: int = 0
    strides: list[int] = field(default_factory=list)


@torch.no_grad()
def sequential_sample(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    schedule: Schedule,
    x0: torch.Tensor,
    Z: torch.Tensor,
) -> SampleResult:
    """Run exact T-step sequential sampling: ``x_{k+1} = x_k + drift(x_k, k, model(x_k, t_k)) + Z_k``.

    Args:
        model: Callable ``(x: [N, *state_shape], t: [N]) -> [N, *state_shape]``.
        schedule: Precomputed ``DiffusersSchedule`` or ``EulerMaruyamaSchedule``.
        x0: Initial states ``[B, *state_shape]``.
        Z: Pre-sampled scaled step noise ``[B, T, *state_shape]``.
    """
    B = x0.shape[0]
    state_shape = x0.shape[1:]
    flat_dim = math.prod(state_shape)
    T = schedule.num_steps
    device = x0.device

    if Z.shape[0] != B or Z.shape[1] != T or Z.shape[2:] != state_shape:
        raise ValueError(f"Z shape {tuple(Z.shape)} does not match (B={B}, T={T}, *{state_shape})")

    x = x0.clone()
    _sync_device(device)
    t0 = time.perf_counter()

    for k in range(T):
        step_idx = torch.full((B,), k, device=device, dtype=torch.long)
        t_in = schedule.t_schedule[step_idx]
        model_out = model(x, t_in)
        delta = schedule.drift(
            x.reshape(B, flat_dim),
            step_idx,
            model_out.reshape(B, flat_dim),
        ).reshape(B, *state_shape)
        x = x + delta + Z[:, k]

    _sync_device(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return SampleResult(
        samples=x,
        passes=T,
        nfe=T * B,
        wall_time_ms=wall_ms,
        host_syncs=0,
        strides=[1] * T,
    )
