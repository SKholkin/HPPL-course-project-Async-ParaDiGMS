"""Deterministic per-trajectory noise generation.

Tying each trajectory's initial state ``x0`` and pre-sampled noise sequence ``Z``
to its integer ``traj_id`` guarantees identical outputs across different batch sizes,
window sizes ``W``, or future multi-stream schedules.
"""

from __future__ import annotations

from typing import Sequence

import torch

from paraflow.dynamics import Schedule


def sample_trajectory_inputs(
    traj_ids: Sequence[int],
    state_shape: tuple[int, ...],
    schedule: Schedule,
    *,
    base_seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic ``(x0, Z)`` for the requested ``traj_ids``.

    Returns:
        x0: Initial states of shape ``[B, *state_shape]``.
        Z: Scaled step noise of shape ``[B, T, *state_shape]`` where
           ``Z[:, k] ~ N(0, schedule.noise_std[k]^2 I)``.
    """
    B = len(traj_ids)
    T = schedule.num_steps
    std = schedule.noise_std.detach().to(device="cpu", dtype=dtype)
    std_view = std.view(T, *([1] * len(state_shape)))

    x0_list = []
    z_list = []
    for tid in traj_ids:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(base_seed) * 1_000_003 + int(tid))
        x0_i = torch.randn(state_shape, generator=gen, dtype=dtype)
        eps_i = torch.randn((T, *state_shape), generator=gen, dtype=dtype)
        x0_list.append(x0_i)
        z_list.append(eps_i * std_view)

    x0 = torch.stack(x0_list, dim=0).to(device=device, dtype=dtype)
    Z = torch.stack(z_list, dim=0).to(device=device, dtype=dtype)
    return x0, Z
