"""Basic synchronous ParaDiGMS sliding-window Picard sampler.

Faithfully mirrors the official ``AndyShih12/paradigms`` algorithm while remaining
completely shape-agnostic (2D toys ``(2,)``, vectors ``(D,)``, or images ``(C, H, W)``).
"""

from __future__ import annotations

import math
import time
from typing import Callable

import torch

from paraflow.dynamics import Schedule
from paraflow.solvers.sequential import SampleResult, _sync_device


@torch.no_grad()
def paradigms_sync_sample(
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    schedule: Schedule,
    x0: torch.Tensor,
    Z: torch.Tensor,
    *,
    window_size: int = 16,
    tol: float = 0.1,
    record_strides: bool = False,
) -> SampleResult:
    """Run basic sliding-window ParaDiGMS sampling.

    Inside each active window ``[begin, end)`` of width up to ``window_size``:
      1. Evaluates ``model`` across all ``B * p`` window states in a single batched call.
      2. Updates the window via cumulative sum of drifts + pre-sampled noise.
      3. Computes normalized Picard error and slides ``begin`` forward by the shared stride.

    Args:
        model: Callable ``(x: [N, *state_shape], t: [N]) -> [N, *state_shape]``.
        schedule: Precomputed ``DiffusersSchedule`` or ``EulerMaruyamaSchedule``.
        x0: Initial states ``[B, *state_shape]``.
        Z: Pre-sampled scaled step noise ``[B, T, *state_shape]``.
        window_size: Sliding window length ``W`` (number of timesteps evaluated in parallel).
        tol: Error tolerance (compared as ``error_ratio > tol**2``). ``tol=0.0`` recovers
            the exact sequential trajectory up to floating-point error.
        record_strides: Whether to return the per-iteration stride sequence in ``SampleResult``.
    """
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if tol < 0.0:
        raise ValueError(f"tol must be >= 0, got {tol}")

    B = x0.shape[0]
    state_shape = x0.shape[1:]
    flat_dim = math.prod(state_shape)
    T = schedule.num_steps
    device = x0.device
    dtype = x0.dtype

    if Z.shape[0] != B or Z.shape[1] != T or Z.shape[2:] != state_shape:
        raise ValueError(f"Z shape {tuple(Z.shape)} does not match (B={B}, T={T}, *{state_shape})")

    buf = torch.empty((B, T + 1, flat_dim), device=device, dtype=dtype)
    buf[:, 0] = x0.reshape(B, flat_dim)
    init_end = min(window_size, T)
    buf[:, 1 : init_end + 1] = buf[:, 0:1]

    Z_flat = Z.reshape(B, T, flat_dim)
    inv_var_norm = (1.0 / (schedule.variance.to(dtype=torch.float32) * flat_dim)).to(device=device)
    scaled_tol = float(tol) ** 2

    begin = 0
    end = init_end
    passes = 0
    nfe = 0
    strides: list[int] = []

    _sync_device(device)
    t0 = time.perf_counter()

    while begin < T:
        p = end - begin
        step_idx = torch.arange(begin, end, device=device, dtype=torch.long)

        # 1. Parallel model evaluation over all B * p states in the window
        x_win = buf[:, begin:end]  # [B, p, flat_dim]
        x_in = x_win.reshape(B * p, *state_shape)
        t_in = schedule.t_schedule[step_idx].unsqueeze(0).expand(B, p).reshape(B * p)
        model_out = model(x_in, t_in).reshape(B, p, flat_dim)

        # 2. Vectorized incremental drift + prefix sum (Picard update)
        step_idx_2d = step_idx.unsqueeze(0).expand(B, p)
        delta = schedule.drift(x_win, step_idx_2d, model_out)
        cum_delta = torch.cumsum(delta, dim=1)
        cum_noise = torch.cumsum(Z_flat[:, begin:end], dim=1)
        x_new = buf[:, begin : begin + 1] + cum_delta + cum_noise

        # 3. Error ratio & shared batch stride (1:1 with official ParaDiGMS)
        diff = (x_new - buf[:, begin + 1 : end + 1]).float()
        err_sq = diff.pow(2).sum(dim=-1)  # [B, p]
        error_ratio = err_sq * inv_var_norm[begin:end].unsqueeze(0)  # [B, p]

        any_bad = (error_ratio > scaled_tol).any(dim=0)  # [p]
        if bool(any_bad.any().item()):
            first_bad = int(any_bad.int().argmax().item())
            stride = min(1 + first_bad, p)
        else:
            stride = p

        # 4. Write refined window, advance start, and initialize newly exposed tail
        new_begin = begin + stride
        new_end = min(new_begin + window_size, T)
        buf[:, begin + 1 : end + 1] = x_new
        if new_end > end:
            buf[:, end + 1 : new_end + 1] = buf[:, end : end + 1]

        begin, end = new_begin, new_end
        passes += 1
        nfe += B * p
        if record_strides:
            strides.append(stride)

    _sync_device(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return SampleResult(
        samples=buf[:, T].reshape(B, *state_shape),
        passes=passes,
        nfe=nfe,
        wall_time_ms=wall_ms,
        host_syncs=passes,  # one .item() host sync per Picard iteration
        strides=strides,
    )
