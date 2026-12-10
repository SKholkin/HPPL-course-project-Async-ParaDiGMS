"""Lightweight time-conditioned Residual MLP for 2D toys and vector workloads."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal timestep embedding accepting int or float 1D tensors."""

    def __init__(self, dim: int, max_period: float = 10_000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        t_f = t.float()
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t_f[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb.to(dtype=t.dtype if t.is_floating_point() else torch.float32)


class _ResMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int, time_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.time_proj = nn.Linear(time_dim, hidden_dim)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        out = self.norm(h)
        out = self.act(self.fc1(out) + self.time_proj(t_emb))
        out = self.fc2(out)
        return h + out


class ResidualMLP(nn.Module):
    """Time-conditioned Residual MLP supporting 2D toys ``(N, 2)`` or arbitrary ``(N, D)``.

    Args:
        state_dim: Input/output vector dimension (e.g. 2 for 2D toys).
        hidden_dim: Hidden layer width.
        depth: Number of residual blocks.
        time_dim: Dimension of sinusoidal time embedding.
        gain: Output multiplier (useful for controlling Lipschitz constant on random weights).
    """

    def __init__(
        self,
        state_dim: int = 2,
        hidden_dim: int = 128,
        depth: int = 4,
        time_dim: int = 64,
        gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.gain = float(gain)

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.in_proj = nn.Linear(state_dim, hidden_dim)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim, time_dim) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, state_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t).to(dtype=x.dtype)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, t_emb)
        out = self.out_proj(self.out_norm(h))
        if self.gain != 1.0:
            out = out * self.gain
        return out
