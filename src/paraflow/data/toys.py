"""2D toy distributions and an analytic linear drift oracle for tests."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def make_swiss_roll(n: int, noise: float = 0.05, seed: int = 0) -> torch.Tensor:
    """Return 2D Swiss Roll points normalized roughly to [-1.5, 1.5], shape ``[n, 2]``."""
    gen = torch.Generator().manual_seed(seed)
    t = 1.5 * math.pi * (1.0 + 2.0 * torch.rand(n, generator=gen))
    x = t * torch.cos(t)
    y = t * torch.sin(t)
    pts = torch.stack([x, y], dim=-1) / 8.0
    if noise > 0:
        pts = pts + noise * torch.randn(pts.shape, generator=gen)
    return pts


def make_eight_gaussians(n: int, scale: float = 2.0, std: float = 0.1, seed: int = 0) -> torch.Tensor:
    """Return points from 8 isotropic Gaussians arranged on a circle, shape ``[n, 2]``."""
    gen = torch.Generator().manual_seed(seed)
    angles = torch.linspace(0.0, 2.0 * math.pi, 9)[:-1]
    centers = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1) * scale
    idx = torch.randint(0, 8, (n,), generator=gen)
    return centers[idx] + std * torch.randn((n, 2), generator=gen)


def make_checkerboard(n: int, scale: float = 2.0, seed: int = 0) -> torch.Tensor:
    """Return points from a 4x4 2D checkerboard, shape ``[n, 2]``."""
    gen = torch.Generator().manual_seed(seed)
    x1 = torch.rand(n, generator=gen) * 4.0 - 2.0
    x2_ = torch.rand(n, generator=gen) - torch.randint(0, 2, (n,), generator=gen).float() * 2.0
    x2 = x2_ + (torch.floor(x1) % 2)
    return torch.stack([x1, x2], dim=-1) * (scale / 2.0)


class LinearDriftModel(nn.Module):
    """Analytic linear drift ``f(x, t) = x @ A.T`` for exact unit-test verification."""

    def __init__(self, matrix: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("A", matrix.clone())

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x @ self.A.to(dtype=x.dtype, device=x.device).T
