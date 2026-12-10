"""HuggingFace diffusers UNet/DiT adapters, checkpoint loaders, and a compact TinyDiT."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DModel

from paraflow.dynamics import DiffusersSchedule
from paraflow.models.mlp import SinusoidalTimeEmbedding


class DiffusersUNetAdapter(nn.Module):
    """Wraps a ``diffusers.UNet2DModel`` behind the uniform ``model(x, t) -> eps`` interface."""

    def __init__(self, unet: UNet2DModel, gain: float = 1.0) -> None:
        super().__init__()
        self.unet = unet
        self.gain = float(gain)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out = self.unet(x, t).sample
        if self.gain != 1.0:
            out = out * self.gain
        return out


class DiffusersDiTAdapter(nn.Module):
    """Wraps a diffusers DiT (``Transformer2DModel`` / ``DiTTransformer2DModel``) without CFG.

    Handles class-conditional models (broadcasting a scalar ``class_label`` to the batch)
    and splits off learned-variance channels when the backbone predicts ``2 * C`` channels.
    """

    def __init__(
        self,
        transformer: nn.Module,
        class_label: int = 0,
        gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.class_label = int(class_label)
        self.gain = float(gain)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        N, C = x.shape[0], x.shape[1]
        class_labels = torch.full((N,), self.class_label, device=x.device, dtype=torch.long)
        out = self.transformer(x, timestep=t, class_labels=class_labels).sample
        if out.shape[1] == 2 * C:
            out = out[:, :C]
        if self.gain != 1.0:
            out = out * self.gain
        return out


def make_tiny_unet(
    img_size: int = 32,
    in_channels: int = 3,
    block_out_channels: tuple[int, ...] = (32, 64),
    gain: float = 1.0,
) -> DiffusersUNetAdapter:
    """Create a small offline ``diffusers.UNet2DModel`` for fast tests and prototyping."""
    unet = UNet2DModel(
        sample_size=img_size,
        in_channels=in_channels,
        out_channels=in_channels,
        layers_per_block=1,
        block_out_channels=block_out_channels,
        down_block_types=("DownBlock2D",) * len(block_out_channels),
        up_block_types=("UpBlock2D",) * len(block_out_channels),
        norm_num_groups=8,
    )
    return DiffusersUNetAdapter(unet, gain=gain)


def load_ddpm_unet(
    repo_id: str = "google/ddpm-cifar10-32",
    *,
    num_inference_steps: int | None = None,
    use_ddim: bool = False,
    eta: float = 0.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[DiffusersUNetAdapter, DiffusersSchedule, tuple[int, int, int]]:
    """Load a pretrained HuggingFace ``UNet2DModel`` and matching DDPM/DDIM schedule.

    Works out of the box with:
      - ``google/ddpm-cifar10-32`` (32x32, ~35.7M params)
      - ``google/ddpm-ema-celebahq-256`` (256x256)
      - ``google/ddpm-ema-church-256`` (256x256)
      - ``google/ddpm-ema-cat-256`` (256x256)
    """
    unet = UNet2DModel.from_pretrained(repo_id, torch_dtype=dtype).to(device)
    unet.eval()

    sched_cls = DDIMScheduler if use_ddim else DDPMScheduler
    scheduler = sched_cls.from_pretrained(repo_id)
    schedule = DiffusersSchedule(
        scheduler,
        num_inference_steps=num_inference_steps,
        eta=eta,
        device=device,
        dtype=dtype,
    )

    sample_size = unet.config.sample_size
    if isinstance(sample_size, int):
        h, w = sample_size, sample_size
    else:
        h, w = int(sample_size[0]), int(sample_size[1])
    state_shape = (int(unet.config.in_channels), h, w)

    return DiffusersUNetAdapter(unet), schedule, state_shape


def load_dit(
    repo_id: str = "facebook/DiT-XL-2-256",
    *,
    class_label: int = 207,
    num_inference_steps: int = 50,
    use_ddim: bool = True,
    eta: float = 0.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[DiffusersDiTAdapter, DiffusersSchedule, AutoencoderKL, tuple[int, int, int]]:
    """Load a pretrained HuggingFace DiT checkpoint (transformer + scheduler + VAE, no CFG)."""
    try:
        from diffusers import DiTTransformer2DModel as _DiTCls
    except ImportError:
        from diffusers import Transformer2DModel as _DiTCls

    transformer = _DiTCls.from_pretrained(repo_id, subfolder="transformer", torch_dtype=dtype).to(device)
    transformer.eval()

    vae = AutoencoderKL.from_pretrained(repo_id, subfolder="vae", torch_dtype=dtype).to(device)
    vae.eval()

    sched_cls = DDIMScheduler if use_ddim else DDPMScheduler
    scheduler = sched_cls.from_pretrained(repo_id, subfolder="scheduler")
    schedule = DiffusersSchedule(
        scheduler,
        num_inference_steps=num_inference_steps,
        eta=eta,
        device=device,
        dtype=dtype,
    )

    sample_size = int(transformer.config.sample_size)
    in_channels = int(transformer.config.in_channels)
    state_shape = (in_channels, sample_size, sample_size)

    adapter = DiffusersDiTAdapter(transformer, class_label=class_label)
    return adapter, schedule, vae, state_shape


class _AdaLNZeroBlock(nn.Module):
    """Minimal DiT Transformer block with AdaLN-Zero time conditioning."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)

        h = self.norm1(x) * (1 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        B, L, D = h.shape
        qkv = self.qkv(h).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, L, D)
        x = x + gate_msa[:, None, :] * self.proj(attn)

        h2 = self.norm2(x) * (1 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        x = x + gate_mlp[:, None, :] * self.mlp(h2)
        return x


class TinyDiT(nn.Module):
    """Compact pure-PyTorch Diffusion Transformer for fast offline tests and small GPUs."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        hidden_dim: int = 128,
        depth: int = 3,
        num_heads: int = 4,
        gain: float = 1.0,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.gain = float(gain)

        self.patch_embed = nn.Conv2d(in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, hidden_dim) * 0.02)
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList([_AdaLNZeroBlock(hidden_dim, num_heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        self.final_proj = nn.Linear(hidden_dim, patch_size * patch_size * in_channels)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        p = self.patch_size
        g = self.grid_size

        h = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        c = self.time_embed(t).to(dtype=x.dtype)
        for blk in self.blocks:
            h = blk(h, c)

        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1 + scale[:, None, :]) + shift[:, None, :]
        patches = self.final_proj(h)  # [B, g*g, p*p*C]
        out = patches.reshape(B, g, g, p, p, self.in_channels)
        out = out.permute(0, 5, 1, 3, 2, 4).reshape(B, self.in_channels, self.img_size, self.img_size)
        if self.gain != 1.0:
            out = out * self.gain
        return out
