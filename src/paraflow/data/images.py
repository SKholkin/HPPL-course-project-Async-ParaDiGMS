"""Image conversion and grid-saving utilities."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from PIL import Image


def to_pil_images(samples: torch.Tensor) -> list[Image.Image]:
    """Convert ``[B, C, H, W]`` tensors in ``[-1, 1]`` into PIL Images."""
    imgs = (samples.detach().float().clamp(-1.0, 1.0) + 1.0) * 0.5
    imgs = (imgs * 255.0).round().to(torch.uint8).cpu()

    pil_list: list[Image.Image] = []
    for i in range(imgs.shape[0]):
        arr = imgs[i].permute(1, 2, 0).numpy()
        if arr.shape[2] == 1:
            pil_list.append(Image.fromarray(arr[:, :, 0], mode="L"))
        else:
            pil_list.append(Image.fromarray(arr, mode="RGB"))
    return pil_list


def save_image_grid(
    samples: torch.Tensor,
    path: str | Path,
    *,
    nrow: int | None = None,
    padding: int = 2,
) -> Path:
    """Save a batch of ``[B, C, H, W]`` images in ``[-1, 1]`` as a PNG grid."""
    pil_images = to_pil_images(samples)
    B = len(pil_images)
    if B == 0:
        raise ValueError("Cannot save an empty image batch.")

    cols = nrow or int(math.ceil(math.sqrt(B)))
    rows = int(math.ceil(B / cols))
    w, h = pil_images[0].size
    mode = pil_images[0].mode

    grid_w = cols * w + (cols + 1) * padding
    grid_h = rows * h + (rows + 1) * padding
    canvas = Image.new(mode, (grid_w, grid_h), color=0)

    for idx, img in enumerate(pil_images):
        r, c = divmod(idx, cols)
        x = padding + c * (w + padding)
        y = padding + r * (h + padding)
        canvas.paste(img, (x, y))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


@torch.no_grad()
def decode_latents(vae: torch.nn.Module, latents: torch.Tensor) -> torch.Tensor:
    """Decode DiT/SD VAE latents ``[B, 4, h, w]`` to pixel images ``[B, 3, H, W]`` in ``[-1, 1]``."""
    scaling = float(getattr(vae.config, "scaling_factor", 0.18215))
    return vae.decode(latents / scaling).sample
