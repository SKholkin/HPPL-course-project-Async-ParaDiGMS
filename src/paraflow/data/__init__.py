"""2D toy datasets and image post-processing helpers."""

from paraflow.data.images import decode_latents, save_image_grid, to_pil_images
from paraflow.data.toys import (
    LinearDriftModel,
    make_checkerboard,
    make_eight_gaussians,
    make_swiss_roll,
)

__all__ = [
    "LinearDriftModel",
    "make_swiss_roll",
    "make_eight_gaussians",
    "make_checkerboard",
    "decode_latents",
    "to_pil_images",
    "save_image_grid",
]
