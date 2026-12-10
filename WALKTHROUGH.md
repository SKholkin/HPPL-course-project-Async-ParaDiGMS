# Walkthrough: `paraflow` Basic ParaDiGMS Base

Implemented the modular, shape-agnostic **basic ParaDiGMS** codebase built on **HuggingFace `diffusers`** (sequential oracle + basic synchronous sliding-window ParaDiGMS, ready for the upcoming trajectory-level async layers).

## Changes Made

| File | Purpose |
|---|---|
| [pyproject.toml](pyproject.toml) | Editable `src/` package config (`paraflow`) |
| [dynamics.py](src/paraflow/dynamics.py) | `DiffusersSchedule` (vectorized exact port of `DDPMScheduler` & `DDIMScheduler`) and `EulerMaruyamaSchedule` |
| [noise.py](src/paraflow/noise.py) | Per-`traj_id` seeded `(x0, Z)` generator (schedule-independent) |
| [mlp.py](src/paraflow/models/mlp.py) | Time-conditioned `ResidualMLP` for 2D toys & vector workloads |
| [diffusers_models.py](src/paraflow/models/diffusers_models.py) | `DiffusersUNetAdapter`, `load_ddpm_unet`, `make_tiny_unet`, `DiffusersDiTAdapter` (no CFG, learned-sigma split), `load_dit`, and `TinyDiT` |
| [toys.py](src/paraflow/data/toys.py) | `make_swiss_roll`, `make_eight_gaussians`, `make_checkerboard`, `LinearDriftModel` |
| [images.py](src/paraflow/data/images.py) | `to_pil_images`, `save_image_grid`, `decode_latents` |
| [sequential.py](src/paraflow/solvers/sequential.py) | Exact $T$-step sequential oracle (`sequential_sample`) |
| [paradigms_sync.py](src/paraflow/solvers/paradigms_sync.py) | Basic synchronous ParaDiGMS sliding-window solver (`paradigms_sync_sample`), 100% shape-agnostic |
| [sample_checkpoint.py](scripts/sample_checkpoint.py) | CLI to sample from pretrained HuggingFace DDPM/DiT checkpoints & compare Sequential vs. ParaDiGMS |
| [train_toy.py](scripts/train_toy.py) | Fast 2D toy DDPM trainer + Sequential vs. ParaDiGMS comparison |
| [test_solvers.py](tests/test_solvers.py) | 14 pytest tests covering scheduler parity, exactness, all 3 model families, and seeded noise |

---

## Validation Results

### 1. Automated Unit Tests (`pytest -v tests/test_solvers.py`)
- **14 / 14 passed** in 2.41s on CPU:
  - `DiffusersSchedule` matches official `diffusers.DDPMScheduler.step` (`fixed_small`/`fixed_large`, `clip_sample=True/False`) and `DDIMScheduler.step` (`eta=0.0`/`0.5`) within `1e-5`.
  - Exactness (`tol=0.0`) matches `sequential_sample` to `< 1e-10` in fp64 on `LinearDriftModel` and `< 1e-4` in fp32 across all three backbones (`ResidualMLP`, `UNet2DModel`, `TinyDiT`).
  - `DiffusersDiTAdapter` cleanly slices learned-sigma `2*C` outputs and broadcasts class labels.

### 2. Pretrained CIFAR-10 Check (`google/ddpm-cifar10-32`, Apple Silicon MPS)

| Config | Sequential Passes | ParaDiGMS Passes | Pass Reduction | RMSE vs. Sequential |
|---|---:|---:|---:|---:|
| **DDPM** (`T=100`, `B=4`, `W=16`, `tol=0.1`) | 100 | **25** (avg stride 4.00) | **4.00×** | **0.0035** (`MSE=1.2e-5`) |
| **DDIM** (`T=50`, `B=4`, `W=8`, `tol=0.1`) | 50 | **12** (avg stride 4.17) | **4.17×** | 0.0985 (`MSE=9.7e-3`) |
| **DDIM** (`T=50`, `B=1`, `W=8`, `tol=0.1`) | 50 | **12** (avg stride 4.17) | **4.17×** | 0.1204 (wall: 3.39s → 3.37s on MPS) |

*Top row: Sequential. Bottom row: Basic ParaDiGMS (same seeded noise).*

![CIFAR-10 DDPM-100: Top Sequential (100 passes) vs Bottom ParaDiGMS (25 passes)](docs/assets/cifar_ddpm100_compare.png)

![CIFAR-10 DDIM-50: Top Sequential (50 passes) vs Bottom ParaDiGMS (12 passes)](docs/assets/cifar_ddim50_compare.png)

### 3. 2D Toy Check (`ResidualMLP` on Swiss Roll, `T=50`, `W=8`, `tol=0.1`)
- Sequential: 50 passes vs. ParaDiGMS: **20 passes** (`2.5×` pass reduction), **RMSE = 0.00060**.

![2D Swiss Roll: Target vs Sequential vs ParaDiGMS](docs/assets/swiss_roll_compare.png)
