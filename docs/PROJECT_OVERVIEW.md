# HPPL Course Project: Async ParaDiGMS (`paraflow`)

A modular, shape-agnostic PyTorch implementation of **ParaDiGMS** (Parallel Sampling of Diffusion Models via sliding-window Picard iteration) built on **HuggingFace `diffusers`**, extended with **Track B: Trajectory-Level Multiprocessing Asynchrony** (`MPParaDiGMSPool` with dynamic task queues vs. static partitioning).

The codebase supports **2D toy datasets (`ResidualMLP`)**, **pretrained image diffusion checkpoints (`UNet2DModel`)**, and **latent diffusion transformers (`DiT`)** under one unified solver interface.

---

## 1. Mathematical Formulation

Every diffusion / SDE sampler in `paraflow` is expressed as a discrete-time stochastic recurrence over step indices $k = 0, \dots, T-1$ in incremental form:

$$x_{k+1} = x_k + d_k(x_k, f_\theta(x_k, t_k)) + Z_k, \qquad Z_k \sim \mathcal{N}(0, \sigma_k^2 I)$$

- **Sequential Oracle:** Computes $x_1 \to x_2 \to \dots \to x_T$ sequentially in $T$ model passes.
- **ParaDiGMS (Sliding-Window Picard Iteration):** Maintains an active window $[a, e)$ of width $p = e - a \le W$:
  1. Evaluates the neural network $f_\theta$ in parallel over all $B \cdot p$ states in the window in a single batched call.
  2. Updates all window states simultaneously via a vectorized prefix sum:
     $$\hat{x}_{a+j+1} = x_a + \sum_{i=0}^{j} \bigl(d_{a+i} + Z_{a+i}\bigr), \qquad j = 0, \dots, p-1$$
  3. Computes normalized per-step Picard error:
     $$e_j = \frac{\|\hat{x}_{a+j+1} - x^{\text{old}}_{a+j+1}\|_2^2}{D \cdot \max(\sigma_{a+j}^2, \varepsilon)}$$
  4. Advances the window start $a$ by stride $s = \min(1 + \text{first } j \text{ with } e_j > \text{tol}^2,\; p)$ and initializes newly exposed tail positions with the last updated state.
  - Setting `tol = 0.0` recovers the exact sequential trajectory up to floating-point precision in at most $T$ passes.

---

## 2. Repository Structure

```text
hppl-proj/
├── pyproject.toml                       # Editable package configuration (`paraflow`)
├── README.md                            # Quickstart overview
├── WALKTHROUGH.md                       # Base implementation walkthrough
├── docs/
│   ├── PROJECT_OVERVIEW.md              # This document (architecture, code, benchmarks, plots)
│   └── assets/                          # Embedded architecture & benchmark PNGs
├── src/paraflow/
│   ├── __init__.py                      # Top-level exports
│   ├── dynamics.py                      # DiffusersSchedule (DDPM/DDIM) & EulerMaruyamaSchedule
│   ├── noise.py                         # Deterministic per-traj_id (x0, Z) generator
│   ├── models/
│   │   ├── __init__.py
│   │   ├── mlp.py                       # Time-conditioned ResidualMLP (2D toys & vectors)
│   │   └── diffusers_models.py          # DiffusersUNetAdapter, DiffusersDiTAdapter, TinyDiT, loaders
│   ├── data/
│   │   ├── __init__.py
│   │   ├── toys.py                      # Swiss Roll, 8-Gaussians, Checkerboard, LinearDriftModel
│   │   └── images.py                    # Image grid saving & VAE latent decoding
│   └── solvers/
│       ├── __init__.py
│       ├── sequential.py                # Exact T-step sequential oracle + SampleResult
│       ├── paradigms_sync.py            # Synchronous sliding-window ParaDiGMS baseline
│       └── paradigms_mp.py              # Track B: Multiprocessing Async ParaDiGMS (Static & Dynamic)
├── scripts/
│   ├── sample_checkpoint.py             # Sample pretrained DDPM/DiT checkpoints (Seq vs Sync vs MP)
│   ├── train_toy.py                     # Fast 2D Swiss Roll DDPM trainer + sampler comparison
│   ├── bench_mp.py                      # Benchmark runner (Scenario 1: Slowdown, Scenario 2: Mixed Steps)
│   └── plot_bench_mp.py                 # Publication-ready matplotlib charts & worker Gantt timelines
└── tests/
    └── test_solvers.py                  # 23 automated unit & multiprocessing tests
```

---

## 3. Track B Architecture: Static MP vs. Dynamic Async MP

![Track B Multiprocessing Architecture: Static MP vs. Dynamic Async MP](assets/track_b_architecture.png)

### How [`paradigms_mp.py`](../src/paraflow/solvers/paradigms_mp.py) Works
1. **Persistent `spawn` Pool & Readiness Barrier (`MPParaDiGMSPool.__init__`):**
   - Uses `multiprocessing.get_context("spawn")` (safe on macOS, MPS, and CUDA).
   - Creates three queue channels: `_dynamic_queue` (shared across all workers), `_static_queues[wid]` (private per worker for static jobs + control signals), and `_result_queue`.
   - Budgets CPU threads automatically (`os.cpu_count() // cpu_workers`) to avoid multi-core oversubscription.
   - Serializes `init_kwargs` once via `torch.save` into `io.BytesIO` bytes and returns finished samples as NumPy arrays (avoiding macOS/Linux `torch_shm_manager` errors and FD leaks).
   - Waits for all `P` workers to load their model and signal `("ready", worker_id)` before any `.sample()` timing begins.
2. **Static MP (`scheduling="static"`):**
   - Contiguously partitions jobs up front (`divmod(N, P)`) into each worker's private `_static_queues[wid]`.
   - Fast workers finish their slice and sit idle waiting for any slowed or heavy worker.
3. **Dynamic Async MP (`scheduling="dynamic"`):**
   - Pushes all jobs + `P` `"round_done"` sentinels into the single shared `_dynamic_queue`, then wakes every worker with `"run_dynamic"`.
   - Every worker greedily pulls the next job as soon as it finishes — automatically routing trajectories around slow workers or uneven step counts.
4. **Zero Noise-Tensor IPC (`_execute_job`):**
   - Because [`noise.py`](../src/paraflow/noise.py) deterministically seeds `(x0, Z)` from `traj_id`, only tiny integer lists cross queues.
   - Workers lazily cache `schedule_cache[T]` per step count to support mixed-step workloads (`T=10` vs. `T=30`) with zero overhead.
   - Main process reassembles out-of-order completions into exact input `traj_ids` order (`out_samples[id_to_pos[tid]]`) and records per-job `job_events` (`start_ms`, `end_ms`) for Gantt timelines.

---

## 4. Core Components Summary

| Module | Purpose |
|---|---|
| [`dynamics.py`](../src/paraflow/dynamics.py) | `DiffusersSchedule` (vectorized exact port of `DDPMScheduler` & `DDIMScheduler` with `clip_sample`, `prediction_type`, `variance_type`, DDIM `eta`) and `EulerMaruyamaSchedule` |
| [`noise.py`](../src/paraflow/noise.py) | Per-`traj_id` deterministic `(x0, Z)` generator guaranteeing schedule independence across batch sizes, chunk sizes, and worker counts |
| [`mlp.py`](../src/paraflow/models/mlp.py) | Time-conditioned `ResidualMLP` with sinusoidal time embeddings and configurable Lipschitz `gain` |
| [`diffusers_models.py`](../src/paraflow/models/diffusers_models.py) | `DiffusersUNetAdapter`, `load_ddpm_unet`, `make_tiny_unet`, `DiffusersDiTAdapter` (learned-sigma `2*C` channel split), `load_dit`, and `TinyDiT` |
| [`sequential.py`](../src/paraflow/solvers/sequential.py) | Exact $T$-step sequential oracle (`sequential_sample`) and `SampleResult` |
| [`paradigms_sync.py`](../src/paraflow/solvers/paradigms_sync.py) | Shape-agnostic synchronous sliding-window ParaDiGMS baseline (`paradigms_sync_sample`) |
| [`paradigms_mp.py`](../src/paraflow/solvers/paradigms_mp.py) | Track B persistent `spawn` pool (`MPParaDiGMSPool`, `MPSampleResult`, `paradigms_mp_sample`) |

---

## 5. Verification & Experimental Results

### 5.1 Automated Unit Tests (`pytest -v tests/test_solvers.py`)
- **23 / 23 tests pass** on macOS CPU (`torch 2.9.0`, 8 cores):
  - `DiffusersSchedule` parity with official `DDPMScheduler.step` & `DDIMScheduler.step` (`< 1e-5`).
  - Exactness (`tol=0.0`) vs. sequential across `LinearDriftModel` (`< 1e-10` fp64), `ResidualMLP`, `UNet2DModel`, and `TinyDiT` (`< 1e-4` fp32).
  - Track B `spawn` multiprocessing: exactness (`tol=0.0`), schedule independence & out-of-order reassembly (`P in {1, 2}`, `chunk_size in {1, 2}`), dynamic vs. static parity with mixed `num_steps` across all 3 backbones, and clean worker exception propagation.

### 5.2 Base ParaDiGMS Validation (Pretrained CIFAR-10 & 2D Toy)
- **Pretrained `google/ddpm-cifar10-32` (Apple Silicon MPS):**
  - DDPM (`T=100`, `B=4`, `W=16`, `tol=0.1`): **25 passes vs. 100 sequential (4.00× pass reduction)**, `RMSE = 0.0035`.
  - DDIM (`T=50`, `B=4`, `W=8`, `tol=0.1`): **12 passes vs. 50 sequential (4.17× pass reduction)**, `RMSE = 0.0985`.
- **2D Swiss Roll (`ResidualMLP`, `T=50`, `W=8`, `tol=0.1`):**
  - **20 passes vs. 50 sequential (2.50× pass reduction)**, `RMSE = 0.00060`.

![CIFAR-10 DDPM-100: Top Sequential (100 passes) vs Bottom ParaDiGMS (25 passes)](assets/cifar_ddpm100_compare.png)

![2D Swiss Roll: Target vs Sequential vs ParaDiGMS](assets/swiss_roll_compare.png)

---

### 5.3 Track B Multiprocessing Benchmarks (macOS 8-Core CPU, UNet `32×32`, `P=4`, `N=16`, `W=8`, `tol=0.1`)

#### Scenario 1 — Artificial Slowdown on Worker 0 (`T=20`)
Simulates external contention / noisy neighbor slowing Worker 0 by `1×`, `2×`, or `4×`:

| Mode | Makespan (s) | Speedup vs. Static | Per-Worker Jobs | Load Imbalance |
|---|---:|---:|---|---:|
| Sync (1 proc, `B=16`, no slowdown) | 19.31 s | — | `[16]` | 1.00× |
| Static MP (`W0=1×`) | 14.21 s | 1.00× | `[4, 4, 4, 4]` | 1.00× |
| Dynamic Async MP (`W0=1×`) | **14.16 s** | 1.00× | `[4, 4, 4, 4]` | **1.00×** |
| Static MP (`W0=2×`) | 19.92 s | 1.00× | `[4, 4, 4, 4]` | 1.38× |
| Dynamic Async MP (`W0=2×`) | **15.15 s** | **1.31×** | `[2, 5, 5, 4]` | **1.04×** |
| Static MP (`W0=4×`) | 31.78 s | 1.00× | `[4, 4, 4, 4]` | 1.89× |
| Dynamic Async MP (`W0=4×`) | **14.86 s** | **2.14×** | `[1, 5, 5, 5]` | **1.00×** |

![Scenario 1: Artificial Slowdown Makespan and Worker Gantt Timelines](assets/scenario1_slowdown.png)

#### Scenario 2 — Mixed Inference Steps (`4 × T=30` + `12 × T=10`)
Simulates heterogeneous request workloads where 25% of trajectories require 3× more diffusion steps:

| Mode | Makespan (s) | Speedup vs. Static | Speedup vs. Sync | Load Imbalance | RMSE vs. Sync |
|---|---:|---:|---:|---:|---:|
| Sync (1 proc) | 14.50 s | — | 1.00× | 1.00× | 0.00000 |
| Static MP | 13.22 s | 1.00× | 1.10× | 1.66× | 0.00092 |
| Dynamic Async MP | **10.07 s** | **1.31×** | **1.44×** | **1.00×** | 0.00092 |

![Scenario 2: Mixed Inference Steps Makespan and Worker Gantt Timelines](assets/scenario2_mixed_steps.png)

#### Load Imbalance & Job Distribution Across Both Scenarios

![Load Imbalance Ratio and Per-Worker Job Distribution](assets/load_imbalance.png)

#### Mac MPS Pretrained CIFAR-10 Smoke Test (`google/ddpm-cifar10-32`, DDIM-50, `B=4`, `P=2`, `device=mps`)
- 2 spawned MPS workers loaded the checkpoint in `4.0 s`, completed `[2, 2]` trajectories (`imbalance = 1.03×`, `NFE = 299` vs. `304` sync), and visually matched Sequential and Sync ParaDiGMS.
- *Top row: Sequential, Middle row: Sync ParaDiGMS, Bottom row: Track B MP (`P=2` on MPS).*

![CIFAR-10 Sequential vs Sync ParaDiGMS vs Track B MP](assets/compare_seq_sync_mp.png)

---

## 6. Quickstart & Commands

```bash
# Install editable package
pip install -e . --no-build-isolation --no-deps

# Run all 23 unit & multiprocessing tests
pytest -v tests/test_solvers.py

# Run Track B benchmarks (Scenario 1: Slowdown + Scenario 2: Mixed Steps) & generate plots
python scripts/bench_mp.py --scenario both --model unet --device cpu --workers 4 --num-trajs 16 --W 8 --tol 0.1
python scripts/plot_bench_mp.py --input outputs/bench_mp/results.jsonl --out-dir outputs/bench_mp/plots

# Sample pretrained CIFAR-10 (Sequential vs. Sync ParaDiGMS vs. Track B MP)
python scripts/sample_checkpoint.py --checkpoint google/ddpm-cifar10-32 --steps 50 --ddim --batch-size 4 --W 8 --tol 0.1 --mp-workers 2

# Train & sample 2D Swiss Roll toy
python scripts/train_toy.py --dataset swiss_roll --train-steps 1000 --diffusion-steps 50 --W 8 --tol 0.1
```

---

## 7. Next Steps (Planned)

- **Track A — Single-Process Multi-Stream Async (1 CPU + 1 GPU):**
  - `paradigms_device.py`: GPU-resident window state (`a[b]`, `stride[b]`, `done[b]` via `gather`/`scatter` on padded buffers) to eliminate `.item()` CPU–GPU syncs, with non-blocking `torch.cuda.Event.query()` polling and optional `CUDAGraph` capture.
  - `paradigms_streams.py`: `S` independent CUDA streams sharing **one** copy of the model weights in VRAM for direct head-to-head comparison against Track B multiprocessing on a single CUDA GPU.
