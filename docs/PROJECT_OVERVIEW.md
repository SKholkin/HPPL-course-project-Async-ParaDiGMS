# HPPL Course Project: Async ParaDiGMS (`paraflow`)

A modular, shape-agnostic PyTorch implementation of **ParaDiGMS** (Parallel Sampling of Diffusion Models via sliding-window Picard iteration) built on **HuggingFace `diffusers`**, extended with **Track B: Trajectory-Level Multiprocessing Asynchrony** (`MPParaDiGMSPool` with dynamic task queues vs. static partitioning).

The codebase supports **2D toy datasets (`ResidualMLP`)**, **pretrained image diffusion checkpoints (`UNet2DModel`)**, and **latent diffusion transformers (`DiT`)** under one unified solver interface.

---

## 1. Background

Diffusion models generate data by reversing a gradual noising process over $T$ discrete timesteps (typically $T = 50\text{--}1000$ for DDIM/DDPM). Standard samplers evaluate the neural network $f_\theta(x_k, t_k)$ **strictly sequentially**, making inference latency proportional to $T$ even when modern hardware has spare parallel compute capacity.

**ParaDiGMS** (*Parallel Sampling of Diffusion Models*, Shih et al., NeurIPS 2023) breaks this sequential bottleneck along the **time axis** by applying **sliding-window Picard iteration**: instead of evaluating one timestep at a time, it speculatively evaluates a window of $W$ future timesteps in parallel, integrates their drifts with a prefix sum, accepts all leading timesteps whose Picard update error is below a tolerance `tol`, and slides the window forward. On smooth regions of the trajectory, this reduces the number of sequential model passes by $2.5\times\text{--}4\times+$ while closely reproducing the sequential output.

---

## 2. Problem Statement

While standard synchronous ParaDiGMS parallelizes across timesteps *within* a window, it remains **synchronous across trajectories and workers**, creating three practical bottlenecks in multi-trajectory / serving workloads:

1. **Shared Batch Stride (Straggler Lock-In):** In batched synchronous ParaDiGMS, all $B$ trajectories in a batch share a single window start $a$ and advance by $\min_b s_b$. A single slow or hard trajectory forces every faster trajectory in the batch to stall and waste redundant forward passes.
2. **Static Partitioning Imbalance:** Naively splitting $N$ trajectories into fixed slices across $P$ workers (Static MP) fails whenever workloads are non-uniform — either due to **external contention / noisy neighbors** slowing down one worker/device, or **heterogeneous requests** (e.g., mixed inference step counts such as $T=10$ vs. $T=30$). Fast workers finish early and sit idle while waiting for the slowest worker.
3. **Host $\leftrightarrow$ Device Synchronization:** Calling `.item()` on the convergence check every Picard iteration blocks the host CPU thread on the GPU, preventing a single CPU thread from servicing independent streams asynchronously (addressed in Track A) and motivating process-level concurrency (Track B) as a clean, orthogonal baseline.

---

## 3. Motivation

This project investigates **trajectory-level asynchrony** for ParaDiGMS — keeping exact synchronous Picard iteration *inside* each trajectory's time window while decoupling execution *across* trajectories with zero inter-trajectory communication:

- **Eliminate idle tails without altering sampling math:** By placing trajectories in a shared dynamic work queue and seeding per-trajectory noise deterministically from `traj_id`, workers pull jobs greedily as soon as they become free. Fast workers automatically absorb remaining trajectories around slow workers or heavy `T=30` requests, achieving near-ideal load balance (`1.00×`) while preserving exact numerical reproducibility.
- **Zero-IPC noise design:** Sending pre-sampled `[B, T, C, H, W]` noise tensors across process boundaries would bottleneck IPC. Regenerating `(x0, Z)` locally from `traj_id` reduces queue payloads to tiny integer lists.
- **Two clean, orthogonal tracks for HPC analysis:**
  - **Track B (Multiprocessing Async — implemented here):** Persistent `spawn` worker pool with dynamic vs. static scheduling. Works directly on top of `paradigms_sync.py`, delivers immediate multi-core CPU and multi-GPU speedups, and cleanly isolates the value of dynamic load balancing.
  - **Track A (Single-Process Multi-Stream Async — planned next):** Eliminates `.item()` via GPU-resident window state + CUDA streams sharing **one** copy of model weights in VRAM, directly addressing the $P\times$ VRAM and single-GPU serialization tradeoffs observed in Track B.

---

## 4. Mathematical Formulation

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

## 5. Repository Structure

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

## 6. Track B Architecture: Static MP vs. Dynamic Async MP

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

## 7. Core Components Summary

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

## 8. Verification & Experimental Results

### 8.1 Automated Unit Tests (`pytest -v tests/test_solvers.py`)
- **23 / 23 tests pass** on macOS CPU (`torch 2.9.0`, 8 cores):
  - `DiffusersSchedule` parity with official `DDPMScheduler.step` & `DDIMScheduler.step` (`< 1e-5`).
  - Exactness (`tol=0.0`) vs. sequential across `LinearDriftModel` (`< 1e-10` fp64), `ResidualMLP`, `UNet2DModel`, and `TinyDiT` (`< 1e-4` fp32).
  - Track B `spawn` multiprocessing: exactness (`tol=0.0`), schedule independence & out-of-order reassembly (`P in {1, 2}`, `chunk_size in {1, 2}`), dynamic vs. static parity with mixed `num_steps` across all 3 backbones, and clean worker exception propagation.

### 8.2 Base ParaDiGMS Validation (Pretrained CIFAR-10 & 2D Toy)
- **Pretrained `google/ddpm-cifar10-32` (Apple Silicon MPS):**
  - DDPM (`T=100`, `B=4`, `W=16`, `tol=0.1`): **25 passes vs. 100 sequential (4.00× pass reduction)**, `RMSE = 0.0035`.
  - DDIM (`T=50`, `B=4`, `W=8`, `tol=0.1`): **12 passes vs. 50 sequential (4.17× pass reduction)**, `RMSE = 0.0985`.
- **2D Swiss Roll (`ResidualMLP`, `T=50`, `W=8`, `tol=0.1`):**
  - **20 passes vs. 50 sequential (2.50× pass reduction)**, `RMSE = 0.00060`.

![CIFAR-10 DDPM-100: Top Sequential (100 passes) vs Bottom ParaDiGMS (25 passes)](assets/cifar_ddpm100_compare.png)

![2D Swiss Roll: Target vs Sequential vs ParaDiGMS](assets/swiss_roll_compare.png)

---

### 8.3 Track B Multiprocessing Benchmarks (macOS 8-Core CPU, UNet `32×32`, `P=4`, `N=16`, `W=8`, `tol=0.1`)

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

## 9. Conclusions

1. **Exact, Modular Base Across Model Families:** Precomputing `diffusers` `DDPMScheduler` / `DDIMScheduler` coefficients into device tensors lets `paraflow` run exact ParaDiGMS across 2D `ResidualMLP`, pretrained `UNet2DModel` (`google/ddpm-cifar10-32`), and `DiT` with `2.5×–4.2×` fewer model passes than sequential sampling and `< 1e-5` scheduler parity.
2. **Dynamic Async MP Eliminates Straggler & Heterogeneous Bottlenecks:**
   - Under a `4×` artificial slowdown on one worker (Scenario 1), **Dynamic Async MP achieves a 2.14× speedup over Static MP** (`14.86 s` vs. `31.78 s`) and even beats un-slowed single-process Sync (`19.31 s`), automatically shifting work to `[1, 5, 5, 5]` trajectories with **1.00× load imbalance** (down from `1.89×`).
   - On mixed inference-step workloads (`4 × T=30` + `12 × T=10`, Scenario 2), **Dynamic Async MP runs 1.31× faster than Static MP and 1.44× faster than Sync** (`10.07 s` vs. `13.22 s` and `14.50 s`), reducing load imbalance from `1.66×` to **1.00×** while maintaining `RMSE = 0.00092`.
3. **Zero-IPC Noise & Persistent Pool Engineering:** Deterministic per-`traj_id` seeding avoids transferring large noise tensors across processes, and a persistent `spawn` pool with a readiness barrier + NumPy/BytesIO IPC eliminates macOS shared-memory failures and separates startup cost from steady-state makespan.
4. **Honest Single-GPU Tradeoff (Motivating Track A):** On a single Apple Silicon MPS GPU running a heavy UNet (`google/ddpm-cifar10-32`), 2 separate processes duplicate model memory ($P\times$) and contend on the same GPU. Thus **Track B (Multiprocessing Async)** is the right solution for **multi-core CPU and multi-GPU** scaling, while **Track A (Single-Process Multi-Stream Async)** is the natural next step for sharing **one** copy of model weights on a single CUDA GPU.

---

## 10. Quickstart & Commands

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

## 11. Next Steps (Planned)

- **Track A — Single-Process Multi-Stream Async (1 CPU + 1 GPU):**
  - `paradigms_device.py`: GPU-resident window state (`a[b]`, `stride[b]`, `done[b]` via `gather`/`scatter` on padded buffers) to eliminate `.item()` CPU–GPU syncs, with non-blocking `torch.cuda.Event.query()` polling and optional `CUDAGraph` capture.
  - `paradigms_streams.py`: `S` independent CUDA streams sharing **one** copy of the model weights in VRAM for direct head-to-head comparison against Track B multiprocessing on a single CUDA GPU.

---

## Appendix

### Appendix A — Implementation Details

#### A.1 Vectorized `DiffusersSchedule` & Shape-Agnostic Solvers
- **Why precompute schedule tables?** Calling `diffusers.DDPMScheduler.step()` inside a Picard loop runs Python control flow and `.item()` calls on every step. [`DiffusersSchedule`](../src/paraflow/dynamics.py) extracts `alphas_cumprod`, posterior/DDIM coefficients, `noise_std`, and error-normalization `variance` once at initialization into 1D tensors on the target device, enabling vectorized drift computation `drift(x, step_idx, model_out)` over the entire `[B, p, D]` window in one tensor expression.
- **Shape-agnostic flattening:** Both [`sequential_sample`](../src/paraflow/solvers/sequential.py) and [`paradigms_sync_sample`](../src/paraflow/solvers/paradigms_sync.py) flatten state tensors to `[B, T + 1, flat_dim]` internally and reshape to `[N, *state_shape]` **only** around the `model(x, t)` call. As a result, 2D toys `(2,)`, vector benchmarks `(64,)`, CIFAR-10 images `(3, 32, 32)`, and DiT latents `(4, 32, 32)` share the exact same solver code with zero branching.

#### A.2 Deterministic Seeded Noise & Zero-IPC Design
- In [`sample_trajectory_inputs`](../src/paraflow/noise.py), each trajectory `tid` instantiates its own CPU `torch.Generator` seeded with `base_seed * 1_000_003 + tid` and draws `(x0_i, eps_i * noise_std)`.
- In [`MPParaDiGMSPool`](../src/paraflow/solvers/paradigms_mp.py), the main process never sends `x0` or `Z` over IPC queues — it sends only a lightweight dictionary containing `traj_ids: list[int]` (~100 bytes). Each worker regenerates the exact same `(x0, Z)` locally, guaranteeing bit-identical noise regardless of worker count `P`, chunk size, or dynamic completion order.

#### A.3 `spawn` Safety, IPC Serialization & Thread Budgeting
- **`spawn` vs. `fork`:** Using `multiprocessing.get_context("spawn")` avoids CUDA/MPS driver deadlocks caused by forking after GPU/Metal context initialization.
- **Avoiding `torch_shm_manager` failures:** Standard `torch.multiprocessing` shares CPU tensors via POSIX shared-memory files (`_share_filename_cpu_`), which can fail under sandboxed macOS environments (`RuntimeError: No such file or directory`) or exhaust file descriptors on long cluster runs. Instead, [`paradigms_mp.py`](../src/paraflow/solvers/paradigms_mp.py) uses standard `multiprocessing`, serializes `init_kwargs` once into `bytes` via `torch.save(..., io.BytesIO())`, and returns completed trajectory arrays as plain NumPy arrays (`samples.cpu().numpy()`).
- **CPU thread budgeting:** On multi-core CPUs (e.g., 8-core Apple Silicon), spawning `P` processes with default PyTorch threads (`8` each = `8P` threads) causes severe OpenMP contention. Workers on `cpu` automatically set `torch.set_num_threads(max(1, os.cpu_count() // cpu_workers))` and `torch.set_num_interop_threads(1)`.
- **Readiness barrier & exception safety:** Every worker reports `("ready", worker_id)` after model initialization, and wraps both initialization and job execution in `try/except` blocks that send `("error", worker_id, traceback.format_exc())` to `_result_queue`, ensuring the main process always fails fast and terminates lingering workers cleanly instead of deadlocking.

#### A.4 Queue Control Protocol, Mixed-Step Caching & Gantt Timing
- **Three-queue protocol:**
  - `_static_queues[wid]` carries control commands (`"run_dynamic"`, `"shutdown"`) and, in static mode, pre-assigned `("job", payload)` tuples.
  - `_dynamic_queue` is shared by all workers in dynamic mode: the main process enqueues all `num_jobs` payloads followed by `P` `("round_done",)` sentinels, then sends `("run_dynamic",)` to every worker's control queue. Each worker drains `_dynamic_queue` until it consumes one `"round_done"` sentinel.
  - `_result_queue` collects `("ok", wid, job_ids, samples_np, passes, nfe, elapsed_ms, start_ms, end_ms, actual_steps, peak_mem)` messages and reassembles them into `out_samples[id_to_pos[tid]]`.
- **Per-step schedule cache:** `_get_schedule_for_steps(...)` caches `DiffusersSchedule` / `EulerMaruyamaSchedule` instances by `num_steps` inside each worker (`schedule_cache[T]`), so mixed-step jobs (`T=10` and `T=30`) incur zero repeated schedule setup.
- **Cross-process Gantt timestamps:** `round_t0`, `start_s`, and `end_s` use `time.monotonic()` (a system-wide monotonic clock on macOS/Linux), allowing exact timeline alignment across all `P` worker processes.

---

### Appendix B — Benchmarking Scenarios & Methodology

#### B.1 Three-Mode Comparison Ladder
All benchmarks in [`scripts/bench_mp.py`](../scripts/bench_mp.py) compare three execution modes on the same model, window size `W`, tolerance `tol`, and seeded `traj_ids`:
1. **Sync (1 process):** Runs [`paradigms_sync_sample`](../src/paraflow/solvers/paradigms_sync.py) in a single process with batched trajectories (shared minimum stride per batch).
2. **Static MP (`P` processes, `scheduling="static"`):** Pre-partitions the `N` trajectories contiguously across `P` workers (`divmod(N, P)`). Each worker processes only its assigned slice; fast workers sit idle once their slice finishes.
3. **Dynamic Async MP (`P` processes, `scheduling="dynamic"`):** Places all `N` trajectories (at `chunk_size=1`) in a single shared queue. Workers pull the next trajectory immediately upon finishing, eliminating idle tails and cross-trajectory stride locks.

#### B.2 Scenario 1 — Artificial Slowdown (`--scenario slowdown`)
- **Purpose:** Tests resilience to external contention, thermal throttling, or a "noisy neighbor" process slowing down one worker/device while all trajectories have identical step counts (`T=20`).
- **Mechanism:** Applies `slowdown_multipliers = [sf, 1.0, ..., 1.0]` for `sf in {1.0, 2.0, 4.0}`. After Worker 0 completes a trajectory in `compute_s` seconds, it sleeps `(sf - 1.0) * compute_s`, reproducibly emulating a `2×` or `4×` slower worker without stealing CPU cycles from Workers `1..P-1`.
- **Expected & Observed Behavior:**
  - In **Static MP**, makespan scales directly with Worker 0's slowdown (`14.21 s → 19.92 s → 31.78 s`) because Worker 0 must finish all 4 assigned trajectories while Workers 1–3 sit idle.
  - In **Dynamic Async MP**, Workers 1–3 absorb the extra trajectories (`jobs = [1, 5, 5, 5]` at `4×`), keeping makespan nearly flat (`14.16 s → 15.15 s → 14.86 s`) and load imbalance at `1.00×`.

#### B.3 Scenario 2 — Mixed Inference Steps (`--scenario mixed_steps`)
- **Purpose:** Models realistic diffusion serving workloads where different requests specify different quality/latency budgets (`T=10` fast drafts vs. `T=30` high-quality samples) on the same model.
- **Mechanism:** Constructs `num_steps_list = [30] * n_slow + [10] * n_fast` (default `slow_frac = 0.25`, i.e., 4 heavy + 12 fast trajectories arriving as a burst).
  - **Sync** groups trajectories by step count and runs each group as a single-process batch.
  - **Static MP** assigns the first contiguous slice (`4 × T=30`) to Worker 0 and `4 × T=10` each to Workers 1–3, creating severe tail imbalance (`1.66×`).
  - **Dynamic Async MP** immediately distributes one `T=30` trajectory to each worker, followed by three `T=10` trajectories each, achieving `1.00×` load imbalance and `1.31×` / `1.44×` wall-clock speedup over Static MP and Sync.

#### B.4 Timing Protocol, Metrics & JSONL Schema
- **Warmup & steady-state timing:** Before timing begins, `MPParaDiGMSPool` completes its readiness barrier and runs a 1-trajectory warmup pass so process spawn, checkpoint loading, and lazy kernel initialization do not distort makespan. Startup latency (`startup_time_ms`) is logged separately.
- **Logged fields (`outputs/bench_mp/results.jsonl`):**
  - `makespan_ms`: Total wall-clock time from job dispatch to final result reassembly.
  - `throughput_trajs_per_s`: `num_trajs / (makespan_ms / 1000.0)`.
  - `load_imbalance`: `max(per_worker_time_ms) / mean(per_worker_time_ms)` (`1.00×` = perfectly balanced).
  - `per_worker_jobs` & `per_worker_time_ms`: Exact job counts and active compute times per worker.
  - `total_passes` & `total_nfe`: Aggregate Picard passes and neural function evaluations.
  - `peak_device_mem_mb`: Peak allocated GPU/MPS memory per worker (`torch.cuda.max_memory_allocated` on CUDA, `torch.mps.current_allocated_memory` on MPS).
  - `rmse_vs_ref`: Root-mean-square difference vs. the Sync reference samples.
  - `job_events`: List of `{worker_id, traj_ids, num_steps, start_ms, end_ms, elapsed_ms, passes}` consumed by [`scripts/plot_bench_mp.py`](../scripts/plot_bench_mp.py) to render the Gantt timelines.
