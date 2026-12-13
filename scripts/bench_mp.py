"""Track B Multiprocessing Async ParaDiGMS benchmark runner.

Compares three execution modes on the same model:
  1. Sync (1 process, batched paradigms_sync_sample)
  2. Static MP (P spawned workers, fixed up-front slice per worker)
  3. Dynamic Async MP (P spawned workers, shared dynamic task queue)

Two clean scenarios:
  - Scenario 1 (--scenario slowdown):
      All trajectories use the same step count T, while Worker 0 experiences
      an artificial slowdown (e.g. 2x / 4x noisy neighbor / background contention).
  - Scenario 2 (--scenario mixed_steps):
      Trajectories have mixed inference step counts (e.g. T=10 vs. T=30).

Results (including per-job timestamps for Gantt plots) are written to JSONL.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from diffusers import DDIMScheduler, DDPMScheduler

from paraflow.dynamics import DiffusersSchedule
from paraflow.models import ResidualMLP, TinyDiT, load_ddpm_unet, make_tiny_unet
from paraflow.noise import sample_trajectory_inputs
from paraflow.solvers import (
    MPParaDiGMSPool,
    init_ddpm_unet,
    init_pickled_model,
    paradigms_sync_sample,
)


def _build_model_and_init(args: argparse.Namespace, device: torch.device, dtype: torch.dtype):
    """Return (sync_model, sync_schedule, state_shape, worker_init, init_kwargs)."""
    if args.model == "ddpm_cifar10":
        model, schedule, state_shape = load_ddpm_unet(
            repo_id=args.checkpoint,
            num_inference_steps=args.steps,
            use_ddim=args.ddim,
            eta=args.eta,
            device=device,
            dtype=dtype,
        )
        worker_init = init_ddpm_unet
        init_kwargs: dict[str, Any] = {
            "repo_id": args.checkpoint,
            "num_inference_steps": args.steps,
            "use_ddim": args.ddim,
            "eta": args.eta,
            "dtype": dtype,
        }
        return model, schedule, state_shape, worker_init, init_kwargs

    torch.manual_seed(0)
    sched_cls = DDIMScheduler if args.ddim else DDPMScheduler
    raw_sched = sched_cls(num_train_timesteps=1000, beta_start=1e-4, beta_end=2e-2)
    schedule = DiffusersSchedule(raw_sched, num_inference_steps=args.steps, eta=args.eta, device=device, dtype=dtype)

    if args.model == "unet":
        state_shape = (3, 32, 32)
        model = make_tiny_unet(img_size=32, in_channels=3, block_out_channels=(64, 128, 128), gain=0.1)
    elif args.model == "dit":
        state_shape = (3, 32, 32)
        model = TinyDiT(img_size=32, patch_size=4, in_channels=3, hidden_dim=192, depth=4, num_heads=6, gain=0.1)
    else:
        state_shape = (64,)
        model = ResidualMLP(state_dim=64, hidden_dim=512, depth=6, time_dim=64, gain=0.05)

    model.eval()
    model_cpu = model.to("cpu", dtype=dtype)
    sched_cpu = DiffusersSchedule(
        sched_cls.from_config(raw_sched.config),
        num_inference_steps=args.steps,
        eta=args.eta,
        device="cpu",
        dtype=dtype,
    )
    model_sync = model.to(device=device, dtype=dtype)
    return (
        model_sync,
        schedule,
        state_shape,
        init_pickled_model,
        {"model": model_cpu, "schedule": sched_cpu, "dtype": dtype},
    )


def _make_schedule_for_steps(base_sched: DiffusersSchedule, num_steps: int, device: torch.device, dtype: torch.dtype):
    sched_cls = type(base_sched.scheduler)
    sched_copy = sched_cls.from_config(base_sched.scheduler.config)
    return DiffusersSchedule(
        sched_copy,
        num_inference_steps=num_steps,
        eta=base_sched.eta,
        var_floor=base_sched.var_floor,
        device=device,
        dtype=dtype,
    )


def _run_sync_mixed(
    model,
    base_schedule: DiffusersSchedule,
    traj_ids: list[int],
    num_steps_list: list[int],
    state_shape: tuple[int, ...],
    base_seed: int,
    window_size: int,
    tol: float,
    device: torch.device,
    dtype: torch.dtype,
):
    """Run Sync (1 process) on mixed step counts by grouping trajectories by step count."""
    t0 = time.monotonic()
    out = torch.empty((len(traj_ids), *state_shape), dtype=dtype)
    total_passes = 0
    total_nfe = 0

    unique_steps = sorted(set(num_steps_list))
    for t_steps in unique_steps:
        positions = [i for i, s in enumerate(num_steps_list) if s == t_steps]
        sub_ids = [traj_ids[i] for i in positions]
        sched = _make_schedule_for_steps(base_schedule, t_steps, device, dtype)
        x0, Z = sample_trajectory_inputs(sub_ids, state_shape, sched, base_seed=base_seed, device=device, dtype=dtype)
        res = paradigms_sync_sample(model, sched, x0, Z, window_size=window_size, tol=tol)
        samples_cpu = res.samples.detach().cpu()
        for local_i, pos in enumerate(positions):
            out[pos] = samples_cpu[local_i]
        total_passes += res.passes
        total_nfe += res.nfe

    wall_ms = (time.monotonic() - t0) * 1000.0
    return out, total_passes, total_nfe, wall_ms


def _record(
    *,
    scenario: str,
    label: str,
    mode: str,
    args: argparse.Namespace,
    wall_ms: float,
    num_trajs: int,
    total_passes: int,
    total_nfe: int,
    per_worker_jobs: list[int],
    per_worker_time_ms: list[float],
    load_imbalance: float,
    peak_mem_mb: list[float],
    rmse_vs_ref: float,
    job_events: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "scenario": scenario,
        "label": label,
        "mode": mode,
        "model": args.model,
        "device": args.device,
        "num_workers": 1 if mode == "sync" else args.workers,
        "num_trajs": num_trajs,
        "window_size": args.W,
        "tol": args.tol,
        "chunk_size": args.chunk_size,
        "makespan_ms": round(wall_ms, 2),
        "throughput_trajs_per_s": round(num_trajs / max(wall_ms / 1000.0, 1e-9), 3),
        "total_passes": int(total_passes),
        "total_nfe": int(total_nfe),
        "per_worker_jobs": per_worker_jobs,
        "per_worker_time_ms": [round(x, 2) for x in per_worker_time_ms],
        "load_imbalance": round(load_imbalance, 3),
        "peak_device_mem_mb": [round(x, 2) for x in peak_mem_mb],
        "rmse_vs_ref": round(rmse_vs_ref, 6),
        "job_events": job_events,
    }
    if extra:
        rec.update(extra)
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Track B MP ParaDiGMS (Slowdown & Mixed Steps).")
    parser.add_argument("--scenario", type=str, choices=["slowdown", "mixed_steps", "both"], default="both")
    parser.add_argument("--model", type=str, choices=["ddpm_cifar10", "unet", "dit", "mlp"], default="unet")
    parser.add_argument("--checkpoint", type=str, default="google/ddpm-cifar10-32")
    parser.add_argument("--device", type=str, choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--num-trajs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=20, help="Uniform steps T for Scenario 1 (slowdown)")
    parser.add_argument("--steps-fast", type=int, default=10, help="Fast trajectory steps for Scenario 2")
    parser.add_argument("--steps-slow", type=int, default=30, help="Slow trajectory steps for Scenario 2")
    parser.add_argument("--slow-frac", type=float, default=0.25, help="Fraction of slow trajectories in Scenario 2")
    parser.add_argument(
        "--slowdown-factors",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 4.0],
        help="Slowdown multipliers applied to Worker 0 in Scenario 1",
    )
    parser.add_argument("--W", type=int, default=8)
    parser.add_argument("--tol", type=float, default=0.1)
    parser.add_argument("--chunk-size", type=int, default=1)
    parser.add_argument("--ddim", action="store_true", default=True)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-jsonl", type=str, default="outputs/bench_mp/results.jsonl")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float32
    traj_ids = list(range(args.num_trajs))

    print(
        f"=== Track B Benchmark | model={args.model} | device={args.device} | "
        f"P={args.workers} | N={args.num_trajs} | W={args.W} | tol={args.tol} ==="
    )
    model_sync, sched_sync, state_shape, worker_init, init_kwargs = _build_model_and_init(args, device, dtype)

    records: list[dict[str, Any]] = []

    mp_devices = [args.device] * args.workers
    with MPParaDiGMSPool(
        worker_init,
        init_kwargs=init_kwargs,
        devices=mp_devices,
        dtype=dtype,
    ) as pool:
        print(f"MP Pool ready ({args.workers} workers) in {pool.startup_time_ms:.1f} ms")

        # Warmup 1 trajectory so lazy kernels / JIT don't skew timing
        _ = pool.sample([0], state_shape, base_seed=args.seed, window_size=args.W, tol=args.tol, chunk_size=1)

        # ------------------------------------------------------------------
        # Scenario 1: Artificial Slowdown on Worker 0
        # ------------------------------------------------------------------
        if args.scenario in ("slowdown", "both"):
            print(f"\n--- Scenario 1: Artificial Slowdown (T={args.steps}, factors={args.slowdown_factors}) ---")
            x0, Z = sample_trajectory_inputs(
                traj_ids, state_shape, sched_sync, base_seed=args.seed, device=device, dtype=dtype
            )
            res_sync = paradigms_sync_sample(model_sync, sched_sync, x0, Z, window_size=args.W, tol=args.tol)
            ref_samples = res_sync.samples.detach().cpu()
            print(
                f"  Sync (1 proc, B={args.num_trajs}): {res_sync.wall_time_ms:7.1f} ms | "
                f"passes={res_sync.passes} | NFE={res_sync.nfe}"
            )
            records.append(
                _record(
                    scenario="slowdown",
                    label="Sync (1 proc)",
                    mode="sync",
                    args=args,
                    wall_ms=res_sync.wall_time_ms,
                    num_trajs=args.num_trajs,
                    total_passes=res_sync.passes,
                    total_nfe=res_sync.nfe,
                    per_worker_jobs=[args.num_trajs],
                    per_worker_time_ms=[res_sync.wall_time_ms],
                    load_imbalance=1.0,
                    peak_mem_mb=[0.0],
                    rmse_vs_ref=0.0,
                    job_events=[],
                    extra={"slowdown_factor": 1.0, "startup_time_ms": round(pool.startup_time_ms, 2)},
                )
            )

            for sf in args.slowdown_factors:
                mults = [sf] + [1.0] * (args.workers - 1)
                for sched_mode in ("static", "dynamic"):
                    res_mp = pool.sample(
                        traj_ids,
                        state_shape,
                        base_seed=args.seed,
                        window_size=args.W,
                        tol=args.tol,
                        chunk_size=args.chunk_size,
                        scheduling=sched_mode,
                        slowdown_multipliers=mults,
                    )
                    rmse = (res_mp.samples - ref_samples).pow(2).mean().sqrt().item()
                    print(
                        f"  {sched_mode.capitalize():7s} MP (W0={sf:.1f}x): {res_mp.wall_time_ms:7.1f} ms | "
                        f"jobs={res_mp.per_worker_jobs} | imbalance={res_mp.load_imbalance:.2f}x | "
                        f"RMSE vs sync={rmse:.5f}"
                    )
                    records.append(
                        _record(
                            scenario="slowdown",
                            label=f"{sched_mode.capitalize()} MP ({sf:.0f}x)",
                            mode=sched_mode,
                            args=args,
                            wall_ms=res_mp.wall_time_ms,
                            num_trajs=args.num_trajs,
                            total_passes=res_mp.passes,
                            total_nfe=res_mp.nfe,
                            per_worker_jobs=res_mp.per_worker_jobs,
                            per_worker_time_ms=res_mp.per_worker_time_ms,
                            load_imbalance=res_mp.load_imbalance,
                            peak_mem_mb=res_mp.peak_device_mem_mb,
                            rmse_vs_ref=rmse,
                            job_events=res_mp.job_events,
                            extra={"slowdown_factor": sf, "startup_time_ms": round(pool.startup_time_ms, 2)},
                        )
                    )

        # ------------------------------------------------------------------
        # Scenario 2: Mixed Inference Steps (e.g. T=10 vs. T=30)
        # ------------------------------------------------------------------
        if args.scenario in ("mixed_steps", "both"):
            n_slow = max(1, int(round(args.num_trajs * args.slow_frac)))
            n_fast = args.num_trajs - n_slow
            # Slow requests clustered at the start (realistic burst arrival -> exposes static imbalance)
            num_steps_list = [args.steps_slow] * n_slow + [args.steps_fast] * n_fast
            print(
                f"\n--- Scenario 2: Mixed Steps ({n_slow} x T={args.steps_slow} + "
                f"{n_fast} x T={args.steps_fast}) ---"
            )
            sync_out, sync_passes, sync_nfe, sync_ms = _run_sync_mixed(
                model_sync,
                sched_sync,
                traj_ids,
                num_steps_list,
                state_shape,
                args.seed,
                args.W,
                args.tol,
                device,
                dtype,
            )
            print(f"  Sync (1 proc)      : {sync_ms:7.1f} ms | passes={sync_passes} | NFE={sync_nfe}")
            records.append(
                _record(
                    scenario="mixed_steps",
                    label="Sync (1 proc)",
                    mode="sync",
                    args=args,
                    wall_ms=sync_ms,
                    num_trajs=args.num_trajs,
                    total_passes=sync_passes,
                    total_nfe=sync_nfe,
                    per_worker_jobs=[args.num_trajs],
                    per_worker_time_ms=[sync_ms],
                    load_imbalance=1.0,
                    peak_mem_mb=[0.0],
                    rmse_vs_ref=0.0,
                    job_events=[],
                    extra={
                        "steps_fast": args.steps_fast,
                        "steps_slow": args.steps_slow,
                        "n_slow": n_slow,
                        "n_fast": n_fast,
                    },
                )
            )

            for sched_mode in ("static", "dynamic"):
                res_mp = pool.sample(
                    traj_ids,
                    state_shape,
                    base_seed=args.seed,
                    window_size=args.W,
                    tol=args.tol,
                    chunk_size=args.chunk_size,
                    scheduling=sched_mode,
                    num_steps=num_steps_list,
                )
                rmse = (res_mp.samples - sync_out).pow(2).mean().sqrt().item()
                print(
                    f"  {sched_mode.capitalize():7s} MP         : {res_mp.wall_time_ms:7.1f} ms | "
                    f"jobs={res_mp.per_worker_jobs} | imbalance={res_mp.load_imbalance:.2f}x | "
                    f"RMSE vs sync={rmse:.5f}"
                )
                records.append(
                    _record(
                        scenario="mixed_steps",
                        label=f"{sched_mode.capitalize()} MP",
                        mode=sched_mode,
                        args=args,
                        wall_ms=res_mp.wall_time_ms,
                        num_trajs=args.num_trajs,
                        total_passes=res_mp.passes,
                        total_nfe=res_mp.nfe,
                        per_worker_jobs=res_mp.per_worker_jobs,
                        per_worker_time_ms=res_mp.per_worker_time_ms,
                        load_imbalance=res_mp.load_imbalance,
                        peak_mem_mb=res_mp.peak_device_mem_mb,
                        rmse_vs_ref=rmse,
                        job_events=res_mp.job_events,
                        extra={
                            "steps_fast": args.steps_fast,
                            "steps_slow": args.steps_slow,
                            "n_slow": n_slow,
                            "n_fast": n_fast,
                        },
                    )
                )

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if args.append else "w"
    with out_path.open(file_mode, encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"\nWrote {len(records)} benchmark records to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
