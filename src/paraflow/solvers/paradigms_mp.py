"""Track B: Multiprocessing Async ParaDiGMS (persistent spawn pool + dynamic/static queues).

Runs ``P`` persistent worker processes directly on top of ``paradigms_sync_sample`` with:
  - Zero noise-tensor IPC: only ``traj_id`` integers cross process boundaries; each worker
    regenerates deterministic ``(x0, Z)`` locally via ``sample_trajectory_inputs``.
  - ``spawn`` start method for full CUDA / MPS / macOS safety.
  - Persistent pool with readiness barrier so spawn & checkpoint-load time never pollute
    sampling makespan measurements.
  - Both ``scheduling="dynamic"`` (shared task queue, no straggler waiting) and
    ``scheduling="static"`` (fixed per-worker slices for ablation).
  - Optional per-trajectory ``num_steps`` (cached ``schedules[T]`` per worker) for
    mixed-step inference workloads.
"""

from __future__ import annotations

import copy
import io
import multiprocessing as mp
import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn

from paraflow.dynamics import DiffusersSchedule, EulerMaruyamaSchedule, Schedule
from paraflow.models.diffusers_models import load_ddpm_unet, load_dit
from paraflow.noise import sample_trajectory_inputs
from paraflow.solvers.paradigms_sync import paradigms_sync_sample
from paraflow.solvers.sequential import SampleResult


@dataclass
class MPSampleResult(SampleResult):
    """Output container returned by ``MPParaDiGMSPool.sample`` / ``paradigms_mp_sample``."""

    per_worker_jobs: list[int] = field(default_factory=list)
    per_worker_time_ms: list[float] = field(default_factory=list)
    per_worker_passes: list[int] = field(default_factory=list)
    peak_device_mem_mb: list[float] = field(default_factory=list)
    scheduling: str = "dynamic"
    job_events: list[dict[str, Any]] = field(default_factory=list)
    load_imbalance: float = 1.0


# ---------------------------------------------------------------------------
# Built-in picklable worker initializers
# ---------------------------------------------------------------------------


def init_pickled_model(
    device: torch.device,
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    schedule: Schedule,
    dtype: torch.dtype = torch.float32,
) -> tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], Schedule]:
    """Move a pickled CPU model and schedule onto the worker's device."""
    if isinstance(model, nn.Module):
        model = model.to(device=device, dtype=dtype)
        model.eval()
    sched = copy.deepcopy(schedule).to(device=device, dtype=dtype)
    return model, sched


def init_ddpm_unet(
    device: torch.device,
    repo_id: str = "google/ddpm-cifar10-32",
    num_inference_steps: int = 100,
    use_ddim: bool = False,
    eta: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], Schedule]:
    """Load a pretrained HuggingFace diffusers UNet + schedule inside a worker."""
    model, schedule, _ = load_ddpm_unet(
        repo_id=repo_id,
        num_inference_steps=num_inference_steps,
        use_ddim=use_ddim,
        eta=eta,
        device=device,
        dtype=dtype,
    )
    return model, schedule


def init_dit(
    device: torch.device,
    repo_id: str = "facebook/DiT-XL-2-256",
    class_label: int = 207,
    num_inference_steps: int = 50,
    use_ddim: bool = True,
    eta: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], Schedule]:
    """Load a pretrained HuggingFace diffusers DiT + schedule inside a worker."""
    model, schedule, _vae, _state_shape = load_dit(
        repo_id=repo_id,
        class_label=class_label,
        num_inference_steps=num_inference_steps,
        use_ddim=use_ddim,
        eta=eta,
        device=device,
        dtype=dtype,
    )
    return model, schedule


# ---------------------------------------------------------------------------
# Worker internals
# ---------------------------------------------------------------------------


def _get_peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    if device.type == "mps":
        fn = getattr(torch.mps, "current_allocated_memory", None)
        if callable(fn):
            return float(fn()) / (1024.0 * 1024.0)
    return 0.0


def _get_schedule_for_steps(
    base_schedule: Schedule,
    schedule_cache: dict[int, Schedule],
    num_steps: int | None,
    device: torch.device,
    dtype: torch.dtype,
) -> Schedule:
    if num_steps is None or num_steps == base_schedule.num_steps:
        return base_schedule
    if num_steps in schedule_cache:
        return schedule_cache[num_steps]

    if isinstance(base_schedule, DiffusersSchedule):
        sched_cls = type(base_schedule.scheduler)
        sched_copy = sched_cls.from_config(base_schedule.scheduler.config)
        new_sched: Schedule = DiffusersSchedule(
            sched_copy,
            num_inference_steps=num_steps,
            eta=base_schedule.eta,
            var_floor=base_schedule.var_floor,
            device=device,
            dtype=dtype,
        )
    elif isinstance(base_schedule, EulerMaruyamaSchedule):
        new_sched = EulerMaruyamaSchedule(
            num_steps=num_steps,
            dt=base_schedule.dt,
            sigma=base_schedule.sigma,
            var_floor=base_schedule.var_floor,
            device=device,
            dtype=dtype,
        )
    else:
        raise TypeError(f"Cannot dynamically adjust num_steps for schedule type {type(base_schedule)}")

    schedule_cache[num_steps] = new_sched
    return new_sched


def _mp_worker_main(
    worker_id: int,
    device_str: str,
    dtype_str: str,
    threads_per_worker: int | None,
    worker_init: Callable[..., tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], Schedule]],
    init_kwargs_blob: bytes,
    dynamic_queue: Any,
    static_queue: Any,
    result_queue: Any,
) -> None:
    """Persistent worker loop spawned by ``MPParaDiGMSPool``."""
    try:
        dtype = getattr(torch, dtype_str)
        device = torch.device(device_str)
        if device.type == "cpu" and threads_per_worker is not None:
            torch.set_num_threads(max(1, int(threads_per_worker)))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        elif device.type == "cuda":
            torch.cuda.set_device(device)

        init_kwargs = torch.load(io.BytesIO(init_kwargs_blob), map_location="cpu", weights_only=False)
        model, base_schedule = worker_init(device=device, **init_kwargs)
        schedule_cache: dict[int, Schedule] = {base_schedule.num_steps: base_schedule}
        result_queue.put(("ready", worker_id))
    except Exception:
        result_queue.put(("error", worker_id, traceback.format_exc()))
        return

    while True:
        try:
            # Main process sends either a control command on static_queue:
            #   ("shutdown",)
            #   ("run_dynamic",) -> drain dynamic_queue until ("round_done",)
            #   ("job", payload) -> execute one static job
            cmd = static_queue.get()
            tag = cmd[0]
            if tag == "shutdown":
                break
            elif tag == "run_dynamic":
                while True:
                    item = dynamic_queue.get()
                    if item[0] == "round_done":
                        break
                    _execute_job(
                        worker_id=worker_id,
                        device=device,
                        dtype=dtype,
                        model=model,
                        base_schedule=base_schedule,
                        schedule_cache=schedule_cache,
                        payload=item[1],
                        result_queue=result_queue,
                    )
            elif tag == "job":
                _execute_job(
                    worker_id=worker_id,
                    device=device,
                    dtype=dtype,
                    model=model,
                    base_schedule=base_schedule,
                    schedule_cache=schedule_cache,
                    payload=cmd[1],
                    result_queue=result_queue,
                )
            else:
                raise ValueError(f"Unknown worker command: {tag!r}")
        except Exception:
            result_queue.put(("error", worker_id, traceback.format_exc()))
            return


def _execute_job(
    *,
    worker_id: int,
    device: torch.device,
    dtype: torch.dtype,
    model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    base_schedule: Schedule,
    schedule_cache: dict[int, Schedule],
    payload: dict[str, Any],
    result_queue: Any,
) -> None:
    traj_ids: list[int] = payload["traj_ids"]
    state_shape: tuple[int, ...] = payload["state_shape"]
    base_seed: int = payload["base_seed"]
    window_size: int = payload["window_size"]
    tol: float = payload["tol"]
    num_steps: int | None = payload["num_steps"]
    slowdown_multipliers: list[float] | None = payload.get("slowdown_multipliers")
    slowdown_mult = float(slowdown_multipliers[worker_id]) if slowdown_multipliers is not None else 1.0
    round_t0: float = float(payload["round_t0"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    sched = _get_schedule_for_steps(base_schedule, schedule_cache, num_steps, device, dtype)
    start_s = time.monotonic()
    x0, Z = sample_trajectory_inputs(
        traj_ids,
        state_shape,
        sched,
        base_seed=base_seed,
        device=device,
        dtype=dtype,
    )
    res = paradigms_sync_sample(
        model,
        sched,
        x0,
        Z,
        window_size=window_size,
        tol=tol,
    )
    if slowdown_mult > 1.0:
        compute_s = time.monotonic() - start_s
        time.sleep((slowdown_mult - 1.0) * compute_s)
    end_s = time.monotonic()

    samples_np = res.samples.detach().to(device="cpu").numpy()
    peak_mem_mb = _get_peak_mem_mb(device)
    result_queue.put(
        (
            "ok",
            worker_id,
            traj_ids,
            samples_np,
            res.passes,
            res.nfe,
            (end_s - start_s) * 1000.0,
            (start_s - round_t0) * 1000.0,
            (end_s - round_t0) * 1000.0,
            sched.num_steps,
            peak_mem_mb,
        )
    )


# ---------------------------------------------------------------------------
# Persistent Pool & Convenience Wrapper
# ---------------------------------------------------------------------------


def _build_jobs(
    traj_ids: Sequence[int],
    num_steps: int | Sequence[int] | None,
    chunk_size: int,
) -> list[tuple[list[int], int | None]]:
    """Group trajectory IDs into chunks without mixing different ``num_steps`` in one chunk."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if num_steps is None or isinstance(num_steps, int):
        ids = [int(t) for t in traj_ids]
        return [(ids[i : i + chunk_size], num_steps) for i in range(0, len(ids), chunk_size)]

    if len(num_steps) != len(traj_ids):
        raise ValueError(
            f"len(num_steps) ({len(num_steps)}) must match len(traj_ids) ({len(traj_ids)})"
        )

    jobs: list[tuple[list[int], int | None]] = []
    cur_ids: list[int] = []
    cur_t: int | None = None
    for tid, t_steps in zip(traj_ids, num_steps):
        t_int = int(t_steps)
        if cur_ids and (t_int != cur_t or len(cur_ids) >= chunk_size):
            jobs.append((cur_ids, cur_t))
            cur_ids = []
        cur_ids.append(int(tid))
        cur_t = t_int
    if cur_ids:
        jobs.append((cur_ids, cur_t))
    return jobs


class MPParaDiGMSPool:
    """Persistent ``spawn`` multiprocessing pool for Track B async ParaDiGMS."""

    def __init__(
        self,
        worker_init: Callable[..., tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], Schedule]],
        *,
        init_kwargs: dict[str, Any] | None = None,
        devices: Sequence[str] = ("cpu", "cpu"),
        dtype: torch.dtype = torch.float32,
        threads_per_worker: int | None = None,
    ) -> None:
        if len(devices) < 1:
            raise ValueError("devices must contain at least one device string")

        self.devices = list(devices)
        self.num_workers = len(self.devices)
        self.dtype = dtype
        self._ctx = mp.get_context("spawn")
        self._dynamic_queue = self._ctx.Queue()
        self._static_queues = [self._ctx.Queue() for _ in range(self.num_workers)]
        self._result_queue = self._ctx.Queue()
        self._closed = False

        if threads_per_worker is None:
            cpu_workers = sum(1 for d in self.devices if torch.device(d).type == "cpu")
            if cpu_workers > 0:
                threads_per_worker = max(1, (os.cpu_count() or 1) // cpu_workers)

        kwargs = dict(init_kwargs or {})
        buf = io.BytesIO()
        torch.save(kwargs, buf)
        init_kwargs_blob = buf.getvalue()
        dtype_str = str(dtype).replace("torch.", "")

        self._startup_t0 = time.monotonic()
        self._procs: list[Any] = []
        for wid, dev_str in enumerate(self.devices):
            proc = self._ctx.Process(
                target=_mp_worker_main,
                args=(
                    wid,
                    dev_str,
                    dtype_str,
                    threads_per_worker,
                    worker_init,
                    init_kwargs_blob,
                    self._dynamic_queue,
                    self._static_queues[wid],
                    self._result_queue,
                ),
            )
            proc.start()
            self._procs.append(proc)

        # Readiness barrier: wait for all workers to finish init
        ready_count = 0
        try:
            while ready_count < self.num_workers:
                msg = self._result_queue.get()
                if msg[0] == "ready":
                    ready_count += 1
                elif msg[0] == "error":
                    raise RuntimeError(f"Worker {msg[1]} failed during init:\n{msg[2]}")
        except Exception:
            self.close(force=True)
            raise

        self.startup_time_ms = (time.monotonic() - self._startup_t0) * 1000.0

    def __enter__(self) -> "MPParaDiGMSPool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if not force:
            for q in self._static_queues:
                try:
                    q.put(("shutdown",))
                except Exception:
                    pass
            for proc in self._procs:
                proc.join(timeout=10.0)
        for proc in self._procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)

    def sample(
        self,
        traj_ids: Sequence[int],
        state_shape: tuple[int, ...],
        *,
        base_seed: int = 0,
        window_size: int = 16,
        tol: float = 0.1,
        chunk_size: int = 1,
        scheduling: Literal["dynamic", "static"] = "dynamic",
        num_steps: int | Sequence[int] | None = None,
        slowdown_multipliers: Sequence[float] | None = None,
    ) -> MPSampleResult:
        """Sample ``traj_ids`` across the worker pool and return results in input order."""
        if self._closed:
            raise RuntimeError("MPParaDiGMSPool is closed")
        if scheduling not in ("dynamic", "static"):
            raise ValueError(f"scheduling must be 'dynamic' or 'static', got {scheduling!r}")
        if slowdown_multipliers is not None and len(slowdown_multipliers) != self.num_workers:
            raise ValueError(
                f"len(slowdown_multipliers) ({len(slowdown_multipliers)}) must match "
                f"num_workers ({self.num_workers})"
            )

        ids_list = [int(t) for t in traj_ids]
        if len(ids_list) == 0:
            raise ValueError("traj_ids must be non-empty")

        jobs = _build_jobs(ids_list, num_steps, chunk_size)
        num_jobs = len(jobs)
        id_to_pos = {tid: idx for idx, tid in enumerate(ids_list)}
        slowdown_list = [float(m) for m in slowdown_multipliers] if slowdown_multipliers is not None else None

        round_t0 = time.monotonic()

        def _make_payload(job_ids: list[int], job_steps: int | None) -> dict[str, Any]:
            return {
                "traj_ids": job_ids,
                "state_shape": tuple(state_shape),
                "base_seed": int(base_seed),
                "window_size": int(window_size),
                "tol": float(tol),
                "num_steps": job_steps,
                "slowdown_multipliers": slowdown_list,
                "round_t0": round_t0,
            }

        if scheduling == "dynamic":
            for job_ids, job_steps in jobs:
                self._dynamic_queue.put(("job", _make_payload(job_ids, job_steps)))
            for _ in range(self.num_workers):
                self._dynamic_queue.put(("round_done",))
            for q in self._static_queues:
                q.put(("run_dynamic",))
        else:
            # Contiguous static partitioning across workers
            base_n, rem = divmod(num_jobs, self.num_workers)
            cursor = 0
            for wid in range(self.num_workers):
                count = base_n + (1 if wid < rem else 0)
                for job_ids, job_steps in jobs[cursor : cursor + count]:
                    self._static_queues[wid].put(("job", _make_payload(job_ids, job_steps)))
                cursor += count

        out_samples = torch.empty((len(ids_list), *state_shape), dtype=self.dtype)
        per_worker_jobs = [0] * self.num_workers
        per_worker_time_ms = [0.0] * self.num_workers
        per_worker_passes = [0] * self.num_workers
        peak_device_mem_mb = [0.0] * self.num_workers
        job_events: list[dict[str, Any]] = []
        total_passes = 0
        total_nfe = 0

        received = 0
        while received < num_jobs:
            msg = self._result_queue.get()
            if msg[0] == "error":
                self.close(force=True)
                raise RuntimeError(f"Worker {msg[1]} failed during sampling:\n{msg[2]}")
            (
                _tag,
                wid,
                job_ids,
                samples_np,
                passes,
                nfe,
                elapsed_ms,
                start_ms,
                end_ms,
                actual_steps,
                peak_mem,
            ) = msg
            samples_cpu = torch.from_numpy(np.asarray(samples_np)).to(dtype=self.dtype)
            for local_i, tid in enumerate(job_ids):
                out_samples[id_to_pos[tid]] = samples_cpu[local_i]
            per_worker_jobs[wid] += 1
            per_worker_time_ms[wid] += float(elapsed_ms)
            per_worker_passes[wid] += int(passes)
            peak_device_mem_mb[wid] = max(peak_device_mem_mb[wid], float(peak_mem))
            total_passes += int(passes)
            total_nfe += int(nfe)
            job_events.append(
                {
                    "worker_id": int(wid),
                    "traj_ids": list(job_ids),
                    "num_steps": int(actual_steps),
                    "start_ms": float(start_ms),
                    "end_ms": float(end_ms),
                    "elapsed_ms": float(elapsed_ms),
                    "passes": int(passes),
                }
            )
            received += 1

        wall_ms = (time.monotonic() - round_t0) * 1000.0
        mean_worker_ms = sum(per_worker_time_ms) / max(self.num_workers, 1)
        load_imbalance = (max(per_worker_time_ms) / mean_worker_ms) if mean_worker_ms > 0.0 else 1.0

        return MPSampleResult(
            samples=out_samples,
            passes=total_passes,
            nfe=total_nfe,
            wall_time_ms=wall_ms,
            host_syncs=total_passes,
            strides=[],
            per_worker_jobs=per_worker_jobs,
            per_worker_time_ms=per_worker_time_ms,
            per_worker_passes=per_worker_passes,
            peak_device_mem_mb=peak_device_mem_mb,
            scheduling=scheduling,
            job_events=job_events,
            load_imbalance=load_imbalance,
        )


def paradigms_mp_sample(
    worker_init: Callable[..., tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], Schedule]],
    traj_ids: Sequence[int],
    state_shape: tuple[int, ...],
    *,
    init_kwargs: dict[str, Any] | None = None,
    devices: Sequence[str] = ("cpu", "cpu"),
    dtype: torch.dtype = torch.float32,
    threads_per_worker: int | None = None,
    base_seed: int = 0,
    window_size: int = 16,
    tol: float = 0.1,
    chunk_size: int = 1,
    scheduling: Literal["dynamic", "static"] = "dynamic",
    num_steps: int | Sequence[int] | None = None,
    slowdown_multipliers: Sequence[float] | None = None,
) -> MPSampleResult:
    """One-shot convenience wrapper that spawns a pool, samples, and shuts down cleanly."""
    with MPParaDiGMSPool(
        worker_init,
        init_kwargs=init_kwargs,
        devices=devices,
        dtype=dtype,
        threads_per_worker=threads_per_worker,
    ) as pool:
        return pool.sample(
            traj_ids,
            state_shape,
            base_seed=base_seed,
            window_size=window_size,
            tol=tol,
            chunk_size=chunk_size,
            scheduling=scheduling,
            num_steps=num_steps,
            slowdown_multipliers=slowdown_multipliers,
        )
