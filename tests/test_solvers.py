"""Unit and correctness tests for paraflow schedules, models, and basic ParaDiGMS."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from diffusers import DDIMScheduler, DDPMScheduler

from paraflow.data.toys import LinearDriftModel, make_checkerboard, make_eight_gaussians, make_swiss_roll
from paraflow.dynamics import DiffusersSchedule, EulerMaruyamaSchedule
from paraflow.models import DiffusersDiTAdapter, ResidualMLP, TinyDiT, make_tiny_unet
from paraflow.noise import sample_trajectory_inputs
from paraflow.solvers import (
    MPParaDiGMSPool,
    init_pickled_model,
    paradigms_mp_sample,
    paradigms_sync_sample,
    sequential_sample,
)


@pytest.mark.parametrize("clip_sample", [True, False])
@pytest.mark.parametrize("variance_type", ["fixed_small", "fixed_large"])
def test_diffusers_ddpm_schedule_matches_official_step(clip_sample: bool, variance_type: str) -> None:
    """Verify our vectorized DiffusersSchedule.drift + noise_std matches DDPMScheduler.step."""
    torch.manual_seed(0)
    scheduler = DDPMScheduler(
        num_train_timesteps=20,
        beta_start=1e-4,
        beta_end=2e-2,
        clip_sample=clip_sample,
        variance_type=variance_type,
    )
    schedule = DiffusersSchedule(scheduler, num_inference_steps=20, dtype=torch.float32)

    x = torch.randn(2, 3, 8, 8)
    eps = torch.randn_like(x)

    for k, t_val in enumerate(scheduler.timesteps.tolist()):
        # Official diffusers step (deterministic part: isolate by running with fixed seed or checking mean)
        gen = torch.Generator().manual_seed(1234 + k)
        out_ref = scheduler.step(eps, t_val, x, generator=gen).prev_sample

        # Recreate the exact same noise draw used inside scheduler.step
        gen2 = torch.Generator().manual_seed(1234 + k)
        if t_val > 0:
            raw_noise = torch.randn(eps.shape, generator=gen2, dtype=eps.dtype)
            z = raw_noise * schedule.noise_std[k]
        else:
            z = torch.zeros_like(x)

        step_idx = torch.full((x.shape[0],), k, dtype=torch.long)
        drift = schedule.drift(x.flatten(1), step_idx, eps.flatten(1)).reshape_as(x)
        out_ours = x + drift + z

        assert torch.allclose(out_ours, out_ref, atol=1e-5, rtol=1e-5), (
            f"Mismatch at step k={k}, t={t_val}: max_diff={(out_ours - out_ref).abs().max().item()}"
        )


@pytest.mark.parametrize("eta", [0.0, 0.5])
def test_diffusers_ddim_schedule_matches_official_step(eta: float) -> None:
    """Verify DiffusersSchedule matches DDIMScheduler.step for ODE (eta=0) and stochastic (eta>0)."""
    torch.manual_seed(1)
    scheduler = DDIMScheduler(num_train_timesteps=50, beta_start=1e-4, beta_end=2e-2, clip_sample=True)
    schedule = DiffusersSchedule(scheduler, num_inference_steps=10, eta=eta, dtype=torch.float32)

    x = torch.randn(2, 3, 8, 8)
    eps = torch.randn_like(x)

    for k, t_val in enumerate(scheduler.timesteps.tolist()):
        gen = torch.Generator().manual_seed(5678 + k)
        out_ref = scheduler.step(eps, t_val, x, eta=eta, generator=gen).prev_sample

        gen2 = torch.Generator().manual_seed(5678 + k)
        if eta > 0:
            z = torch.randn(eps.shape, generator=gen2, dtype=eps.dtype) * schedule.noise_std[k]
        else:
            z = torch.zeros_like(x)

        step_idx = torch.full((x.shape[0],), k, dtype=torch.long)
        drift = schedule.drift(x.flatten(1), step_idx, eps.flatten(1)).reshape_as(x)
        out_ours = x + drift + z

        assert torch.allclose(out_ours, out_ref, atol=1e-5, rtol=1e-5), (
            f"DDIM mismatch at k={k}, t={t_val}: max_diff={(out_ours - out_ref).abs().max().item()}"
        )


def test_linear_sde_exactness_fp64() -> None:
    """With tol=0, ParaDiGMS must match sequential Euler-Maruyama to machine precision in fp64."""
    A = torch.tensor([[-0.5, 0.2], [-0.2, -0.4]], dtype=torch.float64)
    model = LinearDriftModel(A)
    schedule = EulerMaruyamaSchedule(num_steps=20, dt=0.05, sigma=0.1, dtype=torch.float64)
    x0, Z = sample_trajectory_inputs([0, 1, 2], (2,), schedule, dtype=torch.float64)

    res_seq = sequential_sample(model, schedule, x0, Z)
    res_par = paradigms_sync_sample(model, schedule, x0, Z, window_size=6, tol=0.0, record_strides=True)

    assert torch.allclose(res_par.samples, res_seq.samples, atol=1e-10, rtol=1e-10)
    assert res_par.passes <= schedule.num_steps
    assert sum(res_par.strides) == schedule.num_steps


def test_linear_sde_positive_tol_fewer_passes() -> None:
    """With a contractive linear drift and tol > 0, ParaDiGMS should finish in far fewer than T passes."""
    A = torch.tensor([[-0.3, 0.1], [-0.1, -0.3]], dtype=torch.float32)
    model = LinearDriftModel(A)
    schedule = EulerMaruyamaSchedule(num_steps=40, dt=0.05, sigma=0.1)
    x0, Z = sample_trajectory_inputs([0, 1], (2,), schedule)

    res_seq = sequential_sample(model, schedule, x0, Z)
    res_par = paradigms_sync_sample(model, schedule, x0, Z, window_size=8, tol=0.1, record_strides=True)

    assert res_par.passes < schedule.num_steps
    assert sum(res_par.strides) == schedule.num_steps
    assert (res_par.samples - res_seq.samples).abs().max().item() < 1e-2


@pytest.mark.parametrize("model_kind", ["mlp", "unet", "dit"])
def test_all_three_models_exact_and_converge(model_kind: str) -> None:
    """All 3 backbones (MLP on 2D, UNet on images, DiT on images) work identically in both solvers."""
    torch.manual_seed(42)
    scheduler = DDPMScheduler(num_train_timesteps=12, beta_start=1e-4, beta_end=2e-2)
    schedule = DiffusersSchedule(scheduler, num_inference_steps=12)

    if model_kind == "mlp":
        state_shape = (2,)
        model = ResidualMLP(state_dim=2, hidden_dim=32, depth=2, time_dim=16, gain=0.1)
    elif model_kind == "unet":
        state_shape = (3, 16, 16)
        model = make_tiny_unet(img_size=16, in_channels=3, block_out_channels=(16, 32), gain=0.1)
    else:
        state_shape = (3, 16, 16)
        model = TinyDiT(img_size=16, patch_size=4, in_channels=3, hidden_dim=32, depth=2, num_heads=4, gain=0.1)

    model.eval()
    x0, Z = sample_trajectory_inputs([0, 1], state_shape, schedule)

    res_seq = sequential_sample(model, schedule, x0, Z)
    res_exact = paradigms_sync_sample(model, schedule, x0, Z, window_size=4, tol=0.0, record_strides=True)
    res_approx = paradigms_sync_sample(model, schedule, x0, Z, window_size=4, tol=0.1, record_strides=True)

    assert res_exact.samples.shape == (2, *state_shape)
    assert torch.allclose(res_exact.samples, res_seq.samples, atol=1e-4, rtol=1e-4)
    assert res_exact.passes <= schedule.num_steps
    assert sum(res_exact.strides) == schedule.num_steps

    assert res_approx.samples.shape == (2, *state_shape)
    assert res_approx.passes < schedule.num_steps
    assert sum(res_approx.strides) == schedule.num_steps


def test_dit_adapter_splits_learned_sigma() -> None:
    """Verify DiffusersDiTAdapter cleanly slices eps when a transformer outputs 2*C channels."""

    class _FakeDiTOutput:
        def __init__(self, sample: torch.Tensor) -> None:
            self.sample = sample

    class _FakeDiT(nn.Module):
        def forward(self, x: torch.Tensor, timestep: torch.Tensor, class_labels: torch.Tensor):
            assert timestep.shape == (x.shape[0],)
            assert class_labels.shape == (x.shape[0],)
            return _FakeDiTOutput(torch.cat([x * 0.5, torch.ones_like(x)], dim=1))

    adapter = DiffusersDiTAdapter(_FakeDiT(), class_label=7)
    x = torch.randn(3, 4, 8, 8)
    t = torch.tensor([10, 20, 30])
    out = adapter(x, t)
    assert out.shape == x.shape
    assert torch.allclose(out, x * 0.5)


def test_seeded_noise_schedule_independence() -> None:
    """Same traj_id produces bit-identical (x0, Z) regardless of batch composition."""
    schedule = EulerMaruyamaSchedule(num_steps=10, dt=0.05, sigma=0.2)
    x0_a, Z_a = sample_trajectory_inputs([5, 12], (2,), schedule, base_seed=99)
    x0_b, Z_b = sample_trajectory_inputs([12], (2,), schedule, base_seed=99)
    assert torch.equal(x0_a[1], x0_b[0])
    assert torch.equal(Z_a[1], Z_b[0])


def test_2d_toy_generators() -> None:
    for fn in (make_swiss_roll, make_eight_gaussians, make_checkerboard):
        pts = fn(64, seed=0)
        assert pts.shape == (64, 2)
        assert torch.isfinite(pts).all()


# ---------------------------------------------------------------------------
# Track B: Multiprocessing Async ParaDiGMS tests (spawn on CPU)
# ---------------------------------------------------------------------------


def _failing_worker_init(device: torch.device):
    raise RuntimeError("intentional worker init failure")


def test_mp_exactness_tol0() -> None:
    """With tol=0, multiprocessing ParaDiGMS must match sequential_sample to machine precision."""
    A = torch.tensor([[-0.5, 0.2], [-0.2, -0.4]], dtype=torch.float64)
    model = LinearDriftModel(A)
    schedule = EulerMaruyamaSchedule(num_steps=16, dt=0.05, sigma=0.1, dtype=torch.float64)
    traj_ids = [0, 1, 2, 3]
    x0, Z = sample_trajectory_inputs(traj_ids, (2,), schedule, dtype=torch.float64)

    res_seq = sequential_sample(model, schedule, x0, Z)
    res_mp = paradigms_mp_sample(
        init_pickled_model,
        traj_ids,
        (2,),
        init_kwargs={"model": model, "schedule": schedule, "dtype": torch.float64},
        devices=("cpu", "cpu"),
        dtype=torch.float64,
        window_size=6,
        tol=0.0,
        chunk_size=1,
        scheduling="dynamic",
    )
    assert torch.allclose(res_mp.samples, res_seq.samples, atol=1e-10, rtol=1e-10)
    assert sum(res_mp.per_worker_jobs) == len(traj_ids)
    assert len(res_mp.job_events) == len(traj_ids)


@pytest.mark.parametrize("num_workers", [1, 2])
@pytest.mark.parametrize("chunk_size", [1, 2])
def test_mp_schedule_independence_and_ordering(num_workers: int, chunk_size: int) -> None:
    """Non-sequential traj_ids must reassemble in exact input order and match B=1 sync."""
    torch.manual_seed(7)
    scheduler = DDPMScheduler(num_train_timesteps=12, beta_start=1e-4, beta_end=2e-2)
    schedule = DiffusersSchedule(scheduler, num_inference_steps=12)
    model = ResidualMLP(state_dim=2, hidden_dim=32, depth=2, time_dim=16, gain=0.1)
    model.eval()

    traj_ids = [7, 2, 9, 4, 1]
    ref_samples = []
    for tid in traj_ids:
        x0_i, Z_i = sample_trajectory_inputs([tid], (2,), schedule, base_seed=11)
        ref_samples.append(paradigms_sync_sample(model, schedule, x0_i, Z_i, window_size=4, tol=0.1).samples[0])
    ref = torch.stack(ref_samples, dim=0)

    res_mp = paradigms_mp_sample(
        init_pickled_model,
        traj_ids,
        (2,),
        init_kwargs={"model": model, "schedule": schedule, "dtype": torch.float32},
        devices=("cpu",) * num_workers,
        base_seed=11,
        window_size=4,
        tol=0.1,
        chunk_size=chunk_size,
        scheduling="dynamic",
    )
    assert res_mp.samples.shape == ref.shape
    if chunk_size == 1:
        assert torch.allclose(res_mp.samples, ref, atol=1e-5, rtol=1e-5)
    else:
        # chunk_size=2 shares stride within each pair, so still close to B=1
        assert torch.allclose(res_mp.samples, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("model_kind", ["mlp", "unet", "dit"])
def test_mp_dynamic_vs_static_and_mixed_steps(model_kind: str) -> None:
    """Dynamic and static MP produce identical trajectories, including mixed num_steps."""
    torch.manual_seed(42)
    scheduler = DDPMScheduler(num_train_timesteps=20, beta_start=1e-4, beta_end=2e-2)
    schedule = DiffusersSchedule(scheduler, num_inference_steps=10)

    if model_kind == "mlp":
        state_shape = (2,)
        model = ResidualMLP(state_dim=2, hidden_dim=32, depth=2, time_dim=16, gain=0.1)
    elif model_kind == "unet":
        state_shape = (3, 16, 16)
        model = make_tiny_unet(img_size=16, in_channels=3, block_out_channels=(16, 32), gain=0.1)
    else:
        state_shape = (3, 16, 16)
        model = TinyDiT(img_size=16, patch_size=4, in_channels=3, hidden_dim=32, depth=2, num_heads=4, gain=0.1)
    model.eval()

    traj_ids = [0, 1, 2, 3]
    mixed_steps = [6, 12, 6, 12]

    with MPParaDiGMSPool(
        init_pickled_model,
        init_kwargs={"model": model, "schedule": schedule, "dtype": torch.float32},
        devices=("cpu", "cpu"),
    ) as pool:
        res_dyn = pool.sample(
            traj_ids, state_shape, window_size=4, tol=0.1, chunk_size=1, scheduling="dynamic", num_steps=mixed_steps
        )
        res_sta = pool.sample(
            traj_ids, state_shape, window_size=4, tol=0.1, chunk_size=1, scheduling="static", num_steps=mixed_steps
        )

    assert res_dyn.samples.shape == (4, *state_shape)
    assert torch.allclose(res_dyn.samples, res_sta.samples, atol=1e-5, rtol=1e-5)
    assert sorted(e["num_steps"] for e in res_dyn.job_events) == [6, 6, 12, 12]


def test_mp_worker_error_propagates() -> None:
    """An exception inside a worker must surface cleanly instead of hanging."""
    with pytest.raises(RuntimeError, match="intentional worker init failure"):
        MPParaDiGMSPool(_failing_worker_init, devices=("cpu", "cpu"))
