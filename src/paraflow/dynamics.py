"""Schedule / dynamics abstractions shared across all ParaDiGMS solvers.

Every schedule represents a discrete-time stochastic recurrence over step indices
``k = 0, ..., num_steps - 1`` in incremental form:

    x_{k+1} = x_k + drift(x_k, k, model_out) + Z_k,   Z_k ~ N(0, noise_std[k]^2 I)

All schedule constants are precomputed as 1D tensors on the target device so that
both basic ParaDiGMS and future CUDA-Graph solvers run pure tensor ops with zero
host-side scheduler calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Union

import torch
from diffusers import DDIMScheduler, DDPMScheduler


class Schedule(Protocol):
    """Minimal protocol required by sequential and ParaDiGMS solvers."""

    num_steps: int
    t_schedule: torch.Tensor   # [T] model timestep inputs (int64 or float32)
    noise_std: torch.Tensor    # [T] std of additive Gaussian noise Z_k
    variance: torch.Tensor     # [T] positive variance scale used for ParaDiGMS error norm

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "Schedule":
        ...

    def drift(
        self,
        x: torch.Tensor,
        step_idx: torch.Tensor,
        model_out: torch.Tensor,
    ) -> torch.Tensor:
        """Compute deterministic increment d_k = x_{k+1}^{det} - x_k.

        Args:
            x: Current states, shape ``[B, W, D]`` (or ``[B, D]``).
            step_idx: Integer step indices ``k in [0, T-1]``, shape ``[B, W]`` (or ``[B]``).
            model_out: Model output matching ``x`` shape.
        """
        ...


def _broadcast_coeff(table: torch.Tensor, step_idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Gather 1D schedule table at ``step_idx`` and expand trailing dims to match ``x``."""
    vals = table[step_idx]
    while vals.ndim < x.ndim:
        vals = vals.unsqueeze(-1)
    return vals.to(dtype=x.dtype)


class EulerMaruyamaSchedule:
    """Simple SDE Euler-Maruyama schedule: x_{k+1} = x_k + dt * f(x_k, t_k) + sigma * sqrt(dt) * eps."""

    def __init__(
        self,
        num_steps: int,
        dt: float = 0.01,
        sigma: float = 0.1,
        var_floor: float = 1e-6,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_steps = int(num_steps)
        self.dt = float(dt)
        self.sigma = float(sigma)
        self.var_floor = float(var_floor)

        self.t_schedule = torch.arange(self.num_steps, device=device, dtype=dtype) * self.dt
        step_var = (self.sigma ** 2) * self.dt
        self.noise_std = torch.full((self.num_steps,), step_var ** 0.5, device=device, dtype=dtype)
        self.variance = torch.full(
            (self.num_steps,), max(step_var, self.var_floor), device=device, dtype=dtype
        )

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "EulerMaruyamaSchedule":
        self.t_schedule = self.t_schedule.to(device=device, dtype=dtype or self.t_schedule.dtype)
        self.noise_std = self.noise_std.to(device=device, dtype=dtype or self.noise_std.dtype)
        self.variance = self.variance.to(device=device, dtype=dtype or self.variance.dtype)
        return self

    def drift(
        self,
        x: torch.Tensor,
        step_idx: torch.Tensor,
        model_out: torch.Tensor,
    ) -> torch.Tensor:
        return self.dt * model_out


class DiffusersSchedule:
    """Precomputed vectorized DDPM / DDIM schedule extracted from a HuggingFace diffusers scheduler.

    Matches ``diffusers.DDPMScheduler.step`` and ``diffusers.DDIMScheduler.step`` numerically
    (including ``prediction_type``, ``clip_sample``, and ``variance_type``).
    """

    def __init__(
        self,
        scheduler: Union[DDPMScheduler, DDIMScheduler],
        num_inference_steps: int | None = None,
        eta: float = 0.0,
        var_floor: float = 1e-6,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.scheduler = scheduler
        self.is_ddim = isinstance(scheduler, DDIMScheduler)
        self.eta = float(eta)
        self.var_floor = float(var_floor)

        if num_inference_steps is not None:
            scheduler.set_timesteps(num_inference_steps)
        elif scheduler.timesteps is None or len(scheduler.timesteps) == 0:
            scheduler.set_timesteps(scheduler.config.num_train_timesteps)

        timesteps = scheduler.timesteps.to(dtype=torch.long, device="cpu")
        self.num_steps = int(len(timesteps))
        self.prediction_type: str = str(scheduler.config.prediction_type)
        self.clip_sample: bool = bool(getattr(scheduler.config, "clip_sample", False))
        self.clip_sample_range: float = float(getattr(scheduler.config, "clip_sample_range", 1.0))

        if getattr(scheduler.config, "thresholding", False):
            raise NotImplementedError("Dynamic thresholding is not supported yet; disable thresholding.")

        alphas_cumprod = scheduler.alphas_cumprod.to(dtype=torch.float64, device="cpu")
        one = torch.tensor(1.0, dtype=torch.float64)

        alpha_prod_t = torch.empty(self.num_steps, dtype=torch.float64)
        alpha_prod_t_prev = torch.empty(self.num_steps, dtype=torch.float64)
        noise_std = torch.zeros(self.num_steps, dtype=torch.float64)
        variance = torch.empty(self.num_steps, dtype=torch.float64)

        if self.is_ddim:
            step_ratio = scheduler.config.num_train_timesteps // scheduler.num_inference_steps
            final_alpha = scheduler.final_alpha_cumprod.to(dtype=torch.float64, device="cpu")
            for k, t_val in enumerate(timesteps.tolist()):
                prev_t = t_val - step_ratio
                ap_t = alphas_cumprod[t_val]
                ap_prev = alphas_cumprod[prev_t] if prev_t >= 0 else final_alpha
                alpha_prod_t[k] = ap_t
                alpha_prod_t_prev[k] = ap_prev

                bp_t = 1.0 - ap_t
                bp_prev = 1.0 - ap_prev
                ddim_var = (bp_prev / bp_t) * (1.0 - ap_t / ap_prev)
                ddim_var = torch.clamp(ddim_var, min=0.0)
                std_t = self.eta * (ddim_var ** 0.5)
                noise_std[k] = std_t
                # For ParaDiGMS error normalization (even when eta=0 ODE), use underlying step variance
                variance[k] = torch.clamp(ddim_var, min=self.var_floor)

            self._alpha_prod_t = alpha_prod_t.to(device=device, dtype=dtype)
            self._alpha_prod_t_prev = alpha_prod_t_prev.to(device=device, dtype=dtype)
            self._beta_prod_t = (1.0 - alpha_prod_t).to(device=device, dtype=dtype)
            self._dir_coeff = torch.clamp(
                1.0 - alpha_prod_t_prev - noise_std ** 2, min=0.0
            ).sqrt().to(device=device, dtype=dtype)
            self._pred_x0_coeff = alpha_prod_t_prev.sqrt().to(device=device, dtype=dtype)
            self._cur_sample_coeff = torch.zeros_like(self._pred_x0_coeff)
        else:
            variance_type = str(scheduler.config.variance_type)
            for k, t_val in enumerate(timesteps.tolist()):
                prev_t = int(scheduler.previous_timestep(t_val))
                ap_t = alphas_cumprod[t_val]
                ap_prev = alphas_cumprod[prev_t] if prev_t >= 0 else one
                alpha_prod_t[k] = ap_t
                alpha_prod_t_prev[k] = ap_prev

                cur_beta = 1.0 - ap_t / ap_prev
                raw_var = torch.clamp(((1.0 - ap_prev) / (1.0 - ap_t)) * cur_beta, min=1e-20)

                if variance_type == "fixed_small":
                    step_var = raw_var
                    step_std = step_var.sqrt()
                elif variance_type == "fixed_small_log":
                    step_std = torch.exp(0.5 * torch.log(raw_var))
                    step_var = step_std ** 2
                elif variance_type == "fixed_large":
                    step_var = cur_beta
                    step_std = step_var.sqrt()
                elif variance_type == "fixed_large_log":
                    step_var = cur_beta
                    step_std = step_var.sqrt()
                elif variance_type in ("learned", "learned_range"):
                    # Fallback to fixed_small posterior variance when learned sigma is dropped
                    step_var = raw_var
                    step_std = step_var.sqrt()
                else:
                    raise ValueError(f"Unsupported variance_type: {variance_type}")

                noise_std[k] = step_std if t_val > 0 else 0.0
                variance[k] = torch.clamp(step_var, min=self.var_floor)

            beta_prod_t = 1.0 - alpha_prod_t
            beta_prod_t_prev = 1.0 - alpha_prod_t_prev
            current_alpha_t = alpha_prod_t / alpha_prod_t_prev
            current_beta_t = 1.0 - current_alpha_t

            pred_x0_coeff = (alpha_prod_t_prev.sqrt() * current_beta_t) / beta_prod_t
            cur_sample_coeff = (current_alpha_t.sqrt() * beta_prod_t_prev) / beta_prod_t

            self._alpha_prod_t = alpha_prod_t.to(device=device, dtype=dtype)
            self._alpha_prod_t_prev = alpha_prod_t_prev.to(device=device, dtype=dtype)
            self._beta_prod_t = beta_prod_t.to(device=device, dtype=dtype)
            self._pred_x0_coeff = pred_x0_coeff.to(device=device, dtype=dtype)
            self._cur_sample_coeff = cur_sample_coeff.to(device=device, dtype=dtype)
            self._dir_coeff = torch.zeros_like(self._pred_x0_coeff)

        self.t_schedule = timesteps.to(device=device)
        self.noise_std = noise_std.to(device=device, dtype=dtype)
        self.variance = variance.to(device=device, dtype=dtype)

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "DiffusersSchedule":
        dt = dtype or self.noise_std.dtype
        self.t_schedule = self.t_schedule.to(device=device)
        self.noise_std = self.noise_std.to(device=device, dtype=dt)
        self.variance = self.variance.to(device=device, dtype=dt)
        self._alpha_prod_t = self._alpha_prod_t.to(device=device, dtype=dt)
        self._alpha_prod_t_prev = self._alpha_prod_t_prev.to(device=device, dtype=dt)
        self._beta_prod_t = self._beta_prod_t.to(device=device, dtype=dt)
        self._pred_x0_coeff = self._pred_x0_coeff.to(device=device, dtype=dt)
        self._cur_sample_coeff = self._cur_sample_coeff.to(device=device, dtype=dt)
        self._dir_coeff = self._dir_coeff.to(device=device, dtype=dt)
        return self

    def drift(
        self,
        x: torch.Tensor,
        step_idx: torch.Tensor,
        model_out: torch.Tensor,
    ) -> torch.Tensor:
        ap_t = _broadcast_coeff(self._alpha_prod_t, step_idx, x)
        bp_t = _broadcast_coeff(self._beta_prod_t, step_idx, x)
        sqrt_ap_t = ap_t.sqrt()
        sqrt_bp_t = bp_t.sqrt()

        if self.prediction_type == "epsilon":
            pred_x0 = (x - sqrt_bp_t * model_out) / sqrt_ap_t
            pred_eps = model_out
        elif self.prediction_type == "sample":
            pred_x0 = model_out
            pred_eps = (x - sqrt_ap_t * pred_x0) / sqrt_bp_t
        elif self.prediction_type == "v_prediction":
            pred_x0 = sqrt_ap_t * x - sqrt_bp_t * model_out
            pred_eps = sqrt_ap_t * model_out + sqrt_bp_t * x
        else:
            raise ValueError(f"Unsupported prediction_type: {self.prediction_type}")

        if self.clip_sample:
            pred_x0 = pred_x0.clamp(-self.clip_sample_range, self.clip_sample_range)

        if self.is_ddim:
            pred_x0_c = _broadcast_coeff(self._pred_x0_coeff, step_idx, x)
            dir_c = _broadcast_coeff(self._dir_coeff, step_idx, x)
            pred_prev = pred_x0_c * pred_x0 + dir_c * pred_eps
        else:
            pred_x0_c = _broadcast_coeff(self._pred_x0_coeff, step_idx, x)
            cur_c = _broadcast_coeff(self._cur_sample_coeff, step_idx, x)
            pred_prev = pred_x0_c * pred_x0 + cur_c * x

        return pred_prev - x
