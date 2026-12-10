"""Fast 2D toy DDPM trainer + Sequential vs. ParaDiGMS sampler check."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler

from paraflow.data.toys import make_checkerboard, make_eight_gaussians, make_swiss_roll
from paraflow.dynamics import DiffusersSchedule
from paraflow.models import ResidualMLP
from paraflow.noise import sample_trajectory_inputs
from paraflow.solvers import paradigms_sync_sample, sequential_sample

DATASETS = {
    "swiss_roll": make_swiss_roll,
    "eight_gaussians": make_eight_gaussians,
    "checkerboard": make_checkerboard,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 2D toy DDPM MLP and compare Sequential vs. ParaDiGMS.")
    parser.add_argument("--dataset", type=str, choices=list(DATASETS), default="swiss_roll")
    parser.add_argument("--train-steps", type=int, default=1500)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sample-n", type=int, default=512)
    parser.add_argument("--W", type=int, default=10)
    parser.add_argument("--tol", type=float, default=0.1)
    parser.add_argument("--out-dir", type=str, default="outputs/toy2d")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = DATASETS[args.dataset](8192, seed=0).to(device)

    scheduler = DDPMScheduler(num_train_timesteps=args.diffusion_steps, beta_start=1e-4, beta_end=2e-2)
    model = ResidualMLP(state_dim=2, hidden_dim=128, depth=4, time_dim=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    for step in range(1, args.train_steps + 1):
        idx = torch.randint(0, data.shape[0], (args.batch_size,), device=device)
        x_clean = data[idx]
        t = torch.randint(0, args.diffusion_steps, (args.batch_size,), device=device)
        noise = torch.randn_like(x_clean)
        x_noisy = scheduler.add_noise(x_clean, noise, t)
        loss = F.mse_loss(model(x_noisy, t), noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == args.train_steps:
            print(f"step {step:4d}/{args.train_steps} | loss={loss.item():.4f}")

    model.eval()
    schedule = DiffusersSchedule(scheduler, num_inference_steps=args.diffusion_steps, device=device)
    x0, Z = sample_trajectory_inputs(range(args.sample_n), (2,), schedule, device=device)

    res_seq = sequential_sample(model, schedule, x0, Z)
    res_par = paradigms_sync_sample(model, schedule, x0, Z, window_size=args.W, tol=args.tol, record_strides=True)

    rmse = (res_par.samples - res_seq.samples).pow(2).mean().sqrt().item()
    print(f"Sequential: {res_seq.passes} passes, {res_seq.wall_time_ms:.1f} ms")
    print(f"ParaDiGMS : {res_par.passes} passes, {res_par.wall_time_ms:.1f} ms | RMSE={rmse:.5f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / f"{args.dataset}_mlp.pt")

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, pts, title in [
            (axes[0], data[: args.sample_n].cpu(), "Target"),
            (axes[1], res_seq.samples.cpu(), f"Sequential ({res_seq.passes} passes)"),
            (axes[2], res_par.samples.cpu(), f"ParaDiGMS ({res_par.passes} passes, W={args.W})"),
        ]:
            ax.scatter(pts[:, 0], pts[:, 1], s=6, alpha=0.6)
            ax.set_title(title)
            ax.set_aspect("equal")
        fig.tight_layout()
        plot_path = out_dir / f"{args.dataset}_compare.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved plot to: {plot_path.resolve()}")
    except Exception as exc:
        print(f"Skipping matplotlib plot: {exc}")


if __name__ == "__main__":
    main()
