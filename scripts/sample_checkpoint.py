"""Sample images from a pretrained HuggingFace DDPM or DiT checkpoint using Sequential vs. ParaDiGMS.

Examples:
    # Pretrained CIFAR-10 DDPM (32x32, ~35.7M params)
    python scripts/sample_checkpoint.py --checkpoint google/ddpm-cifar10-32 --steps 50 --ddim --W 8 --tol 0.1

    # Full 1000-step DDPM on CIFAR-10
    python scripts/sample_checkpoint.py --checkpoint google/ddpm-cifar10-32 --steps 1000 --W 16 --tol 0.1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from paraflow.data.images import decode_latents, save_image_grid
from paraflow.models import load_ddpm_unet, load_dit
from paraflow.noise import sample_trajectory_inputs
from paraflow.solvers import (
    MPParaDiGMSPool,
    init_ddpm_unet,
    init_dit,
    paradigms_sync_sample,
    sequential_sample,
)


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Sequential vs. Basic ParaDiGMS on pretrained checkpoints.")
    parser.add_argument("--checkpoint", type=str, default="google/ddpm-cifar10-32")
    parser.add_argument("--arch", type=str, choices=["unet", "dit"], default="unet")
    parser.add_argument("--class-label", type=int, default=207, help="ImageNet class label (DiT only)")
    parser.add_argument("--steps", type=int, default=100, help="Number of inference steps T")
    parser.add_argument("--ddim", action="store_true", help="Use DDIMScheduler instead of DDPMScheduler")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM stochasticity eta")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--W", type=int, default=16, help="ParaDiGMS sliding window size")
    parser.add_argument("--tol", type=float, default=0.1, help="ParaDiGMS tolerance")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--mp-workers", type=int, default=0, help="If >0, also run Track B MP pool with P workers")
    parser.add_argument("--chunk-size", type=int, default=1, help="Trajectories per MP job")
    parser.add_argument("--scheduling", type=str, choices=["dynamic", "static"], default="dynamic")
    parser.add_argument("--out-dir", type=str, default="outputs/cifar_check")
    args = parser.parse_args()

    device = pick_device(args.device)
    dtype = torch.float32
    print(f"Device: {device} | Checkpoint: {args.checkpoint} | T={args.steps} | W={args.W} | tol={args.tol}")

    vae = None
    if args.arch == "unet":
        model, schedule, state_shape = load_ddpm_unet(
            args.checkpoint,
            num_inference_steps=args.steps,
            use_ddim=args.ddim,
            eta=args.eta,
            device=device,
            dtype=dtype,
        )
    else:
        model, schedule, vae, state_shape = load_dit(
            args.checkpoint,
            class_label=args.class_label,
            num_inference_steps=args.steps,
            use_ddim=args.ddim or True,
            eta=args.eta,
            device=device,
            dtype=dtype,
        )

    traj_ids = list(range(args.batch_size))
    x0, Z = sample_trajectory_inputs(traj_ids, state_shape, schedule, base_seed=args.seed, device=device, dtype=dtype)

    print("Running sequential baseline...")
    res_seq = sequential_sample(model, schedule, x0, Z)
    print(f"  Sequential: {res_seq.passes} passes, NFE={res_seq.nfe}, time={res_seq.wall_time_ms:.1f} ms")

    print("Running basic ParaDiGMS...")
    res_par = paradigms_sync_sample(model, schedule, x0, Z, window_size=args.W, tol=args.tol, record_strides=True)
    avg_stride = sum(res_par.strides) / max(len(res_par.strides), 1)
    print(
        f"  ParaDiGMS : {res_par.passes} passes (avg stride={avg_stride:.2f}), "
        f"NFE={res_par.nfe}, time={res_par.wall_time_ms:.1f} ms, "
        f"pass reduction={res_seq.passes / res_par.passes:.2f}x, "
        f"wall speedup={res_seq.wall_time_ms / max(res_par.wall_time_ms, 1e-6):.2f}x"
    )

    mse = (res_par.samples - res_seq.samples).pow(2).mean().item()
    max_err = (res_par.samples - res_seq.samples).abs().max().item()
    print(f"  Diff vs Sequential: MSE={mse:.6f}, RMSE={mse**0.5:.6f}, max_abs={max_err:.6f}")

    imgs_seq = decode_latents(vae, res_seq.samples) if vae is not None else res_seq.samples
    imgs_par = decode_latents(vae, res_par.samples) if vae is not None else res_par.samples

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_image_grid(imgs_seq, out_dir / "sequential.png", nrow=args.batch_size)
    save_image_grid(imgs_par, out_dir / "paradigms.png", nrow=args.batch_size)
    # Top row = sequential, bottom row = ParaDiGMS for side-by-side comparison
    combined = torch.cat([imgs_seq, imgs_par], dim=0)
    grid_path = save_image_grid(combined, out_dir / "compare_top_seq_bot_paradigms.png", nrow=args.batch_size)
    print(f"Saved comparison grid to: {grid_path.resolve()}")

    if args.mp_workers > 0:
        dev_str = str(device)
        mp_devices = [dev_str] * args.mp_workers
        if args.arch == "unet":
            worker_init = init_ddpm_unet
            init_kwargs = dict(
                repo_id=args.checkpoint,
                num_inference_steps=args.steps,
                use_ddim=args.ddim,
                eta=args.eta,
                dtype=dtype,
            )
        else:
            worker_init = init_dit
            init_kwargs = dict(
                repo_id=args.checkpoint,
                class_label=args.class_label,
                num_inference_steps=args.steps,
                use_ddim=args.ddim or True,
                eta=args.eta,
                dtype=dtype,
            )

        print(
            f"Running Track B MP ({args.scheduling}, P={args.mp_workers}, "
            f"chunk_size={args.chunk_size}, devices={mp_devices})..."
        )
        with MPParaDiGMSPool(
            worker_init,
            init_kwargs=init_kwargs,
            devices=mp_devices,
            dtype=dtype,
        ) as pool:
            print(f"  Pool ready in {pool.startup_time_ms:.1f} ms")
            res_mp = pool.sample(
                traj_ids,
                state_shape,
                base_seed=args.seed,
                window_size=args.W,
                tol=args.tol,
                chunk_size=args.chunk_size,
                scheduling=args.scheduling,
            )

        mp_samples = res_mp.samples.to(device=res_seq.samples.device)
        mse_mp = (mp_samples - res_seq.samples).pow(2).mean().item()
        print(
            f"  ParaDiGMS MP: total_passes={res_mp.passes}, NFE={res_mp.nfe}, "
            f"time={res_mp.wall_time_ms:.1f} ms, per_worker_jobs={res_mp.per_worker_jobs}, "
            f"imbalance={res_mp.load_imbalance:.2f}x, RMSE vs seq={mse_mp**0.5:.6f}"
        )
        imgs_mp = decode_latents(vae, mp_samples) if vae is not None else mp_samples
        save_image_grid(imgs_mp, out_dir / "paradigms_mp.png", nrow=args.batch_size)
        combined_3 = torch.cat([imgs_seq, imgs_par, imgs_mp], dim=0)
        grid_3_path = save_image_grid(combined_3, out_dir / "compare_seq_sync_mp.png", nrow=args.batch_size)
        print(f"Saved 3-row comparison grid to: {grid_3_path.resolve()}")


if __name__ == "__main__":
    main()
