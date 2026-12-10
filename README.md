# HPPL-course-project-Async-ParaDiGMS

Modular PyTorch implementation of **ParaDiGMS** (Parallel Sampling via sliding-window Picard iteration) built on HuggingFace `diffusers`, supporting 2D toys (`MLP`) and image checkpoints (`UNet` / `DiT`) under one shape-agnostic solver interface.

See [WALKTHROUGH.md](WALKTHROUGH.md) for the architecture overview and validation results.

## Quickstart

```bash
pip install -e . --no-build-isolation --no-deps
pytest -v tests/test_solvers.py
```

### Sample from Pretrained CIFAR-10 DDPM
```bash
python scripts/sample_checkpoint.py --checkpoint google/ddpm-cifar10-32 --steps 100 --batch-size 4 --W 16 --tol 0.1
```

### Train & Sample 2D Swiss Roll Toy
```bash
python scripts/train_toy.py --dataset swiss_roll --train-steps 1000 --diffusion-steps 50 --W 8 --tol 0.1
```
