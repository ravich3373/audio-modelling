# perch-distill

Tooling for distilling **Perch** — Google's TensorFlow bioacoustic embedding model —
into custom PyTorch student networks on arbitrary audio datasets.

Perch is published as a TensorFlow SavedModel. Most research codebases are PyTorch.
This repo bridges the two with a Ray-based service so the teacher (TF) and the
student (PyTorch) can train end-to-end without leaving Python.

## What's in here

- `src/` — shared building blocks (datasets, mel spectrograms, backbones, losses,
  EMA, augmentations) reusable across training paradigms.
- `src/perch_decoder/` — transformer decoder over frozen Perch features.
- `src/perch_distill/` — multi-stage student distillation against the Perch teacher.
- `src/dlvm/`, `src/dlvm_v2/` — latent-variable models on Perch features.
- `src/self_distillation/dino/` — DINO self-distillation pretraining.
- `src/file_mil/`, `src/protossm/` — file-level MIL and prototype-SSM heads.
- `scripts/` — entry points: data prep, training, evaluation, inference.
- `configs/` — JSON experiment specs.

## Why Ray

The teacher (Perch) lives in TensorFlow with its own GPU memory pool and its own
Python ABI quirks. The student lives in PyTorch. Running both in the same process
forces a single CUDA stream and competes for GPU memory.

We isolate Perch in a Ray actor pinned to its own GPU, expose a small RPC interface
(`embed`, `logits`, `protohead`), and let PyTorch workers pull soft targets on
demand. The student can scale across GPUs independently of the teacher.

## Hardware target

Designed against a workstation with 4× RTX 3090 (24 GB) and 256 GB RAM, but the
data and training loops are GPU-count agnostic.
