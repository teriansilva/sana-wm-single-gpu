#!/usr/bin/env bash
# Run NVIDIA SANA-WM (stage-1, single GPU): a still image + a prompt + a camera/action
# path -> a short video clip. Tuned to fit a single 32 GB consumer card (e.g. RTX 5090).
set -euo pipefail

# --- the two settings that actually matter on a 32 GB / WSL2 / Blackwell box ---
# Keep the DEFAULT allocator. `expandable_segments:True` throws a "CUDA driver error:
# unknown error" deep in the VAE decode on WSL2 + Blackwell.
unset PYTORCH_CUDA_ALLOC_CONF
# The default 1024 file-descriptor cap gets tripped during VAE decode / cleanup.
ulimit -n 8192
export WANDB_DISABLED=true

# --- paths / inputs (override via env) ---
SANA_DIR="${SANA_DIR:-$HOME/Sana}"        # the cloned NVlabs/Sana repo
IMAGE="${IMAGE:-input.png}"               # starting frame
PROMPT="${PROMPT:-prompt.txt}"            # text prompt (a file path)
# Camera / action path. Tokens are <move>-<amount>, comma-separated.
# e.g. w = walk forward, jw = turn while walking. "w-80,jw-40,w-40" = fwd, turn, fwd.
ACTION="${ACTION:-w-80,jw-40,w-40}"
FRAMES="${FRAMES:-81}"                    # 81 frames @ 60 steps -> ~1280x704, ~3.5 min on a 5090

cd "$SANA_DIR"
exec python inference_video_scripts/inference_sana_wm.py \
  --image "$IMAGE" \
  --prompt "$PROMPT" \
  --action "$ACTION" \
  --num_frames "$FRAMES" \
  --no_refiner      # the refiner stage wants ~75 GB VRAM; stage-1 fits a 32 GB card
