# SANA-WM on a single consumer GPU

Run [**NVIDIA SANA-WM**](https://github.com/NVlabs/Sana) — a controllable **video world
model** — on **one consumer GPU**. You give it a still image, a prompt, and a
camera/action path ("walk forward, turn, walk forward"), and it generates a short
720p-class clip that obeys that trajectory.

This repo is the run script + the notes that make it fit a **32 GB** card (e.g. an
RTX 5090). The longer write-up is on the blog:
[Running NVIDIA's SANA-WM video world model on a home RTX 5090](https://superstatus.io/blog/running-nvidias-sana-wm-video-world-model-on-a-home-rtx-5090/).

## What it does

SANA-WM is a ~2.6B-parameter controllable video world model. Input: a starting frame
+ a text prompt + an **action string** (the camera/movement path). Output: a short
video that follows that path. The steering is the point — it's part video generator,
part interactive world.

## The one constraint that shapes everything

SANA-WM has a two-stage pipeline (base + refiner). The **refiner wants ~75 GB of
VRAM** — not happening on a 32 GB card. So we run **stage-1 only** (`--no_refiner`):
you give up the final polish pass and keep a working video world model on a desktop GPU.

| | |
|---|---|
| Model | SANA-WM ~2.6B (bidirectional), stage-1 / `--no_refiner` |
| GPU | a single 32 GB card (tested: RTX 5090, Blackwell `sm_120`) |
| Output | 81 frames @ 60 steps → **1280×704** |
| Time | **~3.5 min** per clip |
| Stack | NVlabs `Sana`, PyTorch 2.9 / CUDA 12.8 (Blackwell), Python 3.11 |

## Quickstart

```bash
# 1. Clone the model code
git clone https://github.com/NVlabs/Sana ~/Sana
cd ~/Sana

# 2. Environment (conda/mamba). Use Python 3.11 + a CUDA 12.8 PyTorch for Blackwell.
#    The repo ships an env helper:
bash environment_setup.sh sana
#    flash-attn may fail to build on a 32 GB-RAM box — that's fine, WM inference uses
#    flash-LINEAR-attention and doesn't need it.

# 3. Weights download automatically on first run from Hugging Face
#    (Efficient-Large-Model/SANA-WM_bidirectional).

# 4. Run it (see scripts/run-sana-wm.sh)
IMAGE=input.png PROMPT=prompt.txt ACTION="w-80,jw-40,w-40" FRAMES=81 \
  /path/to/scripts/run-sana-wm.sh
```

The action string is `<move>-<amount>` tokens, comma-separated — e.g.
`w-80,jw-40,w-40` = walk forward, turn while walking, walk forward.

## Gotchas (the part worth reading)

- **Do not enable the expandable-segments allocator.**
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — normally a harmless
  fragmentation win — throws a `CUDA driver error: unknown error` deep in the VAE
  decode on **WSL2 + Blackwell**. The default allocator is fine; the "optimization"
  is the bug. (`run-sana-wm.sh` `unset`s it.)
- **flash-attn won't build, and doesn't need to.** Compiling flash-attention runs a
  32 GB-RAM box out of system memory. WM inference uses flash-**linear**-attention
  instead — skip flash-attn entirely.
- **Raise the file-descriptor limit.** The default `ulimit -n` of 1024 gets tripped
  during VAE decode / cleanup; bump it (the script sets `ulimit -n 8192`).
- **Disable wandb** so a run doesn't block on it.
- If you call the model from your own diffusers code, pass `negative_prompt=""` (not
  `None`) — the caption cleaner calls `.lower()` on it.

## What's in here

```
scripts/run-sana-wm.sh   # env prep + the stage-1 inference command
```

## Credits

- [NVlabs/Sana](https://github.com/NVlabs/Sana) — the SANA / SANA-WM models and code.
- Weights: [Efficient-Large-Model/SANA-WM_bidirectional](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional).

---

Notes from running production self-hosted infrastructure at
[superstatus.io](https://superstatus.io). Licensed under [MIT](LICENSE).
