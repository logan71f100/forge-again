# Performance and stack guide

What actually makes forge-again faster on the hardware it targets, what the
knobs in this repo do, and where the stack goes next. Written after a research
pass in September 2026 (sources at the end); the advice is ranked for an 11 GB
card, with an RTX 2080 Ti as the worked example because that is the reference
machine.

## What your card can and cannot do

| GPU | Arch | Has | Does not have |
|---|---|---|---|
| **RTX 2080 Ti** (11 GB) | Turing, sm_75 | fp16 tensor cores, int8, fp16 accumulation (measured +15 %), FlashAttention through flash-attention-legacy (measured 1.55x on attention) | bf16 (emulated, slow), TF32, flash SDPA, fp8, Triton (dropped after 3.2, so no `torch.compile` and no SageAttention 2) |
| RTX 3060/3080/3090 | Ampere, sm_80/86 | + bf16, TF32, flash SDPA, cuDNN SDPA, SageAttention 2, Triton | fp8 matmul |
| RTX 4070-4090 | Ada, sm_89 | + fp8 `_scaled_mm`, SageAttention 2++ | NVFP4 |
| RTX 50xx | Blackwell, sm_120 | + NVFP4, SageAttention 3 | nothing on this list: the CUDA 13 build of PyTorch the launcher installs supports it |
| AMD RDNA3/4 (ROCm 7.1) | gfx11xx/12xx | AOTriton flash SDPA (torch 2.13 stable), bf16 | fp8, SageAttention, Nunchaku |

So on a 2080 Ti every quantized-matmul trick of 2025-26 is off the table, and
so is every attention kernel but one: a FlashAttention written for the older
generations, which this repo installs on those cards (below). Beyond that,
what transfers is **doing less work per image**: skipping model passes, better
solvers so fewer steps look good, and cheaper memory traffic.

## Ships in this repo

### First Block Cache (Speed boost in the top bar, all models)

Runs only the first transformer block (Flux, Chroma) or the first UNet stage
(SD1.x, SD2.x, SDXL). If its output moved less than a threshold since the last
fully computed step, the rest of the network is skipped and that step's cached
residual is reused. This is the TeaCache / WaveSpeed "FBCache" scheme that
ComfyUI (EasyCache), Forge Classic (sd-forge-blockcache) and reForge users run.

- Published numbers: SDXL 896x1152 on a 3060, 45 s -> 35 s (FBCache) or 25 s
  (TeaCache); Flux 1.5-2x at threshold 0.12.
- **Measured on the reference RTX 2080 Ti** (Chroma1-HD Q6_K GGUF, 1024x1024,
  16 steps, CFG 1 with the flash-heun LoRA, start 0.15): threshold 0.12 ran
  **1.37x faster** (5 of 16 forward passes skipped) and was visually
  indistinguishable from the uncached image (mean pixel difference 3.66/255);
  threshold 0.08 gave 1.20x at 2.06/255. On the everyday Chroma setup (Heun,
  20 steps, flash-heun LoRA, 896x1152) it was **1.52-1.59x** -- Heun's
  corrector call lands close to its predictor, so 14 of 39 forwards skip.
  **On by default in flux mode** (set_mode.py), off in sd and xl:
- **Heun is handled on its own.** Heun runs the model twice at
  each noise level: once to finish a step, once to start the next. Those two
  results are about 2% apart on Chroma, against about 10% for the same pass one
  step back, so the second takes the result of the first and nothing else is
  skipped in such a run. Chroma Q8, 1024x1024, 16 Heun steps, CFG 1.4, no
  LoRA, on the 2080 Ti: cache off 95 s; before this change 63 s at a mean
  pixel difference of 11.3/255 from the uncached picture; now 59 s at 3.7/255,
  and 48 s at 3.8/255 with "Start skipping at" set to 0. Flux (12 Heun steps):
  28 s at 5.8/255 before, 24 s at 4.0/255 now, 37 s uncached. SDXL (20 Heun
  steps): 8.1 s before, 7.1 s now, 12.1 s uncached, same picture change. Leave
  "Start skipping at" above 0 on Flux and SDXL: there the first steps move the
  composition. Pictures from one-pass samplers (Euler and the like) are
  unchanged, bit for bit.
- **Forecasting skipped steps (Spectrum) was measured and left out.** On
  Chroma (16 Heun, 30 and 50 Euler steps) and Flux (28 Euler steps) a forecast
  from earlier steps was further from the real result than reusing the last
  one, at one, two and three steps ahead.
- **Measured on SDXL and SD 1.5, and left off there.** JuggernautXL, DPM++ 2M
  SDE, 30 steps: only 1.08-1.11x (2-3 of 30 skipped -- the SDE sampler's
  per-step noise keeps the first stage from settling). SD 1.5 epicrealism,
  28 steps: 1.15x, but with visible composition drift at 512x640, where the
  latent is small (0.08: near-identical, 1.06x). Not worth the drift on
  images that already take 2-11 s; enable per run if you want it.
- Threshold 0.05 is conservative, 0.12 the usual Flux default, 0.2+ trades
  visible detail. Start at 0.10-0.20 of the run keeps the composition steps
  exact. "Max consecutive skips" forces a full step after N cached ones if
  you see repetitive texture.
- Chroma's first-block residual moves more than Flux's, so it caches less
  often at the same threshold; raise it or accept fewer hits.
- Do not combine with FreeU or other block patches; the cached residual would
  carry the patch's old contribution.
- The console prints "skipped N of M model forward passes" after each run.

Implementation: `backend/misc/first_block_cache.py`, hooked in
`backend/nn/flux.py`, `backend/nn/chroma.py`, `backend/nn/unet.py`; UI in
`extensions-builtin/sd_forge_first_block_cache`. Unit tests in
`tests/unit/test_first_block_cache.py`.

### FlashAttention on RTX 20-series cards (installed for you)

The FlashAttention builds in general use need a 30-series card.
[flash-attention-legacy](https://github.com/sirCamp/flash-attention-legacy)
(MIT licence) is a FlashAttention 2 written for the generations before that.
forge-again uses it for attention in half precision, without a mask, where
both sides have 2048 tokens or more: the attention of Chroma and Flux and the
large self-attention of SDXL. Everything else goes to PyTorch's own attention
as before.

- **Measured on the reference RTX 2080 Ti**, attention alone, 24 heads of 128:
  14 080 tokens (1696x2048) 71 ms -> 46 ms (1.55x); 4608 tokens (1024x1024)
  7.9 ms -> 4.9 ms (1.6x); SDXL at 4096 tokens 1.2-1.3x. The error against a
  full-precision reference is the same as with PyTorch's kernel, and it takes
  no extra memory.
- One Chroma pass with three LoRAs: 6.66 s -> 5.25 s at 1696x2048, 1.42 s ->
  1.28 s at 1024x1024.
- A whole image on the everyday setup (Chroma Q8, Heun, 16 steps, CFG 1.4,
  three LoRAs, cache threshold 0.12, 1696x2048): **294 s -> 242 s**. The
  composition and quality are the same; fine detail differs slightly (mean
  pixel difference 2.0/255), as with any reordering of half-precision sums.
- It is compiled for one system, Python and PyTorch. With an RTX 20-series
  card (also Titan RTX, Quadro RTX and T4), the first start downloads a
  3.5 MB compiled copy from the forge-again releases, checks its SHA-256 and
  installs it (`card_setup.py`, which also picks the PyTorch build for the
  card; `python card_setup.py show` says what it found and chose).
  `FORGE_NO_FLASH_KERNEL=1` skips it; `--no-flash-legacy` also leaves an
  installed copy unused.
- Where there is no compiled copy for the system, Python and PyTorch in use,
  it is compiled on the spot, once, if a CUDA toolkit of the same major
  release as PyTorch's and a C++ compiler are installed (about a minute);
  `FORGE_BUILD_PARTS=1` asks for that even where a compiled copy exists.
  Without the tools the launcher says once a day what is missing and starts
  as usual. It has not been measured here on GTX 10-series cards.

### New samplers and a scheduler (Sampling method dropdown)

Ported from ComfyUI's 2025 solver set: **Res Multistep** (and Ancestral),
**Gradient Estimation**, **ER SDE**, **SEEDS 2**, **SEEDS 3**, plus the
**Linear Quadratic** schedule. Same cost per step as Euler/DPM++ (SEEDS 2/3
are 2- and 3-stage, so 2x/3x model calls per step like Heun) with better
quality at 15-20 steps; ER SDE keeps saturation better than DPM++ SDE,
Gradient Estimation gives cleaner edges on line-art. The rectified-flow
variants (Flux/Chroma) use the flow SNR conversions, not the Karras ones.
Code: `backend/modules/k_diffusion_extra.py`; tests in
`tests/unit/test_samplers.py`.

### CFG-Zero* (accordion)

Projects the conditional prediction onto the unconditional one and rescales
the unconditional branch before applying the guidance scale (the ComfyUI
CFGZeroStar node), with optional zero-init of the first step(s). Built for
flow models with real CFG (Chroma, Flux with CFG > 1, SD3); harmless at CFG 1.
Code: `extensions-builtin/sd_forge_cfg_zero_star`.

### Launch flags (put them on one line in `extra-args.txt`)

| Flag | What | 2080 Ti | Ampere+ |
|---|---|---|---|
| `--cudnn-benchmark` | cuDNN autotunes conv algorithms for every new shape, trial-running each candidate -- including memory-hungry ones | **no**, if you change resolution or run near full VRAM: on the reference 2080 Ti the autotune trials spilled into system RAM and turned a VAE decode into a multi-minute stall, and the flag was removed for it | yes, if you keep the same size |
| `--fast-fp16-accumulation` | fp16 matmuls accumulate in fp16 (`allow_fp16_accumulation`). **On by default on NVIDIA**; `--no-fast-fp16-accumulation` turns it off. ComfyUI measured +10-15 % on SD1.5/SDXL at batch 1, +25-33 % at batch 2+, on 3090/4090. Covers GGUF Flux/Chroma too, which dequantize to fp16 on Turing. | **yes -- measured +15 % on Chroma, +13-15 % on SDXL, ~5 % on SD 1.5**; no visible change at 1:1 up to 1304x2048, no NaNs; stacks with First Block Cache (Chroma 1.71x together) | yes |
| `--tf32` | TF32 matmul/conv | no effect | yes |
| `--no-flash-legacy` | Leave FlashAttention for older cards unused and do not download it (see above) | to compare with and without | no effect |
| `--use-sage-attention` | INT8 attention | not available (needs Triton for sm_75) | yes, 20-40 % on Flux, head dim 64/128 only |
| `--cuda-stream` / `--pin-shared-memory` | When a model does not fit on the card, the part that waits in system memory is sent over while the layers before it are still running. This is the setting in every mode; the flags only force it. In Flux mode it is **Swap Method = Async** and **Swap Location = Shared** at the top of the page, and Queue and CPU are the old way. Measured on the 2080 Ti, same pictures: Chroma Q8 at 1024x1024 37 s against 41 to 42 s, and 37 s against 46 s with 8 GB of the card; SDXL with 4 GB of the card 12.4 s against 13.2 to 13.7 s, with a ControlNet 18 s against 24 s. No difference where the model fits, nor for Chroma at 1696x2048. Costs 2 to 6 GB more system memory while such a model is loaded. | **yes** (already on) | yes |
| `--vram-fraction 0.9` | Cap this process's VRAM so over-allocation raises OOM (which the VAE catches with a tiled retry) instead of Windows silently paging the card into system RAM | see below | same |

**On "bleeding into system RAM".** When the driver's sysmem fallback kicks in
the run keeps going but every touched page crosses PCIe; it can look fine for a
model that only just overflows and awful for one that overflows by gigabytes,
and Forge's own OOM handling never fires because no error is raised. If it
performs well for you, leave it; if a run ever "hangs" at 100 % GPU with low
power draw, `--vram-fraction` turns that into a fast, recoverable OOM.

### Memory settings that matter on 11 GB

- **Flux**: GGUF Q4_K_M or Q5_K_M (7-8 GB) is the practical format on Turing;
  fp8 weights still work as a memory saver (dequantized on the fly) but bring
  no matmul speedup without fp8 hardware. Keep the T5 text encoder in fp8 or
  on CPU.
- **SDXL**: keep the VAE in fp16 with madebyollin's `sdxl-vae-fp16-fix`
  instead of forcing fp32 (Turing has no bf16, which is what Ampere uses
  here); decode is ~2x faster and half the memory, so fewer tiled decodes.
- **Previews**: `TAESD` or `Approx NN` in Settings > Live previews; never
  "Full" on a card that swaps.
- **Diffusion in Low Bits = Automatic** already stores in float8 only when
  fp16 would not fit.
- **INT8 math** (Model precision -> "INT8 math (GGUF)", off by default) runs the
  big layers of GGUF Flux and Chroma models in 8-bit whole numbers with
  [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) (Apache-2.0, 95 MB,
  downloaded on first use). On the 2080 Ti a whole Chroma pass takes 1.02 s in
  place of 1.27 s (1.24x, worked out from one block of each kind), and 1.19x a
  step in a real run with a LoRA and part of the model swapped. The gain shrinks
  as pictures grow: 1.11x a step (21.4 s to 19.2 s) on a big one with three
  LoRAs, where attention, which this does not touch, takes more of the time. The working
  numbers are rounded too, so pictures shift a little: 2.9/255 on average at 16
  Heun steps. It saves no memory. LoRAs are merged into these layers and
  rounded up or down by chance: rounding to the nearest step erased 98% of the
  Chroma flash LoRA, and CFG 1 pictures fell apart. With that and CFG 1, INT8 is
  4 to 7/255 from 16-bit (two seeds).
- **LoRAs merged into 8, 5 and 4-bit weights** are rounded the same way: GGUF Q8_0,
  Q5_0 and Q4_0, and fp8. Nearest rounding kept 0 to 10% of the Chroma flash LoRA;
  now it is 96 to 100%. A Q8_0 picture at CFG 1 went from 32/255 to 2/255 from the
  16-bit way. It adds a little noise, most at 4-bit, so "(fp16 LoRA)" stays the best
  choice there. bitsandbytes nf4 and fp4 do their own rounding and are not changed.

### Fewer steps: distillation LoRAs

Cheapest speedup there is, no code involved. SDXL: DMD2 4-step LoRA (weight
~0.7, LCM sampler, CFG 1), Hyper-SD, Lightning. Flux.1-dev: Turbo-Alpha
(8 steps, guidance 3.5). Chroma: Chroma1-Flash checkpoint (8 steps, CFG 1,
heun / dpmpp_2s_ancestral). At CFG 1 the negative prompt is ignored; CFG-Zero*
does nothing there either.

## Not worth it on a 2080 Ti (and why)

- **SageAttention 1/2/3, the official FlashAttention 2/3/4, cuDNN SDPA**: all
  need sm_80+ (Sage on sm_75 needs a Triton fork). Without the kernel above,
  torch's mem-efficient SDPA kernel is what you get, and it is about equal to
  xformers-cutlass on Turing. Two other FlashAttention builds for Turing were
  measured on the 2080 Ti at 14 080 tokens and are not used: a port of
  FlashAttention 2 (1.21x, and slower than torch on SDXL) and the official
  FlashAttention 1.0.9 (0.82x).
- **torch.compile / Triton / CUDA graphs**: Triton dropped sm_75 after 3.2;
  Forge's changing shapes would recompile constantly anyway.
- **fp8 `_scaled_mm`, torchao fp8/int8, NVFP4**: Ada / Blackwell only. fp8
  dynamic quant is *slower* than fp16 on conv UNets even on Ada.
- **Nunchaku (SVDQuant int4)**: 3x faster Flux where it runs and Turing is
  supported since 1.2.0, but there is no wheel for torch 2.13 and it needs its
  own checkpoints and loader. Worth revisiting when a 2.13/2.14 wheel ships.
- **TaylorSeer / DeepCache / MagCache**: TaylorSeer's cache is tens of GB;
  DeepCache is superseded by First Block Cache and fights ControlNet;
  MagCache needs per-model calibration.

## Stack: applied now, and what comes next

Applied in this branch: `Pillow>=12.3.0` (four 2026 CVEs), `safetensors>=0.8.0`,
`starlette>=1.3.1` and `python-multipart>=0.0.30` (2026 DoS CVEs),
`spandrel 0.4.2` + `spandrel-extra-arches 0.2.0` (MoSR, SeemoRe, RealPLKSR
DySample/LayerNorm, MoESR, RCAN, FDAT, AuraSR upscalers), `einops 0.8.2`,
`accelerate 1.15.0`, `torchdiffeq 0.2.5`.

Next, in this order, each with a `python tests/run_tests.py` run because the
installer cannot be exercised from a static session:

1. **protobuf**: 3.20.3 has no cp312 wheel, so Python 3.12 runs the pure-Python
   backend, which is the code path of CVE-2025-4565 / CVE-2026-0994 (fixed in
   5.29.6+). The cap comes from `open-clip-torch==2.20.0`, which nothing in
   this repo imports at runtime (only `launch_utils.py` installs it);
   `open-clip-torch>=2.23` dropped the protobuf cap and 3.3.0 has no protobuf
   dependency at all. The blocker is `mediapipe` (installed by
   `forge_legacy_preprocessors`), which pins its own protobuf range; resolve
   the three together or drop open-clip.
2. **pytorch_lightning 1.9.4 -> 2.6.6** (or replace with a stub in
   `modules/safe.py`, it is only an unpickle target), which lifts the
   `setuptools<81` cap. 2.6.2/2.6.3 were compromised on PyPI; use 2.6.6.
3. **pydantic 2.13.x -> fastapi 0.141** (gradio, which held them back, is gone).
4. **transformers 5.27 + diffusers 0.43** (done; weekly minors keep shipping breaks;
   test CLIP/T5 loading).
5. **torch 2.16 / torchvision 0.29 on CUDA 13.2** (done, for RTX 20-series
   cards and newer; it needs driver 580 or newer and adds Blackwell). CUDA 13
   dropped Pascal and Volta, so GTX 10-series cards and older stay on torch
   2.13 with CUDA 12.6; `card_setup.py` picks between the two. Measured on
   the 2080 Ti: the same speed as 2.13, about 120 MB less card memory, the
   same pictures but for fine detail. `bitsandbytes` went to 0.51.0, which
   ships binaries for both.
6. **Python stays 3.12**: numpy 2.5 needs >= 3.12, 3.13 is workable once the
   above lands, 3.14 and free-threaded builds are not (no kernel wheels).

## New models worth adding (research summary, not implemented)

Ranked by quality gain x fits-in-11-GB x porting effort in this backend:

1. **Z-Image-Turbo / Z-Image-Omni-Base** (Alibaba, Apache-2.0, Nov 2025 /
   Jan 2026): 6B single-stream DiT, Qwen3-4B text encoder, Flux's 16-channel
   VAE; 8 steps at CFG 1. fp8 ~8 GB, GGUF ~6 GB. The de-facto Flux-dev
   replacement on consumer cards; ComfyUI PR #10892 is the reference.
   Cost: new model class + text-encoder path + LoRA key map.
2. **FLUX.2 [klein] 4B** (BFL, Apache-2.0, Jan 2026): text-to-image and
   multi-reference editing in one 4-step model, fp8 ~8-9 GB. Cost: Flux.2
   blocks, Qwen3 encoder, new 32-channel VAE (ComfyUI PR #11890).
3. **Chroma1-HD / Chroma1-Flash**: drop-in checkpoints for the Chroma path
   that already exists here.
4. **Guidance**: NAG (negative prompts for distilled CFG-1 models), APG, TCFG
   as further post-CFG functions like CFG-Zero*.
5. **Qwen-Image-Edit-2511**: best open editor, but 20B; needs Q3/Q2 GGUF plus
   the Lightning LoRA on 11 GB. Borderline.

## Sources

ComfyUI EasyCache PR #9496 and WaveSpeed FBCache (chengzeyi/Comfy-WaveSpeed);
Haoming02/sd-forge-blockcache measurements; ComfyUI fp16 accumulation PR
#6453; ComfyUI async-offload blog (2026-01-09); thu-ml/SageAttention and
woct0rdho wheels; triton-lang/triton-windows; nunchaku-ai/nunchaku releases;
madebyollin/sdxl-vae-fp16-fix; ComfyUI samplers (`comfy/k_diffusion/sampling.py`)
and PRs #6554 / #6731; WeichenFan/CFG-Zero-star; PyPI metadata and the
download.pytorch.org wheel indexes (2026-09-25); GitHub security advisories
for starlette, python-multipart, Pillow, protobuf, pytorch-lightning.
