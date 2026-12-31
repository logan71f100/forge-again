# forge-again

[![Release](https://img.shields.io/github/v/release/logan71f100/forge-again)](https://github.com/logan71f100/forge-again/releases/latest)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE.txt)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

**Stable Diffusion, SDXL, Flux and Chroma on your own graphics card, with a fast web page and a one-file install.**

forge-again is a fork of [Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) with a web UI of its own instead of Gradio, on current Python and Hugging Face libraries. Like the original, it is made for **ordinary graphics cards with little memory**: big models run on an 11 GB card, because weights that do not fit are swapped to system RAM and the memory kept free for each run follows your card and the picture size.

- **A page that stays fast.** No Gradio. A click is handled in the browser unless the server is needed.
- **Nothing gets lost.** Refresh the page or lose the network, and the running picture is still there. Your settings also survive a restart of the server.
- **One command to install.** Run `start.bat` (or `start.sh`) and it sets up everything it needs, Python included.
- **An assistant that uses the page for you.** It runs on your own machine and can change settings, write prompts, generate and judge the result.

## Screenshots

![The txt2img tab with a finished picture](docs/images/ui-overview.png)
*The main page: SD 1.5, SDXL and Flux are one click apart, and only the settings that work with the chosen model are shown.*

![The assistant changing the prompt](docs/images/ai-assistant.png)
*The assistant changes the prompt and generates. It moves itself out of the card's memory while a picture is made, then comes back with the conversation intact.*

![The Replacer tab](docs/images/replacer.png)
*Replacer: name a thing in the picture, say what should be there instead, and it finds, masks and repaints it.*

## Features

Everything Forge and A1111 do is here: txt2img, img2img, inpainting and outpainting, ControlNet, LoRA, textual inversion, hires fix, X/Y/Z plot, prompt weights, styles, the Extras upscalers and face restoration, a full REST API, and extensions. The [A1111 feature showcase](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features) has the long list. What follows is what this fork adds or changes.

## What's different from upstream Forge

### The page

- **Its own web UI, without Gradio** (upstream: Gradio 4.40). Forge serves the page itself. Tabs are built when they are first opened, and pictures are sent once.
- **Runs belong to the server, not to the browser tab.** Refresh the page or lose the connection, and the picture is still there when you come back. Interrupt and Esc stop the picture of the tab you are on, not somebody else's.
- **Settings are remembered.** A refresh changes nothing on screen, **Restore last session** brings them back in a new window, and **Presets** save them under a name. Profiles from earlier versions are listed there too.
- **Modes** (SD 1.5, SDXL, Flux): one click switches the model, its VAE and text encoders, and the defaults, without a restart.
- **Only the settings that do something.** What the chosen model ignores is hidden.
- **Errors explain themselves.** Known errors get a plain tip and point at the control at fault, and hints under the picture say when a setting works against you. Both are lists that are easy to add to: `modules/error_tips.py` and `modules/generation_hints.py`.
- **Extensions keep working** if they build their controls with `import gradio as gr`: Forge answers to that name (`modules_forge/fastui/`). [PORTING.md](PORTING.md) says what is and is not covered.

### ControlNet

- **Works with Flux and Chroma** as well as SD 1.5 and SDXL.
- **Asks before it downloads.** Choose a function whose model is missing, and it offers a recommended one. Nothing is fetched for functions you never use, and your own models work as before.

### Models and memory

- **Low-bits storage follows your card.** On *Automatic*, a model that cannot fit in fp16 is stored as float8, and one that fits keeps full quality. Checkpoints that are already quantized (GGUF, nf4, fp4) keep their own format, and LoRAs also work on GGUF types that cannot be re-quantized.
- **Speed boost** (First Block Cache) in the top bar, on by default in Flux mode. See [docs/performance.md](docs/performance.md).

### Included tools

- **Assistant**: a chat panel that reads and drives the page through a vision model on your own machine, served by [llama.cpp](https://github.com/ggml-org/llama.cpp). On Windows with an NVIDIA card it works out of the box: a patched `llama-server` is in `forge-llm/`, with the `/sleep` and `/wake` calls that free its memory while Forge generates. Linux and macOS build it on the first run (needs `git`, `cmake` and a C compiler, and is skipped without them): CUDA on NVIDIA, Vulkan on AMD, Metal on macOS. The model (Qwen3.8 9B, ~7.5 GB) downloads on the first launch; set `FORGE_NO_LLM=1` beforehand if you do not want it. Settings → AI Assistant lets you use another GGUF, your own server or the Claude API. The [patch and build instructions](forge-llm/patches) are included.
- **Replacer** with batch modes and prompt chips you can edit, and **Segment Anything**, which it uses to find things. See the credits.

### Under the hood

- **Current libraries**: Python 3.12, PyTorch 2.16 on CUDA 13, transformers 5, numpy 2, Pillow 12, diffusers 0.44.
- **Installs itself**: the launcher downloads a portable Python, builds the environment and starts. A fresh clone needs no Python on the system, and running it again skips what is done.

## Performance

See [docs/performance.md](docs/performance.md) for what makes generation faster on an 11 GB card (First Block Cache, FlashAttention on RTX 20-series cards, INT8 math for GGUF models, the new samplers, CFG-Zero*, the launch flags and swap settings), what is not worth trying on Turing-class GPUs, and the dependency roadmap.

## Requirements

- **Windows 10/11** (tested — this is the development platform), **Linux x86_64**, or **macOS** (best-effort, untested). Each has its own single self-contained launcher; the bootstrap uses `curl` and `tar`, built into Windows 10+ and standard on Linux/macOS.
- **NVIDIA or AMD GPU**. On NVIDIA (Windows/Linux) the launcher reads the card and installs the PyTorch build for it: PyTorch 2.16 on CUDA 13 for RTX 20-series cards and newer, which needs **NVIDIA driver 580 or newer** (with an older driver the launcher stops and asks you to update it), and PyTorch 2.13 on CUDA 12.6 for GTX 10-series cards and older. `python card_setup.py show` prints what it found. AMD (Linux) is auto-detected and installs the ROCm 7.1 wheels — no system ROCm needed, the wheels bundle their runtime. Developed and verified on 11 GB-class NVIDIA hardware and on an AMD Strix Point iGPU. Everything (including flux and the AI assistant's 9B vision model) runs on 11 GB via offloading and VRAM-hibernate, just slower — more VRAM helps. macOS uses PyTorch's MPS backend (untested).
- Disk: ~12 GB for Python + dependencies, plus your Stable Diffusion checkpoints. The AI assistant downloads its ~7.5 GB vision model on first launch (skip with `FORGE_NO_LLM=1`); the bundled `llama-server` adds only ~75 MB (its CUDA math libs come from the PyTorch install). Point the assistant at a smaller GGUF in Settings for faster replies on limited VRAM.

## Quick start

Pick your platform — each guide has its own setup steps, caveats and recommendations:

| Platform | Guide | AI assistant | Status |
|---|---|---|---|
| **Windows** | [docs/install-windows.md](docs/install-windows.md) | prebuilt, works out of the box | ✅ **Verified** |
| **Docker** (any host + NVIDIA GPU) | [docs/install-docker.md](docs/install-docker.md) | opt-in, built from source in the image | ✅ **Verified** |
| **Linux** (native, NVIDIA or **AMD**) | [docs/install-linux.md](docs/install-linux.md) | built from the included patch on first run | ✅ **Verified** (AMD) |
| **macOS** | [docs/install-macos.md](docs/install-macos.md) | build from patch; hibernate untested on Metal | ⚠️ **Untested** |

"Verified" means it was actually built and run on that platform, not just expected to work.

**AMD GPUs work on Linux.** `start.sh` detects an AMD card and installs the ROCm
PyTorch build — those wheels bundle their own ROCm runtime, so no system ROCm
install is needed. Verified end to end on a **Strix Point iGPU (gfx1150)** under
Ubuntu 26.04: torch reports `2.13.0+rocm7.1` with the GPU as its device, and a
512×512 SD 1.5 generation completes in ~12 s. No `HSA_OVERRIDE_GFX_VERSION` is
needed — ROCm 7.1 supports gfx1150 directly. The AI assistant's `llama-server` is
compiled from source with the Vulkan backend on AMD (ggml-hip would need a full
system ROCm; ggml-vulkan needs only the Mesa driver you already have) — also
verified on the same iGPU: completions serve, and the `/sleep`+`/wake` hibernate cycle
preserves the KV cache (`cached_tokens` present on the post-wake request). One
honest note: how much memory `/sleep` actually frees on an iGPU (512 MB dedicated
VRAM + shared GTT) is unmeasured — the mechanism works; the savings figure was
measured on a discrete card.

**Get the code** — [**⬇ Download the latest release**](https://github.com/logan71f100/forge-again/releases/latest), or clone it:

```
git clone https://github.com/logan71f100/forge-again
```

Cloning is recommended: Forge uses git for extension management, updates and version
info, so a downloaded zip loses those (it still runs fine otherwise).

The short version:

```
cd forge-again
start.bat            # Windows        (optionally: start.bat sd|xl|flux)
./start.sh           # Linux
./start-macos.sh     # macOS (untested)
docker compose up -d # Docker         (any host with the NVIDIA Container Toolkit)
```

Each **native** launcher is fully self-contained: on first run it downloads a portable Python 3.12 (and, on Windows, a portable git if you don't have one), builds the venv, installs PyTorch and all dependencies (several GB), downloads the AI assistant's vision model (~7.5 GB, unless `FORGE_NO_LLM=1`), then starts the UI listening on `http://0.0.0.0:7860` (`--listen` is default; set `FORGE_PORT` to change the port, `FORGE_MODELS_DIR` to use an external models folder — default is `.\models`, and the LLM lands in `<models>\llm\`). A browser opens automatically (`FORGE_NO_BROWSER=1` to suppress). Re-runs skip completed steps and start in seconds. The **Docker** image works differently — dependencies are baked in at build time, so the container starts in ~30 s with no bootstrap; see [docs/install-docker.md](docs/install-docker.md).

You still supply your own Stable Diffusion checkpoints — those are not downloaded for you.
**[docs/first-models.md](docs/first-models.md) walks one complete working setup through step by
step**, with verified download links and sizes: any SD 1.5/SDXL checkpoint, or Chroma in flux
mode with the three sidecar files it needs — including which VAE link to avoid, because the
obvious one is gated and answers HTTP 401 in a way that reads as a broken install.

Model layout: checkpoints go in `models\checkpoints\sd|xl|flux\` (one folder per mode — the mode switcher scans the matching folder); LoRAs in `models\Lora`, VAEs in `models\VAE`, text encoders in `models\text_encoder`, upscalers in `models\ESRGAN`. Flux mode expects `ae.safetensors` in `models\VAE` and `clip_l.safetensors` + `t5xxl_fp8_e4m3fn.safetensors` in `models\text_encoder`. SAM/GroundingDINO detection models go in `extensions\sd-webui-segment-anything\models\sam` and `...\grounding-dino`.

> **Flux VRAM note (11 GB cards).** Flux weights load whole, so the checkpoint has
> to fit alongside the working memory the run needs. That reserve is not a fixed
> number: it is `max(your GPU Weights slider, an estimate from this run's
> resolution, batch and architecture)`, and it is capped so that reserving for
> activations can never push the weights themselves into CPU swap — the failure
> that turned a 30-second generation into a two-hour one. A q4 flux checkpoint
> generates 512×512 in ~23 s on an 11 GB card (verified). A ~9.4 GB Q6_K
> checkpoint leaves too little headroom and stalls with a `[Low GPU VRAM
> Warning]` — lower **GPU Weights** at the top of the page, or use a smaller
> quant. When a run genuinely cannot fit, it now says so under the image instead
> of thrashing silently. Note the `fill` checkpoints are *inpainting* models: use
> them from img2img/inpaint or Replacer, not plain txt2img.

## Launch arguments

The launchers pass these by default:

| argument | why |
|---|---|
| `--listen` | serve on all interfaces so other machines on your LAN can connect |
| `--port <FORGE_PORT>` | UI port, default 7860 |
| `--api` | enable the `/sdapi/v1/*` REST API (also used by the AI assistant) |
| `--no-half-vae` | avoids black-image VAE overflows |
| `--disable-xformers` | xformers isn't installed; PyTorch attention is used |
| `--skip-python-version-check` | the bundled Python is already the right one |
| `--ckpt-dir / --lora-dir / --vae-dir / --text-encoder-dir / --esrgan-models-path` | point model scanning at the layout above |

To add your own, either put them on a **single line in `extra-args.txt`** next to the launcher (the file is gitignored — create it), or set the **`FORGE_EXTRA_ARGS`** environment variable. Both are appended to every launch, including automatic restarts.

Commonly useful extras (`venv\Scripts\python.exe launch.py --help` lists everything):

| argument | effect |
|---|---|
| `--gradio-auth user:pass` | password-protect the UI (the name is kept from earlier versions) |
| `--api-auth user:pass` | password-protect the API |
| `--device-id 1` | pick a specific GPU |
| `--theme dark` / `--theme light` | force UI theme |
| `--no-hashing` | skip checkpoint hashing for faster model loads (infotexts lose the model hash) |
| `--loglevel DEBUG` | verbose server logging |

### NVIDIA performance flags (opt-in)

All off by default — add them via `extra-args.txt` / `FORGE_EXTRA_ARGS` if you want them:

| argument | effect |
|---|---|
| `--cudnn-benchmark` | let cuDNN autotune conv kernels. Faster when you generate at the same resolution repeatedly; each new resolution re-runs the autotune, and on a card running near full VRAM those trials can spill into system RAM and stall a VAE decode for minutes -- leave it off if you change sizes often (see [docs/performance.md](docs/performance.md)). |
| `--tf32` | TF32 matmul/conv math on RTX 30xx (Ampere) and newer — a solid speedup for a tiny, normally invisible precision loss. Ignored (with a note) on older GPUs. |
| `--use-sage-attention` | route attention through [SageAttention](https://github.com/thu-ml/SageAttention) (quantized attention kernels) if you've installed it into the venv (`pip install sageattention`). Falls back to PyTorch attention if it isn't installed or a mask is required. |

On an RTX 20-series card, the first start also installs [flash-attention-legacy](https://github.com/sirCamp/flash-attention-legacy), which does the attention of Chroma and Flux about 1.5 times as fast (3.5 MB; skip with `FORGE_NO_FLASH_KERNEL=1`, or add `--no-flash-legacy` to leave it unused). See [docs/performance.md](docs/performance.md).

Note: xformers is deliberately not used — PyTorch's built-in SDPA (flash + memory-efficient attention) is enabled automatically on NVIDIA and covers the same ground on torch ≥ 2.

## Credits

### Base projects

- **[lllyasviel / stable-diffusion-webui-forge](https://github.com/lllyasviel/stable-diffusion-webui-forge)** — the Forge backend and UI this fork is directly based on.
- **[AUTOMATIC1111 / stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui)** — the original WebUI that Forge itself is built on, along with its many contributors — see [A1111's credits](https://github.com/AUTOMATIC1111/stable-diffusion-webui#credits) for the full lineage.

### Included extensions

Both are included at a pinned upstream commit so their authors can see exactly what was taken; changes on top are limited to compatibility with this fork's newer stack (its own UI, transformers 5). They remain the work of their authors — if you are one of them and would like your component handled differently, please open an issue.

- **[light-and-ray / sd-webui-replacer](https://github.com/light-and-ray/sd-webui-replacer)** — folded at upstream [`aa46106`](https://github.com/light-and-ray/sd-webui-replacer/commit/aa46106) (upstream head at the time), plus changes to its UI and per-mode prompt-chip presets.
- **[continue-revolution / sd-webui-segment-anything](https://github.com/continue-revolution/sd-webui-segment-anything)** — folded at upstream [`982138c`](https://github.com/continue-revolution/sd-webui-segment-anything/commit/982138c) (upstream head at the time), plus transformers 5 compatibility fixes for its bundled GroundingDINO.

### Bundled components (via Forge / A1111)

- **[ControlNet](https://github.com/lllyasviel/ControlNet)** by lllyasviel, and the [sd-webui-controlnet](https://github.com/Mikubill/sd-webui-controlnet) extension by Mikubill that the integrated version derives from.
- **[k-diffusion](https://github.com/crowsonkb/k-diffusion)** by Katherine Crowson — samplers.
- **Stable Diffusion** by [Stability AI](https://stability.ai/) / CompVis / Runway; **SDXL** by Stability AI; **FLUX** by [Black Forest Labs](https://blackforestlabs.ai/).
- **[GFPGAN](https://github.com/TencentARC/GFPGAN)** (Tencent ARC), **[CodeFormer](https://github.com/sczhou/CodeFormer)** (S-Lab), **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** — face restoration and upscaling.
- The annotator/preprocessor implementations bundled under `extensions-builtin/forge_legacy_preprocessors` (MiDaS, ZoeDepth, OpenPose, OneFormer/detectron2 and others) — each from its original research project.

### Downloaded on first start, on RTX 20-series cards

- **[flash-attention-legacy](https://github.com/sirCamp/flash-attention-legacy)** by sirCamp (MIT) — FlashAttention for the cards the usual builds leave out. A copy compiled from its 1.1.0 source is kept with the forge-again releases and installed with its licence.

### Downloaded when INT8 math is first turned on

- **[comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen)** by Comfy Org (Apache-2.0) — the 8-bit kernels behind it, from PyPI.

### Models used by the detection pipeline

- **[Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything)** — Meta AI Research.
- **[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)** — IDEA-Research.
- **[BLIP](https://github.com/salesforce/BLIP)** — Salesforce, used for interrogation/captioning.
- Upscaler architectures are loaded through **[Spandrel](https://github.com/chaiNNer-org/spandrel)**.

Licenses for borrowed code can be found in the **Settings → Licenses** screen, and in the [`html/licenses.html`](html/licenses.html) file.

## Documentation

General usage is documented in the [A1111 wiki](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki) — most of it applies unchanged. Fork-specific internals (how the UI works, and what changed for transformers 5) are described in [PORTING.md](PORTING.md).

## Contributing

Issues and pull requests are welcome. If something renders wrong or crashes, include a screenshot and the console traceback — that is how most problems in this fork were found.

## License

AGPL-3.0, inherited from Stable Diffusion WebUI Forge — see [LICENSE.txt](LICENSE.txt). Licenses for bundled third-party code: [`html/licenses.html`](html/licenses.html).
