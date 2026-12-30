# Forge AI Assistant

A chat panel (the assistant button in the header) that puts a **local vision LLM** inside
Forge. It sees every setting on the open tab (txt2img, img2img, and extension tabs like
Replacer), can change them for you, look at your pictures, and make new ones, freeing the
graphics card for Forge while it works.

## Works out of the box

A patched `llama-server` (with `/sleep` + `/wake` fast VRAM-hibernate endpoints) is bundled
in `forge-llm/`, and the vision model (Qwen3.8 9B, ~7.5 GB) downloads automatically on the
first launch to `models/llm/`. Nothing to configure — open the assistant and go. Set `FORGE_NO_LLM=1`
before launching to skip the model download if you don't want the assistant, or point it at
a different GGUF, your own `llama-server`, or the Claude API under **Settings → AI Assistant**.
(The bundled binary is a Windows/CUDA build. On Linux/macOS the launcher **builds the patched
server for you on first run** — CUDA on NVIDIA, Vulkan on AMD, Metal on macOS — needing `git`,
`cmake` and a C compiler, and skipping the build gracefully if they're absent.)

## How it works

- **Backend** (`scripts/forge_ai_assistant.py`): adds `/forge-ai/*` API routes to Forge.
  Starts/stops the bundled `llama-server` as a subprocess, unloading the Forge model weights
  first so the LLM gets the VRAM. Chat is proxied to llama-server's OpenAI-compatible API.
- **Frontend** (`javascript/forge_ai_assistant.js`): the chat panel. The model is given a set of
  tools (`set`, `show_section`, `list_options`, `list_loras`, `get_image`, `generate`, `revert`,
  ...) that the browser carries out, and every request ends with the settings as they are at
  that moment. Sections that are switched off are listed in one line and opened on demand.
- **The VRAM hibernate**: your conversation lives in the browser, so when the LLM calls
  `generate` it can hibernate *itself* — freeing its VRAM while keeping its KV cache in RAM —
  let Forge generate, wake back up in ~1.5 s, and critique the result, without losing the chat.

## Usage

1. Launch Forge (`start.bat`). On first run the vision model downloads (~7.5 GB, once).
2. Open the assistant from the header.
3. Say what you want. The model starts by itself with the first message (or press **⏻**, or turn
   on auto-start in Settings). This unloads the Forge model, which comes back on the next generate.
4. A question gets an answer, a change gets made, and a picture is only made when you ask for
   one. Ask it to keep improving and it compares each picture with the best so far, unaware of
   which is which, up to 10 pictures per request.
5. It sees your input picture and the newest result whenever they change (👁 turns that off).
6. **⏹** while it works stops it.

Settings live under **Settings → AI Assistant**: provider (local `llama-server` or the Claude
API), model, thinking before answering, task guidance, your own per-checkpoint notes, binary/model paths, launch args,
max tokens, and temperature.

## Vision

Image feedback ("does this look right?") needs a **multimodal** model — one with a
`mmproj-*.gguf` vision projector alongside the main GGUF. The default is **Qwen3.8 9B**
(Q5_K_M + `mmproj-f16`), which fits an 11 GB card whole. To use a different vision model, drop
its GGUF and sibling `mmproj-*.gguf` into a subfolder of the models dir and pick it in the chat
dropdown; the extension finds the mmproj and passes `--mmproj` automatically. The model should
support tool calls; one that does not can still write them as JSON in its answer.

Without a vision model everything else still works; the assistant is told to admit it can't see
images rather than hallucinate.

## Notes / limits

- The `generate` tool waits on `/sdapi/v1/progress`, so it works with long jobs (Replacer,
  upscales) too.
- The model is stopped by the PID listening on the API port, so nothing else is touched.
