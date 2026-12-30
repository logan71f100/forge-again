# forge-again — Porting notes

> **Upstream status (surveyed 2026-07-26):** lllyasviel/stable-diffusion-webui-forge
> has been dormant since 2025-06-26 — our fork point (`dfdcbab6`) IS upstream's
> current HEAD, so there is nothing to sync inbound and upstream/main never needs
> re-auditing. The only living Forge lineage worth an occasional backend-fixes
> skim is Haoming02/sd-webui-forge-classic (`neo` branch). Automated sync is
> impossible anyway (this repo's history is a squashed orphan); recommended
> cadence is a twice-yearly `git ls-remote` check that upstream HEAD is still
> `dfdcbab6`, plus a skim of forge-classic.

How this fork brought a customized Forge install up to the current stack
(**transformers 5.27, huggingface-hub 2.x, diffusers, torch 2.13+cu126,
Python 3.12**), and how its web UI works. The port first went from Gradio 4.40 to
Gradio 6, and then left Gradio behind: the page, the server side of it and the
controls are now Forge's own.

## The UI (`modules_forge/fastui/`)

| part | what it does |
|---|---|
| `shim/gradio/` | the package that `import gradio` finds. Controls are plain data, and events are lists of inputs and outputs |
| `shim/gradio_imageslider/` | the same for the one add-on component that Spaces use |
| `engine.py` | runs an event handler and turns its results into data for the page |
| `server.py` | the page, its data and its files, over plain HTTP |
| `web/` | the page itself: no framework and no build step |

`use_own_controls()` puts `shim/` at the front of the import path before anything
else is imported, so scripts and extensions need no change. If the real gradio
package is installed as well, it is not used.

What to know when writing for it:
- A handler gets the values of its `inputs` and returns those of its `outputs`, as
  always. `queue=False` marks a quick one, which then does not wait behind a
  generation. `api_name=` and other options about gradio's transport are accepted
  and have no effect.
- `_js` / `js` handlers run in the page, with the names in `web/compat.js`
  (`gradioApp`, `onUiUpdate`, `onUiLoaded`, `switch_to_img2img`, `updateInput` and
  so on). There is one document, and no shadow root.
- A tab that is built inside `gr.render` is built once, when it is first opened, and
  is the same for every visitor. Values that depend on the moment belong in
  `main_entry.at_open()` or `follows_mode()`.
- Inside a `gr.render`, `Context.root_block` is **None**: use
  `gradio.context.get_blocks_context()`.
- An option that a control does not have is ignored, with a warning in the console.
- An extension's files in `javascript/` and its `style.css` are loaded as before.
  They cannot rely on gradio's own class names or on its Svelte components.
- Changes to `web/` and to extension scripts show after a refresh. Changes to Python
  need a restart.
- `--share` is gone, because it was a service of gradio. `--listen` with a VPN or a
  reverse proxy, or `--ngrok`, take its place.

## transformers 5 API changes
- `pkg_resources` gone (setuptools 81+) → `importlib.metadata`. Legacy deps
  (pytorch_lightning 1.9.4) still need it, so setuptools is pinned `<81`.
- `apply_chunking_to_forward` removed from `modeling_utils` (BLIP/interrogate
  paths hard-fail when invoked) → shimmed.
- `no_init_weights` moved `modeling_utils` → `transformers.initialization` and now
  takes no args (old `_enable=True` gone).
- **CLIPTextModel is flattened** — no more `.text_model` wrapper; embeddings /
  encoder / final_layer_norm are direct children. Breaks BOTH live access AND
  state-dict key matching (checkpoints still ship `text_model.`-prefixed keys, so a
  runtime key-remap is needed; do NOT rename the checkpoint-format string literals
  in the loaders). Fixed in `backend/loader.py` + `backend/text_processing/classic_engine.py`.
- `get_head_mask` removed and `get_extended_attention_mask`'s 3rd positional is now
  a dtype, not a device — patched in GroundingDINO's BERT (Segment Anything).

## Modernization ledger
| component | was | now |
|---|---|---|
| gradio | 4.40.0 | removed |
| huggingface-hub | 0.26.2 | 2.4+ |
| transformers | 4.46.1 | 5.27.1 |
| diffusers | 0.31.0 | 0.43.0 |
| accelerate | 0.31.0 | 1.14.0 |
| peft | 0.13.2 | 0.19.1 |
| fastapi | 0.104.1 | 0.1xx |
| torch | 2.3.1+cu121 | 2.13.0+cu126 |
| python | 3.10 | 3.12 |
