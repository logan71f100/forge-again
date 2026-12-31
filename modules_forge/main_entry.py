import os
import torch
import gradio as gr

from gradio.context import Context
from modules import (
    shared_items,
    shared,
    ui_common,
    sd_models,
    processing,
    infotext_utils,
    paths,
)
from modules.call_queue import queue_lock
from modules_forge import main_thread
from backend import memory_management, stream
from backend.args import dynamic_args


total_vram = int(memory_management.total_vram)

ui_forge_preset: gr.Radio = None

ui_checkpoint: gr.Dropdown = None
ui_vae: gr.Dropdown = None
ui_clip_skip: gr.Slider = None

ui_forge_unet_storage_dtype_options: gr.Radio = None
ui_forge_async_loading: gr.Radio = None
ui_forge_pin_shared_memory: gr.Radio = None
ui_forge_inference_memory: gr.Slider = None
# First Block Cache: enabled, threshold, start, end, max_consecutive -- the script's
# argument order. One set for both tabs: the script hands these out as its controls.
ui_speed_boost: list = None


forge_unet_storage_dtype_options = {
    "Automatic": (None, False),
    "Automatic (fp16 LoRA)": (None, True),
    "bnb-nf4": ("nf4", False),
    "bnb-nf4 (fp16 LoRA)": ("nf4", True),
    "float8-e4m3fn": (torch.float8_e4m3fn, False),
    "float8-e4m3fn (fp16 LoRA)": (torch.float8_e4m3fn, True),
    "bnb-fp4": ("fp4", False),
    "bnb-fp4 (fp16 LoRA)": ("fp4", True),
    "float8-e5m2": (torch.float8_e5m2, False),
    "float8-e5m2 (fp16 LoRA)": (torch.float8_e5m2, True),
    "INT8 math (GGUF)": ("int8", False),
}

module_list = {}

SPEED_LEVELS = {"Light": 0.08, "Balanced": 0.12, "Fast": 0.2}
SPEED_CHOICES = [
    ("Off: every step in full", "Off"),
    ("Light: smallest change to the picture", "Light"),
    ("Balanced: recommended for Flux", "Balanced"),
    ("Fast: may lose fine detail", "Fast"),
]


def make_speed_boost_controls():
    """The one shared set, built detached: the top bar renders them and the First Block
    Cache script only needs the values, so neither side can draw a second copy.
    Whichever is built first creates them. The labels are what saved profiles,
    sessions and the API know these by, so they must not change.
    """
    global ui_speed_boost
    if ui_speed_boost is None:
        ui_speed_boost = [
            gr.Checkbox(
                False, label="First Block Cache", elem_classes=["fh-sr"], render=False
            ),
            gr.Slider(
                label="Residual difference threshold",
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                value=0.12,
                render=False,
            ),
            gr.Slider(
                label="Start (fraction of the run)",
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                value=0.15,
                render=False,
            ),
            gr.Slider(
                label="End (fraction of the run)",
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                value=1.0,
                render=False,
            ),
            gr.Slider(
                label="Max consecutive skips",
                minimum=-1,
                maximum=10,
                step=1,
                value=-1,
                render=False,
            ),
        ]
    return ui_speed_boost


def speed_boost_values(level):
    """Values for ui_speed_boost at `level`; None = leave that control alone."""
    if level == "Off":
        return [False, None, None, None, None]
    if level in SPEED_LEVELS:
        return [True, SPEED_LEVELS[level], 0.15, 1.0, -1]
    return [None] * 5


def speed_boost_level(enabled, *values):
    if not enabled:
        return "Off"
    for level in SPEED_LEVELS:
        if all(
            abs(a - b) < 1e-6 for a, b in zip(values, speed_boost_values(level)[1:])
        ):
            return level
    return "Custom"


def _updates(values):
    return [gr.update() if v is None else gr.update(value=v) for v in values]


def free_gpu_memory():
    if shared.state.job or shared.state.job_count:
        return "Busy, try again after"

    def unload():
        memory_management.unload_all_models()
        memory_management.soft_empty_cache(force=True)

    with queue_lock:
        main_thread.run_and_wait_result(unload)
    return "Memory freed"


def _panel_button(title, summary_id, meter=False):
    bar = '<span class="fh-meter"><i></i></span>' if meter else ""
    return gr.HTML(
        f'<button type="button" class="fh-open" aria-expanded="false"><span><small>{title}</small>'
        f'<b id="{summary_id}"></b>{bar}</span></button>'
    )


DISTILLED_INERT_KEYS = ("chroma", "schnell")


def checkpoint_ignores_distilled(name=None):
    """True when Distilled CFG Scale cannot change the picture for the selected model:
    Chroma dropped its guidance embed (real CFG only) and Schnell is guidance-distilled at
    a fixed value. Measured identical pixels for Chroma at CFG 1 and CFG 4.

    Matched on the checkpoint name on purpose: while the UI is being built, or a checkpoint
    change is in flight, the loaded model object is still the previous model's. Only flux
    mode offers the slider at all, so other modes report False and change nothing.
    """
    if shared.opts.forge_preset != "flux":
        return False
    if name is None:
        name = getattr(shared.opts, "sd_model_checkpoint", "") or ""
    low = str(name).lower()
    return any(k in low for k in DISTILLED_INERT_KEYS)


def _heading(title, hint, mode=""):
    return gr.HTML(f"<b>{title}</b><p>{hint}</p>", elem_classes=["fh-head", mode])


def bind_to_opts(comp, k, save=False, callback=None):
    def on_change(v):
        shared.opts.set(k, v)
        if save:
            shared.opts.save(shared.config_filename)
        if callback is not None:
            callback()
        return

    comp.change(on_change, inputs=[comp], queue=False, show_progress=False)
    return


def make_checkpoint_manager_ui():
    """The top bar. Controls keep the labels saved profiles, sessions and the
    assistant know them by; the plainer names come from headings and style.css.
    Panels are closed by the page, never with visible=False."""
    global \
        ui_checkpoint, \
        ui_vae, \
        ui_clip_skip, \
        ui_forge_unet_storage_dtype_options, \
        ui_forge_async_loading, \
        ui_forge_pin_shared_memory, \
        ui_forge_inference_memory, \
        ui_forge_preset, \
        ui_speed_boost

    ckpt_list, vae_list = refresh_models()
    select_installed_models()

    with gr.Column(elem_classes=["fh-mode"], min_width=0):
        ui_forge_preset = gr.Radio(
            label="UI",
            value=lambda: shared.opts.forge_preset,
            choices=["sd", "xl", "flux"],
            elem_id="forge_ui_preset",
        )

    with gr.Row(elem_classes=["fh-model"]):
        ui_checkpoint = gr.Dropdown(
            value=lambda: shared.opts.sd_model_checkpoint,
            label="Checkpoint",
            elem_classes=["model_selection"],
            choices=ckpt_list,
            # tolerate a value that is transiently not in `choices`: during an in-place
            # mode switch the choices list is repopulated for the new mode while the
            # dropdown's .change fires; checkpoint_change resolves aliases itself, so
            # strict membership validation would otherwise raise a preprocess Error.
            allow_custom_value=True,
        )
        refresh_button = ui_common.ToolButton(
            value=ui_common.refresh_symbol,
            elem_id="forge_refresh_checkpoint",
            tooltip="Rescan the model folders",
        )

    with gr.Column(elem_classes=["fh-wrap"], min_width=0):
        _panel_button("VAE and text encoders", "fh_parts_sum")
        with gr.Column(elem_classes=["fh-pop"]):
            _heading(
                "VAE and text encoders",
                "Leave empty to use the ones built into the model. Flux needs all three of its files.",
            )
            ui_vae = gr.Dropdown(
                value=lambda: [
                    os.path.basename(x) for x in shared.opts.forge_additional_modules
                ],
                multiselect=True,
                label="VAE / Text Encoder",
                elem_id="forge_vae_te",
                choices=vae_list,
                # flux's modules live under the shared FORGE_MODELS_DIR, not this project's
                # models_path, so their basenames are not in the scanned `choices`; allow them
                # so an in-place flux switch can display the active modules as tokens.
                allow_custom_value=True,
            )

    def gr_refresh_models():
        a, b = refresh_models()
        if select_installed_models():
            return (
                gr.update(choices=a, value=selected_checkpoint_tile()),
                gr.update(
                    choices=b,
                    value=[
                        os.path.basename(x)
                        for x in shared.opts.forge_additional_modules
                    ],
                ),
            )
        return gr.update(choices=a), gr.update(choices=b)

    refresh_button.click(
        fn=gr_refresh_models,
        inputs=[],
        outputs=[ui_checkpoint, ui_vae],
        show_progress=False,
        queue=False,
    )
    Context.root_block.load(
        fn=gr_refresh_models,
        inputs=[],
        outputs=[ui_checkpoint, ui_vae],
        show_progress=False,
        queue=False,
    )

    with gr.Column(elem_classes=["fh-wrap"], min_width=0):
        _panel_button("Speed and memory", "fh_mem_sum", meter=True)
        with gr.Column(elem_classes=["fh-pop"]):
            _heading(
                "GPU memory for the model",
                'The rest is kept free for making the image. Was "GPU Weights (MB)".',
                "fh-gpu",
            )
            ui_forge_inference_memory = gr.Slider(
                label="GPU Weights (MB)",
                elem_id="forge_gpu_weights",
                value=lambda: total_vram - shared.opts.forge_inference_memory,
                minimum=0,
                maximum=int(memory_management.total_vram),
                step=1,
            )
            gr.HTML(
                '<p id="fh_mem_split"></p><p id="fh_mem_low" role="status" hidden>Too little left for making the image. Generation can be about 10 times slower.</p>',
                elem_classes=["fh-gpu", "fh-note"],
            )
            gr.HTML(
                '<b>Recent images</b><table><thead><tr><th>Size</th><th>Kept free</th><th>Peak use</th></tr></thead><tbody id="fh_runs"></tbody></table>'
                "<p>Forge checks this before every image and keeps more memory free when a big one needs it.</p>",
                elem_classes=["fh-head"],
            )

            _heading(
                "Model precision",
                'Lower precision uses less memory. "INT8 math" makes GGUF Flux and Chroma models faster '
                'for a slightly different picture; its first use downloads 95 MB. Was "Diffusion in Low Bits".',
                "fh-gpu",
            )
            ui_forge_unet_storage_dtype_options = gr.Dropdown(
                label="Diffusion in Low Bits",
                value=lambda: shared.opts.forge_unet_storage_dtype,
                choices=list(forge_unet_storage_dtype_options.keys()),
            )
            _heading(
                "When the model doesn't fit",
                'How the overflow is moved to the GPU. Was "Swap Method".',
                "fh-flux",
            )
            ui_forge_async_loading = gr.Radio(
                label="Swap Method",
                value=lambda: shared.opts.forge_async_loading,
                choices=["Queue", "Async"],
            )
            _heading("Where the overflow waits", 'Was "Swap Location".', "fh-flux")
            ui_forge_pin_shared_memory = gr.Radio(
                label="Swap Location",
                value=lambda: shared.opts.forge_pin_shared_memory,
                choices=["CPU", "Shared"],
            )
            _heading(
                "Clip skip", "Leave at 1 unless the model's page asks for 2.", "fh-sd"
            )
            ui_clip_skip = gr.Slider(
                label="Clip skip",
                value=lambda: shared.opts.CLIP_stop_at_last_layers,
                **{"minimum": 1, "maximum": 12, "step": 1},
            )

            _heading(
                "Speed boost",
                'Skips most of the work on steps where the picture has barely changed. Was "First Block Cache" on each tab.',
            )
            # derived from the controls below, so it is not a setting of its own
            boost_level = gr.Dropdown(
                label="Speed boost",
                value="Off",
                choices=SPEED_CHOICES,
                allow_custom_value=True,
                elem_id="forge_boost_level",
                elem_classes=["fh-derived"],
            )
            gr.HTML(
                '<button type="button" class="fh-tune-toggle" aria-expanded="false">Fine-tune</button>',
                elem_classes=["fh-tune-row"],
            )
            with gr.Column(elem_classes=["fh-tune"]):
                ui_speed_boost = make_speed_boost_controls()
                ui_speed_boost[0].render()
                for comp, (title, hint) in zip(
                    ui_speed_boost[1:],
                    (
                        (
                            "Skip when the change is under",
                            'Higher is faster and loses more detail. Was "Residual difference threshold".',
                        ),
                        (
                            "Start skipping at",
                            'The first steps set the composition, so they run in full. 0.15 is 15% of the steps. '
                            'With the Heun sampler on Chroma, 0 is faster and changes next to nothing. Was "Start".',
                        ),
                        (
                            "Stop skipping at",
                            'Lower it to run the last steps in full. Was "End".',
                        ),
                        (
                            "Most skips in a row",
                            'Set a limit if you see repeating texture. -1 is no limit. Was "Max consecutive skips".',
                        ),
                    ),
                ):
                    _heading(title, hint)
                    comp.render()

    boost_level.input(
        lambda level: _updates(speed_boost_values(level)),
        inputs=[boost_level],
        outputs=ui_speed_boost,
        queue=False,
        show_progress=False,
    )
    for comp in ui_speed_boost:
        comp.change(
            speed_boost_level,
            inputs=ui_speed_boost,
            outputs=[boost_level],
            queue=False,
            show_progress=False,
        )

    free_button = gr.Button(
        "Free GPU memory",
        elem_id="forge_free_memory",
        elem_classes=["fh-tool"],
        min_width=0,
    )
    free_button.click(
        free_gpu_memory, outputs=[free_button], queue=False, show_progress=False
    ).then(
        fn=None,
        js="() => new Promise(r => setTimeout(() => r('Free GPU memory'), 2500))",
        outputs=[free_button],
    )

    bind_to_opts(
        ui_forge_unet_storage_dtype_options,
        "forge_unet_storage_dtype",
        save=True,
        callback=refresh_model_loading_parameters,
    )

    mem_comps = [
        ui_forge_inference_memory,
        ui_forge_async_loading,
        ui_forge_pin_shared_memory,
    ]

    ui_forge_inference_memory.change(
        ui_refresh_memory_management_settings,
        inputs=mem_comps,
        queue=False,
        show_progress=False,
    )
    ui_forge_async_loading.change(
        ui_refresh_memory_management_settings,
        inputs=mem_comps,
        queue=False,
        show_progress=False,
    )
    ui_forge_pin_shared_memory.change(
        ui_refresh_memory_management_settings,
        inputs=mem_comps,
        queue=False,
        show_progress=False,
    )

    Context.root_block.load(
        ui_refresh_memory_management_settings,
        inputs=mem_comps,
        queue=False,
        show_progress=False,
    )

    bind_to_opts(ui_clip_skip, "CLIP_stop_at_last_layers", save=True)

    ui_checkpoint.change(checkpoint_change, inputs=[ui_checkpoint], queue=False, show_progress=False)
    ui_vae.change(modules_change, inputs=[ui_vae], queue=False, show_progress=False)

    return


def find_files_with_extensions(base_path, extensions):
    found_files = {}
    for root, _, files in os.walk(base_path):
        for file in files:
            if any(file.endswith(ext) for ext in extensions):
                full_path = os.path.join(root, file)
                found_files[file] = full_path
    return found_files


def refresh_models():
    global module_list

    shared_items.refresh_checkpoints()
    ckpt_list = shared_items.list_checkpoint_tiles(
        shared.opts.sd_checkpoint_dropdown_use_short
    )

    file_extensions = ["ckpt", "pt", "bin", "safetensors", "gguf"]

    module_list.clear()

    module_paths = [
        os.path.abspath(os.path.join(paths.models_path, "VAE")),
        os.path.abspath(os.path.join(paths.models_path, "text_encoder")),
    ]

    if isinstance(shared.cmd_opts.vae_dir, str):
        module_paths.append(os.path.abspath(shared.cmd_opts.vae_dir))
    if isinstance(shared.cmd_opts.text_encoder_dir, str):
        module_paths.append(os.path.abspath(shared.cmd_opts.text_encoder_dir))

    for vae_path in module_paths:
        vae_files = find_files_with_extensions(vae_path, file_extensions)
        module_list.update(vae_files)

    return ckpt_list, module_list.keys()


def selected_checkpoint_tile():
    """The selected checkpoint spelled exactly as the dropdown lists it, or None."""
    info = sd_models.checkpoint_aliases.get(shared.opts.sd_model_checkpoint)
    if info is None:
        return None
    return (
        info.short_title if shared.opts.sd_checkpoint_dropdown_use_short else info.name
    )


def select_installed_models():
    """Replace a selection that is not installed with one that is. Covers a fresh
    install (nothing selected until the first download) and deleted files.
    Returns True if the selection changed."""
    sm = _load_set_mode()
    mode = shared.opts.forge_preset if shared.opts.forge_preset in sm.MODELS else "xl"
    changed = False

    if (
        sd_models.checkpoints_list
        and shared.opts.sd_model_checkpoint not in sd_models.checkpoint_aliases
    ):
        last = (shared.opts.data.get("forge_mode_checkpoints") or {}).get(mode)
        name = sm.pick_checkpoint(mode, last)
        if name not in sd_models.checkpoint_aliases:  # e.g. a custom --ckpt-dir
            name = next(iter(sd_models.checkpoints_list.values())).name
        changed = shared.opts.set("sd_model_checkpoint", name)

    if mode == "flux" and not all(
        os.path.exists(x) for x in shared.opts.forge_additional_modules or [""]
    ):
        changed = (
            shared.opts.set("forge_additional_modules", sm.installed_modules(mode))
            or changed
        )

    if changed:
        shared.opts.save(shared.config_filename)
        refresh_model_loading_parameters()
    return changed


def ui_refresh_memory_management_settings(
    model_memory, async_loading, pin_shared_memory
):
    """Passes precalculated 'model_memory' from "GPU Weights" UI slider (skip redundant calculation)"""
    refresh_memory_management_settings(
        async_loading=async_loading,
        pin_shared_memory=pin_shared_memory,
        model_memory=model_memory,  # Use model_memory directly from UI slider value
    )


def refresh_memory_management_settings(
    async_loading=None, inference_memory=None, pin_shared_memory=None, model_memory=None
):
    # Fallback to defaults if values are not passed
    async_loading = (
        async_loading if async_loading is not None else shared.opts.forge_async_loading
    )
    inference_memory = (
        inference_memory
        if inference_memory is not None
        else shared.opts.forge_inference_memory
    )
    pin_shared_memory = (
        pin_shared_memory
        if pin_shared_memory is not None
        else shared.opts.forge_pin_shared_memory
    )

    # If model_memory is provided, calculate inference memory accordingly, otherwise use inference_memory directly
    if model_memory is None:
        model_memory = total_vram - inference_memory
    else:
        inference_memory = total_vram - model_memory

    shared.opts.set("forge_async_loading", async_loading)
    shared.opts.set("forge_inference_memory", inference_memory)
    shared.opts.set("forge_pin_shared_memory", pin_shared_memory)

    stream.stream_activated = async_loading == "Async"
    memory_management.current_inference_memory = (
        inference_memory * 1024 * 1024
    )  # Convert MB to bytes
    memory_management.PIN_SHARED_MEMORY = pin_shared_memory == "Shared"

    log_dict = dict(
        stream=stream.should_use_stream(),
        inference_memory=memory_management.minimum_inference_memory() / (1024 * 1024),
        pin_shared_memory=memory_management.PIN_SHARED_MEMORY,
    )

    print(f"Environment vars changed: {log_dict}")

    if inference_memory < min(512, total_vram * 0.05):
        print("------------------")
        print(
            f"[Low VRAM Warning] You just set Forge to use 100% GPU memory ({model_memory:.2f} MB) to load model weights."
        )
        print(
            "[Low VRAM Warning] This means you will have 0% GPU memory (0.00 MB) to do matrix computation. Computations may fallback to CPU or go Out of Memory."
        )
        print("[Low VRAM Warning] In many cases, image generation will be 10x slower.")
        print(
            "[Low VRAM Warning] To solve the problem, you can lower 'GPU memory for the model' (was GPU Weights) under 'Speed and memory' at the top of the page."
        )
        print("[Low VRAM Warning] The slider is there in SDXL and Flux mode.")
        print("[Low VRAM Warning] Make sure that you know what you are testing.")
        print("------------------")
    else:
        compute_percentage = (inference_memory / total_vram) * 100.0
        print(
            f"[GPU Setting] You will use {(100 - compute_percentage):.2f}% GPU memory ({model_memory:.2f} MB) to load weights, and use {compute_percentage:.2f}% GPU memory ({inference_memory:.2f} MB) to do matrix computation."
        )

    processing.need_global_unload = True
    return


def refresh_model_loading_parameters():
    from modules.sd_models import select_checkpoint, model_data

    checkpoint_info = select_checkpoint()

    unet_storage_dtype, lora_fp16 = forge_unet_storage_dtype_options.get(
        shared.opts.forge_unet_storage_dtype, (None, False)
    )

    dynamic_args["online_lora"] = lora_fp16

    model_data.forge_loading_parameters = dict(
        checkpoint_info=checkpoint_info,
        additional_modules=shared.opts.forge_additional_modules,
        unet_storage_dtype=unet_storage_dtype,
    )

    print(f"Model selected: {model_data.forge_loading_parameters}")
    print(f"Using online LoRAs in FP16: {lora_fp16}")
    processing.need_global_unload = True

    return


def checkpoint_change(ckpt_name: str, save=True, refresh=True):
    """checkpoint name can be a number of valid aliases. Returns True if checkpoint changed."""
    new_ckpt_info = sd_models.get_closet_checkpoint_match(ckpt_name)
    current_ckpt_info = sd_models.get_closet_checkpoint_match(
        shared.opts.data.get("sd_model_checkpoint", "")
    )
    if new_ckpt_info == current_ckpt_info:
        return False

    shared.opts.set("sd_model_checkpoint", ckpt_name)

    if save:
        shared.opts.save(shared.config_filename)
    if refresh:
        refresh_model_loading_parameters()
    return True


def modules_change(module_values: list, save=True, refresh=True) -> bool:
    """module values may be provided as file paths, or just the module names. Returns True if modules changed."""
    # MODE GUARD: the flux trio (ae/clip_l/t5xxl) is resolvable from every mode
    # because --vae-dir/--text-encoder-dir point at the shared dirs -- so a stale
    # flux-era dropdown value (session restore, gradio-6 remount, unordered
    # queue=False event) could write flux modules into an sd/xl config. That
    # loads flux's 16-channel VAE into an SD/XL model: garbage/white decodes at
    # best, 'size mismatch for IntegratedAutoencoderKL' at worst.
    flux_only = set()
    try:
        sm = _load_set_mode()
        flux_only = {
            os.path.basename(p).lower()
            for p in sm.MODELS["flux"]["mods"] + sm.installed_modules("flux")
        }
    except Exception:
        pass
    is_flux = getattr(shared.opts, "forge_preset", "xl") == "flux"
    modules = []
    for v in module_values:
        module_name = os.path.basename(
            v
        )  # If the input is a filepath, extract the file name
        if not is_flux and module_name.lower() in flux_only:
            print(
                f'[modules] dropping flux-only module {module_name!r} (current mode is {getattr(shared.opts, "forge_preset", "?")})'
            )
            continue
        if module_name in module_list:
            modules.append(module_list[module_name])

    # Symmetric stale-event protection: flux cannot run without its modules at
    # all, so an event that would CLEAR a non-empty flux module list is always
    # a stale replay (xl-era dropdown value arriving after a switch into flux),
    # never a valid user action. Selecting different non-empty values still works.
    if is_flux and not modules and shared.opts.data.get("forge_additional_modules"):
        print(
            "[modules] ignoring empty module list in flux mode (stale event; flux requires ae + text encoders)"
        )
        return False

    # skip further processing if value unchanged
    if sorted(modules) == sorted(shared.opts.data.get("forge_additional_modules", [])):
        return False

    shared.opts.set("forge_additional_modules", modules)

    if save:
        shared.opts.save(shared.config_filename)
    if refresh:
        refresh_model_loading_parameters()
    return True


def get_a1111_ui_component(tab, label):
    # LAZY IMG2IMG: when a tab body is deferred (built via gr.render on first select), its
    # add_paste_fields(tab, ...) has not run yet at forge_main_entry() time, so the tab key is
    # absent from paste_fields. Return None so the preset output_targets filtering below drops it
    # (the deferred body rebuilds fresh on preset change via full page reload). Eager tabs are
    # unaffected -- their key is present.
    tab_fields = infotext_utils.paste_fields.get(tab)
    if tab_fields is None:
        return None
    fields = tab_fields["fields"]
    for f in fields:
        if f.label == label or f.api == label:
            return f.component


def forge_main_entry():
    ui_txt2img_width = get_a1111_ui_component("txt2img", "Size-1")
    ui_txt2img_height = get_a1111_ui_component("txt2img", "Size-2")
    ui_txt2img_cfg = get_a1111_ui_component("txt2img", "CFG scale")
    ui_txt2img_distilled_cfg = get_a1111_ui_component("txt2img", "Distilled CFG Scale")
    ui_txt2img_sampler = get_a1111_ui_component("txt2img", "sampler_name")
    ui_txt2img_scheduler = get_a1111_ui_component("txt2img", "scheduler")

    ui_img2img_width = get_a1111_ui_component("img2img", "Size-1")
    ui_img2img_height = get_a1111_ui_component("img2img", "Size-2")
    ui_img2img_cfg = get_a1111_ui_component("img2img", "CFG scale")
    ui_img2img_distilled_cfg = get_a1111_ui_component("img2img", "Distilled CFG Scale")
    ui_img2img_sampler = get_a1111_ui_component("img2img", "sampler_name")
    ui_img2img_scheduler = get_a1111_ui_component("img2img", "scheduler")

    ui_txt2img_hr_cfg = get_a1111_ui_component("txt2img", "Hires CFG Scale")
    ui_txt2img_hr_distilled_cfg = get_a1111_ui_component(
        "txt2img", "Hires Distilled CFG Scale"
    )

    output_targets = [
        ui_vae,
        ui_clip_skip,
        ui_forge_unet_storage_dtype_options,
        ui_forge_async_loading,
        ui_forge_pin_shared_memory,
        ui_forge_inference_memory,
        ui_txt2img_width,
        ui_img2img_width,
        ui_txt2img_height,
        ui_img2img_height,
        ui_txt2img_cfg,
        ui_img2img_cfg,
        ui_txt2img_distilled_cfg,
        ui_img2img_distilled_cfg,
        ui_txt2img_sampler,
        ui_img2img_sampler,
        ui_txt2img_scheduler,
        ui_img2img_scheduler,
        ui_txt2img_hr_cfg,
        ui_txt2img_hr_distilled_cfg,
    ]

    # The speed boost follows the mode like the controls above: Balanced for flux,
    # off for sd/xl (set_mode.MODELS[mode]["fbc"]). Appended AFTER the fixed
    # list so on_preset_change's positional returns stay aligned.
    output_targets += ui_speed_boost

    # LAZY IMG2IMG: when the img2img tab body is deferred (built via gr.render only on first tab
    # select), its 6 components above (ui_img2img_width/height/cfg/distilled_cfg/sampler/scheduler)
    # do not exist yet at UI-build time, so get_a1111_ui_component('img2img', ...) returns None.
    # The preset page-LOAD initializer (.load below) must only target components that exist right
    # now, so drop the None entries and filter on_preset_change's aligned return the same way.
    # When img2img is eager (all 20 present) this is a no-op. A preset CHANGE reloads the whole
    # page (see the js below), so a deferred img2img rebuilds fresh in the new mode and never needs
    # to be a live target here.
    _all_targets = output_targets
    _valid_target_idx = [i for i, c in enumerate(output_targets) if c is not None]
    output_targets = [output_targets[i] for i in _valid_target_idx]

    def _on_preset_change_filtered(preset=None):
        full = on_preset_change(preset)
        if full is None:
            return None
        fbc_on = bool(
            _load_set_mode().MODELS.get(shared.opts.forge_preset, {}).get("fbc", False)
        )
        full = list(full) + _updates(
            speed_boost_values("Balanced" if fbc_on else "Off")
        )
        if shared.opts.forge_preset == "flux" and is_chroma_name():
            # The mode's own values are for distilled Flux. Say what Chroma starts with
            # here too, or the picture depends on which of the two answers is last.
            for comp, kind in ((ui_txt2img_cfg, "cfg"), (ui_txt2img_scheduler, "scheduler")):
                if comp is not None:
                    i = next(i for i, c in enumerate(_all_targets) if c is comp)
                    full[i] = gr.update(value=chroma_start(kind, full[i]["value"]))
        return [full[i] for i in _valid_target_idx]

    # IN-PLACE mode switch (no restart, no page reload). Handlers on the same
    # trigger, run in registration order:
    #   1. preset_apply_and_refresh_checkpoint: writes files + pushes opts + repoints
    #      the checkpoint scan dir + hot-swaps the model, and returns the checkpoint
    #      + VAE dropdown updates (per-mode choices + this mode's defaults).
    #      NOTE (issue #11): this update is verified to land on every REAL (trusted)
    #      radio click, including repeated switches -- the harness guards it
    #      ("ui: mode switch refreshes checkpoint list"). Synthetic el.click()
    #      events from scripts can exhibit dropped updates after the first switch;
    #      only trusted clicks are supported.
    #   2. _on_preset_change_filtered: returns the main txt2img/img2img control updates,
    #      keyed off the forge_preset that handler #1 just set.
    #   3. clickLoraRefresh: refilters the extra-networks tabs.
    mode_applied = ui_forge_preset.change(
        preset_apply_and_refresh_checkpoint,
        inputs=[ui_forge_preset],
        outputs=[ui_checkpoint, ui_vae],
        queue=False,
        show_progress=False,
    )
    # AFTER it, not beside it: it reads the mode that the first one sets. Side by
    # side it answered with the values of the mode that was being left.
    global mode_followed
    mode_followed = mode_applied.then(
        _on_preset_change_filtered,
        inputs=[ui_forge_preset],
        outputs=output_targets,
        queue=False,
        show_progress=False,
    )
    ui_forge_preset.change(
        js="clickLoraRefresh", fn=None, queue=False, show_progress=False
    )

    # Chroma runs REAL CFG (its guidance embed was removed), so flux mode's
    # distilled default of 1.0 turns it to mush. When the checkpoint dropdown
    # lands on a chroma model, apply chroma-friendly settings; when leaving for
    # a distilled flux model, revert each one ONLY if it still sits at exactly
    # our chroma value -- a hand-tuned value survives both directions.
    #   CFG      <2  -> 4.0        (real CFG; 1.0 is pure blur)   back to 1.0
    #   scheduler Simple/Automatic -> Beta (converges better)     back to Simple
    #   steps    <26 -> 26         (chroma needs more than dev)   back to 20
    #   distilled slider hidden for chroma/schnell (the model ignores it)  shown again
    # Lazy img2img may leave its components None; wire what exists.
    ui_txt2img_steps = get_a1111_ui_component("txt2img", "Steps")
    ui_img2img_steps = get_a1111_ui_component("img2img", "Steps")
    chroma_targets = [
        (c, kind)
        for c, kind in (
            (ui_txt2img_cfg, "cfg"),
            (ui_img2img_cfg, "cfg"),
            (ui_txt2img_scheduler, "scheduler"),
            (ui_img2img_scheduler, "scheduler"),
            (ui_txt2img_steps, "steps"),
            (ui_img2img_steps, "steps"),
            (ui_txt2img_distilled_cfg, "distilled"),
            (ui_img2img_distilled_cfg, "distilled"),
            (ui_txt2img_hr_distilled_cfg, "distilled"),
        )
        if c is not None
    ]

    def _chroma_settings_bump(ckpt_name, was_chroma, *vals):
        is_chroma = "chroma" in (ckpt_name or "").lower()
        if was_chroma and is_chroma:
            # from one Chroma file to another: these settings are the user's by now
            return [gr.update() for _ in vals] + [True]
        out = _chroma_settings(ckpt_name, *vals)
        if was_chroma and shared.opts.forge_preset != "flux":
            # the new mode brings its own CFG and schedule, but says nothing about steps
            out = [
                gr.update(value=20) if kind == "steps" and val == CHROMA_STEPS else gr.update()
                for (_, kind), val in zip(chroma_targets, vals)
            ]
        return (out if isinstance(out, list) else [out]) + [is_chroma]

    def _chroma_settings(ckpt_name, *vals):
        if shared.opts.forge_preset != "flux":
            return [gr.update() for _ in vals] if len(vals) > 1 else gr.update()
        is_chroma = "chroma" in (ckpt_name or "").lower()
        out = []
        for (_, kind), val in zip(chroma_targets, vals):
            if kind == "cfg":
                if is_chroma and chroma_start(kind, val) != val:
                    out.append(gr.update(value=CHROMA_CFG))
                elif not is_chroma and val == CHROMA_CFG:
                    out.append(gr.update(value=1.0))
                else:
                    out.append(gr.update())
            elif kind == "scheduler":
                if is_chroma and chroma_start(kind, val) != val:
                    out.append(gr.update(value=CHROMA_SCHEDULER))
                elif not is_chroma and val == CHROMA_SCHEDULER:
                    out.append(gr.update(value="Simple"))
                else:
                    out.append(gr.update())
            elif kind == "distilled":
                # Chroma dropped its guidance embed (real CFG only) and Schnell is
                # guidance-distilled at a fixed value, so this slider cannot change
                # the picture -- measured: identical pixels at CFG 1 and CFG 4.
                # Name match, like the rules above; the true source is
                # sd_model.use_distilled_cfg_scale, which is still the previous
                # model's when .change fires.
                out.append(
                    gr.update(visible=not checkpoint_ignores_distilled(ckpt_name))
                )
            else:  # steps
                if is_chroma and (val or 0) < CHROMA_STEPS:
                    out.append(gr.update(value=CHROMA_STEPS))
                elif not is_chroma and val == CHROMA_STEPS:
                    out.append(gr.update(value=20))
                else:
                    out.append(gr.update())
        return out if len(out) > 1 else out[0]

    if chroma_targets:
        chroma_comps = [c for c, _ in chroma_targets]
        was_chroma = gr.State(False)
        ui_checkpoint.change(
            _chroma_settings_bump,
            inputs=[ui_checkpoint, was_chroma] + chroma_comps,
            outputs=chroma_comps + [was_chroma],
            queue=False,
            show_progress=False,
        )
        # A chroma checkpoint that is ALREADY selected when the page loads never
        # fires .change -- bump on page load too, or a fresh session starts
        # generating chroma at the distilled cfg 1.0 (pure blur).
        Context.root_block.load(
            _chroma_settings_bump,
            inputs=[ui_checkpoint, was_chroma] + chroma_comps,
            outputs=chroma_comps + [was_chroma],
            queue=False,
            show_progress=False,
        )
    Context.root_block.load(
        _on_preset_change_filtered,
        inputs=None,
        outputs=output_targets,
        queue=False,
        show_progress=False,
    )

    wire_followers()

    # Keep the Replacer profile file in sync with the launch preset. mode_profile.json
    # is only rewritten on an in-app preset switch (or by set_mode.py at start.sh time);
    # a plain launch straight into a mode (config forge_preset) would otherwise leave a
    # stale profile from a previous mode, handing Replacer the wrong defaults -- most
    # visibly flux inpainting washed out by the sd/xl distilled-guidance value (3.5)
    # instead of flux's ~30. This writes ONLY mode_profile.json (no config/ui rewrite).
    try:
        _load_set_mode().write_mode_profile(shared.opts.forge_preset)
    except Exception as e:
        print(f"[forge] could not sync Replacer mode profile: {e}")

    # The saved memory settings have to reach the loader here. Until now only the
    # page did that, when it loaded: a server used through the API alone kept a
    # 1 GB reserve and no send-ahead whatever config.json said, and sending it
    # the same values again changed nothing, because they matched the saved ones.
    refresh_memory_management_settings()
    refresh_model_loading_parameters()
    return


CHROMA_CFG = 4.0
CHROMA_SCHEDULER = "Beta"
CHROMA_STEPS = 26


def is_chroma_name(name=None):
    if name is None:
        name = getattr(shared.opts, "sd_model_checkpoint", "")
    return "chroma" in (name or "").lower()


def chroma_start(kind, value):
    """What Chroma starts with where `value` was meant for distilled Flux."""
    if kind == "cfg":
        return CHROMA_CFG if (value or 0) < 2 else value
    return CHROMA_SCHEDULER if value in ("Automatic", "Simple") else value


mode_followed = None        # the handler that puts a mode's values on the page
_followers = []             # (control, now, the part of the page it is in), until they are wired


def at_open(now):
    """For a tab that is built when it is first opened: `now()` returns {control: update},
    what is different from when it was built. Every page gets the same tab, so without this
    a page opened later shows the lists and values of the first one."""
    part = gr.context.LocalContext.renderable.get()
    if part is not None:
        before = part.at_open
        part.at_open = lambda: {**(before() if before else {}), **now()}


def follows_mode(control, now):
    """`now()` returns the update that makes `control` right for the mode Forge is in.
    It is used when a page opens and when the mode is changed."""
    _followers.append((control, now, gr.context.LocalContext.renderable.get()))
    return control


def wire_followers():
    """Connect the controls given to follows_mode() in the part that is being built."""
    part = gr.context.LocalContext.renderable.get()
    mine = [f for f in _followers if f[2] is part]
    _followers[:] = [f for f in _followers if f[2] is not part]
    if not mine or mode_followed is None:
        return
    controls = [f[0] for f in mine]

    def values():
        return [f[1]() for f in mine]

    def handler():
        out = values()
        return out if len(out) > 1 else out[0]

    mode_followed.then(handler, inputs=None, outputs=controls, queue=False, show_progress=False)
    if part is None:
        Context.root_block.load(handler, inputs=None, outputs=controls, queue=False, show_progress=False)
    else:
        at_open(lambda: dict(zip(controls, values())))


def follow_mode_in_img2img():
    """Make the img2img tab, built when it is first opened, follow the mode as txt2img does.
    """
    # place in what on_preset_change() returns -> control
    places = {7: "Size-1", 9: "Size-2", 11: "CFG scale", 13: "Distilled CFG Scale", 15: "sampler_name", 17: "scheduler"}
    comps = {i: get_a1111_ui_component("img2img", label) for i, label in places.items()}
    comps = {i: c for i, c in comps.items() if c is not None}
    if not comps or mode_followed is None:
        return

    distilled = comps.get(13)

    def useful(name=None):
        return shared.opts.forge_preset == "flux" and not checkpoint_ignores_distilled(name)

    def values():
        full = on_preset_change()
        return [full[i] for i in comps]

    negative = get_a1111_ui_component("img2img", "Negative prompt")

    def now():
        out = dict(zip(comps.values(), values()))
        if negative is not None and 11 in comps:
            out[negative] = {"interactive": out[comps[11]].get("value") != 1}   # not used at CFG 1
        return out

    mode_followed.then(values, inputs=None, outputs=list(comps.values()), queue=False, show_progress=False)
    at_open(now)
    wire_followers()
    if distilled is not None:
        ui_checkpoint.change(
            lambda name: gr.update(visible=useful(name)),
            inputs=[ui_checkpoint], outputs=[distilled], queue=False, show_progress=False)


_set_mode_module = None


def _load_set_mode():
    """Import THIS project's set_mode.py as a module (cached) so mode switching can
    reuse its file-writing + defaults tables in-process (no subprocess/restart)."""
    global _set_mode_module
    if _set_mode_module is None:
        import importlib.util
        from modules.paths_internal import script_path

        _path = os.path.join(script_path, "set_mode.py")
        _spec = importlib.util.spec_from_file_location("forge_set_mode", _path)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _set_mode_module = _mod
    return _set_mode_module


def _apply_mode_inplace(mode):
    """Switch mode LIVE, without restarting the process.

    - writes this project's config/ui/profile files (persists for the next launch)
    - pushes the model-affecting values into the live shared.opts
    - repoints the checkpoint scan dir to the mode's subfolder (keeps the dropdown
      per-mode) and rescans
    - hot-swaps flux modules + checkpoint (both flag need_global_unload, so the new
      model loads on the next generation -- the only unavoidable cost)

    Returns (ckpt_list, default_ckpt) for updating the checkpoint dropdown, or
    (None, None) if the switch could not be applied.
    """
    try:
        sm = _load_set_mode()
        m, ex = sm.write_mode_files(
            mode
        )  # also persists config.json/current_mode.txt/etc.

        # live opts (the config.json write above does not touch the running session)
        shared.opts.set("forge_preset", mode)
        # re-clamp the profile's inference reserve against torch's VRAM number:
        # write_mode_files scales via nvidia-smi, which doesn't exist on AMD/CPU.
        shared.opts.set(
            "forge_inference_memory", sm._scaled_infmem(m["infmem"], int(total_vram))
        )
        shared.opts.set("forge_async_loading", "Async")
        shared.opts.set("forge_pin_shared_memory", "Shared")
        shared.opts.set("forge_unet_storage_dtype", m["udtype"])
        shared.opts.set("replacer_detection_prompt_examples", ex["det"])
        shared.opts.set("replacer_positive_prompt_examples", ex["pos"])
        shared.opts.set("replacer_negative_prompt_examples", ex["neg"])

        # repoint the checkpoint scan dir to this mode's subfolder so the dropdown
        # shows only this mode's checkpoints (list_models reads cmd_opts.ckpt_dir
        # fresh on every scan), then rescan.
        ckpt_list = None
        cur = shared.cmd_opts.ckpt_dir
        if cur:
            base = os.path.dirname(cur.rstrip("/\\"))
            shared.cmd_opts.ckpt_dir = os.path.join(base, mode)
        ckpt_list, vae_list = (
            refresh_models()
        )  # rescans new dir; populates sd_models.checkpoints_list

        # hot-swap. Set the additional modules DIRECTLY to the mode's full paths
        # (flux's ae/clip_l/t5xxl live under the shared FORGE_MODELS_DIR, NOT under
        # this project's models_path -- so modules_change(), which filters through
        # module_list scanned from models_path, would silently drop them to []). This
        # mirrors what set_mode.py writes to config.json for a restart-based switch.
        shared.opts.set("forge_additional_modules", list(m["mods"]))
        # set directly: with no checkpoint in this mode, checkpoint_change() would
        # leave the previous mode's selected
        shared.opts.set("sd_model_checkpoint", m["ckpt"])
        shared.opts.data["forge_mode_checkpoints"] = m["mode_checkpoints"]
        select_installed_models()
        refresh_model_loading_parameters()  # sets model_data.forge_loading_parameters + need_global_unload

        shared.opts.save(shared.config_filename)

        value = selected_checkpoint_tile()
        vae_value = [os.path.basename(x) for x in m["mods"]]
        return ckpt_list, value, vae_value, vae_list
    except Exception as _e:
        import traceback

        print("[mode-switch] in-place switch failed:", _e)
        traceback.print_exc()
        return None, None, None, None


def preset_apply_and_refresh_checkpoint(preset=None):
    """ui_forge_preset.change handler #1: apply the mode in-place and return the
    checkpoint + VAE dropdown updates. Runs before the main-component handler below.

    Verified (harness "ui: mode switch refreshes checkpoint list") to land on
    every real radio click, including repeated switches. Returns per-mode choices
    AND the mode's default as the value so the selection tracks the mode."""
    if preset is None:
        return gr.update(), gr.update()
    ckpt_list, default_ckpt, vae_value, vae_list = _apply_mode_inplace(preset)
    if ckpt_list is None:
        return gr.update(), gr.update()
    return gr.update(choices=ckpt_list, value=default_ckpt), gr.update(
        choices=vae_list, value=vae_value
    )


def _mode_gpu_weights(mode):
    """GPU Weights (MB) to SHOW for `mode`, kept in lockstep with the reserve.

    The slider means "total VRAM minus the inference reserve", so its value and
    shared.opts.forge_inference_memory are two views of ONE number. They were
    computed from different sources: the mode switch wrote the profile's reserve
    into forge_inference_memory, while this function pushed <mode>_GPU_MB, which
    defaults to total-1024 and knows nothing about the profile. On a flux switch
    the page therefore showed "reserve 1024" while the engine used 3072, and
    because a programmatic gr.update does NOT fire the slider's .change handler,
    nothing reconciled them -- the first nudge of the slider then overwrote the
    profile's reserve with the number the UI had been showing all along.

    Now: the mode profile wins on a switch (that is what switching asks for),
    a <mode>_GPU_MB the user actually changed in Settings still wins over it,
    and whichever wins is written back so the slider and the reserve agree.
    """
    reserve = getattr(shared.opts, "forge_inference_memory", 1024)
    model_mem = total_vram - reserve

    key = f"{mode}_GPU_MB"
    saved = getattr(shared.opts, key, None)
    try:
        default = shared.opts.get_default(key)
    except Exception:
        default = None
    if saved is not None and 0 <= saved <= total_vram and saved != default:
        model_mem = saved  # customised in Settings -- honour it

    model_mem = int(max(0, min(total_vram, model_mem)))
    shared.opts.set("forge_inference_memory", int(max(0, total_vram - model_mem)))
    return model_mem


def on_preset_change(preset=None):
    # NOTE: the actual mode switch (opts + files + model hot-swap) is done in-place by
    # preset_apply_and_refresh_checkpoint (wired first). This function only returns the
    # UI gr.update()s for the main txt2img/img2img controls, keyed off the now-current
    # shared.opts.forge_preset. No restart, no page reload.
    #
    # The legacy 'all' preset was removed (it mapped to no mode profile and just
    # un-hid every advanced control). Normalize it -- or any unknown value left in
    # an old config.json -- to xl so the page-load initializer still works.
    current = shared.opts.forge_preset
    if current not in ("sd", "xl", "flux"):
        current = "xl"
        shared.opts.set("forge_preset", current)

    if current == "sd":
        return [
            gr.update(visible=True),  # ui_vae
            gr.update(visible=True, value=1),  # ui_clip_skip
            gr.update(
                visible=False, value="Automatic"
            ),  # ui_forge_unet_storage_dtype_options
            gr.update(visible=False, value="Async"),  # ui_forge_async_loading
            gr.update(visible=False, value="Shared"),  # ui_forge_pin_shared_memory
            gr.update(
                visible=False, value=_mode_gpu_weights("sd")
            ),  # ui_forge_inference_memory
            gr.update(
                value=getattr(shared.opts, "sd_t2i_width", 512)
            ),  # ui_txt2img_width
            gr.update(
                value=getattr(shared.opts, "sd_i2i_width", 512)
            ),  # ui_img2img_width
            gr.update(
                value=getattr(shared.opts, "sd_t2i_height", 640)
            ),  # ui_txt2img_height
            gr.update(
                value=getattr(shared.opts, "sd_i2i_height", 512)
            ),  # ui_img2img_height
            gr.update(value=getattr(shared.opts, "sd_t2i_cfg", 7)),  # ui_txt2img_cfg
            gr.update(value=getattr(shared.opts, "sd_i2i_cfg", 7)),  # ui_img2img_cfg
            gr.update(visible=False, value=3.5),  # ui_txt2img_distilled_cfg
            gr.update(visible=False, value=3.5),  # ui_img2img_distilled_cfg
            gr.update(
                value=getattr(shared.opts, "sd_t2i_sampler", "Euler a")
            ),  # ui_txt2img_sampler
            gr.update(
                value=getattr(shared.opts, "sd_i2i_sampler", "Euler a")
            ),  # ui_img2img_sampler
            gr.update(
                value=getattr(shared.opts, "sd_t2i_scheduler", "Automatic")
            ),  # ui_txt2img_scheduler
            gr.update(
                value=getattr(shared.opts, "sd_i2i_scheduler", "Automatic")
            ),  # ui_img2img_scheduler
            gr.update(
                visible=True, value=getattr(shared.opts, "sd_t2i_hr_cfg", 7.0)
            ),  # ui_txt2img_hr_cfg
            gr.update(visible=False, value=3.5),  # ui_txt2img_hr_distilled_cfg
        ]

    if current == "xl":
        model_mem = _mode_gpu_weights("xl")
        return [
            gr.update(visible=True),  # ui_vae
            gr.update(visible=False, value=1),  # ui_clip_skip
            gr.update(
                visible=True, value="Automatic"
            ),  # ui_forge_unet_storage_dtype_options
            gr.update(visible=False, value="Async"),  # ui_forge_async_loading
            gr.update(visible=False, value="Shared"),  # ui_forge_pin_shared_memory
            gr.update(visible=True, value=model_mem),  # ui_forge_inference_memory
            gr.update(
                value=getattr(shared.opts, "xl_t2i_width", 896)
            ),  # ui_txt2img_width
            gr.update(
                value=getattr(shared.opts, "xl_i2i_width", 1024)
            ),  # ui_img2img_width
            gr.update(
                value=getattr(shared.opts, "xl_t2i_height", 1152)
            ),  # ui_txt2img_height
            gr.update(
                value=getattr(shared.opts, "xl_i2i_height", 1024)
            ),  # ui_img2img_height
            gr.update(value=getattr(shared.opts, "xl_t2i_cfg", 5)),  # ui_txt2img_cfg
            gr.update(value=getattr(shared.opts, "xl_i2i_cfg", 5)),  # ui_img2img_cfg
            gr.update(visible=False, value=3.5),  # ui_txt2img_distilled_cfg
            gr.update(visible=False, value=3.5),  # ui_img2img_distilled_cfg
            gr.update(
                value=getattr(shared.opts, "xl_t2i_sampler", "Euler a")
            ),  # ui_txt2img_sampler
            gr.update(
                value=getattr(shared.opts, "xl_i2i_sampler", "Euler a")
            ),  # ui_img2img_sampler
            gr.update(
                value=getattr(shared.opts, "xl_t2i_scheduler", "Automatic")
            ),  # ui_txt2img_scheduler
            gr.update(
                value=getattr(shared.opts, "xl_i2i_scheduler", "Automatic")
            ),  # ui_img2img_scheduler
            gr.update(
                visible=True, value=getattr(shared.opts, "xl_t2i_hr_cfg", 5.0)
            ),  # ui_txt2img_hr_cfg
            gr.update(visible=False, value=3.5),  # ui_txt2img_hr_distilled_cfg
        ]

    if current == "flux":
        distilled = not checkpoint_ignores_distilled()
        model_mem = _mode_gpu_weights("flux")
        return [
            gr.update(visible=True),  # ui_vae
            gr.update(visible=False, value=1),  # ui_clip_skip
            gr.update(
                visible=True, value="Automatic"
            ),  # ui_forge_unet_storage_dtype_options
            gr.update(visible=True, value="Async"),  # ui_forge_async_loading
            gr.update(visible=True, value="Shared"),  # ui_forge_pin_shared_memory
            gr.update(visible=True, value=model_mem),  # ui_forge_inference_memory
            gr.update(
                value=getattr(shared.opts, "flux_t2i_width", 896)
            ),  # ui_txt2img_width
            gr.update(
                value=getattr(shared.opts, "flux_i2i_width", 1024)
            ),  # ui_img2img_width
            gr.update(
                value=getattr(shared.opts, "flux_t2i_height", 1152)
            ),  # ui_txt2img_height
            gr.update(
                value=getattr(shared.opts, "flux_i2i_height", 1024)
            ),  # ui_img2img_height
            gr.update(value=getattr(shared.opts, "flux_t2i_cfg", 1)),  # ui_txt2img_cfg
            gr.update(value=getattr(shared.opts, "flux_i2i_cfg", 1)),  # ui_img2img_cfg
            gr.update(
                visible=distilled,
                value=getattr(shared.opts, "flux_t2i_d_cfg", 3.5),
            ),  # ui_txt2img_distilled_cfg
            gr.update(
                visible=distilled,
                value=getattr(shared.opts, "flux_i2i_d_cfg", 3.5),
            ),  # ui_img2img_distilled_cfg
            gr.update(
                value=getattr(shared.opts, "flux_t2i_sampler", "Euler")
            ),  # ui_txt2img_sampler
            gr.update(
                value=getattr(shared.opts, "flux_i2i_sampler", "Euler")
            ),  # ui_img2img_sampler
            gr.update(
                value=getattr(shared.opts, "flux_t2i_scheduler", "Simple")
            ),  # ui_txt2img_scheduler
            gr.update(
                value=getattr(shared.opts, "flux_i2i_scheduler", "Simple")
            ),  # ui_img2img_scheduler
            gr.update(
                visible=True, value=getattr(shared.opts, "flux_t2i_hr_cfg", 1.0)
            ),  # ui_txt2img_hr_cfg
            gr.update(
                visible=distilled,
                value=getattr(shared.opts, "flux_t2i_hr_d_cfg", 3.5),
            ),  # ui_txt2img_hr_distilled_cfg
        ]

    # unreachable: `current` is normalized to sd/xl/flux above (legacy 'all' removed)
    return None


shared.options_templates.update(
    shared.options_section(
        ("ui_sd", "UI defaults 'sd'", "ui"),
        {
            "sd_t2i_width": shared.OptionInfo(
                512,
                "txt2img width",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "sd_t2i_height": shared.OptionInfo(
                640,
                "txt2img height",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "sd_t2i_cfg": shared.OptionInfo(
                7, "txt2img CFG", gr.Slider, {"minimum": 1, "maximum": 30, "step": 0.1}
            ),
            "sd_t2i_hr_cfg": shared.OptionInfo(
                7,
                "txt2img HiRes CFG",
                gr.Slider,
                {"minimum": 1, "maximum": 30, "step": 0.1},
            ),
            "sd_i2i_width": shared.OptionInfo(
                512,
                "img2img width",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "sd_i2i_height": shared.OptionInfo(
                512,
                "img2img height",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "sd_i2i_cfg": shared.OptionInfo(
                7, "img2img CFG", gr.Slider, {"minimum": 1, "maximum": 30, "step": 0.1}
            ),
        },
    )
)
shared.options_templates.update(
    shared.options_section(
        ("ui_xl", "UI defaults 'xl'", "ui"),
        {
            "xl_t2i_width": shared.OptionInfo(
                896,
                "txt2img width",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "xl_t2i_height": shared.OptionInfo(
                1152,
                "txt2img height",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "xl_t2i_cfg": shared.OptionInfo(
                5, "txt2img CFG", gr.Slider, {"minimum": 1, "maximum": 30, "step": 0.1}
            ),
            "xl_t2i_hr_cfg": shared.OptionInfo(
                5,
                "txt2img HiRes CFG",
                gr.Slider,
                {"minimum": 1, "maximum": 30, "step": 0.1},
            ),
            "xl_i2i_width": shared.OptionInfo(
                1024,
                "img2img width",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "xl_i2i_height": shared.OptionInfo(
                1024,
                "img2img height",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "xl_i2i_cfg": shared.OptionInfo(
                5, "img2img CFG", gr.Slider, {"minimum": 1, "maximum": 30, "step": 0.1}
            ),
            "xl_GPU_MB": shared.OptionInfo(
                total_vram - 1024,
                "GPU Weights (MB)",
                gr.Slider,
                {"minimum": 0, "maximum": total_vram, "step": 1},
            ),
        },
    )
)
shared.options_templates.update(
    shared.options_section(
        ("ui_flux", "UI defaults 'flux'", "ui"),
        {
            "flux_t2i_width": shared.OptionInfo(
                896,
                "txt2img width",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "flux_t2i_height": shared.OptionInfo(
                1152,
                "txt2img height",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "flux_t2i_cfg": shared.OptionInfo(
                1, "txt2img CFG", gr.Slider, {"minimum": 1, "maximum": 30, "step": 0.1}
            ),
            "flux_t2i_hr_cfg": shared.OptionInfo(
                1,
                "txt2img HiRes CFG",
                gr.Slider,
                {"minimum": 1, "maximum": 30, "step": 0.1},
            ),
            "flux_t2i_d_cfg": shared.OptionInfo(
                3.5,
                "txt2img Distilled CFG",
                gr.Slider,
                {"minimum": 0, "maximum": 30, "step": 0.1},
            ),
            "flux_t2i_hr_d_cfg": shared.OptionInfo(
                3.5,
                "txt2img Distilled HiRes CFG",
                gr.Slider,
                {"minimum": 0, "maximum": 30, "step": 0.1},
            ),
            "flux_i2i_width": shared.OptionInfo(
                1024,
                "img2img width",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "flux_i2i_height": shared.OptionInfo(
                1024,
                "img2img height",
                gr.Slider,
                {"minimum": 64, "maximum": 2048, "step": 8},
            ),
            "flux_i2i_cfg": shared.OptionInfo(
                1, "img2img CFG", gr.Slider, {"minimum": 1, "maximum": 30, "step": 0.1}
            ),
            "flux_i2i_d_cfg": shared.OptionInfo(
                3.5,
                "img2img Distilled CFG",
                gr.Slider,
                {"minimum": 0, "maximum": 30, "step": 0.1},
            ),
            "flux_GPU_MB": shared.OptionInfo(
                total_vram - 1024,
                "GPU Weights (MB)",
                gr.Slider,
                {"minimum": 0, "maximum": total_vram, "step": 1},
            ),
        },
    )
)
