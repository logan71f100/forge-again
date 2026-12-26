import json, os, re, sys

# Deployable/isolated: config files live in THIS project dir (not a hardcoded
# F:\forge); model paths come from MODELS_DIR (env, default the shared models).
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("FORGE_MODELS_DIR", os.path.join(HERE, "models"))

FLUX_MODS = [
    os.path.join(MODELS_DIR, "VAE", "ae.safetensors"),
    os.path.join(MODELS_DIR, "text_encoder", "clip_l.safetensors"),
    os.path.join(MODELS_DIR, "text_encoder", "t5xxl_fp8_e4m3fn.safetensors"),
]
# model + main-tab (txt2img/img2img) optimized defaults. "ckpt" is only a preference:
# pick_checkpoint() falls back to whatever is installed.
MODELS = {
    "sd":   {"ckpt": "epicrealism_pureEvolutionV5.safetensors",    "mods": [],        "W": 512,  "H": 512,  "cfg": 7.0, "dcfg": 3.5, "denoise": 0.5,  "hires_denoise": 0.4,  "steps": 28, "sampler": "DPM++ 2M",     "scheduler": "Karras", "infmem": 1025, "udtype": "",                      "mask_blur": 4, "inpaint_padding": 64, "fbc": False},
    "xl":   {"ckpt": "epicrealismXL_vxviiCrystalclear.safetensors", "mods": [],        "W": 1024, "H": 1024, "cfg": 6.0, "dcfg": 3.5, "denoise": 0.7,  "hires_denoise": 0.35, "steps": 30, "sampler": "DPM++ 2M SDE", "scheduler": "Karras", "infmem": 1025, "udtype": "",                      "mask_blur": 8, "inpaint_padding": 96, "fbc": False},
    "flux": {"ckpt": "",                                            "mods": FLUX_MODS, "W": 1024, "H": 1024, "cfg": 1.0, "dcfg": 3.5, "denoise": 1.0,  "hires_denoise": 0.3,  "steps": 25, "sampler": "Euler",        "scheduler": "Simple", "infmem": 3072, "udtype": "Automatic (fp16 LoRA)", "mask_blur": 8, "inpaint_padding": 96, "fbc": True},
}
# Replacer optimized profile (read at UI build by the patched make_advanced_options.py / inpaint.py)
REPLACER = {
    "sd":   {"REPLACER_DEF_SAMPLER": "DPM++ 2M",     "REPLACER_DEF_SCHEDULER": "Karras", "REPLACER_DEF_WIDTH": 512,  "REPLACER_DEF_HEIGHT": 512,  "REPLACER_DEF_STEPS": 28, "REPLACER_DEF_CFG": 7.0, "REPLACER_DEF_DENOISE": 0.5, "REPLACER_DEF_MASK_BLUR": 4, "REPLACER_DEF_PADDING": 32, "REPLACER_FLUX_GUIDANCE": 3.5},
    "xl":   {"REPLACER_DEF_SAMPLER": "DPM++ 2M SDE", "REPLACER_DEF_SCHEDULER": "Karras", "REPLACER_DEF_WIDTH": 1024, "REPLACER_DEF_HEIGHT": 1024, "REPLACER_DEF_STEPS": 30, "REPLACER_DEF_CFG": 6.0, "REPLACER_DEF_DENOISE": 0.7, "REPLACER_DEF_MASK_BLUR": 0, "REPLACER_DEF_PADDING": 48, "REPLACER_FLUX_GUIDANCE": 3.5},
    "flux": {"REPLACER_DEF_SAMPLER": "Euler",        "REPLACER_DEF_SCHEDULER": "Simple", "REPLACER_DEF_WIDTH": 1024, "REPLACER_DEF_HEIGHT": 1024, "REPLACER_DEF_STEPS": 25, "REPLACER_DEF_CFG": 1.0, "REPLACER_DEF_DENOISE": 1.0, "REPLACER_DEF_MASK_BLUR": 6, "REPLACER_DEF_PADDING": 48, "REPLACER_FLUX_GUIDANCE": 30},
}
COMMON = {"REPLACER_DEF_MASK_EXPAND": 15, "REPLACER_DEF_BOX_THRESHOLD": 0.35, "REPLACER_DEF_FILL": "original"}

# First Block Cache defaults for modes where MODELS[mode]["fbc"] is on. The
# title must match the extension's InputAccordion label exactly: ui-config keys
# the accordion by it (extensions-builtin/sd_forge_first_block_cache).
FBC_TITLE = "First Block Cache (faster sampling: SD, SDXL, Flux, Chroma)"
FBC_DEFAULTS = {"threshold": 0.12, "start": 0.15}

# Replacer quick-chip examples (newline-separated; clicking a chip REPLACES the field) -- per mode
EXAMPLES = {
    "sd": {
        "det": "shirt\nhair\nsunglasses",
        "pos": ("RAW photo of a woman in a red summer dress, detailed fabric texture, realistic, highly detailed, 8k"
                "\nphoto of a man in a black leather jacket, detailed skin, realistic, masterpiece, best quality, ultra detailed"),
        "neg": "cartoon, painting, illustration, (worst quality, low quality, normal quality:2), bad anatomy, deformed, extra limbs, fused fingers, watermark, text, blurry, lowres",
    },
    "xl": {
        "det": "shirt\nhair\nsunglasses",
        "pos": ("score_9, score_8_up, score_7_up, score_6_up, photo of a woman in an elegant evening gown, detailed fabric, realistic, 8k uhd, professional photography"
                "\nphoto of a man in a tailored navy suit, detailed fabric texture, realistic, professional photography, 8k, sharp focus"
                "\n<lora:RealisticSkinTexture-XL:0.6>, "),
        "neg": "score_6, score_5, score_4, cartoon, 3d, render, anime, painting, worst quality, low quality, bad anatomy, deformed, extra limbs, watermark, text, blurry",
    },
    "flux": {
        "det": "shirt\nhair\nsunglasses",
        "pos": ("photo of a woman wearing a blue denim jacket, detailed fabric texture, natural lighting, "
                "<lora:RealisticSkinTexture-Flux:0.6>"
                "\n<lora:RealisticSkinTexture-Flux:0.6>, "),
        "neg": "blurry, low quality, deformed",  # flux runs at CFG 1 -> negatives are ignored anyway
    },
}

def _vram_mb():
    """Total VRAM of GPU 0 in MB, or None if unknowable.

    set_mode runs before torch exists (start scripts call it pre-venv), so this
    has to be answered without torch. nvidia-smi covers NVIDIA on Windows and
    Linux; it does not exist on AMD or macOS, and returning None there left the
    profile's reserve UNSCALED in the config.json a fresh launch reads (only an
    in-app mode switch re-clamped it, which a user who never switches never
    triggers). So fall back to the platform's own numbers.
    """
    # NVIDIA (Windows + Linux)
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return int(out.stdout.strip().splitlines()[0])
    except Exception:
        pass

    # AMD on Linux: the amdgpu driver exports this in sysfs, so no rocm-smi and
    # no ROCm install is needed. Largest card wins (matches nvidia-smi's GPU 0
    # convention closely enough for a reserve clamp).
    try:
        import glob
        best = 0
        for f in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
            try:
                with open(f) as fh:
                    best = max(best, int(fh.read().strip()) // (1024 * 1024))
            except (OSError, ValueError):
                continue
        if best:
            return best
    except Exception:
        pass

    # Apple Silicon: memory is unified, so "VRAM" is a slice of system RAM.
    # Metal will not hand the whole machine to the GPU -- budget against a
    # conservative share so the reserve clamp stays meaningful.
    try:
        import platform
        if platform.system() == "Darwin":
            import subprocess
            out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0:
                return int(int(out.stdout.strip()) * 0.7) // (1024 * 1024)
    except Exception:
        pass

    return None


def _scaled_infmem(table_mb, vram_mb):
    """Clamp a profile's inference reserve to the actual card.

    The reserve is an absolute working-memory need (it tracks resolution, not
    card size -- flux at 1024x1024 wants ~3 GB on ANY GPU), so big cards keep
    the table value. Small cards can't give up half their VRAM to reserve, so
    cap at half the card; keep a 512 MB floor so the cap itself can't starve
    the sampler into the driver-paging cliff.
    """
    if not vram_mb:
        return table_mb
    return max(min(table_mb, vram_mb // 2), min(512, table_mb))


def _hires_upscaler():
    """Best available hires-fix upscaler: the user's 4x-UltraSharp if installed,
    else R-ESRGAN 4x+ (bundled/auto-downloaded), never Latent."""
    try:
        if any(f.lower().startswith("4x-ultrasharp") for f in os.listdir(os.path.join(MODELS_DIR, "ESRGAN"))):
            return "4x-UltraSharp"
    except OSError:
        pass
    return "R-ESRGAN 4x+"


def _find_checkpoints(folder):
    """Checkpoints under `folder`, as the relative names Forge's dropdown uses."""
    found = []
    for root, dirs, files in os.walk(folder, followlinks=True):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            path = os.path.join(root, f)
            if (f.lower().endswith((".ckpt", ".safetensors", ".gguf"))
                    and not f.lower().endswith((".vae.ckpt", ".vae.safetensors"))
                    and os.path.exists(path)):   # skips broken symlinks
                found.append(os.path.relpath(path, folder))
    return sorted(found, key=str.lower)


def pick_checkpoint(mode, last=None):
    """An installed checkpoint for `mode`, or "" when there are none (fresh install).

    Order: the one last used in this mode, the MODELS preference, then the first
    installed one that can do plain txt2img (fill/inpaint/refiner models cannot).
    """
    own = _find_checkpoints(os.path.join(MODELS_DIR, "checkpoints", mode))
    # Forge lists this folder in every mode
    common = _find_checkpoints(os.path.join(HERE, "models", "Stable-diffusion"))

    last = re.sub(r"\s*\[[^]]+]\s*$", "", last or "")   # drop a trailing " [hash]"
    for name in own + common:
        if last in (name, os.path.splitext(os.path.basename(name))[0]):
            return name
    if MODELS[mode]["ckpt"] in own:
        return MODELS[mode]["ckpt"]
    return min(own or common, default="",
               key=lambda n: any(w in n.lower() for w in ("fill", "inpaint", "refiner")))


def installed_modules(mode):
    """The mode's VAE/text encoders, swapping a missing file for an installed
    variant of the same kind (e.g. an fp16 or GGUF T5). With no variant the
    default path is kept, so a later download of that file just works."""
    kinds = {"ae.safetensors": r"^ae[._-]|flux", "clip_l.safetensors": r"clip_l",
             "t5xxl_fp8_e4m3fn.safetensors": r"t5.*xxl"}
    mods = []
    for path in MODELS[mode]["mods"]:
        folder, name = os.path.split(path)
        if not os.path.exists(path) and os.path.isdir(folder):
            path = next((os.path.join(folder, f) for f in sorted(os.listdir(folder))
                         if re.search(kinds[name], f.lower())
                         and f.lower().endswith((".safetensors", ".gguf"))), path)
        mods.append(path)
    return mods


def write_mode_files(mode, here=None):
    """Write this project's config/ui/profile files for `mode`.

    Returns (m, ex): the model-defaults dict and the Replacer examples dict, so
    an in-process caller (the live mode switch in main_entry) can also push the
    model-affecting values straight into shared.opts without a subprocess.
    """
    mode = (mode or "xl").lower()
    if mode not in ("sd", "xl", "flux"):
        mode = "xl"
    here = here or HERE

    m = dict(MODELS[mode])
    ex = dict(EXAMPLES[mode])

    # scale the inference reserve to this machine's card (see _scaled_infmem);
    # the returned m carries the clamped value so in-process callers agree.
    m["infmem"] = _scaled_infmem(m["infmem"], _vram_mb())

    # 1) config.json -> checkpoint + modules + memory + per-mode Replacer example chips
    cp = os.path.join(here, "config.json")
    # fresh clone: no config.json yet -- start from empty and create it below
    try:
        c = json.load(open(cp, encoding="utf-8"))
    except FileNotFoundError:
        c = {}

    # per-mode chip overrides from user settings (Settings > Replacer, stored in the
    # untracked config.json). Empty/missing = the SFW built-in defaults above.
    for short, name in (("det", "detection"), ("pos", "positive"), ("neg", "negative")):
        ov = c.get(f"replacer_mode_chips_{mode}_{name}", "")
        if isinstance(ov, str) and ov.strip():
            ex[short] = ov
    # remember the checkpoint in use, so every mode comes back to its own
    last = dict(c.get("forge_mode_checkpoints") or {})
    if c.get("forge_preset") in MODELS and c.get("sd_model_checkpoint"):
        last[c["forge_preset"]] = c["sd_model_checkpoint"]
    m["ckpt"] = pick_checkpoint(mode, last.get(mode))
    m["mods"] = installed_modules(mode)
    m["mode_checkpoints"] = last
    c["forge_mode_checkpoints"] = last
    c["sd_model_checkpoint"] = m["ckpt"]
    c["forge_additional_modules"] = m["mods"]
    c["forge_preset"] = mode
    c["forge_inference_memory"] = m["infmem"]   # GPU Weights = total - this; reserve pre-scaled to the card
    c["forge_async_loading"] = "Queue"
    c["forge_pin_shared_memory"] = "CPU"
    c["forge_unet_storage_dtype"] = m["udtype"]
    c["replacer_detection_prompt_examples"] = ex["det"]
    c["replacer_positive_prompt_examples"] = ex["pos"]
    c["replacer_negative_prompt_examples"] = ex["neg"]
    json.dump(c, open(cp, "w", encoding="utf-8"), indent=4)

    # saved-mode marker (launcher/radio restart into same mode + start.bat reads it for --ckpt-dir)
    open(os.path.join(here, "current_mode.txt"), "w").write(mode)

    # 2) ui-config.json -> main txt2img/img2img defaults; strip Replacer keys (profile file wins)
    up = os.path.join(here, "ui-config.json")
    if os.path.exists(up):
        u = json.load(open(up, encoding="utf-8"))
        for tab in ("txt2img", "img2img"):
            u[f"{tab}/Width/value"] = m["W"]
            u[f"{tab}/Height/value"] = m["H"]
            u[f"{tab}/CFG Scale/value"] = m["cfg"]
            u[f"{tab}/Distilled CFG Scale/value"] = m["dcfg"]
            u[f"{tab}/Denoising strength/value"] = m["denoise"]
            u[f"{tab}/Sampling steps/value"] = m["steps"]
            u[f"{tab}/Sampling method/value"] = m["sampler"]
            u[f"{tab}/Schedule type/value"] = m["scheduler"]
        # inpaint defaults (img2img tab only): "Only masked" renders the masked
        # crop at full generation resolution (the single biggest quality win for
        # small-region fixes like hands/faces), and generous padding gives the
        # model enough surrounding context to conform to instead of inventing
        # content. Mask blur scales with the mode's working resolution.
        u["img2img/Masked content/value"] = "original"
        u["img2img/Inpaint area/value"] = "Only masked"
        u["img2img/Mask blur/value"] = m["mask_blur"]
        u["img2img/Only masked padding, pixels/value"] = m["inpaint_padding"]
        # hires-fix defaults: in txt2img the "Denoising strength" slider IS the
        # hires-fix denoise. Latent upscaling needs high denoise, and high
        # denoise at 2x redraws anatomy (elongated bodies on XL) -- a GAN
        # upscaler at low denoise keeps the composition and just adds detail.
        u["txt2img/Denoising strength/value"] = m["hires_denoise"]
        u["txt2img/Upscaler/value"] = _hires_upscaler()
        # First Block Cache: on by default where it has been verified on the
        # reference card (Flux/Chroma, Euler and Heun), off elsewhere. The
        # extension's own default is off, and ui-config records whatever value
        # a control was first built with -- so without writing it here a code
        # default would never reach an existing install. main_entry pushes the
        # same flag live on a mode switch and on page load.
        for tab in ("txt2img", "img2img"):
            base = f"customscript/forge_first_block_cache.py/{tab}"
            u[f"{base}/{FBC_TITLE}/value"] = m["fbc"]
            u[f"{base}/Residual difference threshold/value"] = FBC_DEFAULTS["threshold"]
            u[f"{base}/Start (fraction of the run)/value"] = FBC_DEFAULTS["start"]
        u = {k: v for k, v in u.items() if not k.startswith("Replacer/")}
        json.dump(u, open(up, "w", encoding="utf-8"), indent=4)

    # 3) mode_profile.json -> Replacer defaults (+ current mode marker)
    write_mode_profile(mode, here)
    return m, ex


def write_mode_profile(mode, here=None):
    """Write ONLY mode_profile.json (the Replacer defaults) for `mode`.

    Cheap and side-effect-free beyond that one file, so it is safe to call at
    startup to keep the profile in sync with the live forge_preset. The full
    write_mode_files() also rewrites config.json/ui-config.json, which must NOT
    happen on a plain launch (it would reset the user's checkpoint/modules to the
    mode defaults). A stale profile from a previous mode is exactly what gives
    Replacer the wrong defaults -- e.g. flux inpainting washed out by the sd/xl
    distilled-guidance value (3.5) instead of flux's ~30.
    """
    mode = (mode or "xl").lower()
    if mode not in ("sd", "xl", "flux"):
        mode = "xl"
    here = here or HERE
    prof = dict(REPLACER[mode]); prof.update(COMMON); prof["_mode"] = mode
    json.dump(prof, open(os.path.join(here, "mode_profile.json"), "w", encoding="utf-8"), indent=4)
    return prof


if __name__ == "__main__":
    _mode = sys.argv[1] if len(sys.argv) > 1 else "xl"
    _m, _ = write_mode_files(_mode)
    _mode = (_mode or "xl").lower()
    if _mode not in ("sd", "xl", "flux"):
        _mode = "xl"
    print("mode=" + _mode + " ckpt=" + (_m["ckpt"] or "(none installed yet)") + " sampler=" + _m["sampler"] + "/" + _m["scheduler"])
