"""A control model to offer when somebody uses a control type without having one for it.

Whoever has a model that fits is never asked: these are only a way to start.
"""
import os

from modules.util import load_file_from_url
from modules_forge.shared import controlnet_dir

from lib_controlnet import global_state

HUB = "https://huggingface.co/"
SD15 = HUB + "comfyanonymous/ControlNet-v1-1_fp16_safetensors/resolve/main/"
IPADAPTER = HUB + "h94/IP-Adapter/resolve/main/"
FACEID = HUB + "h94/IP-Adapter-FaceID/resolve/main/"
INSTANTID = HUB + "InstantX/InstantID/resolve/main/"
FACE_REMARK = " Its license is for non-commercial use, and it works best with the LoRA of the same name in the prompt."
LABELS = {"sd": "SD 1.5", "xl": "SDXL", "flux": "Flux"}

# file name here, address, start of its sha256, remark
XL_UNION = ("controlnet-union-promax-sdxl_canny-depth-openpose-tile-scribble-lineart-softedge-seg-normal-inpaint.safetensors",
            HUB + "xinsir/controlnet-union-sdxl-1.0/resolve/main/diffusion_pytorch_model_promax.safetensors", "9fae2e50cb", "")
FLUX_UNION = ("FLUX.1-dev-ControlNet-Union-Pro-2.0.safetensors",
              HUB + "Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0/resolve/main/diffusion_pytorch_model.safetensors", "9d03f63f36",
              " Its license is for non-commercial use.")


def _sd15(name, sha256):
    return f"{name}.safetensors", f"{SD15}{name}.safetensors", sha256, ""


TILE = _sd15("control_v11f1e_sd15_tile_fp16", "2f31868eed")
RECOMMENDED = {
    "sd": {
        "Canny": _sd15("control_v11p_sd15_canny_fp16", "8932b66e15"),
        "Depth": _sd15("control_v11f1p_sd15_depth_fp16", "1c4a79aa52"),
        "OpenPose": _sd15("control_v11p_sd15_openpose_fp16", "4003c1da17"),
        "SoftEdge": _sd15("control_v11p_sd15_softedge_fp16", "e78fea5b45"),
        "Lineart": _sd15("control_v11p_sd15_lineart_fp16", "10559106d1"),
        "Scribble": _sd15("control_v11p_sd15_scribble_fp16", "99edfd25b5"),
        "MLSD": _sd15("control_v11p_sd15_mlsd_fp16", "0d689682fc"),
        "NormalMap": _sd15("control_v11p_sd15_normalbae_fp16", "79864bfc3a"),
        "Segmentation": _sd15("control_v11p_sd15_seg_fp16", "acd4dd3df2"),
        "Inpaint": _sd15("control_v11p_sd15_inpaint_fp16", "677a4fe351"),
        "Shuffle": _sd15("control_v11e_sd15_shuffle_fp16", "8cc77ae071"),
        "Tile": TILE,
        "Blur": TILE,
    },
    "xl": dict.fromkeys(("Canny", "Depth", "OpenPose", "SoftEdge", "Lineart", "Scribble", "MLSD", "NormalMap", "Segmentation", "Inpaint", "Tile", "Blur"), XL_UNION),
    "flux": dict.fromkeys(("Canny", "Depth", "OpenPose", "SoftEdge", "Lineart", "Scribble"), FLUX_UNION),
}
# These go with one preprocessor rather than with the type.
FOR_PREPROCESSOR = {
    ("sd", "lineart_anime"): _sd15("control_v11p_sd15s2_lineart_anime_fp16", "067bf84510"),
    ("sd", "lineart_anime_denoise"): _sd15("control_v11p_sd15s2_lineart_anime_fp16", "067bf84510"),
    ("sd", "CLIP-ViT-H (IPAdapter)"): ("ip-adapter-plus_sd15.safetensors", IPADAPTER + "models/ip-adapter-plus_sd15.safetensors", "a1c250be40", ""),
    ("xl", "CLIP-ViT-H (IPAdapter)"): ("ip-adapter-plus_sdxl_vit-h.safetensors", IPADAPTER + "sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors", "3f5062b840", ""),
    ("xl", "CLIP-ViT-bigG (IPAdapter)"): ("ip-adapter_sdxl.safetensors", IPADAPTER + "sdxl_models/ip-adapter_sdxl.safetensors", "ba1002529e", ""),
    ("sd", "InsightFace+CLIP-H (IPAdapter)"): ("ip-adapter-faceid-plusv2_sd15.bin", FACEID + "ip-adapter-faceid-plusv2_sd15.bin", "26d0d86a1d", FACE_REMARK),
    ("xl", "InsightFace+CLIP-H (IPAdapter)"): ("ip-adapter-faceid-plusv2_sdxl.bin", FACEID + "ip-adapter-faceid-plusv2_sdxl.bin", "c6945d82b5", FACE_REMARK),
    ("xl", "InsightFace (InstantID)"): ("ip-adapter_instant_id_sdxl.bin", INSTANTID + "ip-adapter.bin", "02b3618e36", ""),
    ("xl", "instant_id_face_keypoints"): ("control_instant_id_sdxl.safetensors", INSTANTID + "ControlNetModel/diffusion_pytorch_model.safetensors", "c8127be9f1", ""),
}


def installed(file):
    stem = os.path.splitext(file)[0].lower()
    return next((x for x in global_state.get_all_controlnet_names() if x.rsplit(" [", 1)[0].lower() == stem), None)


def model_for(control_type, module, kind):
    """The name of a model to use for a unit that has none chosen, asking to
    download the recommended one if nothing fits. None: the person has to choose."""
    if control_type in (None, "", "All"):
        control_type = next(iter(global_state.get_preprocessor(module).tags), None)
    best = FOR_PREPROCESSOR.get((kind, module)) or RECOMMENDED.get(kind, {}).get(control_type)
    if best is None:
        return None
    file, url, sha256, remark = best
    here = installed(file)
    if here:
        return here
    # InstantID is two units with a model each: having the one says nothing about the other
    if control_type != "Instant-ID" and any(global_state.made_for(x) == kind for x in global_state.get_filtered_controlnet_names(control_type) if x != "None"):
        return None                 # there is one of their own to choose
    import gradio as gr
    if not getattr(gr, "can_ask", bool)():
        return None                 # nobody to ask, and nobody asked for it
    load_file_from_url(url, model_dir=controlnet_dir, file_name=file, hash_prefix=sha256,
                       why=f"You have no {control_type} control model for {LABELS[kind]} yet.{remark} The recommended one is")
    global_state.update_controlnet_filenames()
    return installed(file)
