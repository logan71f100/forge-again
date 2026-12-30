from modules_forge.supported_preprocessor import Preprocessor, PreprocessorParameter
from modules_forge.shared import add_supported_preprocessor
from modules_forge.utils import resize_image_with_pad

import torch
import numpy as np

from huggingface_hub import try_to_load_from_cache
from modules.util import ask_first_download
from modules_forge.diffusers_patcher import DiffusersModelPatcher
from modules_forge.utils import numpy_to_pytorch, HWC3

# Version 1.1 needs 4 steps where the first one took 20. Version 2 (2026) is a
# 20 billion parameter model, which is out of proportion for a depth map.
REPO = "prs-eth/marigold-depth-v1-1"


class PreprocessorMarigold(Preprocessor):
    def __init__(self):
        super().__init__()
        self.name = 'depth_marigold'
        self.tags = ['Depth']
        self.model_filename_filters = ['depth']
        self.slider_resolution = PreprocessorParameter(
            label='Resolution', minimum=128, maximum=2048, value=768, step=8, visible=True)
        self.slider_1 = PreprocessorParameter(
            label='Steps', minimum=1, maximum=20, value=4, step=1, visible=True)
        self.slider_2 = PreprocessorParameter(visible=False)
        self.slider_3 = PreprocessorParameter(visible=False)
        self.show_control_mode = True
        self.do_not_need_model = False
        self.sorting_priority = 100  # higher goes to top in the list
        self.diffusers_patcher = None

    def load_model(self):
        if self.diffusers_patcher is not None:
            return

        from diffusers import MarigoldDepthPipeline

        ask_first_download(self.name, 2.6e9, isinstance(try_to_load_from_cache(REPO, "unet/diffusion_pytorch_model.fp16.safetensors"), str))
        self.diffusers_patcher = DiffusersModelPatcher(
            pipeline_class=MarigoldDepthPipeline,
            pretrained_model_name_or_path=REPO,
            variant="fp16",
            torch_dtype=torch.float16)

    @torch.no_grad()
    def __call__(self, input_image, resolution, slider_1=None, slider_2=None, slider_3=None, **kwargs):
        input_image, remove_pad = resize_image_with_pad(input_image, resolution)

        self.load_model()

        H, W, C = input_image.shape

        self.diffusers_patcher.prepare_memory_before_sampling(
            batchsize=1, latent_width=W // 8, latent_height=H // 8
        )

        img = self.diffusers_patcher.move_tensor_to_current_device(numpy_to_pytorch(input_image).movedim(-1, 1))
        depth = self.diffusers_patcher.pipeline(
            img,
            num_inference_steps=int(slider_1) if slider_1 and slider_1 >= 1 else 4,
            processing_resolution=0,        # the size was chosen with the slider
            generator=torch.Generator(img.device).manual_seed(0),       # the same picture gives the same map
        ).prediction[0]
        # 0 is near: control models want near to be bright
        return remove_pad(HWC3(((1.0 - depth) * 255.0).clip(0, 255).astype(np.uint8)))


add_supported_preprocessor(PreprocessorMarigold())
