import torch
from diffusers import DiffusionPipeline
from backend import operations, memory_management
from backend.patcher.base import ModelPatcher

try:
    # transformers >= 5 moved no_init_weights out of modeling_utils
    from transformers.initialization import no_init_weights
except ImportError:  # transformers < 5
    from transformers.modeling_utils import no_init_weights


class DiffusersModelPatcher:
    def __init__(self, pipeline_class, dtype=torch.float16, *args, **kwargs):
        load_device = memory_management.get_torch_device()
        offload_device = torch.device("cpu")

        if not memory_management.should_use_fp16(device=load_device):
            dtype = torch.float32

        self.dtype = dtype

        if issubclass(pipeline_class, DiffusionPipeline):
            # it creates its parts empty and fills them by name: our layers have weights it does not know
            self.pipeline = pipeline_class.from_pretrained(*args, **kwargs)
        else:
            with operations.using_forge_operations():
                with no_init_weights():
                    self.pipeline = pipeline_class.from_pretrained(*args, **kwargs)

        # a pipeline of the diffusers library is no module itself, but has some
        model = self.pipeline
        if not isinstance(model, torch.nn.Module):
            model = torch.nn.ModuleList([part for part in self.pipeline.components.values() if isinstance(part, torch.nn.Module)])

        if hasattr(self.pipeline, 'unet'):
            if hasattr(self.pipeline.unet, 'set_attn_processor'):
                from diffusers.models.attention_processor import AttnProcessor2_0
                self.pipeline.unet.set_attn_processor(AttnProcessor2_0())
                print('Attention optimization applied to DiffusersModelPatcher')

        model.to(device=offload_device, dtype=torch.float16 if self.dtype == torch.float16 else None)
        model.eval()

        self.patcher = ModelPatcher(
            model=model,
            load_device=load_device,
            offload_device=offload_device)

    def prepare_memory_before_sampling(self, batchsize, latent_width, latent_height):
        area = 2 * batchsize * latent_width * latent_height
        inference_memory = (((area * 0.6) / 0.9) + 1024) * (1024 * 1024)
        memory_management.load_models_gpu(
            models=[self.patcher],
            memory_required=inference_memory
        )

    def move_tensor_to_current_device(self, x):
        return x.to(device=self.patcher.current_device, dtype=self.dtype)
