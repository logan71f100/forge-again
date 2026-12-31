"""INT8 math for the big layers of GGUF Flux and Chroma models.

The kernels are comfy-kitchen's (Apache-2.0, https://github.com/Comfy-Org/comfy-kitchen),
downloaded the first time the option is used. They round the numbers a layer works on as
well as its weights. "Rotated" spreads outliers over 256 columns before rounding: on Chroma
that cut the change to the picture to a third for 5% of the speed.

The weight stays a ParameterGGUF with a format of its own, so moving, swapping, unloading
and merging a LoRA go through the same code as any GGUF weight. LoRAs are always merged
into these layers: one applied online needs the 16-bit weight on every pass.
"""
import importlib
import re

import torch

from backend import memory_management

VERSION = '0.2.45'
GROUP = 256     # columns rotated together; the width of a layer has to be a multiple
# the layers the picture passes through; the text side is short and gains nothing
LAYERS = re.compile(r'blocks\.\d+\.(img_attn\.(qkv|proj)|img_mlp\.[02]|linear[12])$')


def kitchen():
    """The comfy_kitchen module, installed on first use."""
    try:
        return importlib.import_module('comfy_kitchen')
    except ImportError:
        from modules.launch_utils import run_pip
        run_pip(f'install --no-deps comfy-kitchen=={VERSION}', f'comfy-kitchen {VERSION} for INT8 math (95 MB, once)')
        importlib.invalidate_caches()
        return importlib.import_module('comfy_kitchen')


def call(name, **kwargs):
    return kitchen().registry.get_implementation(name, kwargs=kwargs)(**kwargs)


class Int8Rotated:
    """Rows of whole numbers followed by one float32 scale a row, in one flat tensor so that it moves as one."""

    @staticmethod
    def bake(parameter):
        pass        # made ready by quantize_pytorch

    @staticmethod
    def quantize_pytorch(data, parent, seed=1):
        # A merged LoRA often changes a weight by less than half a step: rounded to the nearest one it is
        # gone (2% was left of a flash LoRA). Rounded up or down by chance, it is kept on average. 0 = nearest.
        q, scale = call('quantize_int8_convrot_weight', weight=data.float(), group_size=GROUP, stochastic_rounding=seed)
        parent.data = torch.cat([q.flatten(), scale.contiguous().view(torch.int8).flatten()]).to(parent.data.device)
        return parent

    # the LoRA loader looks for this name to see whether a merged weight can be stored again
    quantize_blocks_pytorch = quantize_pytorch

    @staticmethod
    def split(parameter):
        rows, columns = parameter.shape
        data = parameter.data
        return data[:rows * columns].view(rows, columns), data[rows * columns:].view(torch.float32).view(rows, 1)

    @classmethod
    def dequantize_pytorch(cls, parameter):
        # worked out on the card and left there, also for a weight in system memory: merging a LoRA on the CPU takes seconds a layer
        q, scale = (t.to(memory_management.get_torch_device()) for t in cls.split(parameter))
        return call('dequantize_int8_convrot_weight', q=q, scale=scale, group_size=GROUP).to(parameter.computation_dtype)


class Int8Weight:
    """A weight on the card that can be cut like a tensor and multiplies in INT8. Cut columns at multiples of GROUP."""

    def __init__(self, q, scale):
        self.q, self.scale = q, scale

    def __getitem__(self, cut):
        rows = cut[0] if isinstance(cut, tuple) else cut
        return Int8Weight(self.q[cut], self.scale[rows])

    def linear(self, x, bias):
        return kitchen().int8_linear(x, self.q.contiguous(), self.scale, bias, out_dtype=x.dtype, convrot=True, convrot_groupsize=GROUP)


def usable(layer, x):
    return getattr(layer.weight, 'gguf_cls', None) is Int8Rotated and x.is_cuda and not getattr(layer, 'forge_online_loras', None)


def convert(model, device):
    """Store the big layers of a GGUF model for INT8 math. A layer that fails keeps the format it had."""
    done = 0
    try:
        kitchen()
        for name, layer in model.named_modules():
            weight = getattr(layer, 'weight', None)
            if not LAYERS.search(name) or getattr(weight, 'gguf_cls', None) is None or weight.shape[-1] % GROUP:
                continue
            weight.gguf_cls.bake(weight)
            Int8Rotated.quantize_pytorch(weight.gguf_cls.dequantize_pytorch(weight.to(device)), weight, seed=0)
            weight.gguf_cls = Int8Rotated
            done += 1
    except Exception as e:
        print(f'INT8 math: stopped after {done} layers, the rest stay as they are: {type(e).__name__}: {str(e)[:200]}')
    print(f'INT8 math: {done} layers.' if done else 'INT8 math: this model has no layers it applies to.')
