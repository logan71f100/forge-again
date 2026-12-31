import gguf
import torch


quants_mapping = {
    gguf.GGMLQuantizationType.Q2_K: gguf.Q2_K,
    gguf.GGMLQuantizationType.Q3_K: gguf.Q3_K,
    gguf.GGMLQuantizationType.Q4_0: gguf.Q4_0,
    gguf.GGMLQuantizationType.Q4_K: gguf.Q4_K,
    gguf.GGMLQuantizationType.Q4_1: gguf.Q4_1,
    gguf.GGMLQuantizationType.Q5_0: gguf.Q5_0,
    gguf.GGMLQuantizationType.Q5_1: gguf.Q5_1,
    gguf.GGMLQuantizationType.Q5_K: gguf.Q5_K,
    gguf.GGMLQuantizationType.Q6_K: gguf.Q6_K,
    gguf.GGMLQuantizationType.Q8_0: gguf.Q8_0,
    gguf.GGMLQuantizationType.BF16: gguf.BF16,
}


class ParameterGGUF(torch.nn.Parameter):
    def __init__(self, tensor=None, requires_grad=False, no_init=False):
        super().__init__()
        if no_init:
            return

        if isinstance(tensor, ParameterGGUF):
            # Re-wrap of an existing ParameterGGUF. This happens implicitly: when
            # torch.nn.Parameter(x) receives a Parameter subclass, __new__ returns
            # that subclass and Python then calls type(obj).__init__ -- i.e. THIS
            # method -- with the ParameterGGUF as `tensor`. It has no .tensor_type
            # (that only exists on raw gguf-reader tensors), so carry the quant
            # metadata over instead of crashing.
            self.gguf_cls = tensor.gguf_cls
            self.real_shape = tensor.real_shape
            self.computation_dtype = tensor.computation_dtype
            self.baked = tensor.baked
            return

        self.gguf_cls = quants_mapping.get(tensor.tensor_type, None)
        self.real_shape = torch.Size(reversed(list(tensor.shape)))
        self.computation_dtype = torch.float16
        self.baked = False
        return

    @property
    def shape(self):
        return self.real_shape

    def __new__(cls, tensor=None, requires_grad=False, no_init=False):
        data = tensor.data
        if not isinstance(data, torch.Tensor):
            # straight from the file reader: read it into memory once
            data = torch.tensor(data)
        # A tensor is wrapped as it is. Copying it here (torch.tensor) copied
        # every weight a second time on each move between system memory and the
        # card, on every pass for the swapped part, and the copy of a pinned
        # tensor is no longer pinned.
        return torch.Tensor._make_subclass(cls, data, requires_grad)

    def dequantize_as_pytorch_parameter(self):
        if self.gguf_cls is not None:
            self.gguf_cls.bake(self)
        return torch.nn.Parameter(dequantize_tensor(self), requires_grad=False)

    def copy_with_data(self, data):
        new = ParameterGGUF(data, no_init=True)
        new.gguf_cls = self.gguf_cls
        new.real_shape = self.real_shape
        new.computation_dtype = self.computation_dtype
        new.baked = self.baked
        return new

    def to(self, *args, **kwargs):
        return self.copy_with_data(self.data.to(*args, **kwargs))

    def detach(self):
        # Must return the SAME type. torch.nn.Parameter.detach() returns a plain
        # Tensor, but newer PyTorch rejects re-wrapping a Parameter subclass whose
        # detach() doesn't return that subclass ("Creating a Parameter from an
        # instance of type ParameterGGUF requires that detach() returns an
        # instance of the same type ..."), which broke GGUF checkpoint loading.
        # copy_with_data carries the gguf metadata across, like to()/pin_memory().
        return self.copy_with_data(self.data.detach())

    def pin_memory(self, device=None):
        # self.data, not self: pin the underlying storage, not the ParameterGGUF
        # wrapper (which carries the quant metadata copy_with_data re-attaches).
        return self.copy_with_data(self.data.pin_memory(device=device))


def dequantize_tensor(tensor):
    if tensor is None:
        return None

    if not hasattr(tensor, 'gguf_cls'):
        return tensor

    gguf_cls = tensor.gguf_cls

    if gguf_cls is None:
        return tensor

    return gguf_cls.dequantize_pytorch(tensor)
