"""ControlNets for Flux, and for models with the same layout such as Chroma.

A Flux ControlNet is a short copy of Flux: a few of its blocks, which see the
picture being made and the control picture, and whose outputs are added to the
picture tokens of the real model's blocks. Two file layouts are in use:

- diffusers (InstantX, Shakker-Labs, jasperai): the control picture is given as
  a VAE latent, and output k serves a run of neighbouring blocks
- XLabs-AI: the control picture is given as pixels, and the outputs take turns
"""
import math

import torch
from torch import nn

from backend.nn.flux import DoubleStreamBlock, EmbedND, IntegratedFluxTransformer2DModel, MLPEmbedder, SingleStreamBlock, timestep_embedding


class FluxControlNet(nn.Module):
    def __init__(self, depth, depth_single, xlabs=False, modes=0, guidance_embed=True, hidden_size=3072, num_heads=24, context_in_dim=4096, vec_in_dim=768, axes_dim=(16, 56, 56), mlp_ratio=4.0):
        super().__init__()
        self.xlabs = xlabs
        self.vec_in_dim = vec_in_dim
        self.pe_embedder = EmbedND(dim=hidden_size // num_heads, theta=10000, axes_dim=list(axes_dim))
        self.img_in = nn.Linear(64, hidden_size)
        self.time_in = MLPEmbedder(256, hidden_size)
        self.vector_in = MLPEmbedder(vec_in_dim, hidden_size)
        self.guidance_in = MLPEmbedder(256, hidden_size) if guidance_embed else None
        self.txt_in = nn.Linear(context_in_dim, hidden_size)
        self.double_blocks = nn.ModuleList([DoubleStreamBlock(hidden_size, num_heads, mlp_ratio, qkv_bias=True) for _ in range(depth)])
        self.single_blocks = nn.ModuleList([SingleStreamBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth_single)])
        self.controlnet_blocks = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(depth)])
        self.controlnet_single_blocks = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(depth_single)])
        self.pos_embed_input = nn.Linear(64, hidden_size)
        self.mode_in = nn.Embedding(modes, hidden_size) if modes else None
        if xlabs:
            layers = []
            for i, stride in enumerate((1, 1, 2, 1, 2, 1, 2, 1)):
                layers += [nn.Conv2d(16 if i else 3, 16, 3, padding=1, stride=stride), nn.SiLU()]
            self.input_hint_block = nn.Sequential(*layers[:-1])

    _patchify = IntegratedFluxTransformer2DModel._patchify

    def forward(self, x, hint, timesteps, context, y=None, guidance=None, mode=None):
        """x and hint are latents (hint: pixels in -1..1 for XLabs). Returns the
        outputs for the double and for the single blocks."""
        bs = x.shape[0]
        img, img_ids, _, _ = self._patchify(x, bs)
        if self.xlabs:
            hint = self.input_hint_block(hint)
        img = self.img_in(img) + self.pos_embed_input(self._patchify(hint, bs)[0])

        # Chroma has neither pooled text nor guidance; these are the neutral
        # values of the model that the ControlNet was trained with.
        if y is None:
            y = torch.zeros((bs, self.vec_in_dim), device=x.device, dtype=x.dtype)
        vec = self.time_in(timestep_embedding(timesteps, 256).to(x.dtype)) + self.vector_in(y)
        if self.guidance_in is not None:
            if guidance is None:
                guidance = torch.full((bs,), 3.5, device=x.device, dtype=torch.float32)
            vec = vec + self.guidance_in(timestep_embedding(guidance, 256).to(x.dtype))

        txt = self.txt_in(context)
        if self.mode_in is not None:
            token = self.mode_in(torch.full((bs, 1), int(mode or 0), device=x.device, dtype=torch.long))
            txt = torch.cat((token.to(txt), txt), dim=1)
        txt_len = txt.shape[1]
        txt_ids = torch.zeros((bs, txt_len, 3), device=x.device, dtype=x.dtype)
        pe = self.pe_embedder(torch.cat((txt_ids, img_ids), dim=1))

        double, single = [], []
        for block, out in zip(self.double_blocks, self.controlnet_blocks):
            img, txt = block(img=img, txt=txt, vec=vec, pe=pe)
            double.append(out(img))
        if len(self.single_blocks) > 0:
            img = torch.cat((txt, img), 1)
            for block, out in zip(self.single_blocks, self.controlnet_single_blocks):
                img = block(img, vec=vec, pe=pe)
                single.append(out(img[:, txt_len:]))
        return double, single


class FluxControl:
    """What the ControlNets add to one forward pass of the model. They run when
    the first output is asked for: a pass that First Block Cache skips then
    skips them too."""

    def __init__(self, parts):
        self.parts = parts              # [(name, function giving (double, single, takes_turns))]
        self.outputs = None

    @property
    def tag(self):
        return tuple(name for name, _ in self.parts)

    def add(self, hidden, kind, index, total, start=0):
        """Add to the picture tokens, which begin at `start`, after block `index` of `total`."""
        if self.outputs is None:
            self.outputs = [run() for _, run in self.parts]
        for double, single, takes_turns in self.outputs:
            outputs = double if kind == "double" else single
            if not outputs:
                continue
            k = index % len(outputs) if takes_turns else index // math.ceil(total / len(outputs))
            out = outputs[k].to(hidden)
            # reference pictures (Kontext) come after the picture itself
            hidden[:, start:start + out.shape[1]] += out
        return hidden


DIFFUSERS_NAMES = {
    "x_embedder": "img_in",
    "context_embedder": "txt_in",
    "controlnet_x_embedder": "pos_embed_input",
    "controlnet_mode_embedder": "mode_in",
    "time_text_embed.timestep_embedder.linear_1": "time_in.in_layer",
    "time_text_embed.timestep_embedder.linear_2": "time_in.out_layer",
    "time_text_embed.text_embedder.linear_1": "vector_in.in_layer",
    "time_text_embed.text_embedder.linear_2": "vector_in.out_layer",
    "time_text_embed.guidance_embedder.linear_1": "guidance_in.in_layer",
    "time_text_embed.guidance_embedder.linear_2": "guidance_in.out_layer",
}
DOUBLE_NAMES = {
    "norm1.linear": "img_mod.lin", "norm1_context.linear": "txt_mod.lin",
    "attn.to_out.0": "img_attn.proj", "attn.to_add_out": "txt_attn.proj",
    "ff.net.0.proj": "img_mlp.0", "ff.net.2": "img_mlp.2",
    "ff_context.net.0.proj": "txt_mlp.0", "ff_context.net.2": "txt_mlp.2",
    "attn.norm_q": "img_attn.norm.query_norm", "attn.norm_k": "img_attn.norm.key_norm",
    "attn.norm_added_q": "txt_attn.norm.query_norm", "attn.norm_added_k": "txt_attn.norm.key_norm",
}
SINGLE_NAMES = {
    "norm.linear": "modulation.lin", "proj_out": "linear2",
    "attn.norm_q": "norm.query_norm", "attn.norm_k": "norm.key_norm",
}
DOUBLE_JOINED = {
    "img_attn.qkv": ("attn.to_q", "attn.to_k", "attn.to_v"),
    "txt_attn.qkv": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
}
SINGLE_JOINED = {"linear1": ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp")}


def from_diffusers(sd):
    """Diffusers names and separate q, k, v -> the names and joined qkv used here."""
    out, joined = {}, {}
    for key, value in sd.items():
        name, _, kind = key.rpartition(".")
        prefix, block = "", name
        for theirs, ours, names, joins in (("transformer_blocks.", "double_blocks.", DOUBLE_NAMES, DOUBLE_JOINED), ("single_transformer_blocks.", "single_blocks.", SINGLE_NAMES, SINGLE_JOINED)):
            if not name.startswith(theirs):
                continue
            number, _, block = name[len(theirs):].partition(".")
            prefix = f"{ours}{number}."
            for target, parts in joins.items():
                if block in parts:
                    joined.setdefault(f"{prefix}{target}.{kind}", [None] * len(parts))[parts.index(block)] = value
                    break
            else:
                new = names.get(block, block)
                out[f"{prefix}{new}.{'scale' if new.endswith('_norm') else kind}"] = value
            break
        else:
            out[f"{DIFFUSERS_NAMES.get(name, name)}.{kind}"] = value
    for key, parts in joined.items():
        if any(p is None for p in parts):
            raise ValueError(f"This Flux ControlNet file is incomplete ({key}).")
        out[key] = torch.cat(parts, dim=0)
    return out


def is_flux_controlnet(sd):
    return "controlnet_blocks.0.weight" in sd and ("transformer_blocks.0.attn.to_q.weight" in sd or "double_blocks.0.img_attn.qkv.weight" in sd)


def convert(sd):
    """(state dict in the names used here, arguments for FluxControlNet)"""
    if "transformer_blocks.0.attn.to_q.weight" in sd:
        sd = from_diffusers(sd)

    def count(prefix):
        return len({k.split(".")[1] for k in sd if k.startswith(prefix)})

    inputs = sd["pos_embed_input.weight"].shape[1] if "pos_embed_input.weight" in sd else 0
    if inputs != 64:
        raise ValueError(f"This Flux ControlNet expects a different kind of control picture ({inputs} channels instead of 64), for example one made for inpainting. That is not supported yet.")
    hidden, qk = sd["img_in.weight"].shape[0], sd["double_blocks.0.img_attn.norm.query_norm.scale"].shape[0]
    return sd, dict(
        depth=count("double_blocks."), depth_single=count("single_blocks."), xlabs="input_hint_block.0.weight" in sd,
        modes=sd["mode_in.weight"].shape[0] if "mode_in.weight" in sd else 0, guidance_embed="guidance_in.in_layer.weight" in sd,
        hidden_size=hidden, num_heads=hidden // qk, context_in_dim=sd["txt_in.weight"].shape[1], vec_in_dim=sd["vector_in.in_layer.weight"].shape[1],
    )
