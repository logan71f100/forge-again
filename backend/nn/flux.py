# Single File Implementation of Flux with aggressive optimizations, Copyright Forge 2024
# If used outside Forge, only non-commercial use is allowed.
# See also https://github.com/black-forest-labs/flux


import math
import torch

from torch import nn
from einops import rearrange, repeat
from backend.attention import attention_function
from backend.operations import linear_by_piece, linear_of_pieces
from backend.misc import stop_request
from backend.misc.first_block_cache import cache as first_block_cache
from backend.utils import fp16_fix, tensor2parameter


def attention(q, k, v, pe):
    q, k = apply_rope(q, k, pe)
    x = attention_function(q, k, v, q.shape[1], skip_reshape=True)
    return x


def rope(pos, dim, theta):
    if pos.device.type == "mps" or pos.device.type == "xpu":
        scale = torch.arange(0, dim, 2, dtype=torch.float32, device=pos.device) / dim
    else:
        scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta ** scale)

    # out = torch.einsum("...n,d->...nd", pos, omega)
    out = pos.unsqueeze(-1) * omega.unsqueeze(0)

    cos_out = torch.cos(out)
    sin_out = torch.sin(out)
    out = torch.stack([cos_out, -sin_out, sin_out, cos_out], dim=-1)
    del cos_out, sin_out

    # out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    b, n, d, _ = out.shape
    out = out.view(b, n, d, 2, 2)

    return out.float()


def rotated(x, freqs_cis):
    """Position encoding applied to q or to k. One at a time, so that a block
    can let go of the unrotated one before it makes the next."""
    if x.dtype == torch.float16:
        # Rotate in the model's own fp16. Going up to fp32 and back, as below,
        # ends in the same fp16 rounding, so it buys no accuracy that survives
        # (mean error against exact maths 0.00017 here, 0.00012 there, on
        # values around 0.8) and costs three times the memory traffic:
        # at 1696x2048 on a 2080 Ti, 7.9 ms and 1347 MB a call against 2.5 ms
        # and 687 MB, 57 calls a pass.
        freqs_cis = freqs_cis.to(x.dtype)
        pairs = x.reshape(*x.shape[:-1], -1, 1, 2)
        out = freqs_cis[..., 0] * pairs[..., 0]
        out.addcmul_(freqs_cis[..., 1], pairs[..., 1])  # added onto the first half, not into a third tensor
        return out.reshape(*x.shape)

    x_ = x.float().reshape(*x.shape[:-1], -1, 1, 2)
    out = freqs_cis[..., 0] * x_[..., 0] + freqs_cis[..., 1] * x_[..., 1]
    del x_
    return out.reshape(*x.shape).type_as(x)


def apply_rope(xq, xk, freqs_cis):
    return rotated(xq, freqs_cis), rotated(xk, freqs_cis)


def heads(x, num_heads):
    # rearrange(x, "B L (H D) -> B H L D")
    return x.view(x.size(0), x.size(1), num_heads, -1).permute(0, 2, 1, 3)


GELU_SLICE_BYTES = 32 * 1024 * 1024


def gelu_in_place(x):
    """tanh GELU written back over its input, a slice of the tokens at a time.

    The MLP's hidden layer is the widest thing a block makes, four times the
    width of the block. Out of place, GELU needs a second tensor that size for
    a moment, and that moment was a block's peak."""
    if x.requires_grad:
        return torch.nn.functional.gelu(x, approximate="tanh")
    per_token = x[:, :1].nelement() * x.element_size()
    for part in x.split(max(1, GELU_SLICE_BYTES // max(1, per_token)), dim=1):
        part.copy_(torch.nn.functional.gelu(part, approximate="tanh"))
    return x


def normed_qkv(attn, x):
    """q, k and v of a SelfAttention for `x`, q and k normalised, each in
    memory of its own. From the one Linear they would be three views of a
    single block, which stays whole until the last of them is done with."""
    width = x.shape[-1]
    with linear_by_piece(attn.qkv, x) as piece:
        q = attn.norm.query_norm(heads(piece(0, width), attn.num_heads))
        k = attn.norm.key_norm(heads(piece(width, width), attn.num_heads))
        v = heads(piece(2 * width, width), attn.num_heads)
    return q, k, v


def joined_attention(txt_qkv, img_qkv, pe):
    """Attention over text and image tokens together, from each side's q, k
    and v. The lists are emptied as their parts are joined."""
    q = rotated(torch.cat((txt_qkv.pop(0), img_qkv.pop(0)), dim=2), pe)
    k = rotated(torch.cat((txt_qkv.pop(0), img_qkv.pop(0)), dim=2), pe)
    v = torch.cat((txt_qkv.pop(0), img_qkv.pop(0)), dim=2)
    return attention_function(q, k, v, q.shape[1], skip_reshape=True)


def mlp_in_place(mlp, x):
    """A block's MLP (Linear, tanh GELU, Linear) with the GELU done in place."""
    x = mlp[0](x)
    x = gelu_in_place(x)
    return mlp[2](x)


def single_stream(block, x, scale, shift, pe):
    """What a single block adds to `x`, before its gate.

    linear1 makes q, k, v and the MLP's input in one go, seven times the width
    of the block, and all of it used to stay until the MLP was done. Here each
    piece is made when it is needed: q, k and v go once attention has run, and
    the MLP's input does not exist until then. linear2 takes attention and MLP
    as they are, in place of a joined copy five times the width."""
    width, mlp_width, num_heads = block.hidden_size, block.mlp_hidden_dim, block.num_heads
    x_mod = (1 + scale) * block.pre_norm(x) + shift
    with linear_by_piece(block.linear1, x_mod) as piece:
        q = rotated(block.norm.query_norm(heads(piece(0, width), num_heads)), pe)
        k = rotated(block.norm.key_norm(heads(piece(width, width), num_heads)), pe)
        v = heads(piece(2 * width, width), num_heads)
        attn = attention_function(q, k, v, num_heads, skip_reshape=True)
        del q, k, v
        mlp = piece(3 * width, mlp_width)
    del x_mod, piece
    mlp = gelu_in_place(mlp)
    return linear_of_pieces(block.linear2, (attn, mlp))


def timestep_embedding(t, dim, max_period=10000, time_factor=1000.0):
    t = time_factor * t
    half = dim // 2

    # TODO: Once A trainer for flux get popular, make timestep_embedding consistent to that trainer

    # Do not block CUDA steam, but having about 1e-4 differences with Flux official codes:
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half)

    # Block CUDA steam, but consistent with official codes:
    # freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(t.device)

    args = t[:, None].float() * freqs[None]
    del freqs
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    del args
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(t)
    return embedding


class EmbedND(nn.Module):
    def __init__(self, dim, theta, axes_dim):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids):
        n_axes = ids.shape[-1]
        emb = torch.cat(
            [rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(n_axes)],
            dim=-3,
        )
        del ids, n_axes
        return emb.unsqueeze(1)


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=True)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, x):
        x = self.silu(self.in_layer(x))
        return self.out_layer(x)


if hasattr(torch, 'rms_norm'):
    functional_rms_norm = torch.rms_norm
else:
    def functional_rms_norm(x, normalized_shape, weight, eps):
        if x.dtype in [torch.bfloat16, torch.float32]:
            n = torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + eps) * weight
        else:
            n = torch.rsqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + eps).to(x.dtype) * weight
        return x * n


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = None  # to trigger module_profile
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = 1e-6
        self.normalized_shape = [dim]

    def forward(self, x):
        if self.scale.dtype != x.dtype:
            self.scale = tensor2parameter(self.scale.to(dtype=x.dtype))
        return functional_rms_norm(x, self.normalized_shape, self.scale, self.eps)


class QKNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q, k, v):
        del v
        q = self.query_norm(q)
        k = self.key_norm(k)
        return q.to(k), k.to(q)


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm = QKNorm(head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, pe):
        qkv = self.qkv(x)

        # q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        B, L, _ = qkv.shape
        qkv = qkv.view(B, L, 3, self.num_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        del qkv

        q, k = self.norm(q, k, v)

        x = attention(q, k, v, pe=pe)
        del q, k, v

        x = self.proj(x)
        return x


class Modulation(nn.Module):
    def __init__(self, dim, double):
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=True)

    def forward(self, vec):
        out = self.lin(nn.functional.silu(vec))[:, None, :].chunk(self.multiplier, dim=-1)
        return out


class DoubleStreamBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio, qkv_bias=False):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.img_mod = Modulation(hidden_size, double=True)
        self.img_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_attn = SelfAttention(dim=hidden_size, num_heads=num_heads, qkv_bias=qkv_bias)
        self.img_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=True),
        )
        self.txt_mod = Modulation(hidden_size, double=True)
        self.txt_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_attn = SelfAttention(dim=hidden_size, num_heads=num_heads, qkv_bias=qkv_bias)
        self.txt_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=True),
        )

    def forward(self, img, txt, vec, pe):
        img_mod1_shift, img_mod1_scale, img_mod1_gate, img_mod2_shift, img_mod2_scale, img_mod2_gate = self.img_mod(vec)

        img_qkv = list(normed_qkv(self.img_attn, (1 + img_mod1_scale) * self.img_norm1(img) + img_mod1_shift))
        del img_mod1_shift, img_mod1_scale

        txt_mod1_shift, txt_mod1_scale, txt_mod1_gate, txt_mod2_shift, txt_mod2_scale, txt_mod2_gate = self.txt_mod(vec)
        del vec

        txt_qkv = list(normed_qkv(self.txt_attn, (1 + txt_mod1_scale) * self.txt_norm1(txt) + txt_mod1_shift))
        del txt_mod1_shift, txt_mod1_scale

        attn = joined_attention(txt_qkv, img_qkv, pe)
        del pe, txt_qkv, img_qkv
        txt_attn, img_attn = attn[:, :txt.shape[1]], attn[:, txt.shape[1]:]
        del attn

        img_attn, txt_attn = self.img_attn.proj(img_attn), self.txt_attn.proj(txt_attn)
        img = img + img_mod1_gate * img_attn
        del img_attn, img_mod1_gate
        hidden = mlp_in_place(self.img_mlp, (1 + img_mod2_scale) * self.img_norm2(img) + img_mod2_shift)
        img = img + img_mod2_gate * hidden
        del img_mod2_gate, img_mod2_scale, img_mod2_shift, hidden

        txt = txt + txt_mod1_gate * txt_attn
        del txt_attn, txt_mod1_gate
        hidden = mlp_in_place(self.txt_mlp, (1 + txt_mod2_scale) * self.txt_norm2(txt) + txt_mod2_shift)
        txt = txt + txt_mod2_gate * hidden
        del txt_mod2_gate, txt_mod2_scale, txt_mod2_shift, hidden

        img = fp16_fix(img)
        txt = fp16_fix(txt)

        return img, txt


class SingleStreamBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, qk_scale=None):
        super().__init__()
        self.hidden_dim = hidden_size
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.linear1 = nn.Linear(hidden_size, hidden_size * 3 + self.mlp_hidden_dim)
        self.linear2 = nn.Linear(hidden_size + self.mlp_hidden_dim, hidden_size)
        self.norm = QKNorm(head_dim)
        self.hidden_size = hidden_size
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp_act = nn.GELU(approximate="tanh")
        self.modulation = Modulation(hidden_size, double=False)

    def forward(self, x, vec, pe):
        mod_shift, mod_scale, mod_gate = self.modulation(vec)
        del vec
        output = single_stream(self, x, mod_scale, mod_shift, pe)
        del mod_shift, mod_scale, pe

        x = x + mod_gate * output
        del mod_gate, output

        x = fp16_fix(x)

        return x


class LastLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

    def forward(self, x, vec):
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=1)
        del vec
        x = (1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :]
        del scale, shift
        x = self.linear(x)
        return x


class IntegratedFluxTransformer2DModel(nn.Module):
    def __init__(self, in_channels: int, vec_in_dim: int, context_in_dim: int, hidden_size: int, mlp_ratio: float, num_heads: int, depth: int, depth_single_blocks: int, axes_dim: list[int], theta: int, qkv_bias: bool, guidance_embed: bool):
        super().__init__()

        self.guidance_embed = guidance_embed
        self.in_channels = in_channels * 4
        self.out_channels = self.in_channels

        if hidden_size % num_heads != 0:
            raise ValueError(f"Hidden size {hidden_size} must be divisible by num_heads {num_heads}")

        pe_dim = hidden_size // num_heads
        if sum(axes_dim) != pe_dim:
            raise ValueError(f"Got {axes_dim} but expected positional dim {pe_dim}")

        self.hidden_size = hidden_size
        self.num_heads = num_heads

        self.pe_embedder = EmbedND(dim=pe_dim, theta=theta, axes_dim=axes_dim)
        self.img_in = nn.Linear(self.in_channels, self.hidden_size, bias=True)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size)
        self.vector_in = MLPEmbedder(vec_in_dim, self.hidden_size)
        self.guidance_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size) if guidance_embed else nn.Identity()
        self.txt_in = nn.Linear(context_in_dim, self.hidden_size)

        self.double_blocks = nn.ModuleList(
            [
                DoubleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                )
                for _ in range(depth)
            ]
        )

        self.single_blocks = nn.ModuleList(
            [
                SingleStreamBlock(self.hidden_size, self.num_heads, mlp_ratio=mlp_ratio)
                for _ in range(depth_single_blocks)
            ]
        )

        self.final_layer = LastLayer(self.hidden_size, 1, self.out_channels)

    def inner_forward(self, img, img_ids, txt, txt_ids, timesteps, y, guidance=None, control=None):
        if img.ndim != 3 or txt.ndim != 3:
            raise ValueError("Input img and txt tensors must have 3 dimensions.")
        img = self.img_in(img)
        vec = self.time_in(timestep_embedding(timesteps, 256).to(img.dtype))
        if self.guidance_embed:
            if guidance is None:
                raise ValueError("Didn't get guidance strength for guidance distilled model.")
            vec = vec + self.guidance_in(timestep_embedding(guidance, 256).to(img.dtype))
        vec = vec + self.vector_in(y)
        txt = self.txt_in(txt)
        del y, guidance
        ids = torch.cat((txt_ids, img_ids), dim=1)
        del txt_ids, img_ids
        pe = self.pe_embedder(ids)
        del ids

        # First Block Cache (backend/misc/first_block_cache.py): run block 0,
        # and if its residual barely moved since the last computed step reuse
        # the cached residual of every remaining block. Flow timesteps run
        # 1 -> 0, so progress through the run is 1 - t.
        # float() on a CUDA tensor is a device sync -- do it only when the cache
        # is on, so the default path does not stall the CPU on every forward.
        cache_key = None
        if first_block_cache.enabled:
            t_key = float(timesteps.flatten()[0])
            cache_key = first_block_cache.begin_call(progress=1.0 - t_key, t_key=t_key)
        img_before = img
        img, txt = self.double_blocks[0](img=img, txt=txt, vec=vec, pe=pe)
        use_cache = cache_key is not None and first_block_cache.should_use_cache(cache_key, img - img_before, tag=(control and control.tag, txt.shape[1]))
        del img_before
        txt_len = txt.shape[1]

        if use_cache:
            img = first_block_cache.apply(cache_key, torch.cat((txt, img), 1))
        else:
            # the residual must start right after block 0 -- that is the state a
            # cache hit resumes from, so it has to cover double blocks 1..N as
            # well as the single blocks. Capturing it after the double blocks
            # dropped their whole contribution on every skipped step.
            hidden_before = torch.cat((txt, img), 1) if cache_key is not None else None
            for i, block in enumerate(self.double_blocks):
                stop_request.stop_if_asked()
                if i > 0:
                    img, txt = block(img=img, txt=txt, vec=vec, pe=pe)
                if control is not None:
                    img = control.add(img, "double", i, len(self.double_blocks))
            img = torch.cat((txt, img), 1)
            for i, block in enumerate(self.single_blocks):
                stop_request.stop_if_asked()
                img = block(img, vec=vec, pe=pe)
                if control is not None:
                    img = control.add(img, "single", i, len(self.single_blocks), start=txt_len)
            if cache_key is not None:
                first_block_cache.store(cache_key, img - hidden_before)
                del hidden_before
        del pe
        img = img[:, txt_len:, ...]
        del txt
        img = self.final_layer(img, vec)
        del vec
        return img

    def _patchify(self, x, bs, index=0, h_offset=0, w_offset=0):
        """Patchify a latent into tokens + position ids.

        index goes into id dim 0 -- Kontext marks reference-image tokens with
        index=1 so RoPE separates them from the target image (index=0). The
        h/w offsets tile multiple references apart in position space.
        """
        input_device = x.device
        input_dtype = x.dtype
        patch_size = 2
        h, w = x.shape[-2], x.shape[-1]
        pad_h = (patch_size - h % patch_size) % patch_size
        pad_w = (patch_size - w % patch_size) % patch_size
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="circular")
        img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch_size, pw=patch_size)
        h_len = ((h + (patch_size // 2)) // patch_size)
        w_len = ((w + (patch_size // 2)) // patch_size)
        h_offset = ((h_offset + (patch_size // 2)) // patch_size)
        w_offset = ((w_offset + (patch_size // 2)) // patch_size)
        img_ids = torch.zeros((h_len, w_len, 3), device=input_device, dtype=input_dtype)
        img_ids[..., 0] = index
        img_ids[..., 1] = img_ids[..., 1] + torch.linspace(h_offset, h_len - 1 + h_offset, steps=h_len, device=input_device, dtype=input_dtype)[:, None]
        img_ids[..., 2] = img_ids[..., 2] + torch.linspace(w_offset, w_len - 1 + w_offset, steps=w_len, device=input_device, dtype=input_dtype)[None, :]
        img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)
        return img, img_ids, h_len, w_len

    def forward(self, x, timestep, context, y, guidance=None, transformer_options=None, **kwargs):
        bs, c, h, w = x.shape
        img, img_ids, h_len, w_len = self._patchify(x, bs)
        del x
        img_tokens = img.shape[1]

        # Kontext instruction editing: clean reference latents ride along as
        # extra tokens (index=1 position ids), attended to by every block but
        # sliced off the output. Refs are per-image (bs may be cond+uncond
        # batched -- same reference for both), stored under transformer_options
        # so they bypass cond batching entirely.
        refs = (transformer_options or {}).get('kontext_latents') or kwargs.get('kontext_latents')
        if refs:
            ref_h = 0
            ref_w = 0
            for ref in refs:
                ref = ref.to(device=img.device, dtype=img.dtype)
                if ref.shape[0] != bs:
                    ref = ref.repeat(bs // ref.shape[0], 1, 1, 1)
                h_offset = 0
                w_offset = 0
                if ref.shape[-2] + ref_h > ref.shape[-1] + ref_w:
                    w_offset = ref_w
                else:
                    h_offset = ref_h
                ref_h = max(ref_h, ref.shape[-2] + h_offset)
                ref_w = max(ref_w, ref.shape[-1] + w_offset)
                kontext, kontext_ids, _, _ = self._patchify(ref, bs, index=1, h_offset=h_offset, w_offset=w_offset)
                img = torch.cat([img, kontext], dim=1)
                img_ids = torch.cat([img_ids, kontext_ids], dim=1)

        txt_ids = torch.zeros((bs, context.shape[1], 3), device=img.device, dtype=img.dtype)
        out = self.inner_forward(img, img_ids, context, txt_ids, timestep, y, guidance, control=kwargs.get("control"))
        del img, img_ids, txt_ids, timestep, context
        out = out[:, :img_tokens]
        out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h_len, w=w_len, ph=2, pw=2)[:, :, :h, :w]
        del h_len, w_len, bs
        return out
