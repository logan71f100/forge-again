"""The Flux and Chroma blocks let go of each intermediate result as soon as it
has been used, which is what keeps a pass's working memory down. These tests
hold the blocks to the plain, keep-everything version of the same maths.

The double blocks have to match it to the bit. The single blocks put attention
and MLP through linear2 separately and add the results, where the plain version
joins them first: the same sum taken in a different order, so they are held to
a few parts in a million.

    python -m unittest tests.unit.test_flux_blocks
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'packages_3rdparty')]

import torch

from backend import operations
from backend.nn import chroma, flux
from backend.nn.flux import attention
from backend.utils import fp16_fix

HIDDEN, HEADS, IMG, TXT = 32, 2, 12, 5


def position_encoding(tokens):
    ids = torch.zeros(1, tokens, 3)
    ids[0, :, 1] = torch.arange(tokens)
    return flux.EmbedND(dim=HIDDEN // HEADS, theta=10000, axes_dim=[4, 6, 6])(ids)


def modulation():
    return chroma.ModulationOut(shift=torch.randn(1, 1, HIDDEN) * .1, scale=torch.randn(1, 1, HIDDEN) * .1, gate=torch.randn(1, 1, HIDDEN) * .1 + 1)


def built(block):
    """q and k each have a norm of their own, both starting out as all ones:
    given different numbers, one used in place of the other shows."""
    for name, value in block.named_parameters():
        if name.endswith('norm.scale'):
            value.data = torch.rand_like(value) + .5
    return block


def split_heads(qkv):
    B, L, _ = qkv.shape
    return qkv.view(B, L, 3, HEADS, -1).permute(2, 0, 3, 1, 4)


def plain_single(block, x, shift, scale, gate, pe):
    x_mod = (1 + scale) * block.pre_norm(x) + shift
    qkv, mlp = torch.split(block.linear1(x_mod), [3 * HIDDEN, block.mlp_hidden_dim], dim=-1)
    q, k, v = split_heads(qkv)
    q, k = block.norm(q, k, v)
    attn = attention(q, k, v, pe=pe)
    output = block.linear2(torch.cat((attn, block.mlp_act(mlp)), dim=2))
    return fp16_fix(x + gate * output)


def plain_double(block, img, txt, img_mod1, img_mod2, txt_mod1, txt_mod2, pe):
    img_q, img_k, img_v = split_heads(block.img_attn.qkv((1 + img_mod1.scale) * block.img_norm1(img) + img_mod1.shift))
    img_q, img_k = block.img_attn.norm(img_q, img_k, img_v)
    txt_q, txt_k, txt_v = split_heads(block.txt_attn.qkv((1 + txt_mod1.scale) * block.txt_norm1(txt) + txt_mod1.shift))
    txt_q, txt_k = block.txt_attn.norm(txt_q, txt_k, txt_v)
    attn = attention(torch.cat((txt_q, img_q), dim=2), torch.cat((txt_k, img_k), dim=2), torch.cat((txt_v, img_v), dim=2), pe=pe)
    txt_attn, img_attn = attn[:, :txt.shape[1]], attn[:, txt.shape[1]:]
    img = img + img_mod1.gate * block.img_attn.proj(img_attn)
    img = img + img_mod2.gate * block.img_mlp((1 + img_mod2.scale) * block.img_norm2(img) + img_mod2.shift)
    txt = txt + txt_mod1.gate * block.txt_attn.proj(txt_attn)
    txt = txt + txt_mod2.gate * block.txt_mlp((1 + txt_mod2.scale) * block.txt_norm2(txt) + txt_mod2.shift)
    return img, txt


class Blocks(unittest.TestCase):
    def assertSameSum(self, got, want):
        self.assertEqual(got.shape, want.shape)
        self.assertTrue(torch.allclose(got, want, rtol=1e-5, atol=1e-6), f'largest difference {(got - want).abs().max():.2e}')

    def setUp(self):
        torch.manual_seed(3)
        self.img, self.txt = torch.randn(1, IMG, HIDDEN), torch.randn(1, TXT, HIDDEN)
        self.pe = position_encoding(TXT + IMG)

    @torch.no_grad()
    def test_chroma_single_block(self):
        block = built(chroma.SingleStreamBlock(HIDDEN, HEADS))
        x, mod = torch.cat((self.txt, self.img), 1), modulation()
        want = plain_single(block, x, mod.shift, mod.scale, mod.gate, self.pe)
        self.assertSameSum(block(x, mod=mod, pe=self.pe), want)

    @torch.no_grad()
    def test_flux_single_block(self):
        block = built(flux.SingleStreamBlock(HIDDEN, HEADS))
        x, vec = torch.cat((self.txt, self.img), 1), torch.randn(1, HIDDEN)
        shift, scale, gate = block.modulation(vec)
        want = plain_single(block, x, shift, scale, gate, self.pe)
        self.assertSameSum(block(x, vec=vec, pe=self.pe), want)

    @torch.no_grad()
    def test_flux_double_block(self):
        block = built(flux.DoubleStreamBlock(HIDDEN, HEADS, mlp_ratio=4.0, qkv_bias=True))
        vec = torch.randn(1, HIDDEN)
        img_mods, txt_mods = block.img_mod(vec), block.txt_mod(vec)
        mods = [chroma.ModulationOut(*m[:3]) for m in (img_mods, img_mods[3:], txt_mods, txt_mods[3:])]
        want_img, want_txt = plain_double(block, self.img, self.txt, *mods, self.pe)
        got_img, got_txt = block(img=self.img, txt=self.txt, vec=vec, pe=self.pe)
        self.assertTrue(torch.equal(got_img, fp16_fix(want_img)))
        self.assertTrue(torch.equal(got_txt, fp16_fix(want_txt)))

    @torch.no_grad()
    def test_chroma_double_block(self):
        block = built(chroma.DoubleStreamBlock(HIDDEN, HEADS, mlp_ratio=4.0, qkv_bias=True))
        mods = [modulation() for _ in range(4)]
        want_img, want_txt = plain_double(block, self.img, self.txt, *mods, self.pe)
        got_img, got_txt = block(img=self.img, txt=self.txt, mod=((mods[0], mods[1]), (mods[2], mods[3])), pe=self.pe)
        self.assertTrue(torch.equal(got_img, want_img))
        self.assertTrue(torch.equal(got_txt, fp16_fix(want_txt)))


class Unsliceable(torch.nn.Module):
    """Stands in for a 4-bit layer, whose weight is packed and cannot be cut up."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.calls = inner, 0

    def forward(self, x):
        self.calls += 1
        return self.inner(x)


def forge_linear(*size):
    """The Linear Forge builds models from, holding the same numbers as a plain one."""
    plain = torch.nn.Linear(*size)
    with operations.using_forge_operations(device=torch.device('cpu'), dtype=torch.float32, manual_cast_enabled=True):
        layer = torch.nn.Linear(*size)
    layer.load_state_dict(plain.state_dict())
    return layer, plain


if __name__ == '__main__':
    unittest.main()
