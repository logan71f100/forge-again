"""Flux ControlNet against the reference implementation in diffusers (CPU, tiny models).

    python -m unittest tests.unit.test_flux_controlnet
"""
import os
import sys
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "packages_3rdparty"))
from backend.args import args  # noqa: E402

args.always_cpu = True          # before anything below looks for a graphics card

from backend.misc.first_block_cache import cache
from backend.nn.chroma import IntegratedChromaTransformer2DModel
from backend.nn.cnets import flux as cnets
from backend.nn.flux import IntegratedFluxTransformer2DModel
from backend.patcher.controlnet import FluxControlNetPatch

HEADS, HEAD, AXES, TEXT, POOLED = 2, 16, (4, 6, 6), 24, 20
WIDTH = HEADS * HEAD
SHARED = dict(patch_size=1, in_channels=64, attention_head_dim=HEAD, num_attention_heads=HEADS, joint_attention_dim=TEXT, pooled_projection_dim=POOLED, guidance_embeds=True, axes_dims_rope=AXES)


def randomize(model, seed):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.1 + (1.0 if p.ndim == 1 and p.shape[0] == HEAD else 0.0))
    return model.eval()


def reference_net(double=2, single=0, modes=None, seed=1):
    from diffusers import FluxControlNetModel
    return randomize(FluxControlNetModel(num_layers=double, num_single_layers=single, num_mode=modes, **SHARED), seed)


def our_net(sd):
    sd, config = cnets.convert(dict(sd))
    net = cnets.FluxControlNet(axes_dim=AXES, **config)
    net.load_state_dict(sd)
    net.dtype = torch.float32
    return net.eval()


def our_flux(reference, double, single):
    sd = cnets.from_diffusers(reference.state_dict())
    scale, shift = sd.pop("norm_out.linear.weight").chunk(2), sd.pop("norm_out.linear.bias").chunk(2)
    sd["final_layer.adaLN_modulation.1.weight"], sd["final_layer.adaLN_modulation.1.bias"] = torch.cat(scale[::-1]), torch.cat(shift[::-1])
    for kind in ("weight", "bias"):
        sd[f"final_layer.linear.{kind}"] = sd.pop(f"proj_out.{kind}")
    model = IntegratedFluxTransformer2DModel(in_channels=16, vec_in_dim=POOLED, context_in_dim=TEXT, hidden_size=WIDTH, mlp_ratio=4.0, num_heads=HEADS, depth=double, depth_single_blocks=single, axes_dim=list(AXES), theta=10000, qkv_bias=True, guidance_embed=True)
    model.load_state_dict(sd)
    return model.eval()


def patch(net, hint, strength=1.0, area=(0.0, 1.0)):
    p = FluxControlNetPatch(net, load_device=torch.device("cpu"), manual_cast_dtype=torch.float32).set_cond_hint(hint, strength, area)
    p.model_sampling_current = types.SimpleNamespace(timestep=lambda t: t, calculate_input=lambda t, x: x)
    p.timestep_range = (1.0 - area[0], 1.0 - area[1])
    return p


class FluxControlNetTests(unittest.TestCase):
    def setUp(self):
        mode = torch.inference_mode()
        mode.__enter__()
        self.addCleanup(mode.__exit__, None, None, None)
        gen = torch.Generator().manual_seed(0)
        self.x, self.hint = torch.randn(2, 16, 8, 12, generator=gen), torch.randn(2, 16, 8, 12, generator=gen)
        self.text, self.pooled = torch.randn(2, 5, TEXT, generator=gen), torch.randn(2, POOLED, generator=gen)
        self.t, self.guidance = torch.tensor([0.7, 0.7]), torch.tensor([3.5, 3.5])
        self.cond = dict(c_crossattn=self.text, y=self.pooled, guidance=self.guidance)
        cache.disable()

    def tokens(self, x):
        return IntegratedFluxTransformer2DModel._patchify(None, x, x.shape[0])

    def reference_outputs(self, net, scale=1.0, **more):
        img, ids, _, _ = self.tokens(self.x)
        return net(hidden_states=img, controlnet_cond=self.tokens(self.hint)[0], conditioning_scale=scale, encoder_hidden_states=self.text, pooled_projections=self.pooled, timestep=self.t, guidance=self.guidance, img_ids=ids[0], txt_ids=torch.zeros(5, 3), return_dict=False, **more)

    def assertSame(self, a, b, tolerance=2e-4):
        self.assertEqual(a.shape, b.shape)
        self.assertGreater(b.abs().max().item(), 1e-3)
        self.assertLess((a - b).abs().max().item() / b.abs().max().item(), tolerance)

    def test_outputs_match_diffusers(self):
        for double, single, modes in ((3, 0, None), (2, 2, None), (2, 1, 7)):
            with self.subTest(double=double, single=single, modes=modes):
                reference = reference_net(double, single, modes)
                more = dict(controlnet_mode=torch.full((2, 1), 2)) if modes else {}
                want_double, want_single = self.reference_outputs(reference, **more)
                got_double, got_single = our_net(reference.state_dict())(self.x, self.hint, self.t, self.text, self.pooled, self.guidance, mode=2)
                self.assertEqual((len(got_double), len(got_single)), (double, single))
                for a, b in zip(got_double + got_single, list(want_double) + list(want_single or [])):
                    self.assertSame(a, b)

    def test_controlled_flux_matches_diffusers(self):
        from diffusers import FluxTransformer2DModel
        reference = randomize(FluxTransformer2DModel(num_layers=5, num_single_layers=5, **SHARED), 2)
        net = reference_net(2, 2)
        img, ids, h, w = self.tokens(self.x)
        double, single = self.reference_outputs(net, scale=0.6)
        want = reference(hidden_states=img, encoder_hidden_states=self.text, pooled_projections=self.pooled, timestep=self.t, guidance=self.guidance, img_ids=ids[0], txt_ids=torch.zeros(5, 3), controlnet_block_samples=double, controlnet_single_block_samples=single, return_dict=False)[0]
        model = our_flux(reference, 5, 5)
        control = patch(our_net(net.state_dict()), self.hint, strength=0.6).get_control(self.x, self.t, self.cond, 1)
        got = model(self.x, self.t, self.text, self.pooled, self.guidance, control=control)
        self.assertSame(self.tokens(got)[0], want)
        plain = model(self.x, self.t, self.text, self.pooled, self.guidance)
        self.assertGreater((plain - got).abs().max().item(), 1e-3)

    def test_first_block_cache_notices_the_control_ending(self):
        from diffusers import FluxTransformer2DModel
        model = our_flux(randomize(FluxTransformer2DModel(num_layers=3, num_single_layers=2, **SHARED), 2), 3, 2)
        net = our_net(reference_net(2).state_dict())
        p = patch(net, self.hint, area=(0.0, 0.5))
        runs = []
        original = net.forward
        net.forward = lambda *a, **k: runs.append(1) or original(*a, **k)

        def step(t):
            t = torch.full((2,), t)
            return model(self.x, t, self.text, self.pooled, self.guidance, control=p.get_control(self.x, t, self.cond, 1))

        cache.configure(True, threshold=1e9)
        try:
            step(0.9)
            step(0.8)
            self.assertEqual((len(runs), cache.hits), (1, 1))       # a skipped pass skips the ControlNet too
            after = step(0.4)
            self.assertEqual((len(runs), cache.hits), (1, 1))
        finally:
            cache.disable()
        self.assertSame(after, step(0.4))

    def test_chroma(self):
        torch.manual_seed(3)
        model = IntegratedChromaTransformer2DModel(in_channels=16, vec_in_dim=POOLED, context_in_dim=TEXT, hidden_size=WIDTH, mlp_ratio=4.0, num_heads=HEADS, depth=3, depth_single_blocks=2, axes_dim=list(AXES), theta=10000, qkv_bias=True, guidance_out_dim=WIDTH, guidance_hidden_dim=40, guidance_n_layers=2).eval()
        net = our_net(reference_net(2, 1).state_dict())
        cond = dict(c_crossattn=self.text)
        plain = model(self.x, self.t, self.text)
        with_control = model(self.x, self.t, self.text, control=patch(net, self.hint).get_control(self.x, self.t, cond, 1))
        off = model(self.x, self.t, self.text, control=patch(net, self.hint, strength=0.0).get_control(self.x, self.t, cond, 1))
        self.assertGreater((plain - with_control).abs().max().item(), 1e-3)
        self.assertTrue(torch.equal(plain, off))

    def test_xlabs_layout(self):
        torch.manual_seed(4)
        reference = cnets.FluxControlNet(depth=2, depth_single=0, xlabs=True, hidden_size=WIDTH, num_heads=HEADS, context_in_dim=TEXT, vec_in_dim=POOLED, axes_dim=AXES)
        net = our_net(reference.state_dict())
        self.assertTrue(net.xlabs)
        pixels = torch.rand(1, 3, 50, 70)                           # not the size of the picture
        control = patch(net, pixels).get_control(self.x, self.t, self.cond, 1)
        outputs = [torch.ones(1, 24, WIDTH) * k for k in (1.0, 2.0)]
        _, _, takes_turns = control.parts[0][1]()
        control.outputs = [(outputs, [], takes_turns)]
        added = [control.add(torch.zeros(1, 24, WIDTH), "double", i, 5)[0, 0, 0].item() for i in range(5)]
        self.assertEqual(added, [1, 2, 1, 2, 1])
        control.outputs = [(outputs, [], False)]
        added = [control.add(torch.zeros(1, 24, WIDTH), "double", i, 5)[0, 0, 0].item() for i in range(5)]
        self.assertEqual(added, [1, 1, 1, 2, 2])

    def test_weights(self):
        net = our_net(reference_net(1).state_dict())
        p = patch(net, self.hint[:1], strength=0.5)
        p.cond_scale, p.uncond_scale = 1.0, 0.0
        p.transformer_options = dict(cond_or_uncond=[1, 0], sigmas=self.t)
        self.assertEqual(p.weight(4, 4, 6, 2, p.transformer_options).flatten().tolist(), [0, 0, 0.5, 0.5])
        p.advanced_mask_weighting = torch.cat((torch.zeros(1, 1, 64, 48), torch.ones(1, 1, 64, 48)), 3)
        w = p.weight(4, 4, 6, 2, p.transformer_options)
        self.assertEqual(w.shape, (4, 24, 1))
        self.assertEqual(w[2].view(4, 6)[0].tolist(), [0, 0, 0, 0.5, 0.5, 0.5])

    def test_two_nets_and_reference_pictures(self):
        net = our_net(reference_net(1).state_dict())
        first, second = patch(net, self.hint, 0.5), patch(net, self.hint, 0.25)
        second.set_previous_controlnet(first)
        img = torch.zeros(2, 5 + 24 + 7, WIDTH)                     # text, picture, a Kontext reference
        out = second.get_control(self.x, self.t, self.cond, 1).add(img.clone(), "double", 0, 1, start=5)
        alone = net(self.x, self.hint, self.t, self.text, self.pooled, self.guidance)[0][0]
        self.assertSame(out[:, 5:29], alone * 0.75)
        self.assertEqual(out[:, :5].abs().sum() + out[:, 29:].abs().sum(), 0)

    def test_unsupported_file_says_so(self):
        sd = dict(reference_net(1).state_dict())
        sd["controlnet_x_embedder.weight"] = torch.zeros(WIDTH, 260)
        with self.assertRaisesRegex(ValueError, "not supported"):
            cnets.convert(sd)
        self.assertFalse(cnets.is_flux_controlnet({"zero_convs.0.0.weight": 0}))


if __name__ == "__main__":
    unittest.main()
