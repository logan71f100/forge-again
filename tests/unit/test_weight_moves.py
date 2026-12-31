"""Unit tests for how weights travel between system memory and the card.

    python -m unittest tests.unit.test_weight_moves

The ones that need a card use a few MB of it and are skipped without one.
"""
import ast
import collections
import os
import sys
import types
import unittest
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'packages_3rdparty')]

from backend.misc import home_copies

needs_card = unittest.skipUnless(torch.cuda.is_available(), 'needs a card')


def small_model():
    return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4, bias=False)).requires_grad_(False)


def to_card(model):
    was_home = home_copies.before_loading(model)
    model.to('cuda')
    home_copies.after_loading(model, was_home)


@needs_card
class HomeCopies(unittest.TestCase):
    def setUp(self):
        self.model = small_model()
        self.values = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.places = {k: p.data_ptr() for k, p in self.model.named_parameters()}

    def assertSameValues(self, values):
        for k, v in self.model.state_dict().items():
            self.assertEqual(v.device.type, 'cpu')
            self.assertTrue(torch.equal(v, values[k]), k)

    def test_unchanged_weights_are_put_back_not_copied(self):
        for _ in range(3):
            to_card(self.model)
            self.assertTrue(all(p.device.type == 'cuda' for p in self.model.parameters()))
            home_copies.bring_home(self.model)
            self.assertSameValues(self.values)
            self.assertEqual(self.places, {k: p.data_ptr() for k, p in self.model.named_parameters()})


class OnlineLoras(unittest.TestCase):
    """Adding a layer's LoRAs in one step gives what the long way gives."""

    def setUp(self):
        from backend.patcher import lora
        self.lora = lora
        torch.manual_seed(1)
        self.weight = torch.randn(12, 20)
        self.plain = [(s, ('lora', (torch.randn(12, r), torch.randn(r, 20), a, None, None, None)), 1.0, None, None)
                      for s, r, a in ((1.0, 4, 4.0), (0.75, 8, None), (-0.5, 2, 1.0))]

    def long_way(self, patches, weight=None):
        weight = self.weight if weight is None else weight
        return self.lora.merge_lora_to_weight(patches=patches, weight=weight, key='t', computation_dtype=weight.dtype)

    def one_step(self, patches, layer=None, weight=None):
        return self.lora.add_online_loras(layer or torch.nn.Identity(), 'weight', patches, self.weight if weight is None else weight)

    def test_plain_loras_match(self):
        before = self.weight.clone()
        self.assertTrue(torch.allclose(self.one_step(self.plain), self.long_way(self.plain), atol=1e-5))
        self.assertTrue(torch.equal(self.weight, before))          # the layer's own weight is not written to


class DecodeInStrips(unittest.TestCase):
    """A picture decoded in overlapping strips is the picture decoded in one go."""

    def vae(self):
        from backend.patcher.vae import VAE

        class Upscaler(torch.nn.Module):          # stands in for a decoder: every latent pixel becomes an 8x8 block
            def decode(self, latent):
                return torch.nn.functional.interpolate(latent[:, :3].float(), scale_factor=8, mode='nearest')

        vae = VAE(no_init=True)
        vae.first_stage_model, vae.vae_dtype, vae.downscale_ratio = Upscaler(), torch.float32, 8
        vae.device = vae.output_device = torch.device('cpu')
        return vae

    def test_strips_match_one_go(self):
        vae = self.vae()
        for shape in ((1, 16, 256, 212), (2, 16, 100, 180), (1, 16, 70, 64), (1, 16, 129, 131)):
            latent = torch.randn(shape)
            whole = torch.clamp((vae.first_stage_model.decode(latent) + 1.0) / 2.0, min=0.0, max=1.0)
            for bands in (2, 3, 4):
                strips = vae.decode_in_bands(latent, bands)
                self.assertEqual(strips.shape, whole.shape)
                self.assertTrue(torch.allclose(strips, whole, atol=1e-5), (shape, bands))


class BakeBeforeLoading(unittest.TestCase):
    """A GGUF model is rearranged in system memory, before it is sized and sent.

    On the card each weight made again left a hole torch could not hand back:
    2 to 3 GB of them for Flux Q4_K, which put the first picture's working
    memory off an 11 GB card.
    """

    def test_baked_where_it_is_before_it_is_sized(self):
        from unittest import mock
        from gguf import quants
        from backend import memory_management as mm
        from backend.operations_gguf import ParameterGGUF

        w = ParameterGGUF(torch.arange(4 * 34, dtype=torch.uint8).reshape(4, 34), no_init=True)
        w.gguf_cls, w.real_shape, w.computation_dtype, w.baked = quants.Q8_0, torch.Size((4, 32)), torch.float16, False
        model = torch.nn.Module()
        model.weight = w

        class Patcher:
            load_device = torch.device('cpu')
            is_clone = staticmethod(lambda other: False)
        Patcher.model = model

        seen = []

        class Sized(Exception):
            pass

        def sized(loaded):
            seen.append((loaded.model.model.weight.baked, loaded.model.model.weight.device.type))
            raise Sized

        with mock.patch.object(mm, 'current_loaded_models', []), mock.patch.object(mm.LoadedModel, 'compute_inclusive_exclusive_memory', sized):
            with self.assertRaises(Sized):
                mm.load_models_gpu([Patcher])
        self.assertEqual(seen, [(True, 'cpu')])
        self.assertTrue(model.gguf_baked)


@needs_card
class SendAhead(unittest.TestCase):
    """Swapped layers give the same answer in every mode, and stay under the limit."""

    def run_layers(self, streaming, pinned, limit=None):
        from backend import memory_management, operations, stream
        from backend.sampling.sampling_function import free_between_passes
        torch.manual_seed(0)
        layers = []
        for _ in range(12):
            layer = operations.ForgeOperations.Linear(512, 512)
            layer.weight = torch.nn.Parameter(torch.randn(512, 512) / 23, requires_grad=False)
            layer.bias = torch.nn.Parameter(torch.randn(512), requires_grad=False)
            if pinned:
                layer._apply(lambda t: t.pin_memory())
            layer.parameters_manual_cast = True
            layers.append(layer)
        x = torch.randn(64, 512).cuda()
        was, keep = stream.stream_activated, operations.MAX_BYTES_IN_FLIGHT
        stream.stream_activated = streaming
        operations.MAX_BYTES_IN_FLIGHT = limit or keep
        most = 0
        try:
            with torch.inference_mode():
                for layer in layers:
                    x = layer(x)
                    most = max(most, sum(m.size for m in operations.in_flight))
            self.assertEqual(bool(operations.in_flight), streaming)
            self.assertEqual(free_between_passes('cuda'), memory_management.get_free_memory('cuda'))
            self.assertEqual(len(operations.in_flight), 0)      # or the next pass has less to use than there is
        finally:
            stream.stream_activated, operations.MAX_BYTES_IN_FLIGHT = was, keep
        return x.cpu(), most

    def test_same_answer(self):
        expected, _ = self.run_layers(False, False)
        for pinned in (False, True):
            got, most = self.run_layers(True, pinned)
            self.assertTrue(torch.equal(got, expected))
            self.assertGreater(most, 0)


class TogetherOrApart(unittest.TestCase):
    """Prompt and negative prompt go through the model together when there is memory for both."""

    def passes(self, waiting_mb, needs_mb, free_mb=1352):
        """The batch size of each pass, how often sent weights were dropped, and the result."""
        from backend import memory_management
        from backend.sampling import condition, sampling_function as sf
        seen, dropped, sent = [], [], collections.deque([waiting_mb] if waiting_mb else [])

        def drop():
            dropped.append(1)
            sent.clear()

        model = types.SimpleNamespace(memory_required=lambda shape: shape[0] * needs_mb / 2, apply_model=lambda x, t, **c: seen.append(x.shape[0]) or x + c['c_crossattn'])
        conds = [[{'model_conds': {'c_crossattn': condition.Condition(torch.full((1, 1, 1, 1), v))}}] for v in (1.0, 2.0)]
        with mock.patch.multiple(sf, in_flight=sent, cleanup_cache=drop), mock.patch.object(sf.args, 'disable_gpu_warning', True), \
                mock.patch.multiple(memory_management, signal_empty_cache=False, give_back_idle_memory=lambda device: None, get_free_memory=lambda device: free_mb - sum(sent)):
            out = sf.calc_cond_uncond_batch(model, *conds, torch.zeros(1, 4, 8, 8), torch.ones(1), {})
        self.assertEqual([round(float(o.mean()), 4) for o in out], [1, 2])
        return seen, len(dropped)

    def test_weights_already_used_do_not_count_as_taken(self):
        self.assertEqual(self.passes(waiting_mb=109, needs_mb=1311), ([2], 1))      # 1243 free with them, 1352 without

    def test_nothing_changes_when_no_weights_are_sent(self):
        self.assertEqual(self.passes(waiting_mb=0, needs_mb=1311), ([2], 0))
        self.assertEqual(self.passes(waiting_mb=0, needs_mb=1400), ([1, 1], 0))


class PinnedMemoryGoesBack(unittest.TestCase):
    """torch keeps pinned memory for itself after the model that used it is gone."""

    def test_when_a_model_is_replaced_or_unloaded(self):
        done = []
        note = lambda name: lambda *a: done.append(name)
        with open(os.path.join(ROOT, 'modules', 'sd_models.py'), encoding='utf-8') as f:
            tree = ast.parse(f.read())
        wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('forge_model_reload', 'unload_model_weights')]
        data = types.SimpleNamespace(forge_loading_parameters=dict(checkpoint_info=None), forge_hash='another', sd_model='old')
        names = dict(torch=torch, model_data=data, print=lambda *a: None, Timer=lambda: types.SimpleNamespace(record=lambda what: None), shared=types.SimpleNamespace(state=types.SimpleNamespace()),
                     cmd_opts=types.SimpleNamespace(ckpt_dir='x'), model_path='x', gc=types.SimpleNamespace(collect=note('forget')),
                     memory_management=types.SimpleNamespace(unload_all_models=note('unload'), soft_empty_cache=note('card'), release_pinned_memory=note('pinned')))
        exec(compile(ast.Module(wanted, []), 'sd_models', 'exec'), names)
        with self.assertRaises(ValueError):         # there is no model to load next
            names['forge_model_reload']()
        self.assertEqual(done, ['unload', 'card', 'forget', 'pinned'])      # not before the old model is gone
        done.clear()
        names['unload_model_weights']()
        self.assertEqual(done, ['unload', 'pinned'])


if __name__ == '__main__':
    unittest.main()
