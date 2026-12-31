"""Interrupt has to be noticed inside a pass, not only between the sampler's
calls to the model.

    python -m unittest tests.unit.test_stop_request
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'packages_3rdparty')]

import torch

from backend.misc import stop_request
from backend.nn import chroma, flux


class Stopped(BaseException):
    pass


class StopRequest(unittest.TestCase):

    def test_raises_what_the_listener_catches_once_asked(self):
        asked = [False]
        with stop_request.listening(lambda: asked[0], Stopped):
            stop_request.stop_if_asked()
            asked[0] = True
            with self.assertRaises(Stopped):
                stop_request.stop_if_asked()


class ModelsAskBetweenBlocks(unittest.TestCase):
    """Each model has to ask once per block, so a click lands within a block's
    time. Counted on the real models, small."""

    def blocks_run_before_stopping(self, model, call, stop_at):
        asks = [0]

        def asked():
            asks[0] += 1
            return asks[0] >= stop_at

        ran = []
        for block in list(model.double_blocks) + list(model.single_blocks):
            block.register_forward_hook(lambda *_: ran.append(1))
        with self.assertRaises(Stopped):
            with stop_request.listening(asked, Stopped):
                call(model)
        return len(ran)

    @torch.no_grad()
    def test_chroma_stops_at_the_block_it_was_asked_at(self):
        model = chroma.IntegratedChromaTransformer2DModel(
            in_channels=4, vec_in_dim=8, context_in_dim=16, hidden_size=48, mlp_ratio=2.0, num_heads=2, depth=2, depth_single_blocks=3,
            axes_dim=[8, 8, 8], theta=10000, qkv_bias=True, guidance_out_dim=48, guidance_hidden_dim=32, guidance_n_layers=1)

        def call(m):
            m(torch.randn(1, 4, 8, 8), torch.tensor([0.5]), torch.randn(1, 5, 16))

        self.assertEqual(self.blocks_run_before_stopping(model, call, stop_at=4), 3)


if __name__ == '__main__':
    unittest.main()
