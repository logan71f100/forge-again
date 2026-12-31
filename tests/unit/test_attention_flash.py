"""Unit tests for the optional FlashAttention kernel for cards older than the 30-series.

    python -m unittest tests.unit.test_attention_flash

None of them needs a card or the kernel: a stand-in does the same maths.
"""
import os
import sys
import types
import unittest
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'packages_3rdparty')]

from backend import attention


class Kernel:
    """Takes and gives (batch, heads, tokens, head size), as the real one does."""

    def __init__(self, fails=None):
        self.calls, self.fails = [], fails

    def flash_attention(self, q, k, v):
        self.calls.append(tuple(q.shape))
        if self.fails:
            raise self.fails
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)


def on_card(dtype=torch.float16):
    return types.SimpleNamespace(is_cuda=True, dtype=dtype)


class Loading(unittest.TestCase):
    def load(self, result):
        def loader(name):
            self.assertEqual(name, 'flash_attn_legacy')
            if isinstance(result, Exception):
                raise result
            return result
        with mock.patch('builtins.print') as said:
            return attention.load_flash_legacy(loader), [c.args[0] for c in said.call_args_list]


    def test_installed_for_another_pytorch_is_said_once_and_left_unused(self):
        module, said = self.load(ImportError('DLL load failed while importing flash_attn_legacy_cuda'))
        self.assertIsNone(module)
        self.assertEqual(len(said), 1)
        self.assertIn('DLL load failed', said[0])
        self.assertIn('not used', said[0])


class SameAnswer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.kernel, self.tokens, self.use = Kernel(), [], True
        for p in (mock.patch.object(attention, 'FLASH_LEGACY', self.kernel),
                  mock.patch.object(attention, 'flash_legacy_fits', lambda q, k, v, head, mask, tokens: self.tokens.append(tokens) or (self.use and mask is None))):
            p.start()
            self.addCleanup(p.stop)

    def both(self, *args, **kwargs):
        self.use = False
        plain = attention.attention_pytorch(*args, **kwargs)
        self.use = True
        return plain, attention.attention_pytorch(*args, **kwargs)

    def test_heads_first_as_flux_and_chroma_give_it(self):
        q, k, v = (torch.randn(2, 3, 7, 64) for _ in range(3))
        plain, flash = self.both(q, k, v, 3, skip_reshape=True)
        self.assertEqual(flash.shape, (2, 7, 192))
        self.assertTrue(torch.equal(plain, flash))
        self.assertEqual(self.kernel.calls, [(2, 3, 7, 64)])

    def test_heads_folded_in_as_the_older_models_give_it(self):
        q, k, v = torch.randn(2, 7, 192), torch.randn(2, 5, 192), torch.randn(2, 5, 192)
        plain, flash = self.both(q, k, v, 3)
        self.assertEqual(flash.shape, (2, 7, 192))
        self.assertTrue(torch.equal(plain, flash))
        self.assertEqual(self.kernel.calls, [(2, 3, 7, 64)])
        self.assertEqual(self.tokens, [5, 5])          # the shorter side counts


class Failing(unittest.TestCase):
    def run_with(self, error):
        kernel = Kernel(fails=error)
        q, k, v = (torch.randn(1, 2, 4, 64) for _ in range(3))
        with mock.patch.object(attention, 'FLASH_LEGACY', kernel), \
                mock.patch.object(attention, 'flash_legacy_fits', lambda *a: attention.FLASH_LEGACY is not None), \
                mock.patch('builtins.print') as said:
            first = attention.attention_pytorch(q, k, v, 2, skip_reshape=True)
            second = attention.attention_pytorch(q, k, v, 2, skip_reshape=True)
            return kernel, first, second, said, torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, 4, 128)

    def test_a_kernel_that_refuses_is_turned_off_and_the_built_in_answers(self):
        kernel, first, second, said, plain = self.run_with(ValueError('no such head size'))
        self.assertTrue(torch.equal(first, plain))
        self.assertTrue(torch.equal(second, plain))
        self.assertEqual(len(kernel.calls), 1)          # not asked again
        self.assertEqual(said.call_count, 1)
        self.assertIn('no such head size', said.call_args[0][0])


if __name__ == '__main__':
    unittest.main()
