"""Every frontend patch must still match the installed gradio bundle.

A gradio upgrade renames the minified code; the patches then skip themselves
with only a console line, so nothing else notices they are gone.
"""
import glob
import importlib.util
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from modules import gradio_frontend_patches as fp  # noqa: E402


class FrontendPatches(unittest.TestCase):
    def test_every_patch_applies(self):
        spec = importlib.util.find_spec("gradio")
        if spec is None:
            self.skipTest("gradio not installed")
        assets = os.path.join(os.path.dirname(spec.origin), "templates", "frontend", "assets")
        with tempfile.TemporaryDirectory() as tmp:
            for pattern, marker, patches, what in fp.PATCH_SETS:
                with self.subTest(what):
                    results = []
                    for path in glob.glob(os.path.join(assets, pattern)):
                        results.append(fp._patch_file(shutil.copy(path, tmp), patches, marker))
                    self.assertTrue(any(results), f"signature not found: {what}")


if __name__ == "__main__":
    unittest.main()
