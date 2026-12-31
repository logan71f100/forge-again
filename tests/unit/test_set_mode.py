"""set_mode.py must work with whatever models are installed, including none."""
import importlib.util
import json
import os
import re
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class SetModeModels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.here = tmp.name
        self.models = os.path.join(tmp.name, "models")
        spec = importlib.util.spec_from_file_location("set_mode_under_test", os.path.join(ROOT, "set_mode.py"))
        self.sm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.sm)
        self.sm.HERE = self.here
        self.sm.MODELS_DIR = self.models
        self.sm._vram_mb = lambda: None
        for m in self.sm.MODELS.values():
            m["mods"] = [os.path.join(self.models, os.path.relpath(p, os.path.dirname(os.path.dirname(p))))
                         for p in m["mods"]]

    def add(self, *parts):
        path = os.path.join(self.models, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
        return path

    def config(self, **changes):
        path = os.path.join(self.here, "config.json")
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        if changes:
            c.update(changes)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(c, f)
        return c

    def switch(self, mode):
        self.sm.write_mode_files(mode, self.here)
        return self.config()["sd_model_checkpoint"]

    def test_no_models(self):
        for mode in ("sd", "xl", "flux"):
            self.assertEqual(self.switch(mode), "")

    def test_every_mode_sends_weights_ahead(self):
        for mode in ("sd", "xl", "flux"):
            self.switch(mode)
            self.config(forge_async_loading="Queue", forge_pin_shared_memory="CPU")
            self.switch(mode)
            c = self.config()
            self.assertEqual((c["forge_async_loading"], c["forge_pin_shared_memory"]), ("Async", "Shared"), mode)

    def test_and_so_do_the_page_and_a_fresh_install(self):
        """Read from the source: neither file can be imported without the whole server."""
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "modules_forge")
        with open(os.path.join(folder, "main_entry.py"), encoding="utf-8") as f:
            page = f.read()
        with open(os.path.join(folder, "shared_options.py"), encoding="utf-8") as f:
            defaults = f.read()
        for name, value in (("async_loading", "Async"), ("pin_shared_memory", "Shared")):
            self.assertEqual(re.findall(rf'opts\.set\("forge_{name}", "(\w+)"\)', page), [value])
            self.assertEqual(re.findall(rf'value="(\w+)"\),  # ui_forge_{name}\n', page), [value] * 3)
            self.assertEqual(re.findall(rf'"forge_{name}": OptionInfo\(\'(\w+)\'\)', defaults), [value])

    def test_picks_first_download(self):
        self.assertEqual(self.switch("xl"), "")
        self.add("checkpoints", "xl", "put checkpoints here.txt")
        self.add("checkpoints", "xl", ".cache", "partial.safetensors")
        self.add("checkpoints", "xl", "a-inpainting.safetensors")
        self.assertEqual(self.switch("xl"), "a-inpainting.safetensors")
        self.config(sd_model_checkpoint="")
        self.add("checkpoints", "xl", "sub", "b.safetensors")
        self.assertEqual(self.pick("xl"), os.path.join("sub", "b.safetensors"))

    def pick(self, mode, last=None):
        return self.sm.pick_checkpoint(mode, last)

    def test_each_mode_keeps_its_own(self):
        for f in ("a.safetensors", "b.safetensors"):
            self.add("checkpoints", "sd", f)
            self.add("checkpoints", "xl", "xl-" + f)
        self.assertEqual(self.switch("sd"), "a.safetensors")
        self.config(sd_model_checkpoint="b.safetensors [0123456789]")   # user picks b
        self.assertEqual(self.switch("sd"), "b.safetensors")            # relaunch
        self.assertEqual(self.switch("xl"), "xl-a.safetensors")
        self.assertEqual(self.switch("sd"), "b.safetensors")            # and back
        os.remove(os.path.join(self.models, "checkpoints", "sd", "b.safetensors"))
        self.assertEqual(self.switch("sd"), "a.safetensors")            # deleted

    def test_shared_folder(self):
        self.add("Stable-diffusion", "only.safetensors")
        self.assertEqual(self.pick("sd"), "only.safetensors")

    def test_modules_use_installed_variant(self):
        default = self.sm.MODELS["flux"]["mods"]
        self.assertEqual(self.sm.installed_modules("flux"), default)
        self.add("VAE", "sdxlVAE.safetensors")          # contains "ae", is not flux's
        t5 = self.add("text_encoder", "t5xxl_fp16.safetensors")
        self.assertEqual(self.sm.installed_modules("flux"), default[:2] + [t5])


if __name__ == "__main__":
    unittest.main()
