"""A script made for one kind of model stays out of the way of the others."""
import ast
import os
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_fits():
    """The method alone: modules.scripts needs a running webui."""
    tree = ast.parse(open(os.path.join(ROOT, "modules", "scripts.py"), encoding="utf8").read())
    script = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Script")
    fits = next(n for n in script.body if isinstance(n, ast.FunctionDef) and n.name == "fits")
    scope = {}
    exec(compile(ast.Module([fits], []), "scripts.py", "exec"), scope)
    return scope["fits"]


class ScriptFitsModel(unittest.TestCase):
    def test_kinds(self):
        fits = load_fits()
        model = lambda **kw: types.SimpleNamespace(**{"is_sd1": False, "is_sd2": False, "is_sdxl": False, **kw})
        for only_for, sd1, sdxl, flux in ((None, True, True, True), ("unet", True, True, False), ("flow", False, False, True)):
            script = types.SimpleNamespace(only_for=only_for)
            self.assertEqual(
                (fits(script, model(is_sd1=True)), fits(script, model(is_sdxl=True)), fits(script, model())),
                (sd1, sdxl, flux), only_for)


if __name__ == "__main__":
    unittest.main()
