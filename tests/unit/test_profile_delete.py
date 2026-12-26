"""Deleting a saved profile removes that one and leaves the rest alone.

Runs the real route functions, cut out of the extension (importing it needs a
running webui), against a temporary file.
"""

import ast
import json
import os
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCE = os.path.join(
    ROOT, "extensions", "forge-ai-assistant", "scripts", "forge_ai_assistant.py"
)


class ProfileDelete(unittest.TestCase):
    def test_deletes_only_the_named_profile(self):
        with open(SOURCE, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        wanted = {"_profiles_load", "_profiles_store", "profiles_delete"}
        funcs = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name in wanted
        ]
        self.assertEqual({n.name for n in funcs}, wanted)
        for n in funcs:
            n.decorator_list = []
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "profiles.json")
            env = {
                "os": os,
                "json": json,
                "PROFILES_FILE": path,
                "Body": lambda *a: None,
            }
            exec(compile(ast.Module(funcs, []), SOURCE, "exec"), env)
            env["_profiles_store"]({"a": {"x": 1}, "b": {"x": 2}})

            self.assertFalse(env["profiles_delete"]({"name": "missing"})["ok"])
            self.assertEqual(env["_profiles_load"](), {"a": {"x": 1}, "b": {"x": 2}})
            self.assertEqual(
                env["profiles_delete"]({"name": "a"}), {"ok": True, "profiles": ["b"]}
            )
            self.assertEqual(env["_profiles_load"](), {"b": {"x": 2}})


if __name__ == "__main__":
    unittest.main()
