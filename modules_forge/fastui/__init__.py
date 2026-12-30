"""Forge's own UI. See server.py for the web side and shim/gradio for the controls."""

import os
import sys

SHIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shim")


def use_own_controls():
    """From here on, `import gradio` finds Forge's own package of that name.

    Has to run before anything imports gradio: some package may have brought the real one along.
    """
    loaded = sys.modules.get("gradio")
    if loaded is not None and not getattr(loaded, "FORGE", False):
        raise RuntimeError("Something imported the gradio package before Forge could put its own in its place.")
    if SHIM not in sys.path:
        sys.path.insert(0, SHIM)
