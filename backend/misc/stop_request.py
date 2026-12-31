"""Lets a pass stop part-way when Interrupt or Skip is pressed.

The sampler looks for the request before each call to the model, but one call
is every pass of a step. At 1696 x 2048 with a negative prompt that is two
passes of about 7 s each, so a click could wait 14 s to be noticed. The model
asks here between its blocks instead, which is 57 times a pass for Chroma.

Nothing is raised unless a sampler has said it is listening: a model called
from anywhere else runs to the end, as it always did.
"""
import contextlib

listener = None  # (asked, exception) while a sampler's call to the model is open


@contextlib.contextmanager
def listening(asked, exception):
    """`asked()` says whether the user wants out; `exception` is what the
    caller is ready to catch when they do."""
    global listener
    before, listener = listener, (asked, exception)
    try:
        yield
    finally:
        listener = before


def stop_if_asked():
    if listener is not None and listener[0]():
        raise listener[1]
