"""The address of a file on this server. Extensions import these names from here."""

import os

from modules import util


def webpath(fn):
    return f'gradio_api/file={util.truncate_path(fn)}?{os.path.getmtime(fn)}'


def reload_javascript():
    """The page asks for its scripts itself, so there is nothing to put into it."""
