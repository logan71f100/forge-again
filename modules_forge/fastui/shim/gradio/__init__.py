"""Forge's stand-in for the gradio package.

Scripts and extensions declare their controls with `import gradio as gr`. This
package gives them the same names, and nothing of what was behind those names:
controls are plain data that FastUI's page draws (see core.py, controls.py), and
handlers run through calls.py.
"""

import os
import sys
import types

from . import core, files, helpers
from . import controls as _controls
from .controls import *  # noqa: F401,F403
from .controls import (  # noqa: F401
    HTML, JSON, Audio, Box, Brush, Button, Checkbox, CheckboxGroup, Code, ColorPicker, Column, Dataset, Dropdown, Eraser,
    Examples, File, Files, Form, Gallery, Group, Image, ImageEditor, Interface, Label, Markdown, Number, Radio, Row, Slider,
    State, Tab, TabItem, Tabs, Text, TextArea, Textbox, Video)
from .core import Blocks, Context, DuplicateBlockError, LocalContext, on, render  # noqa: F401
from .helpers import (  # noqa: F401
    DeletedFileData, Error, EventData, Info, ask, can_ask, KeyUpData, Progress, Request, SelectData, Success, Warning, skip, update)

__version__ = "forge"
FORGE = True            # tells this package from the real one


def _module(name, **content):
    """Code also reaches these names by module, as in `from gradio.context import Context`."""
    module = types.ModuleType(f"{__name__}.{name}")
    module.__dict__.update(content)
    sys.modules[module.__name__] = module
    parent, _, last = name.rpartition(".")
    target = sys.modules[f"{__name__}.{parent}"] if parent else sys.modules[__name__]
    setattr(target, last, module)
    return module


_layouts = {n: getattr(_controls, n) for n in ("Row", "Column", "Group", "Form", "Accordion", "Sidebar", "Tabs", "Tab", "TabItem")}
_parts = {n: c for n, c in vars(_controls).items() if isinstance(c, type) and issubclass(c, core.Component) and n not in _layouts}

def mount_gradio_app(app, blocks, path, **_options):
    """Show another page of the same server at `path`."""
    from .serve import mount
    return mount(app, blocks, path)


components = _module("components", **_parts, Form=_controls.Form, IOComponent=core.Component,
                     __all__=list(_parts), __path__=[])
_module("components.base", Component=core.Component, FormComponent=core.FormComponent, Block=core.Block)
for _n in ("dropdown", "radio", "checkboxgroup", "slider", "number", "textbox", "gallery", "image", "file", "state"):
    _module(f"components.{_n}", **_parts)
_module("components.image_editor", Brush=Brush, Eraser=Eraser, ImageEditor=ImageEditor)
layouts = _module("layouts", **_layouts, __all__=list(_layouts))
blocks = _module("blocks", Block=core.Block, BlockContext=core.BlockContext, Blocks=core.Blocks)
context = _module("context", Context=core.Context, LocalContext=core.LocalContext, get_blocks_context=core.get_blocks_context,
                  get_render_context=core.get_render_context)
events = _module("events", Dependency=core.Dependency, EventData=EventData, SelectData=SelectData, on=on)
exceptions = _module("exceptions", Error=Error, DuplicateBlockError=DuplicateBlockError)
utils = _module("utils", NamedString=files.NamedString, abspath=lambda p: os.path.abspath(str(p)), get_upload_folder=files.upload_folder)
processing_utils = _module("processing_utils", save_pil_to_cache=files.save_pil_to_cache)
themes = _module("themes", __path__=[], **{n: helpers._Theme for n in ("Base", "Default", "Soft", "Monochrome", "Glass", "Ocean", "ThemeClass")})
_module("themes.utils", **{n: helpers.AnyName() for n in ("sizes", "colors", "fonts")})
_module("oauth", attach_oauth=lambda app: None)
_module("routes", attach_oauth=lambda app: None, mount_gradio_app=mount_gradio_app)
