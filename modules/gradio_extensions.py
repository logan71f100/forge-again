"""Tells scripts about every control as it is created, so they can add to the UI."""

import contextlib

from gradio import core

from modules import scripts, ui_tempdir

GradioDeprecationWarning = core.UnknownOptionWarning


def before_create(block, **options):
    if scripts.scripts_current is not None:
        scripts.scripts_current.before_component(block, **options)
    scripts.script_callbacks.before_component_callback(block, **options)


def after_create(block, **options):
    # gr.Button becomes .gradio-button for style sheets and scripts
    block.elem_classes = [f"gradio-{block.get_block_name()}", *block.elem_classes]
    if getattr(block, "multiselect", False):
        block.elem_classes.append("multiselect")
    scripts.script_callbacks.after_component_callback(block, **options)
    if scripts.scripts_current is not None:
        scripts.scripts_current.after_component(block, **options)


core.before_create[:] = [before_create]
core.after_create[:] = [after_create]
ui_tempdir.install_ui_tempdir_override()

# For extensions that use it. The page itself works out whether a control can be changed.
force_interactive_components = contextlib.nullcontext
