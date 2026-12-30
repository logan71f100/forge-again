import json
import os

import gradio as gr

from modules import errors
# InputAccordion is a factory function; the instances are InputAccordionImpl. The type()
# checks below never matched the function, so accordion states (Hires. fix, Refiner, ...)
# were neither saved to nor applied from ui-config.json.
from modules.ui_components import ToolButton, InputAccordionImpl as InputAccordion


def radio_choices(comp):  # gradio 3.41 changes choices from list of values to list of pairs
    return [x[0] if isinstance(x, tuple) else x for x in getattr(comp, 'choices', [])]


class UiLoadsave:
    """allows saving and restoring default values for gradio components"""

    def __init__(self, filename):
        self.filename = filename
        self.ui_settings = {}
        self.component_mapping = {}
        self.error_loading = False
        self.finalized_ui = False
        # set while applying saved values to a block that was built AFTER
        # finalization (the lazy img2img tab); see apply_saved_to_components
        self.apply_only = False

        self.ui_defaults_view = None
        self.ui_defaults_apply = None
        self.ui_defaults_review = None

        try:
            self.ui_settings = self.read_from_file()
        except FileNotFoundError:
            pass
        except Exception as e:
            self.error_loading = True
            errors.display(e, "loading settings")

    def add_component(self, path, x):
        """adds component to the registry of tracked components"""

        assert not self.finalized_ui or self.apply_only

        def apply_field(obj, field, condition=None, init_field=None):
            key = f"{path}/{field}"

            if getattr(obj, 'custom_script_source', None) is not None:
                key = f"customscript/{obj.custom_script_source}/{key}"

            if getattr(obj, 'do_not_save_to_config', False):
                return

            saved_value = self.ui_settings.get(key, None)

            if isinstance(obj, gr.Accordion) and isinstance(x, InputAccordion) and field == 'value':
                field = 'open'

            if saved_value is None:
                value_in_gradio = getattr(obj, field)
                if isinstance(obj, gr.Textbox) and field == 'value' and value_in_gradio is None:
                    value_in_gradio = ''  # Gradio 4 fix: https://github.com/lllyasviel/stable-diffusion-webui-forge/issues/880
                # Record the built-in default even in apply_only mode. Lazily
                # built controls (the entire img2img body, constructed inside a
                # gr.render) used to return here without registering anything,
                # so ui-config.json never learned what a fresh page shows for
                # them -- leaving anything that asks "is this value still the
                # default?" with no answer for most of the tab.
                self.ui_settings[key] = value_in_gradio
                if self.apply_only:
                    return            # recorded; there is nothing saved to apply
            elif condition and not condition(saved_value):
                pass
            elif field in ('value', 'open') and isinstance(obj, (gr.Checkbox, gr.Accordion)) \
                    and not isinstance(saved_value, bool):
                # Two controls share a ui-config key when they share a label on
                # the same tab. Replacer's "Hires. fix" radio ('Follow txt2img' /
                # 'Off' / 'On') and the core Hires. fix accordion both save to
                # txt2img/Hires. fix/value -- and the string 'Follow txt2img' is
                # truthy, so hires fix came up ENABLED on every page load. A
                # boolean control only takes a boolean; anything else is some
                # other control's value, so keep the built default.
                pass
            else:
                if isinstance(obj, gr.Textbox) and field == 'value':  # due to an undesirable behavior of gr.Textbox, if you give it an int value instead of str, everything dies
                    saved_value = str(saved_value)
                elif isinstance(obj, gr.Number) and field == 'value':
                    try:
                        saved_value = float(saved_value)
                    except ValueError:
                        return

                setattr(obj, field, saved_value)
                if init_field is not None:
                    init_field(saved_value)

            # Never grow the mapping in apply-only mode: the Defaults tab was
            # already built against a FIXED component list and zip()s its values
            # against component_mapping, so adding entries later misaligns it.
            if field == 'value' and key not in self.component_mapping and not self.apply_only:
                self.component_mapping[key] = obj

        if type(x) in [gr.Slider, gr.Radio, gr.Checkbox, gr.Textbox, gr.Number, gr.Dropdown, ToolButton, gr.Button] and x.visible:
            apply_field(x, 'visible')

        if type(x) == gr.Slider:
            apply_field(x, 'value')
            apply_field(x, 'minimum')
            apply_field(x, 'maximum')
            apply_field(x, 'step')

        if type(x) == gr.Radio:
            apply_field(x, 'value', lambda val: val in radio_choices(x))

        if type(x) == gr.Checkbox:
            apply_field(x, 'value')

        if type(x) == gr.Textbox:
            apply_field(x, 'value')

        if type(x) == gr.Number:
            apply_field(x, 'value')

        if type(x) == gr.Dropdown:
            def check_dropdown(val):
                choices = radio_choices(x)
                if getattr(x, 'multiselect', False):
                    return all(value in choices for value in val)
                else:
                    return val in choices

            apply_field(x, 'value', check_dropdown, getattr(x, 'init_field', None))

        if type(x) == InputAccordion:
            if hasattr(x, 'custom_script_source'):
                x.accordion.custom_script_source = x.custom_script_source
            if x.accordion.visible:
                apply_field(x.accordion, 'visible')
            apply_field(x, 'value')
            apply_field(x.accordion, 'value')

        def check_tab_id(tab_id):
            tab_items = list(filter(lambda e: isinstance(e, gr.TabItem), x.children))
            if type(tab_id) == str:
                tab_ids = [t.id for t in tab_items]
                return tab_id in tab_ids
            elif type(tab_id) == int:
                return 0 <= tab_id < len(tab_items)
            else:
                return False

        if type(x) == gr.Tabs:
            apply_field(x, 'selected', check_tab_id)

    def apply_saved_to_components(self, components, path=""):
        """Apply saved ui-config values to controls built AFTER finalization.

        create_ui() calls add_block()/setup_ui() while building the page, but
        the img2img tab's body is constructed lazily inside a gr.render the
        first time the tab is opened -- long after that. Its controls therefore
        never received their ui-config defaults at all: 'Inpaint area',
        'Masked content', 'Mask blur', 'Only masked padding', 'Resize by' and
        friends silently ignored whatever was in ui-config.json.

        This applies the saved values to such controls without registering them
        (see the component_mapping note in add_component).
        """
        prev = self.apply_only
        self.apply_only = True
        applied = 0
        try:
            for c in components:
                label = getattr(c, 'label', None)
                try:
                    if label:
                        self.add_component(f"{path}/{label}", c)
                        applied += 1
                    elif isinstance(c, gr.Button) and getattr(c, 'value', None):
                        self.add_component(f"{path}/{c.value}", c)
                        applied += 1
                except Exception as e:
                    print(f"[ui-config] could not apply defaults to {path}/{label}: {e}")
        finally:
            self.apply_only = prev
        self.merge_new_defaults_to_file()
        return applied

    def merge_new_defaults_to_file(self):
        """Persist defaults recorded after startup, WITHOUT touching existing ones.

        Deliberately not dump_defaults(): that rewrites the whole file from this
        object's in-memory copy, which was loaded at boot. set_mode.py rewrites
        ui-config.json on every sd/xl/flux switch (Width, Height, CFG, Distilled
        CFG, Denoising, Steps, Sampler, Scheduler on both tabs, plus the inpaint
        defaults), so a full dump from a stale in-memory copy would quietly
        revert the mode the user just switched to. Add only keys the file does
        not already have -- the lazily-built controls we just learned about --
        and leave every existing value exactly as written.
        """
        try:
            on_disk = {}
            if os.path.exists(self.filename):
                with open(self.filename, "r", encoding="utf8") as file:
                    on_disk = json.load(file)
            if not isinstance(on_disk, dict):
                return 0
            new_keys = {k: v for k, v in self.ui_settings.items() if k not in on_disk}
            if not new_keys:
                return 0
            on_disk.update(new_keys)
            self.write_to_file(on_disk)
            print(f"[ui-config] recorded defaults for {len(new_keys)} lazily-built control(s)")
            return len(new_keys)
        except Exception as e:
            print(f"[ui-config] could not record lazily-built defaults: {e}")
            return 0

    def add_block(self, x, path=""):
        """adds all components inside a gradio block x to the registry of tracked components"""

        if hasattr(x, 'children'):
            if isinstance(x, gr.Tabs) and x.elem_id is not None:
                # Tabs element can't have a label, have to use elem_id instead
                self.add_component(f"{path}/Tabs@{x.elem_id}", x)
            for c in x.children:
                self.add_block(c, path)
        elif x.label is not None:
            self.add_component(f"{path}/{x.label}", x)
        elif isinstance(x, gr.Button) and x.value is not None:
            self.add_component(f"{path}/{x.value}", x)

    def read_from_file(self):
        with open(self.filename, "r", encoding="utf8") as file:
            return json.load(file)

    def write_to_file(self, current_ui_settings):
        with open(self.filename, "w", encoding="utf8") as file:
            json.dump(current_ui_settings, file, indent=4, ensure_ascii=False)

    def dump_defaults(self):
        """saves default values to a file unless the file is present and there was an error loading default values at start"""

        if self.error_loading and os.path.exists(self.filename):
            return

        self.write_to_file(self.ui_settings)

    def iter_changes(self, current_ui_settings, values):
        """
        given a dictionary with defaults from a file and current values from gradio elements, returns
        an iterator over tuples of values that are not the same between the file and the current;
        tuple contents are: path, old value, new value
        """

        for (path, component), new_value in zip(self.component_mapping.items(), values):
            old_value = current_ui_settings.get(path)

            choices = radio_choices(component)
            if isinstance(new_value, int) and choices:
                if new_value >= len(choices):
                    continue

                new_value = choices[new_value]
                if isinstance(new_value, tuple):
                    new_value = new_value[0]

            if new_value == old_value:
                continue

            if old_value is None and new_value == '' or new_value == []:
                continue

            yield path, old_value, new_value

    def ui_view(self, *values):
        text = ["<table><thead><tr><th>Path</th><th>Old value</th><th>New value</th></thead><tbody>"]

        for path, old_value, new_value in self.iter_changes(self.read_from_file(), values):
            if old_value is None:
                old_value = "<span class='ui-defaults-none'>None</span>"

            text.append(f"<tr><td>{path}</td><td>{old_value}</td><td>{new_value}</td></tr>")

        if len(text) == 1:
            text.append("<tr><td colspan=3>No changes</td></tr>")

        text.append("</tbody>")
        return "".join(text)

    def ui_apply(self, *values):
        num_changed = 0

        current_ui_settings = self.read_from_file()

        for path, _, new_value in self.iter_changes(current_ui_settings.copy(), values):
            num_changed += 1
            current_ui_settings[path] = new_value

        if num_changed == 0:
            return "No changes."

        self.write_to_file(current_ui_settings)

        return f"Wrote {num_changed} changes."

    def create_ui(self):
        """creates ui elements for editing defaults UI, without adding any logic to them"""

        gr.HTML(
            f"This page allows you to change default values in UI elements on other tabs.<br />"
            f"Make your changes, press 'View changes' to review the changed default values,<br />"
            f"then press 'Apply' to write them to {self.filename}.<br />"
            f"New defaults will apply after you restart the UI.<br />"
        )

        with gr.Row():
            self.ui_defaults_view = gr.Button(value='View changes', elem_id="ui_defaults_view", variant="secondary")
            self.ui_defaults_apply = gr.Button(value='Apply', elem_id="ui_defaults_apply", variant="primary")

        self.ui_defaults_review = gr.HTML("")

    def setup_ui(self):
        """adds logic to elements created with create_ui; all add_block class must be made before this

        Runs once for every page that opens Settings, since each gets its own buttons."""

        self.finalized_ui = True

        self.ui_defaults_view.click(fn=self.ui_view, inputs=list(self.component_mapping.values()), outputs=[self.ui_defaults_review])
        self.ui_defaults_apply.click(fn=self.ui_apply, inputs=list(self.component_mapping.values()), outputs=[self.ui_defaults_review])
