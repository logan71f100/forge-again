"""The controls, their options, and how their values travel.

Every class says how the page draws it (BLOCK), which options it takes (PARAMS)
and which events it has (EVENTS). preprocess() turns what the page sent into
what a handler expects, postprocess() does the opposite.
"""

import inspect
import json
import math
import random
import types
from pathlib import Path

from . import files
from .core import Block, BlockContext, Blocks, Component, FormComponent

COMMON = dict(every=None, inputs=None, show_label=True, container=True, scale=None, min_width=160, interactive=None,
              visible=True, elem_id=None, elem_classes=None, render=True, key=None, preserved_by_key="value")
PLACE = dict(visible=True, elem_id=None, elem_classes=None, render=True, key=None, preserved_by_key=None)


# ---------------------------------------------------------------- layout

class Row(BlockContext):
    BLOCK = "row"
    PARAMS = dict(variant="default", **PLACE, scale=None, height=None, max_height=None, min_height=None,
                  equal_height=False, show_progress=False)

    @property
    def allow_expected_parents(self):
        return self.variant != "compact"


class Column(BlockContext):
    BLOCK = "column"
    PARAMS = dict(scale=1, min_width=320, variant="default", **PLACE, show_progress=False)
    allow_expected_parents = Row.allow_expected_parents


class Group(BlockContext):
    BLOCK = "group"
    PARAMS = PLACE


class Form(BlockContext):
    BLOCK = "form"
    PARAMS = dict(scale=0, min_width=0, render=True, key=None, preserved_by_key=None)

    def add(self, child):
        """In a row, a frame takes the room its controls ask for."""
        around = self.parent
        in_row = isinstance(around, Row)
        if in_row or isinstance(around, Column) and isinstance(around.parent, Row) and around.parent.equal_height:
            scale = getattr(child, "scale", None)
            self.scale += 1 if scale is None else scale
        if in_row:
            self.min_width += getattr(child, "min_width", None) or 0
        super().add(child)

    add_child = add


class Accordion(BlockContext):
    BLOCK = "accordion"
    PARAMS = dict(label=None, open=True, height=None, max_height=None, **PLACE)
    EVENTS = ("expand", "collapse")


class Sidebar(Accordion):
    BLOCK = "accordion"


class Tabs(BlockContext):
    BLOCK = "tabs"
    PARAMS = dict(selected=None, overflow_behavior="menu", **PLACE)
    EVENTS = ("change", "select")


class Tab(BlockContext):
    BLOCK = "tabitem"
    PARAMS = dict(label=None, visible=True, interactive=True, id=None, alignment="left", elem_id=None, elem_classes=None,
                  scale=None, height=None, max_height=None, render=True, key=None, preserved_by_key=None, render_children=False)
    EVENTS = ("select",)

    def get_expected_parent(self):
        return Tabs


# ---------------------------------------------------------------- text

class Textbox(FormComponent):
    BLOCK = "textbox"
    PARAMS = dict(value=None, type="text", lines=1, max_lines=None, placeholder=None, label=None, info=None, **COMMON,
                  autofocus=False, autoscroll=True, text_align=None, rtl=False, buttons=None, max_length=None,
                  submit_btn=False, stop_btn=False, html_attributes=None)
    EVENTS = ("change", "input", "select", "submit", "focus", "blur", "stop", "copy")

    def preprocess(self, payload):
        return None if payload is None else str(payload)

    postprocess = preprocess


class TextArea(Textbox):
    PARAMS = {**Textbox.PARAMS, "lines": 7}


class Code(Component):
    BLOCK = "code"
    PARAMS = dict(value=None, language=None, lines=5, max_lines=None, label=None, info=None, **COMMON, wrap_lines=False,
                  show_line_numbers=True, autocomplete=False, buttons=None)
    EVENTS = ("change", "input", "focus", "blur")

    def postprocess(self, value):
        return None if value is None else str(value).strip()


class HTML(Component):
    BLOCK = "html"
    PARAMS = {**dict(value=None, label=None), **COMMON, "show_label": False, "container": False, "min_width": None,
              "min_height": None, "max_height": None, "padding": False, "autoscroll": False, "buttons": None}
    EVENTS = ("change", "input", "click", "submit", "focus", "blur", "load", "select")


class Markdown(Component):
    BLOCK = "markdown"
    PARAMS = {**dict(value=None, label=None), **COMMON, "container": False, "min_width": None, "rtl": False,
              "latex_delimiters": None, "sanitize_html": True, "line_breaks": False, "header_links": False, "height": None,
              "max_height": None, "min_height": None, "buttons": None, "padding": False}
    EVENTS = ("change", "copy")

    def postprocess(self, value):
        return None if value is None else inspect.cleandoc(str(value))


# ---------------------------------------------------------------- numbers and switches

def rounded(value, precision):
    if isinstance(value, str):            # a handler may pass on what it got from a text box
        try:
            value = float(value) if set(value.lower()) & set(".en") else int(value)
        except ValueError:
            pass
    if value is None or precision is None:
        return value
    return int(round(value)) if precision == 0 else round(value, precision)


class Number(FormComponent):
    BLOCK = "number"
    PARAMS = dict(value=None, label=None, placeholder=None, info=None, **COMMON, buttons=None, precision=None, minimum=None,
                  maximum=None, step=1)
    EVENTS = ("change", "input", "submit", "focus", "blur")

    def preprocess(self, payload):
        return rounded(payload, self.precision)

    postprocess = preprocess


class Slider(FormComponent):
    BLOCK = "slider"
    PARAMS = dict(minimum=0, maximum=100, value=None, step=None, precision=None, label=None, info=None, **COMMON,
                  randomize=False, buttons=None)
    EVENTS = ("change", "input", "release")

    def setup(self):
        if self.step is None:
            size = self.maximum - self.minimum
            self.step = 10 ** math.floor(math.log10(size) - 2) if size > 0 else 1
        if self.randomize:
            self.value = lambda: self.minimum + self.step * random.randint(0, int((self.maximum - self.minimum) / self.step))

    # No bounds check on purpose: ControlNet and others use -1 for "automatic"
    # on sliders that start higher.
    def preprocess(self, payload):
        return rounded(payload, self.precision)

    def postprocess(self, value):
        return rounded(self.minimum if value is None else value, self.precision)


class Checkbox(FormComponent):
    BLOCK = "checkbox"
    PARAMS = dict(value=False, label=None, info=None, **COMMON, buttons=None)
    EVENTS = ("change", "input", "select")

    def postprocess(self, value):
        return bool(value)


class ColorPicker(Component):
    BLOCK = "colorpicker"
    PARAMS = dict(value=None, label=None, info=None, **COMMON)
    EVENTS = ("change", "input", "release", "submit", "focus", "blur")

    def preprocess(self, payload):
        return None if payload is None else str(payload)

    postprocess = preprocess


# ---------------------------------------------------------------- choices

class Choices(FormComponent):
    """`choices` may be plain values or (label, value) pairs, also when changed later."""
    PARAMS = dict(choices=None)

    @property
    def choices(self):
        return self.__dict__.get("_choices", [])

    @choices.setter
    def choices(self, choices):
        self.__dict__["_choices"] = [tuple(c) if isinstance(c, (tuple, list)) else (str(c), c) for c in choices or []]

    def setup(self):
        # stored directly by Block.__init__, so not through the property
        self.choices = self.__dict__.pop("choices", None)

    # An unknown value is passed on: saved settings may name a model that is not
    # there at the moment, and the code that uses the value copes with that.
    def preprocess(self, payload):
        if self.type != "index" or payload is None:
            return payload
        values = [v for _, v in self.choices]
        if isinstance(payload, list):
            return [values.index(v) if v in values else None for v in payload]
        return values.index(payload) if payload in values else None


class Radio(Choices):
    BLOCK = "radio"
    PARAMS = dict(choices=None, value=None, type="value", label=None, info=None, **COMMON, rtl=False, buttons=None)
    EVENTS = ("select", "change", "input")


class CheckboxGroup(Choices):
    BLOCK = "checkboxgroup"
    PARAMS = dict(choices=None, value=None, type="value", label=None, info=None, **COMMON, show_select_all=False, buttons=None)
    EVENTS = ("change", "input", "select")

    def postprocess(self, value):
        return [] if value is None else value if isinstance(value, list) else [value]


class Dropdown(Choices):
    BLOCK = "dropdown"
    FIRST = object()            # no value given: start with the first choice
    PARAMS = dict(choices=None, value=FIRST, type="value", multiselect=None, allow_custom_value=False, max_choices=None,
                  num_choices_shown=100, filterable=True, label=None, info=None, **COMMON, buttons=None)
    EVENTS = ("change", "input", "select", "focus", "blur", "key_up")

    def setup(self):
        super().setup()
        if self.value is Dropdown.FIRST:
            self.value = [] if self.multiselect else self.choices[0][1] if self.choices else None

    def postprocess(self, value):
        if self.multiselect and value is not None and not isinstance(value, list):
            return list(value) if isinstance(value, (tuple, set)) else [value]
        return value


# ---------------------------------------------------------------- buttons

class Button(Component):
    BLOCK = "button"
    PARAMS = {"value": "Run", "every": None, "inputs": None, "variant": "secondary", "size": "lg", "icon": None, "link": None,
              "link_target": "_self", **PLACE, "interactive": True, "scale": None, "min_width": None}
    EVENTS = ("change", "click")

    def postprocess(self, value):
        return str(value)


class DuplicateButton(Button):
    """Copies an app on the website it was made for; here it has nothing to do."""
    PARAMS = {**Button.PARAMS, "value": "Duplicate Space", "visible": False}


class ClearButton(Button):
    PARAMS = {"components": None, **Button.PARAMS, "value": "Clear"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        listed, self.components = self.components, None
        if listed:
            self.add(listed)

    def add(self, components):
        components = [components] if isinstance(components, Block) else list(components)
        self.click(lambda: [c.value if isinstance(c, Checkbox) else None for c in components] if len(components) > 1 else None,
                   None, components, queue=False)
        return self


class UploadButton(Component):
    BLOCK = "uploadbutton"
    PARAMS = {"label": "Upload a File", **Button.PARAMS, "value": None, "type": "filepath", "file_count": "single", "file_types": None}
    EVENTS = ("change", "click", "upload")

    def preprocess(self, payload):
        return File.preprocess(self, payload)

    def postprocess(self, value):
        return File.postprocess(self, value)


class DownloadButton(Component):
    BLOCK = "downloadbutton"
    PARAMS = {"label": "Download", **Button.PARAMS, "value": None}
    EVENTS = ("change", "click")

    def postprocess(self, value):
        return files.reference(value) if value else None


# ---------------------------------------------------------------- pictures and files

class Image(Component):
    BLOCK = "image"
    PARAMS = dict(value=None, format="png", height=None, width=None, image_mode="RGB", sources=None, type="numpy", label=None,
                  **COMMON, buttons=None, streaming=False, webcam_options=None, placeholder=None, watermark=None, alt_text=None,
                  tool=None, brush_color=None)
    EVENTS = ("clear", "change", "stream", "select", "upload", "input")

    def setup(self):
        self.sources = [self.sources] if isinstance(self.sources, str) else self.sources or ["upload", "clipboard"]

    def preprocess(self, payload):
        if self.tool != "sketch":
            return files.load_image(payload, self.type, self.image_mode)
        # What gradio 3 gave for a picture to paint on, and extensions still expect.
        image = files.load_image(payload, "pil", self.image_mode)
        if image is None:
            return None
        import PIL.Image
        painted = files.painted(payload, image.size).getchannel("A").point(lambda a: 255 if a > 127 else 0)
        return {"image": files.converted(image, self.type), "mask": files.converted(PIL.Image.merge("RGB", [painted] * 3), self.type)}

    def postprocess(self, value):
        same = files.same_picture(value) if hasattr(value, "convert") else None
        return files.reference(same) if same else files.image_reference(value)


class ImageEditor(Image):
    """A picture to paint on, with one layer."""
    PARAMS = {**Image.PARAMS, "image_mode": "RGBA", "transforms": None, "eraser": None, "brush": None, "layers": True,
              "canvas_size": None, "fixed_canvas": False, "crop_size": None, "_selectable": False}
    EVENTS = ("clear", "change", "input", "select", "upload", "apply")

    def preprocess(self, payload):
        image = files.load_image(payload, "pil", "RGBA")
        if image is None:
            return None
        import PIL.Image
        layer = files.painted(payload, image.size)
        both = PIL.Image.alpha_composite(image, layer)
        return {"background": files.converted(image.convert(self.image_mode or "RGBA"), self.type),
                "layers": [files.converted(layer, self.type)],
                "composite": files.converted(both.convert(self.image_mode or "RGBA"), self.type)}

    def postprocess(self, value):
        if isinstance(value, dict):
            value = value.get("composite") if value.get("composite") is not None else value.get("background")
        return super().postprocess(value)


class Sketchpad(ImageEditor):
    pass


Paint = ImageMask = Sketchpad


class Gallery(Component):
    BLOCK = "gallery"
    PARAMS = dict(value=None, format="png", file_types=None, label=None, **COMMON, columns=2, rows=None, height=None,
                  allow_preview=True, preview=None, selected_index=None, object_fit=None, buttons=None, type="filepath",
                  fit_columns=True, sources=None)
    EVENTS = ("select", "upload", "change", "delete", "preview_close", "preview_open")

    def preprocess(self, payload):
        out = []
        for item in payload or []:
            media = item.get("image") or item.get("video") or item
            out.append((files.checked(media["path"]) if "video" in item else files.load_image(media, self.type, None),
                        item.get("caption")))
        return out or None

    def postprocess(self, value):
        out = []
        for item in value or []:
            item, caption = item if isinstance(item, (tuple, list)) else (item, None)
            media = files.image_reference(item)
            kind = "video" if (media.get("mime_type") or "").startswith("video") else "image"
            out.append({kind: media, "caption": caption})
        return out


class File(Component):
    BLOCK = "file"
    PARAMS = dict(value=None, file_count="single", file_types=None, type="filepath", label=None, **COMMON, height=None,
                  allow_reordering=False, buttons=None)
    EVENTS = ("change", "select", "clear", "upload", "delete", "download")

    def _open(self, item):
        path = files.checked(item["path"] if isinstance(item, dict) else item)
        return Path(path).read_bytes() if self.type == "binary" else files.NamedString(path)

    def preprocess(self, payload):
        if payload is None:
            return None
        items = payload if isinstance(payload, list) else [payload]
        if self.file_count == "single":
            return File._open(self, items[0]) if items else None
        return [File._open(self, i) for i in items]

    def postprocess(self, value):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return [files.reference(v) for v in value]
        return files.reference(value)


class Files(File):
    PARAMS = {**File.PARAMS, "file_count": "multiple"}


class Video(Component):
    BLOCK = "video"
    PARAMS = dict(value=None, format=None, sources=None, height=None, width=None, label=None, **COMMON, webcam_options=None,
                  include_audio=None, autoplay=False, buttons=None, loop=False, streaming=False, watermark=None, subtitles=None,
                  playback_position=0)
    EVENTS = ("change", "clear", "start_recording", "stop_recording", "stop", "play", "pause", "end", "upload", "input")

    def preprocess(self, payload):
        return files.checked(payload["path"]) if payload else None

    def postprocess(self, value):
        return files.reference(value) if value else None


class Audio(Video):
    BLOCK = "audio"
    PARAMS = dict(value=None, sources=None, type="filepath", label=None, **COMMON, streaming=False, format=None, autoplay=False,
                  editable=True, buttons=None, waveform_options=None, loop=False, recording=False)
    EVENTS = ("stream", "change", "clear", "play", "pause", "stop", "start_recording", "pause_recording", "stop_recording",
              "upload", "input")


# ---------------------------------------------------------------- the rest

class State(Component):
    """A value kept on the server for each visitor; the page never sees it."""
    BLOCK = "state"
    PARAMS = dict(value=None, render=True, time_to_live=None, delete_callback=None)
    EVENTS = ("change",)
    stateful = True

    def set_initial_value(self):
        self.load_event_to_attach = None

    def get_config(self):
        return {}


class Label(Component):
    BLOCK = "label"
    PARAMS = dict(value=None, num_top_classes=None, label=None, **COMMON, color=None, show_heading=True, buttons=None)
    EVENTS = ("change", "select")

    def preprocess(self, payload):
        if not payload:
            return None
        listed = payload.get("confidences")
        return payload.get("label") if listed is None else {c["label"]: c["confidence"] for c in listed}

    def postprocess(self, value):
        if value is None or value == {}:
            return {}
        if not isinstance(value, dict):
            return {"label": str(value)}
        ranked = sorted(value.items(), key=lambda kv: kv[1], reverse=True)[:self.num_top_classes]
        return {"label": ranked[0][0], "confidences": [{"label": k, "confidence": v} for k, v in ranked]}


class HighlightedText(Component):
    BLOCK = "highlightedtext"
    PARAMS = dict(value=None, color_map=None, show_legend=False, show_inline_category=True, combine_adjacent=False,
                  adjacent_separator="", show_whitespaces=True, label=None, **COMMON, rtl=False, buttons=None)
    EVENTS = ("change", "select")

    def postprocess(self, value):
        if value is None:
            return None
        if isinstance(value, dict):
            text, end, value, whole = value["text"], 0, [], value
            for e in sorted(whole["entities"], key=lambda e: e["start"]):
                value += [(text[end:e["start"]], None), (text[e["start"]:e["end"]], e.get("entity") or e.get("entity_group"))]
                end = e["end"]
            value.append((text[end:], None))
        out = []
        for text, kind in value:
            if self.combine_adjacent and out and out[-1]["class_or_confidence"] == kind:
                out[-1]["token"] += self.adjacent_separator + text
            elif text or not self.combine_adjacent:
                out.append({"token": text, "class_or_confidence": kind})
        return out


class JSON(Component):
    BLOCK = "json"
    PARAMS = dict(value=None, label=None, **COMMON, open=False, show_indices=False, height=None, max_height=500, min_height=None,
                  buttons=None)
    EVENTS = ("change",)

    def postprocess(self, value):
        return json.loads(value) if isinstance(value, str) else value


class Dataset(Component):
    """Rows to click on; used for examples."""
    BLOCK = "dataset"
    PARAMS = dict(label=None, show_label=True, components=None, component_props=None, samples=None, headers=None, type="values",
                  layout=None, samples_per_page=10, visible=True, elem_id=None, elem_classes=None, render=True, key=None,
                  preserved_by_key="value", container=True, scale=None, min_width=160, proxy_url=None, sample_labels=None)
    EVENTS = ("change", "click", "select")
    value = None

    def setup(self):
        self.headers = self.headers or [c.label or "" for c in self.components or []]
        self.samples = [list(s) if isinstance(s, (list, tuple)) else [s] for s in self.samples or []]
        self.columns_of, self.components = self.components or [], None
        self.value = None

    def get_config(self):
        """Handlers get the samples as given; the page needs pictures in a form it can show."""
        def shown(i, value):
            column = self.columns_of[i] if i < len(self.columns_of) else None
            return column.postprocess(value) if isinstance(column, (Image, File, Video)) and value is not None else value
        return {**super().get_config(), "samples": [[shown(i, v) for i, v in enumerate(row)] for row in self.samples]}

    def preprocess(self, payload):
        if payload is None or self.type == "index":
            return payload
        row = self.samples[payload]
        return (payload, row) if self.type == "tuple" else row

    def postprocess(self, value):
        return self.samples.index(value) if isinstance(value, list) and value in self.samples else value if isinstance(value, int) else None


class Timer(Component):
    BLOCK = "timer"
    PARAMS = dict(value=1, active=True, render=True)
    EVENTS = ("change", "tick")


class Dataframe(Component):
    BLOCK = "dataframe"
    PARAMS = dict(value=None, headers=None, datatype="str", type="pandas", label=None, **COMMON, wrap=False, max_height=500)
    EVENTS = ("change", "input", "select", "edit")

    def postprocess(self, value):
        if value is None:
            return None
        if hasattr(value, "to_dict"):
            split = value.to_dict(orient="split")
            return {"headers": [str(c) for c in split["columns"]], "data": split["data"]}
        rows = value.tolist() if hasattr(value, "tolist") else value
        return rows if isinstance(rows, dict) else {"headers": list(self.headers or []), "data": [list(r) for r in rows]}

    def preprocess(self, payload):
        if payload is None or self.type != "pandas":
            return payload and payload.get("data")
        import pandas
        return pandas.DataFrame(payload["data"], columns=payload.get("headers") or None)


class Plot(Component):
    BLOCK = "image"
    PARAMS = dict(value=None, label=None, **COMMON)
    EVENTS = ("change",)

    def postprocess(self, value):
        if value is None:
            return None
        import io

        import PIL.Image
        data = io.BytesIO()
        value.savefig(data, format="png")
        data.seek(0)
        return files.image_reference(PIL.Image.open(data))


class Examples:
    """Example inputs under a form; clicking a row fills them in."""

    def __init__(self, examples, inputs, outputs=None, fn=None, cache_examples=False, *_args, label="Examples", elem_id=None,
                 examples_per_page=10, run_on_click=False, **_other):
        inputs = [inputs] if isinstance(inputs, Block) else list(inputs)
        rows = [r if isinstance(r, (list, tuple)) else [r] for r in examples]
        self.dataset = Dataset(label=label, components=inputs, samples=rows, type="values", samples_per_page=examples_per_page,
                               elem_id=elem_id)
        used = inputs[:max((len(r) for r in rows), default=0)]

        def fill(row):
            row = list(row) + [None] * (len(used) - len(row))
            return row[0] if len(used) == 1 else row

        self.load_input_event = self.dataset.click(fill, self.dataset, used, queue=False)
        if run_on_click and fn is not None:
            self.load_input_event.then(fn, inputs, outputs)


def from_name(control):
    """gr.Interface also takes controls by name, as in inputs=["text", "slider"]."""
    if not isinstance(control, str):
        return control.render() if not control.is_rendered else control
    names = {"text": Textbox, "textbox": Textbox, "file": File, "bool": Checkbox}
    known = {c.BLOCK: c for c in Component.__subclasses__() + FormComponent.__subclasses__() + Choices.__subclasses__()}
    return (names.get(control) or known[control.lower()])()


class Interface(Blocks):
    """A page made from one function: its inputs, a button, and its outputs."""

    def __init__(self, fn, inputs, outputs, examples=None, title=None, description=None, article=None, submit_btn="Submit",
                 clear_btn="Clear", **kwargs):
        super().__init__(title=title, **{k: v for k, v in kwargs.items() if k in Blocks.PARAMS})
        with self:
            for text in (f"# {title}" if title else None, description):
                if text:
                    Markdown(text)
            with Row():
                with Column():
                    takes = [from_name(c) for c in (inputs if isinstance(inputs, (list, tuple)) else [inputs])]
                    for control, parameter in zip(takes, inspect.signature(fn).parameters):
                        control.label = control.label or parameter
                    with Row():
                        clear = ClearButton(value=clear_btn)
                        submit = Button(submit_btn, variant="primary")
                with Column():
                    gives = [from_name(c) for c in (outputs if isinstance(outputs, (list, tuple)) else [outputs])]
                    for control in gives:
                        control.label = control.label or "Output"
            clear.add([*takes, *gives])
            submit.click(fn, takes, gives)
            if examples:
                Examples(examples, takes)
            if article:
                Markdown(article)


class Brush(types.SimpleNamespace):
    pass


Eraser = LayerOptions = WebcamOptions = WatermarkOptions = Brush
Text, TabItem, Box, Numpy, DataFrame = Textbox, Tab, Group, Dataframe, Dataframe
