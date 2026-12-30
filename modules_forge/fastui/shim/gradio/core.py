"""Controls, layout and event handlers, as declared by the UI scripts.

Declaring a UI builds plain objects and nothing else: which controls exist, how
they are nested, and which function runs when one of them is used. calls.py runs
those functions; FastUI's page draws the controls.
"""

import copy
import inspect
import itertools
import threading
import warnings
from contextvars import ContextVar


class DuplicateBlockError(ValueError):
    pass


class UnknownOptionWarning(DeprecationWarning):
    pass


# ---------------------------------------------------------------- where we are

class Context:
    """The UI being declared at startup. During a render (see below) both are None."""
    root_block = None
    block = None


class LocalContext:
    """What the current handler call belongs to."""
    renderable = ContextVar("renderable", default=None)
    render_block = ContextVar("render_block", default=None)
    blocks_config = ContextVar("blocks_config", default=None)
    request = ContextVar("request", default=None)
    message = ContextVar("message", default=None)       # where gr.Info() and the like go
    answers = ContextVar("answers", default=None)       # what gr.ask() was told during this run


def get_render_context():
    return LocalContext.render_block.get() if LocalContext.renderable.get() else Context.block


def set_render_context(block):
    if LocalContext.renderable.get():
        LocalContext.render_block.set(block)
    else:
        Context.block = block


def get_blocks_context():
    if LocalContext.renderable.get():
        return LocalContext.blocks_config.get()
    return Context.root_block.default_config if Context.root_block else None


# Called around the creation of every control: f(block, **options)
before_create = []
after_create = []

_ids = itertools.count(1)

# Options that only matter on the server, or that the page has no use for.
SERVER_ONLY = frozenset((
    "every", "inputs", "render", "key", "preserved_by_key", "buttons", "show_progress", "latex_delimiters",
    "sanitize_html", "webcam_options", "watermark", "streaming", "link_target", "autofocus", "submit_btn", "stop_btn",
    "alignment", "render_children", "overflow_behavior", "header_links", "line_breaks", "num_choices_shown",
    "time_to_live", "delete_callback", "randomize", "component_props", "autoscroll", "html_attributes", "rtl", "padding",
))


# ---------------------------------------------------------------- events

class Dependency(dict):
    """What `button.click(...)` returns: lets another handler run after it."""

    def __init__(self, handler, targets):
        super().__init__(id=handler.id)
        self.handler = handler
        self.fn = handler.fn
        self._targets = targets

    def _after(self, fn, args, kwargs, **when):
        return add_handler([], fn, *args, trigger_after=self.handler.id, **when, **kwargs)

    def then(self, fn=None, *args, **kwargs):
        return self._after(fn, args, kwargs)

    def success(self, fn=None, *args, **kwargs):
        return self._after(fn, args, kwargs, trigger_only_on_success=True)

    def failure(self, fn=None, *args, **kwargs):
        return self._after(fn, args, kwargs, trigger_only_on_failure=True)

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


class Trigger:
    """`button.click`: call it to attach a handler, or pass it on in a list of triggers."""
    has_trigger = True
    callback = None

    def __init__(self, block, event_name):
        self.block = self.__self__ = block
        self.event_name = event_name

    def __call__(self, fn=None, *args, **kwargs):
        return add_handler([self], fn, *args, **kwargs)


class Event:
    def __init__(self, name):
        self.name = name

    def __get__(self, block, owner=None):
        return self if block is None else Trigger(block, self.name)


def on(triggers=None, fn=None, inputs=None, outputs=None, **kwargs):
    if fn is None:
        return lambda f: on(triggers, f, inputs, outputs, **kwargs) and f
    triggers = [triggers] if isinstance(triggers, Trigger) else list(triggers or [])
    return add_handler(triggers, fn, inputs, outputs, **kwargs)


class Handler:
    def __init__(self, **values):
        self.__dict__.update(values)

    def plain(self):
        out = {"id": self.id, "inputs": [b._id for b in self.inputs], "outputs": [b._id for b in self.outputs]}
        for name in ("js", "trigger_after", "trigger_only_on_success", "trigger_only_on_failure", "cancels", "render_id"):
            value = getattr(self, name)
            if value or value == 0 and name in ("trigger_after", "render_id") and value is not False:
                out[name] = value
        if self.targets:
            out["targets"] = self.targets
        if self.fn is not None:
            out["backend_fn"] = True
            if not self.queue:
                out["first"] = True     # quick work that others started by the same click rely on
            if getattr(self.fn, "values_belong_together", False):
                out["together"] = True  # what reacts to one of its values must not change the others
        if self.streams:
            out["streams"] = True
        return out


def _as_list(blocks):
    if blocks is None:
        return []
    if isinstance(blocks, Block):
        return [blocks]
    if isinstance(blocks, (set, frozenset)):
        return sorted(blocks, key=lambda b: b._id)
    return [b for b in blocks if b is not None]


def callable_js(js):
    """js="name" means: call the page's function of that name with the inputs."""
    if isinstance(js, str) and js.strip().replace("$", "_").isidentifier():
        return f"(...args) => window.{js.strip()}(...args)"
    return js or None


def add_handler(triggers, fn=None, inputs=None, outputs=None, *_ignored, js=None, _js=None, queue=True, preprocess=True,
                postprocess=True, cancels=None, trigger_after=None, trigger_only_on_success=False,
                trigger_only_on_failure=False, renderable=None, **_other):
    config = get_blocks_context()
    if config is None:
        raise AttributeError("Event handlers can only be attached inside a `with gr.Blocks()`.")
    real = renderable.fn if renderable else fn
    handler = Handler(
        id=config.root_block.next_handler_id(),
        targets=[[t.block._id if t.block is not None else None, t.event_name] for t in triggers],
        fn=fn, inputs=_as_list(inputs), outputs=_as_list(outputs), as_dict=isinstance(inputs, (set, frozenset)),
        js=callable_js(_js or js), queue=queue is not False, preprocess=preprocess, postprocess=postprocess,
        cancels=[d["id"] for d in ([cancels] if isinstance(cancels, dict) else cancels or [])],
        trigger_after=trigger_after, trigger_only_on_success=trigger_only_on_success,
        trigger_only_on_failure=trigger_only_on_failure, renderable=renderable,
        render_id=renderable._id if renderable else None, rendered_in=LocalContext.renderable.get(),
        streams=inspect.isgeneratorfunction(real) or inspect.isasyncgenfunction(real),
    )
    config.fns[handler.id] = handler
    return Dependency(handler, triggers)


# ---------------------------------------------------------------- controls

class Block:
    BLOCK = "block"             # how the page draws it
    PARAMS = {}                 # option -> default, in the order they may be given by position
    EVENTS = ()
    stateful = False
    elem_id = label = None      # for the few controls that do not have these options
    visible = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in cls.EVENTS:
            if name not in cls.__dict__:
                setattr(cls, name, Event(name))

    def __init__(self, *args, tooltip=None, source=None, **kwargs):
        params = type(self).PARAMS
        given = dict(zip(params, args))
        for name, value in kwargs.items():
            if name in params:
                given[name] = value
            else:
                warnings.warn(f"unexpected argument for {type(self).__name__}: {name}", UnknownOptionWarning, stacklevel=2)
        if source and "sources" in params:
            given["sources"] = [source]
        self.given = given                                  # what an update made from this object carries
        options = {**params, **given}
        for f in before_create:
            f(self, **given)
        self.__dict__.update((k, v) for k, v in options.items() if k != "render")     # also the name of a method
        classes = options.get("elem_classes")
        self.elem_classes = [classes] if isinstance(classes, str) else list(classes or [])
        self.webui_tooltip = tooltip
        self.setup()
        self._id = next(_ids)
        self.parent = None
        self.rendered_in = None
        self.is_rendered = False
        if options.get("render", True):
            self.render()
        self.set_initial_value()
        for f in after_create:
            f(self, **given)

    def setup(self):
        """Options that need more than being stored."""

    def set_initial_value(self):
        pass

    def render(self):
        config, parent = get_blocks_context(), get_render_context()
        if config is not None and self._id in config.blocks and not self.stateful:
            raise DuplicateBlockError(f"This {self.BLOCK} is already part of the page.")
        self.rendered_in = LocalContext.renderable.get()
        if parent is not None:
            parent.add(self)
        if config is not None:
            config.blocks[self._id] = self
            self.is_rendered = True
        return self

    def unrender(self):
        if self.parent is not None and self in self.parent.children:
            self.parent.children.remove(self)
        self.parent = None
        config = get_blocks_context()
        if config is not None:
            config.blocks.pop(self._id, None)
        self.is_rendered = False
        return self

    def get_block_name(self):
        return self.BLOCK

    get_block_class = get_block_name

    def get_expected_parent(self):
        return None

    def get_config(self):
        out = {}
        for name, default in type(self).PARAMS.items():
            value = getattr(self, name, None)
            if value is None or name in SERVER_ONLY or name.startswith("_"):
                continue
            if name == "visible" and value is True or name == "elem_classes" and not value:
                continue
            out[name] = value
        if self.webui_tooltip:
            out["webui_tooltip"] = self.webui_tooltip
        return out

    def plain(self):
        return {"id": self._id, "type": self.get_block_name(), "props": self.get_config()}

    def updated(self, changes):
        """This control with some options changed: for one visitor, so a copy."""
        new = copy.copy(self)
        for name, value in changes.items():
            setattr(new, name, value)
        return new

    @staticmethod
    def update(*value, **kwargs):
        from .helpers import update
        return update(**(dict(value=value[0]) if value else {}), **kwargs)


class BlockContext(Block):
    """Something that other controls go into: `with gr.Row():`"""
    allow_expected_parents = True

    def __init__(self, *args, **kwargs):
        self.children = []
        super().__init__(*args, **kwargs)

    def add(self, child):
        child.parent = self
        self.children.append(child)

    add_child = add

    def __enter__(self):
        self.parent = get_render_context()
        set_render_context(self)
        return self

    def __exit__(self, exc_type=None, *args):
        set_render_context(self.parent)
        if exc_type is None and self.allow_expected_parents:
            self.fill_expected_parents()

    def fill_expected_parents(self):
        """Neighbouring form controls share one frame, and a tab needs tabs around it."""
        config, children, wrapper = get_blocks_context(), [], None
        for child in self.children:
            expected = child.get_expected_parent()
            if not expected or isinstance(self, expected):
                if not child.stateful:
                    wrapper = None
                children.append(child)
                continue
            if not isinstance(wrapper, expected):
                wrapper = expected(render=False)
                wrapper.parent = self
                wrapper.rendered_in = child.rendered_in
                children.append(wrapper)
                if config is not None:
                    config.blocks[wrapper._id] = wrapper
            wrapper.add(child)
        self.children = children


class Component(Block):
    """A control with a value."""
    PARAMS = {"value": None}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def set_initial_value(self):
        if getattr(self, "container", None) is False:
            self.show_label = False
        value = self.value
        self.load_event_to_attach = None
        if callable(value):         # worked out again for every visitor
            inputs = _as_list(getattr(self, "inputs", None))
            self.load_event_to_attach = (value, inputs)
            value = None if inputs else value()
        self.value = self.postprocess(value)

    def preprocess(self, payload):
        """From what the page sent to what the handler receives."""
        return payload

    def postprocess(self, value):
        """From what the handler returned to what the page shows."""
        return value


class FormComponent(Component):
    """A control that shares a frame with its neighbours."""

    def get_expected_parent(self):
        from .controls import Form
        return None if getattr(self, "container", None) is False else Form


# ---------------------------------------------------------------- the whole page

class BlocksConfig:
    def __init__(self, root_block, blocks=None, fns=None):
        self.root_block = root_block
        self.blocks = {} if blocks is None else blocks
        self.fns = {} if fns is None else fns

    def attach_load_events(self, renderable=None):
        for block in list(self.blocks.values()):
            load = getattr(block, "load_event_to_attach", None)
            if load and (renderable is None or block.rendered_in is renderable):
                block.load_event_to_attach = None
                fn, inputs = load
                triggers = [Trigger(i, "change") for i in inputs if hasattr(i, "change")]
                handler = add_handler([*triggers, Trigger(self.root_block, "load")], fn, inputs, block).handler
                handler.rendered_in = renderable

    def plain(self, top, renderable=None):
        """`top` and everything inside it, as data for the page."""
        inside = {}         # by id: a script may place the same control twice

        def layout(block):
            inside[block._id] = block
            if not isinstance(block, BlockContext):
                return {"id": block._id}
            return {"id": block._id, "children": [layout(c) for c in block.children]}

        tree = layout(top)
        return {
            "components": [self.blocks.get(b._id, b).plain() for b in inside.values() if b is not top or renderable],
            "handlers": [h.plain() for h in list(self.fns.values()) if h.rendered_in is renderable],
            "layout": tree,
        }


class Blocks(BlockContext):
    BLOCK = "blocks"
    PARAMS = dict.fromkeys(("analytics_enabled", "mode", "title", "fill_height", "fill_width", "delete_cache", "head",
                            "css", "js", "theme", "elem_id", "elem_classes"))
    EVENTS = ("load", "unload")

    def __init__(self, *args, **kwargs):
        self._handler_ids = itertools.count(0)
        self.default_config = BlocksConfig(self)
        self.temp_file_sets = [set()]
        self.server = None
        super().__init__(*args, **kwargs)

    # Before/after hooks are for controls; a page is not one.
    def render(self):
        """Put this page, declared on its own, into the one being declared now."""
        config, parent = get_blocks_context(), get_render_context()
        if config is not None and config is not self.default_config and self.blocks:
            if any(i in config.blocks and not b.stateful for i, b in self.blocks.items()):
                raise DuplicateBlockError("Part of this page is already on the current one.")
            root = config.root_block
            config.blocks.update(self.blocks)
            number = {old: root.next_handler_id() for old in self.fns}
            for old, handler in self.fns.items():
                handler.id = number[old]
                handler.targets = [[root._id if t == self._id else t, e] for t, e in handler.targets]
                handler.cancels = [number.get(c, c) for c in handler.cancels]
                if handler.trigger_after is not None:
                    handler.trigger_after = number[handler.trigger_after]
                config.fns[handler.id] = handler
            if parent is not None:
                for child in self.children:
                    parent.add(child)
        return self

    @property
    def blocks(self):
        return self.default_config.blocks

    @property
    def fns(self):
        return self.default_config.fns

    def next_handler_id(self):
        return next(self._handler_ids)

    def __enter__(self):
        if get_render_context() is None:
            Context.root_block = self
        return super().__enter__()

    def __exit__(self, exc_type=None, *args):
        if exc_type is not None:
            set_render_context(None)
            Context.root_block = None
            return
        self.fill_expected_parents()
        config = get_blocks_context()
        if config is not None:
            config.attach_load_events()
        set_render_context(self.parent)
        if self.parent is None:
            Context.root_block = None
        else:                       # `with gr.Blocks()` inside another page is just a part of it
            for child in self.children:
                self.parent.add(child)

    def queue(self, *args, **kwargs):
        return self

    def launch(self, **kwargs):
        from .serve import launch
        return launch(self, **kwargs)

    def close(self, *args, **kwargs):
        if self.server is not None:
            self.server.close()
            self.server = None


# ---------------------------------------------------------------- parts built later

class Renderable:
    """A part of the page that a function builds when it is needed.

    One without inputs comes out the same for everybody, so it is built once and
    every visitor gets that one. Extensions keep the controls they made in global
    variables; building the part again for a second visitor would leave the first
    one's buttons wired to the second one's controls.
    """

    def __init__(self, fn, inputs):
        from .controls import Column, Row
        self.fn = fn
        self.inputs = inputs
        self.container_class = Row if isinstance(get_render_context(), Row) else Column
        self.container = self.container_class()
        self._id = self.container._id
        self.lock = threading.Lock()
        self.built = None
        self.at_open = None     # returns {control: update}: what is different now from when it was built

    def build(self, config, args):
        """Run the function and return what it made, as data for the page."""
        container = self.container_class(render=False)
        container._id = self._id
        container.elem_classes = self.container.elem_classes
        LocalContext.renderable.set(self)
        LocalContext.blocks_config.set(config)
        LocalContext.render_block.set(None)
        old = [i for i, h in config.fns.items() if h.rendered_in is self]
        try:
            with container:
                self.fn(*args)
                config.attach_load_events(self)
            for i in old:
                config.fns.pop(i, None)
            config.blocks[self._id] = container
            return {**config.plain(container, self), "container": self._id}
        except BaseException:
            for i in [i for i, h in config.fns.items() if h.rendered_in is self and i not in old]:
                config.fns.pop(i, None)
            raise
        finally:
            LocalContext.renderable.set(None)
            LocalContext.render_block.set(None)

    def run(self, session, args):
        if self.inputs:
            return self.build(BlocksConfig(session.root, session.blocks, session.fns), args)
        with self.lock:
            if self.built is None:
                LocalContext.request.set(None)      # what it builds belongs to nobody in particular
                self.built = self.build(session.root.default_config, args)
        if self.at_open is None:
            return self.built
        now = {}
        for block, update in self.at_open().items():
            changes = {k: v for k, v in update.items() if k != "__type__"}
            now[block._id] = block.updated(changes).plain()
        return {**self.built, "components": [now.get(c["id"], c) for c in self.built["components"]]}


def render(fn=None, inputs=None, triggers=None, **_other):
    if callable(fn) and not isinstance(fn, Block):
        return render()(fn)
    inputs = _as_list(inputs if inputs is not None else fn)

    def declare(f):
        part = Renderable(f, inputs)
        if triggers is None:
            start = [Trigger(get_blocks_context().root_block, "load")] + [Trigger(i, "change") for i in inputs if hasattr(i, "change")]
        else:
            start = [triggers] if isinstance(triggers, Trigger) else list(triggers)
        add_handler(start, part.run, inputs, None, renderable=part, preprocess=True, postprocess=False)
        return f
    return declare
