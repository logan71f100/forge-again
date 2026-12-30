"""Running a handler for one visitor."""

import asyncio
import contextvars
import functools
import inspect
import pickle
import threading
import time
import traceback
import typing
from collections import ChainMap, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from .core import Block, LocalContext
from .helpers import Error, EventData, Progress, Request, is_update

# Quick handlers have threads of their own, so a queue of pictures waiting for
# the GPU can never keep a checkbox from reacting.
long_running = ThreadPoolExecutor(24, thread_name_prefix="ui-run")
quick = ThreadPoolExecutor(8, thread_name_prefix="ui-quick")


class Session:
    """What differs between visitors: the values of gr.State, and changed options."""

    def __init__(self, root):
        self.root = root
        self.blocks = ChainMap({}, root.blocks)
        self.fns = ChainMap({}, root.fns)
        self.state = {}
        self.used = time.monotonic()

    def get_state(self, block):
        if block._id not in self.state:
            try:
                self.state[block._id] = deepcopy(block.value() if callable(block.value) else block.value)
            except Exception:       # something that cannot be copied is shared instead
                self.state[block._id] = block.value
        return self.state[block._id]


class Sessions:
    """Kept for a long time, so that a page left open overnight still works."""
    KEEP, SECONDS = 60, 3 * 86400

    def __init__(self, root):
        self.root = root
        self.all = OrderedDict()
        self.lock = threading.Lock()

    def __getitem__(self, name):
        with self.lock:
            session = self.all.pop(name, None) or Session(self.root)
            self.all[name] = session
            session.used = now = time.monotonic()
            while len(self.all) > self.KEEP or next(iter(self.all.values())).used < now - self.SECONDS:
                self.all.popitem(last=False)
            return session


# ---------------------------------------------------------------- arguments

@functools.lru_cache(maxsize=4096)
def special_parameters(fn):
    """Parameters that are not inputs: [(position, kind, default)], and how many can be given by position."""
    try:
        parameters = [p for p in inspect.signature(fn).parameters.values()
                      if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    except (TypeError, ValueError):
        return ()
    inner = fn
    while isinstance(inner, functools.partial):
        inner = inner.func
    try:
        hints = typing.get_type_hints(inner if inspect.isroutine(inner) else type(inner).__call__)
    except Exception:           # hints that name something that is not importable here
        hints = getattr(inner, "__annotations__", {})
    found = []
    for i, p in enumerate(parameters):
        hint = hints.get(p.name)
        kinds = [h for h in (hint, *typing.get_args(hint)) if isinstance(h, type)]
        if isinstance(p.default, Progress):
            found.append((i, Progress, p.default))
        elif Request in kinds:
            found.append((i, Request, None))
        else:
            event = next((k for k in kinds if issubclass(k, EventData)), None)
            if event:
                found.append((i, event, None))
    return tuple(found)


def add_special(fn, args, request, trigger, event_data):
    args = list(args)
    try:
        special = special_parameters(fn)
    except TypeError:           # not hashable
        special = special_parameters.__wrapped__(fn)
    for i, kind, default in special:
        value = default if kind is Progress else request if kind is Request else kind(trigger, event_data)
        args.insert(i, value)
    return args


# ---------------------------------------------------------------- values in and out

def _describe(block):
    name = getattr(block, "elem_id", None) or getattr(block, "label", None) or block._id
    return f"{block.get_block_name()} {name!r}"


def _collect(session, handler, data):
    out = []
    for i, block in enumerate(handler.inputs):
        if block.stateful:
            out.append(session.get_state(block))
            continue
        value = data[i] if i < len(data) else None
        if handler.preprocess:
            try:
                value = session.blocks.get(block._id, block).preprocess(value)
            except Error:
                raise
            except Exception as e:
                raise ValueError(f"Could not read the value of {_describe(block)}: {e}") from e
        out.append(value)
    return [dict(zip(handler.inputs, out))] if handler.as_dict else out


def _changed(session, block, changes, postprocess):
    """Options changed by a handler: remembered for this visitor and sent to the page."""
    changes = {k: v for k, v in changes.items() if k == "value" or v is not None and k != "__type__"}
    has_value = "value" in changes
    value = changes.pop("value", None)
    known = {k: v for k, v in changes.items() if k in type(block).PARAMS}
    block = session.blocks.get(block._id, block)
    if known:
        block = session.blocks[block._id] = block.updated(known)
    out = {k: getattr(block, k) for k in known}
    if has_value:
        out["value"] = block.postprocess(value) if postprocess and hasattr(block, "postprocess") else value
    out["__type__"] = "update"
    return out


def _deliver(session, handler, result):
    outputs = handler.outputs
    if isinstance(result, dict) and result and all(isinstance(k, Block) for k in result):
        by_id = {k._id: v for k, v in result.items()}
        unknown = set(by_id) - {b._id for b in outputs}
        if unknown:
            raise ValueError(f"The handler {_name(handler)} returned values for controls that are not among its outputs.")
        result = [by_id.get(b._id, {"__type__": "update"}) for b in outputs]
    elif len(outputs) == 1:
        result = [result]
    elif not outputs:
        return []
    elif is_update(result) and len(result) == 1:
        result = [result] * len(outputs)
    elif not isinstance(result, (list, tuple)) or len(result) < len(outputs):
        got = len(result) if isinstance(result, (list, tuple)) else 1
        raise ValueError(f"The handler {_name(handler)} returned {got} values for {len(outputs)} outputs.")
    out = []
    for block, value in zip(outputs, result):
        if block.stateful:
            if not is_update(value):
                session.state[block._id] = value
            elif "value" in value:
                session.state[block._id] = value["value"]
            out.append(None)
            continue
        try:
            if isinstance(value, Block):
                out.append(_changed(session, block, value.given, handler.postprocess))
            elif is_update(value):
                out.append(_changed(session, block, value, handler.postprocess))
            elif handler.postprocess:
                out.append(session.blocks.get(block._id, block).postprocess(value))
            else:
                out.append(value)
        except Error:
            raise
        except Exception as e:
            raise ValueError(f"Could not show the result in {_describe(block)}: {e}") from e
    return out


def _name(handler):
    return getattr(handler.fn, "__qualname__", None) or repr(handler.fn)


def _fingerprint(value):
    """Tells whether a State changed, also when a handler changed it in place."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        return hash(pickle.dumps(value, protocol=5))
    except Exception:
        return id(value)


# ---------------------------------------------------------------- one call

async def run(session, handler, data, *, trigger=None, event_data=None, request=None, message=None, should_stop=lambda: False):
    """Yield {"data", "changed_states", "render"?} once, or each time a generator handler reports."""
    context = contextvars.copy_context()
    context.run(LocalContext.request.set, request)
    context.run(LocalContext.message.set, message)
    context.run(LocalContext.answers.set, {})
    loop = asyncio.get_running_loop()
    pool = long_running if handler.queue else quick

    def in_thread(fn, *args):
        return loop.run_in_executor(pool, context.run, fn, *args)

    watched = [b for b in {b._id: b for b in (*handler.inputs, *handler.outputs) if b.stateful}.values()]
    before = {}

    def prepare():
        before.update((b._id, _fingerprint(session.get_state(b))) for b in watched)
        return _collect(session, handler, data)

    def finish(result, build=None):
        out = {"data": _deliver(session, handler, result), "changed_states": []}
        for b in watched:
            now = _fingerprint(session.get_state(b))
            if now != before[b._id]:
                before[b._id] = now
                out["changed_states"].append(b._id)
        if build is not None:
            out["render"] = build
        return out

    if handler.renderable is not None:
        def build():
            part = handler.renderable
            args = add_special(part.fn, prepare(), request, session.blocks.get(trigger), event_data)
            return finish(None, part.run(session, args))
        yield await in_thread(build)
        return

    def call():
        args = add_special(handler.fn, prepare(), request, session.blocks.get(trigger), event_data)
        return handler.fn(*args)

    if inspect.iscoroutinefunction(handler.fn):
        result = await (await in_thread(call))
        yield await in_thread(finish, result)
    elif handler.streams:
        steps = await in_thread(call)
        done = object()
        is_async = hasattr(steps, "__anext__")
        try:
            while not should_stop():
                result = await anext(steps, done) if is_async else await in_thread(next, steps, done)
                if result is done:
                    return
                yield await in_thread(finish, result)
        finally:
            try:
                await steps.aclose() if is_async else await in_thread(steps.close)
            except Exception:
                traceback.print_exc()
    else:
        yield await in_thread(lambda: finish(call()))
