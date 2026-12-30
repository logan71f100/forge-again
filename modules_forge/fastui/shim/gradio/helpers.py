"""What handlers use while they run."""

import secrets
import threading
import time
import types

from .core import Block, LocalContext


class Error(Exception):
    """A message for the user, shown without a traceback."""

    def __init__(self, message="Error raised.", duration=10, visible=True, title="Error", print_exception=True):
        self.message = str(message)
        super().__init__(self.message)


def _say(level):
    def say(message="", *_args, note=None, **_options):
        """`note` names a message that is updated in place when it is sent again, and taken away by an empty one."""
        send = LocalContext.message.get()
        if send is None:
            if not note:
                print(f"[{level}] {message}")
        else:
            send(str(message), level, note)
    return say


Info, Warning, Success = _say("info"), _say("warning"), _say("success")

questions = {}      # id -> what a run is waiting to be told


def can_ask():
    """Whether there is a page to put a question to."""
    return LocalContext.message.get() is not None


def ask(text, yes="Yes", no="No", about=None, limit=300, stop=lambda: False):
    """Ask the person at the page, and wait. True or False; None when there is no page to ask.

    `about` names the matter: the same one is not asked twice in a run. No
    answer within `limit` seconds, or `stop()` turning true, counts as no."""
    send, answers = LocalContext.message.get(), LocalContext.answers.get()
    if send is None:
        return None
    if about is not None and about in answers:
        return answers[about]
    key = "ask-" + secrets.token_hex(8)
    question = questions[key] = {"id": key, "text": str(text), "buttons": [yes, no], "answer": False, "answered": threading.Event()}
    end = time.monotonic() + limit
    try:
        send(question["text"], "warning", key, question["buttons"])
        while not question["answered"].wait(0.25) and time.monotonic() < end and not stop():
            pass
    finally:
        del questions[key]
        send("", "warning", key)
    if about is not None:
        answers[about] = question["answer"]
    return question["answer"]


def answer(key, yes):
    """What the page was told. False if nobody is waiting for it any more."""
    question = questions.get(key)
    if question is None:
        return False
    question["answer"] = yes is True
    question["answered"].set()
    return True


def update(elem_id=None, elem_classes=None, visible=None, **changes):
    """Returned by a handler to change a control's options, not only its value."""
    for name, value in (("elem_id", elem_id), ("elem_classes", elem_classes), ("visible", visible)):
        if value is not None:
            changes[name] = value
    return {**changes, "__type__": "update"}


def skip():
    return {"__type__": "update"}


def is_update(value):
    return isinstance(value, dict) and "update" in str(value.get("__type__", ""))


class Request:
    """The browser's request; anything not listed here is looked up on it."""

    def __init__(self, request=None, username=None, session_hash=None, **kwargs):
        self.request = request
        self.username = username
        self.session_hash = session_hash
        self.kwargs = kwargs

    def __getattr__(self, name):
        if name.startswith("__") or self.__dict__.get("request") is None:
            raise AttributeError(name)
        return getattr(self.request, name)


class EventData:
    """Details of the event, for handlers that ask for them: `def f(evt: gr.SelectData)`."""

    def __init__(self, target: Block, data):
        self.target = target
        self._data = data
        for name, value in (data if isinstance(data, dict) else {}).items():
            setattr(self, name, value)


class SelectData(EventData):
    index = value = None
    selected = True


class KeyUpData(EventData):
    key = input_value = None


class DeletedFileData(EventData):
    file = None


class Progress:
    """`progress=gr.Progress()`. Loops pass through it; Forge reports progress its own way."""

    def __init__(self, track_tqdm=False):
        self.track_tqdm = track_tqdm

    def __call__(self, progress=None, desc=None, total=None, unit="steps", **_other):
        return progress

    def tqdm(self, iterable, *args, **kwargs):
        return iterable


class AnyName:
    """gr.themes.utils.sizes.radius_md and the like: accepted, and without effect."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


class _Theme(types.SimpleNamespace):
    """Themes belonged to the old page. They can be set up, and do nothing."""

    def __init__(self, *args, **kwargs):
        super().__init__(name="default")

    def set(self, **kwargs):
        return self

    @classmethod
    def load(cls, *args, **kwargs):
        return cls()

    from_hub = load

    def dump(self, *args, **kwargs):
        pass
