"""Pictures and other files on their way between the page and the handlers.

A file travels as {"path", "url", "orig_name", ...}. The path comes back from
the page, so it is only trusted when this server handed it out itself or it lies
in one of the upload folders.
"""

import hashlib
import io
import mimetypes
import os
import re
import shutil
import tempfile
import uuid
import warnings
from collections import OrderedDict
from functools import lru_cache

from .helpers import Error

FILE_URL = "/gradio_api/file="


class NamedString(str):
    """A path that also has .name, like an opened file."""

    @property
    def name(self):
        return str(self)


def upload_folder():
    return os.path.abspath(os.environ.get("GRADIO_TEMP_DIR") or os.path.join(tempfile.gettempdir(), "gradio"))


extra_folders = []      # added at launch: --gradio-allowed-path
program_folders = []    # added at launch: only what a page is made of may be read from here
PAGE_FILES = ("image/", "video/", "audio/", "font/", "text/css", "text/javascript", "application/javascript")
_shared = set()         # files outside those folders that were shown on a page


def _real(path):
    return os.path.normcase(os.path.realpath(path))


def share(path):
    _shared.add(_real(path))
    return path


def readable(path):
    """Whether the page may read this file."""
    path = _real(path)

    def inside(folders):
        return any(path.startswith(_real(folder) + os.sep) for folder in folders)

    # The program's own folder also holds the settings, so not everything in it.
    return (path in _shared or inside((upload_folder(), *extra_folders))
            or (mimetypes.guess_type(path)[0] or "").startswith(PAGE_FILES) and inside(program_folders))


def checked(path):
    path = str(path).rsplit("?", 1)[0]
    if re.match(r"https?://", path):
        raise Error("Upload the file instead of giving its address.")
    if not readable(path):
        raise Error(f"This file was not uploaded or made here: {path}")
    if not os.path.isfile(path):
        raise Error(f"This file no longer exists; please add it again: {os.path.basename(path)}")
    return path


def reference(path, **more):
    path = str(getattr(path, "name", None) or path)
    if re.match(r"(https?:)?//|data:", path):
        return {"path": path, "url": path, "orig_name": os.path.basename(path.split("?")[0])[:80], **more}
    path = os.path.abspath(path.rsplit("?", 1)[0]).replace("\\", "/")
    share(path)
    return {"path": path, "url": FILE_URL + path, "orig_name": os.path.basename(path),
            "mime_type": mimetypes.guess_type(path)[0], **more}


def store_upload(name, stream):
    folder = os.path.join(upload_folder(), uuid.uuid4().hex)
    os.makedirs(folder)
    safe = "".join(ch if ch.isalnum() or ch in " ._-()[]" else "_" for ch in os.path.basename(name or "file"))
    path = os.path.join(folder, safe.strip(" .")[-120:] or "file")
    with open(path, "wb") as f:
        shutil.copyfileobj(stream, f)
    return reference(path, orig_name=name, size=os.path.getsize(path))


# Saves a picture that exists only in memory. The app replaces this to add its
# own metadata and to reuse files that it has already written.
def save_pil_to_cache(image, cache_dir=None, name="image", format="png"):
    data = io.BytesIO()
    image.save(data, format="PNG")
    folder = cache_dir or upload_folder()
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, hashlib.sha256(data.getbuffer()).hexdigest()[:32] + ".png")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(data.getbuffer())
    return path


def _save(image):
    import sys
    save = sys.modules["gradio.processing_utils"].save_pil_to_cache
    return save(image, cache_dir=upload_folder(), format="png")


def image_reference(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if hasattr(value, "__array__") and not hasattr(value, "save"):
        import PIL.Image
        value = PIL.Image.fromarray(value)
    if hasattr(value, "save"):
        value = _save(value)
    return reference(value)


_recent = OrderedDict()             # files whose pictures handlers were given lately


def loaded(path):
    path = os.path.realpath(path)           # as it is spelled: the browser tells upper from lower case
    _recent.pop(path, None)
    _recent[path] = True
    while len(_recent) > 12:
        _recent.popitem(last=False)


def _pixels(image):
    return hashlib.blake2b(image.convert("RGBA").tobytes(), digest_size=16).digest()


@lru_cache(maxsize=32)
def _file_pixels(path, _changed):
    import PIL.Image
    import PIL.ImageOps
    with PIL.Image.open(path) as image:
        return _pixels(PIL.ImageOps.exif_transpose(image))


def same_picture(image):
    """The file this picture came from, if a handler hands it on unchanged. The
    page already has that file; a copy under a new name it would have to fetch."""
    import PIL.Image
    pixels, tried = None, 0
    for path in reversed(list(_recent)):
        try:
            if re.search(r"[#?%]", path) or not readable(path):
                continue
            with PIL.Image.open(path) as other:
                if sorted(other.size) != sorted(image.size) or getattr(other, "is_animated", False):
                    continue
            pixels, tried = pixels or _pixels(image), tried + 1
            if _file_pixels(path, os.stat(path).st_mtime_ns) == pixels:
                return path.replace("\\", "/")
        except Exception:                                       # gone, or not a picture any more
            continue
        if tried == 4:
            break
    return None


def load_image(payload, kind, mode):
    if not payload:
        return None
    import PIL.Image
    import PIL.ImageOps
    path = payload if isinstance(payload, str) else payload.get("url") if str(payload.get("url")).startswith("data:") else payload["path"]
    if path.startswith("data:"):
        import base64
        image = PIL.Image.open(io.BytesIO(base64.b64decode(path.split(",", 1)[1])))
    else:
        path = checked(path)
        if kind == "filepath" and path.lower().endswith(".svg"):
            return path
        image = PIL.Image.open(path)
        loaded(path)
        if kind == "filepath" and mode in (None, image.mode):
            return path
    if image.getexif().get(274, 1) != 1:        # a phone picture that says which way is up
        info = image.info
        image = PIL.ImageOps.exif_transpose(image)
        image.info = {**info, **image.info}
    if mode is not None and not path.lower().endswith(".gif"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            image = image.convert(mode)
    return converted(image, kind)


def converted(image, kind):
    if kind == "numpy":
        import numpy
        return numpy.array(image)
    return _save(image) if kind == "filepath" else image


def painted(payload, size):
    """What was painted on a picture in the page, as a layer of its own."""
    import PIL.Image
    layer = load_image(payload.get("mask"), "pil", "RGBA") if isinstance(payload, dict) else None
    if layer is None:
        return PIL.Image.new("RGBA", size)
    return layer if layer.size == size else layer.resize(size, PIL.Image.NEAREST)
