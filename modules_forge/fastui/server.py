"""FastUI: Forge's own page, at /fast.

    GET    /fast                  the page
    GET    /fastui/graph          every control and event handler, as plain data
    POST   /fastui/run            run event handlers
    GET    /fastui/job/{id}       wait for a handler that takes longer than one request
    DELETE /fastui/job/{id}       stop a handler that reports progress as it goes
    GET    /fastui/questions      what running handlers want to know; POST /fastui/answer tells them
    POST   /fastui/upload         keep a file and return a reference to it
    GET    /fastui/networks       LoRA / checkpoint / embedding cards
    GET    /fastui/presets        saved presets (PUT and DELETE on /fastui/presets/{name})

The controls and handlers are the ones that Forge and its extensions declare in
Python, so a third-party script needs nothing of its own to appear here.
What the controls are and how a handler runs is confined to engine.py.
"""

import asyncio
import gzip
import html
import json
import os
import re
import threading
import time
import traceback
from collections import OrderedDict

from fastapi import Body, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

from modules import shared
from modules.json_file import write_json
from modules.paths_internal import data_path, script_path

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(ROOT, "web")

WAIT_SECONDS = 20       # how long one request may wait before the page is told to ask again
# Finished jobs are kept so a dropped connection or a reloaded page can still
# collect its result. Opening a page alone makes a few dozen.
KEEP_SECONDS = 900
KEEP_FINISHED = 400
JOB_PREFIX = "fastui-"
NO_CACHE = {"Cache-Control": "no-cache"}


def to_json(value):
    # default=str: a third-party control may carry something JSON cannot express
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def presets_file():
    from modules.paths_internal import data_path
    return os.environ.get("FASTUI_PRESETS_FILE", os.path.join(data_path, "fastui-presets.json"))


# ---------------------------------------------------------------- running handlers

class Job:
    def __init__(self, job_id, session):
        self.id = job_id          # chosen by the page
        self.session = session
        self.version = 0          # bumped on every partial result
        self.result = {}
        self.logs = []            # messages for the page, numbered: an updated note takes the place of the older one
        self.said = 0
        self.loop = asyncio.get_running_loop()
        self.done = False
        self.stop = False
        self.ended = None
        self.changed = asyncio.Event()

    def publish(self, result):
        # A page that asks late must not miss a tab body that was built earlier.
        if "render" in self.result and "render" not in result:
            result["render"] = self.result["render"]
        self.result = result
        self.version += 1
        self.changed.set()

    def payload(self):
        return {**self.result, "job": self.id, "version": self.version, "done": self.done, "logs": self.logs[:]}

    def say(self, text, level, note=None, buttons=None):
        """A message from a handler, which may be running in any thread."""
        self.said += 1
        entry = {"n": self.said, "text": text, "level": level, **({"note": note} if note else {}), **({"buttons": buttons} if buttons else {})}
        self.logs = [x for x in self.logs if not note or x.get("note") != note] + [entry]
        self.loop.call_soon_threadsafe(self.changed.set)

    async def wait(self, since, seconds, heard=0):
        """Return once there is a result newer than `since` or a message after
        number `heard`, or after `seconds`."""
        deadline = time.monotonic() + seconds
        while not self.done and self.version <= since and self.said <= heard:
            self.changed.clear()
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                await asyncio.wait_for(self.changed.wait(), left)
            except asyncio.TimeoutError:
                break


jobs: "OrderedDict[str, Job]" = OrderedDict()
_tasks = set()      # asyncio only keeps weak references to running tasks


def _remember(job):
    jobs[job.id] = job
    finished = [k for k, j in jobs.items() if j.done]
    old = time.monotonic() - KEEP_SECONDS
    for n, k in enumerate(finished):
        if len(finished) - n > KEEP_FINISHED or jobs[k].ended < old:
            del jobs[k]


def _on_message(run_id, text, level, *how):
    """A message raised by a handler. True if it belonged to one of our jobs."""
    if not (isinstance(run_id, str) and run_id.startswith(JOB_PREFIX)):
        return False
    job = jobs.get(run_id)
    if job is not None:
        job.say(text, level, *how)
    return True


async def _execute(engine, job, **call):
    try:
        async for result in engine.run(session=job.session, run_id=job.id, should_stop=lambda: job.stop, **call):
            job.publish(result)
    except Exception as e:
        if not isinstance(e, engine.UserError):
            traceback.print_exc()
        cause = e.__cause__ or e
        job.publish({"error": str(getattr(e, "message", None) or cause) or type(cause).__name__})
    finally:
        job.ended = time.monotonic()
        job.done = True
        job.version += 1
        job.changed.set()


# ---------------------------------------------------------------- scripts

# Files of the page that are kept elsewhere.
SHARED_FILES = {
    "canvas.min.js": os.path.join(script_path, "modules_forge", "forge_canvas", "canvas.min.js"),
    "canvas.css": os.path.join(script_path, "modules_forge", "forge_canvas", "canvas.css"),
    **{n: os.path.join(script_path, "javascript", n)
       for n in ("hints.js", "edit-attention.js", "edit-order.js", "flashLoraWarning.js", "profilerVisualization.js")},
}

# What the page runs, in this order, served as one file.
BUNDLE = ("core.js", "widgets.js", "compat.js", "hints.js", "canvas.min.js", "networks.js", "run.js", "scripting.js",
          "edit-attention.js", "edit-order.js", "flashLoraWarning.js", "profilerVisualization.js", "app.js", "extras.js", "pose.js")
STYLES = ("canvas.css", "style.css")


def own_file(name):
    return SHARED_FILES.get(name) or os.path.join(WEB, name)


def read_all(names):
    out = []
    for name in names:
        with open(own_file(name), encoding="utf-8-sig") as f:
            out.append(f.read())
    return "\n;\n".join(out) if names[0].endswith(".js") else "\n".join(out)


# Extensions' scripts and the handlers declared in Python call what these declare.
PUBLIC = ("compat.js", "hints.js", "edit-attention.js", "edit-order.js", "profilerVisualization.js")


def page_script(names):
    """The page's scripts as one, in a scope of their own: a name that an extension
    also uses would otherwise keep the extension's whole script from loading."""
    api = {}
    for name in names:
        if name in PUBLIC:
            found = re.findall(r"^(?:async )?(function|var|let|const) ([A-Za-z_$][\w$]*)", read_all([name]), re.M)
            api.update((n, kind) for kind, n in found)
    # Reading and setting one from outside reaches the page's own, so that an
    # extension can still put something in its place.
    share = ",\n".join(
        f"{n}: {{configurable: true, enumerable: true, " + (
            f"writable: true, value: {n}}}" if kind == "const" else f"get: () => {n}, set: v => {{ {n} = v; }}}}")
        for n, kind in api.items())
    return f"(() => {{\nif (window.F) return;\n{read_all(names)}\nObject.defineProperties(window, {{{share}}});\n}})();"


def stamp():
    """Changes whenever one of the page's files does, so an update is never hidden by a cached copy."""
    return str(max(os.stat(own_file(n)).st_mtime_ns for n in (*BUNDLE, *STYLES, "index.html")) // 1000000)


ASSISTANT = "forge_ai_assistant.js"     # large, so the page loads it when it is opened


def extension_scripts():
    """Name -> path of each extension's browser scripts, for their event handlers to call."""
    from modules import scripts
    out = {}
    for f in scripts.list_scripts("javascript", ".js", include_extensions=True):
        if os.path.abspath(f.basedir) != os.path.abspath(script_path):
            folder = os.path.basename(f.basedir)
            out[f"{folder}/{f.filename}"] = f.path
    for f in scripts.list_files_with_name("style.css"):
        if os.path.dirname(os.path.abspath(f)) != os.path.abspath(script_path):
            out[f"{os.path.basename(os.path.dirname(f))}/style.css"] = f
    own = os.path.join(data_path, "user.css")
    if os.path.exists(own):
        out["user.css"] = own
    return out


def translation():
    """Words of the language chosen in Settings, or nothing."""
    from modules import localization
    code = localization.localization_js(shared.opts.localization)
    return json.loads(code.split("=", 1)[1]) or None


# ---------------------------------------------------------------- extra networks

def strip_networks(graph):
    """Leave out the ready-made card HTML: the page draws cards from /fastui/networks."""
    cards = set()
    for c in graph["components"]:
        if str(c["props"].get("elem_id", "")).endswith("_cards_html"):
            c["props"].pop("value", None)
            cards.add(c["id"])
    graph["handlers"] = [h for h in graph["handlers"] if not h.get("outputs") or not cards.issuperset(h["outputs"])]
    return graph


def network_cards(page_name, refresh=False):
    from modules import ui_extra_networks

    page = next((p for p in ui_extra_networks.extra_pages
                 if p.extra_networks_tabname == page_name), None)
    if page is None:
        raise HTTPException(404, f"no such page: {page_name}")
    if refresh:
        page.refresh()
    page.lister.reset()
    page.metadata = {}
    items = {x["name"]: x for x in page.list_items()}
    page.items = items
    roots = [os.path.abspath(d) for d in page.allowed_directories_for_previews()]
    hidden_models = shared.opts.extra_networks_hidden_models
    out = []
    for item in items.values():
        # a folder whose name starts with a dot is hidden: "When searched", "Always" or "Never" shown
        path = item.get("filename", "")
        inside = next((path[len(r):] for r in roots if path.startswith(r)), "").replace("\\", "/")
        search_only = "/." in inside and hidden_models != "Always"
        if search_only and hidden_models == "Never":
            continue
        if item.get("metadata"):
            page.metadata[item["name"]] = item["metadata"]
        out.append({
            "name": item["name"],
            "file": (item.get("search_terms") or [""])[0],
            "path": item.get("filename", ""),
            "search": " ".join(str(s) for s in item.get("search_terms") or []),
            "description": (item.get("description") or "") if shared.opts.extra_networks_card_show_desc else "",
            "preview": item.get("preview"),
            "prompt": item.get("prompt"),
            "negative": item.get("negative_prompt"),
            "onclick": html.unescape(item.get("onclick") or ""),
            "has_metadata": bool(item.get("metadata")),
            "version": item.get("sd_version_str", ""),
            "search_only": search_only,
            "sort": item.get("sort_keys", {}),
        })
    return {"title": page.title, "negative": page.allow_negative_prompt, "cards": out}


# ---------------------------------------------------------------- presets

_presets_lock = threading.Lock()


def read_presets():
    try:
        with open(presets_file(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}


def write_presets(change):
    with _presets_lock:
        data = read_presets()       # an unreadable file raises here rather than being overwritten
        change(data)
        write_json(presets_file(), data, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- routes

def setup(demo, app: FastAPI, forge=True, base="."):
    """Serve `demo` from `app`. `forge` is True for the main page, "part" for another
    page of the same program, and False for a Space, which stands on its own.
    `base` is the way from this page to the main one."""
    if demo is None:        # --nowebui: no controls were declared, so there is nothing to show
        return
    from modules_forge.fastui.engine import Engine       # after Forge is loaded
    engine = Engine(demo, app, _on_message)
    graph_body = script_body = None
    scripts = extension_scripts() if forge else {}
    kind = {True: "main", False: "space"}.get(forge, "part")
    # this one asks about the main page's own settings
    bundled = BUNDLE if forge is True else tuple(n for n in BUNDLE if n != "flashLoraWarning.js")

    async def ping():
        return {}

    async def signed_in(request: Request):
        try:
            return await engine.user(request)
        except PermissionError as e:
            raise HTTPException(401, str(e)) from None

    def require_header(request: Request):
        # A cross-site page cannot add a custom header without asking the browser
        # for permission first, which it does not get. This keeps other sites
        # from driving the server.
        if "x-fastui" not in request.headers:
            raise HTTPException(403, "missing X-FastUI header")

    async def packed(text, request, media_type="application/json", headers=None):
        """Text, compressed: a tab's contents are ten times smaller that way."""
        data, headers = text.encode("utf-8"), {"Vary": "Accept-Encoding", **(headers or {})}
        if len(data) > 1000 and "gzip" in request.headers.get("accept-encoding", ""):
            data = await asyncio.to_thread(gzip.compress, data, 5) if len(data) > 100000 else gzip.compress(data, 5)
            headers["Content-Encoding"] = "gzip"
        return Response(data, media_type=media_type, headers=headers)

    async def text_file(path, request, media_type):
        info = os.stat(path)
        etag = f'"{info.st_mtime_ns:x}-{info.st_size:x}"'
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag, **NO_CACHE})
        with open(path, encoding="utf-8", errors="replace") as f:
            return await packed(f.read(), request, media_type, {"ETag": etag, **NO_CACHE})

    async def page(request: Request):
        try:
            await engine.user(request)
        except PermissionError:
            return HTMLResponse('<meta charset="utf-8"><p><a href="./">Sign in</a> first, then come back here.</p>', status_code=401)
        with open(os.path.join(WEB, "index.html"), encoding="utf-8") as f:
            text = f.read()
        return await packed(text.replace("%STAMP%", stamp()).replace("%PAGE%", kind).replace("%BASE%", base).replace("%THEME%", shared.cmd_opts.theme or "").replace("/*%STYLE%*/", read_all(STYLES)), request, "text/html", NO_CACHE)

    async def bundle(request: Request):
        nonlocal script_body
        await signed_in(request)
        now = stamp()
        etag = f'"{now}"'
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304)
        if script_body is None or script_body[0] != now:
            script_body = now, gzip.compress(page_script(bundled).encode("utf-8"), 6)
        return Response(script_body[1], media_type="text/javascript",
                        headers={"ETag": etag, "Content-Encoding": "gzip", **NO_CACHE})

    async def asset(name: str, request: Request):
        await signed_in(request)
        # exact names only, so no path can escape
        path = os.path.join(WEB, name) if name in os.listdir(WEB) else SHARED_FILES.get(name)
        if path is None:
            raise HTTPException(404)
        types = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
        kind = types.get(os.path.splitext(name)[1])
        return await text_file(path, request, kind) if kind else FileResponse(path, headers=NO_CACHE, media_type="application/octet-stream")

    async def script(name: str, request: Request):
        await signed_in(request)
        if name not in scripts:
            raise HTTPException(404)
        return await text_file(scripts[name], request,
                            media_type="text/css" if name.endswith(".css") else "text/javascript")

    async def graph(request: Request):
        nonlocal graph_body
        await signed_in(request)
        etag = f'"{engine.version}"'
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304)
        if graph_body is None:
            assistant = next((n for n in scripts if n.endswith("/" + ASSISTANT)), None)
            body = {"version": engine.version, "words": translation() if forge else None, "title": getattr(demo, "title", None), "assistant": assistant,
                    "scripts": [n for n in scripts if n.endswith(".js") and n != assistant],
                    "styles": [n for n in scripts if n.endswith(".css")], **strip_networks(engine.graph())}
            graph_body = gzip.compress(to_json(body).encode("utf-8"), 6)
        return Response(graph_body, media_type="application/json",
                        headers={"ETag": etag, "Content-Encoding": "gzip", **NO_CACHE})

    def start(session, item, request, user):
        """Start one handler, or find it again if this is a retry of a request that got lost."""
        job_id, handler_id = item.get("job"), item.get("handler")
        if not (isinstance(job_id, str) and re.fullmatch(JOB_PREFIX + r"[0-9a-z]{8,40}", job_id)):
            raise HTTPException(400, "bad job id")
        job = jobs.get(job_id)
        if job is not None:
            if job.session != session:
                raise HTTPException(403, "not your job")
            return job
        if not engine.has_handler(session, handler_id):
            raise HTTPException(404, "no such handler")
        for other_id in item.get("cancel") or []:
            other = jobs.get(other_id)
            if other is not None and other.session == session:
                other.stop = True
        job = Job(job_id, session)
        _remember(job)
        task = asyncio.create_task(_execute(
            engine, job, handler_id=handler_id, data=item.get("data") or [], request=request, user=user,
            trigger=item.get("trigger"), event_data=item.get("event_data")))
        _tasks.add(task)
        task.add_done_callback(_tasks.discard)
        return job

    async def run(request: Request, body: dict = Body(...)):
        """Start handlers and wait a while for them. The page names each job, so
        repeating this request after a dropped connection never runs one twice."""
        user = await signed_in(request)
        require_header(request)
        if body.get("version") != engine.version:
            # The server restarted: this page's handler numbers mean nothing here.
            raise HTTPException(409, "the server restarted")
        session = body.get("session")
        if not isinstance(session, str) or not session:
            raise HTTPException(400, "no session")
        started = [start(session, item, request, user) for item in body.get("runs") or []]
        deadline = time.monotonic() + min(WAIT_SECONDS, max(0.0, float(body.get("wait") or WAIT_SECONDS)))
        for job in started:
            await job.wait(0, max(0.0, deadline - time.monotonic()))
        return await packed(to_json([job.payload() for job in started]), request)

    async def job_state(job_id: str, request: Request, since: int = 0, heard: int = 0, wait: float = WAIT_SECONDS):
        await signed_in(request)
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "this job is gone; the server may have restarted")
        await job.wait(since, min(WAIT_SECONDS, max(0.0, wait)), heard)
        return await packed(to_json(job.payload()), request)

    async def job_stop(job_id: str, request: Request):
        await signed_in(request)
        require_header(request)
        job = jobs.get(job_id)
        if job is not None:
            job.stop = True
        return {"ok": job is not None}

    async def questions(request: Request):
        """What runs are waiting to be told, for a page that was opened after they asked."""
        await signed_in(request)
        import gradio.helpers as said
        return [{k: q[k] for k in ("id", "text", "buttons")} for q in list(getattr(said, "questions", {}).values())]

    async def answer(request: Request, body: dict = Body(...)):
        await signed_in(request)
        require_header(request)
        import gradio.helpers as said
        return {"ok": await asyncio.to_thread(said.answer, body.get("id"), body.get("yes"))}

    async def upload(request: Request, files: list[UploadFile]):
        await signed_in(request)
        require_header(request)
        return [await asyncio.to_thread(engine.store_upload, f.filename, f.file) for f in files]

    async def networks(request: Request, page: str, refresh: bool = False):
        await signed_in(request)
        return await packed(json.dumps(await asyncio.to_thread(network_cards, page, refresh), ensure_ascii=False), request)

    async def presets(request: Request):
        await signed_in(request)
        return read_presets()

    async def preset_put(name: str, request: Request, body: dict = Body(...)):
        await signed_in(request)
        require_header(request)
        write_presets(lambda d: d.__setitem__(name, body))
        return {"ok": True}

    async def preset_delete(name: str, request: Request):
        await signed_in(request)
        require_header(request)
        write_presets(lambda d: d.pop(name, None))
        return {"ok": True}

    if engine.whole_site or not forge:
        app.add_api_route("/", page, methods=["GET"], include_in_schema=False)
    for path, fn, method in (
        ("/fast", page, "GET"),
        ("/fastui/ping", ping, "GET"),
        ("/fastui/all.js", bundle, "GET"),
        ("/fastui/web/{name}", asset, "GET"),
        ("/fastui/script/{name:path}", script, "GET"),
        ("/fastui/graph", graph, "GET"),
        ("/fastui/run", run, "POST"),
        ("/fastui/job/{job_id}", job_state, "GET"),
        ("/fastui/job/{job_id}", job_stop, "DELETE"),
        ("/fastui/questions", questions, "GET"),
        ("/fastui/answer", answer, "POST"),
        ("/fastui/upload", upload, "POST"),
        ("/fastui/networks", networks, "GET"),
        ("/fastui/presets", presets, "GET"),
        ("/fastui/presets/{name}", preset_put, "PUT"),
        ("/fastui/presets/{name}", preset_delete, "DELETE"),
    ):
        app.add_api_route(path, fn, methods=[method], include_in_schema=False)
