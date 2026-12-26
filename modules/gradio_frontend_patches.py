"""Launch-time patches to gradio's prebuilt frontend bundle.

gradio ships its UI as minified JS under gradio/templates/frontend/assets.
One hot path in it makes every click on a large app slow, and there is no
Python-side switch for it, so the bundle is patched on disk at launch:

  * `Z(root, id)` -- the component-tree lookup (core bundle). It is a recursive
    depth-first search over the WHOLE tree, and `update_loading_stati_state`
    calls it once per component that has ever carried a loading status, on
    EVERY event dispatch. With 1,800+ components (txt2img + img2img +
    ControlNet units + extensions) that is 100-260 ms of frozen main thread
    for a single checkbox click, growing with every tab the user opens.
    Measured on this install, headless Chromium, real clicks:
        checkbox with img2img mounted: 234 ms -> 0 ms of long-frame time
        tab switch:                    262 ms -> 0 ms
        Extras first open:            1393 ms -> 391 ms
    The patch memoises an id -> node Map per root, rebuilt on a miss and
    reset wherever the tree is restructured (rerender of a gr.render block,
    reload), so a stale node can never be returned.

  * the "Connection Lost" handler (Blocks bundle). When a generation's event
    stream breaks, gradio polls `reconnect()` every 2 s and RELOADS THE PAGE
    as soon as the server answers -- even when it answers "connected", i.e.
    the very same server process that never went away. A stream that broke
    in a background tab (seen: Replacer run, tab hidden, network TypeError
    at 148 s) therefore wiped the inpaint canvas, mask and every unsaved
    field ~30 s later while the run finished fine on the server. Now only
    "changed" (a different app_id: the server really restarted) reloads; on
    "connected" the error toast is cleared and the page carries on -- its
    session is still alive on the server, and connectionWatchdog.js's orphan
    recovery fetches the finished image. If the connection is lost again
    within 60 s of such a recovery (the session itself may be gone), the old
    reload happens after all.

  * the shared event stream's onerror (client bundle). It tells the waiting
    events the connection broke but leaves `stream_status.open` true, so
    every later event assumes a stream is open, never opens one, and waits
    forever -- gradio's page reload was what hid this. Without the fix the
    page above survived but its next Generate wedged. Now a broken stream is
    marked closed and the next event opens a fresh one.

Patches are exact-substring replacements guarded by a marker: applied once,
skipped if already present, skipped (with a console line) if the bundle no
longer contains the expected code -- a gradio upgrade then simply runs
unpatched instead of breaking. Re-applied automatically after a venv
reinstall because the original signature is back.

Browsers cache the asset by URL (the hashed filename does not change) and,
with no Cache-Control from the server, treat it as fresh for a tenth of its
age -- days, for a bundle installed months ago. A plain reload, even a server
restart, then kept running the UNPATCHED copy (seen: the reconnect patch
"did nothing" until Ctrl+F5). NoCachePatchedAssets makes browsers revalidate
exactly the patched files: a 304 when nothing changed, the new code when it did.
"""

import glob
import os

# basenames of bundles carrying a patch, served with Cache-Control: no-cache
PATCHED_ASSETS = set()

MARKER = "/*forge-patched:tree-lookup*/"

# (description, original, replacement, expected occurrences) -- every
# pattern must match exactly that many times or the file is left alone.
TREE_LOOKUP_PATCH = [
    (
        "memoised component-tree lookup",
        "function Z(e,t){if(e.id===t)return e;if(e.children)for(let n of e.children){let e=Z(n,t);if(e)return e}return null}",
        MARKER
        + "var __uCache=new WeakMap();"
        + "function __uIndex(s){const m=new Map();(function w(n){m.set(n.id,n);if(n.children)for(const c of n.children)w(c)})(s);__uCache.set(s,m);return m}"
        + "function Z(s,t){let m=__uCache.get(s);if(!m)m=__uIndex(s);let r=m.get(t);if(r===undefined){m=__uIndex(s);r=m.get(t)}return r||null}",
        1,
    ),
    (
        # gr.render swaps a subtree under the SAME root object
        "cache reset on rerender",
        "a.children=i.children,this.#f(i)}",
        "a.children=i.children,__uCache=new WeakMap(),this.#f(i)}",
        1,
    ),
    (
        # the constructor and reload() fill root.children in place
        "cache reset on reload",
        "this.root.children=this.#t.children.map(",
        "__uCache=new WeakMap(),this.root.children=this.#t.children.map(",
        2,
    ),
]


RECONNECT_MARKER = "/*forge-patched:reconnect*/"

RECONNECT_PATCH = [
    (
        "reload only when the server really restarted",
        'D=setInterval(async()=>{try{let e=await r.app.reconnect();(e===`connected`||e===`changed`)&&(clearInterval(D),D=null,window.location.reload())}catch(e){console.debug(e)}},2e3)',
        'D=setInterval(async()=>{try{let e=await r.app.reconnect();' + RECONNECT_MARKER
        + 'e===`connected`&&Date.now()-(window.__forgeSoftReconnect||0)>6e4'
        + '?(clearInterval(D),D=null,window.__forgeSoftReconnect=Date.now(),R.connection_lost=!1,'
        + 'M(w,T(w).filter(e=>e.title!==`Connection Lost`),!0),'
        + 'console.log("[forge] event stream recovered on the same server -- page kept"))'
        + ':(e===`connected`||e===`changed`)&&(clearInterval(D),D=null,window.location.reload())}catch(e){console.debug(e)}},2e3)',
        1,
    ),
]

STREAM_MARKER = "/*forge-patched:stream-reopen*/"

STREAM_PATCH = [
    (
        "mark a broken event stream closed so the next event reopens it",
        's.onerror=async function(t){console.error(t),await Promise.all(Object.keys(e).map(t=>e[t]({msg:`broken_connection`,message:Ee})))}',
        's.onerror=async function(t){' + STREAM_MARKER + 'console.error(t),r.open=!1,await Promise.all(Object.keys(e).map(t=>e[t]({msg:`broken_connection`,message:Ee})))}',
        1,
    ),
]

# (bundle glob, marker, patches, message once patched)
PATCH_SETS = [
    ("core-*.js", MARKER, TREE_LOOKUP_PATCH, "component-tree lookup memoised"),
    ("index-*.js", STREAM_MARKER, STREAM_PATCH, "a broken event stream is reopened instead of wedging later events"),
    ("Blocks-*.js", RECONNECT_MARKER, RECONNECT_PATCH, "no page reload when a broken stream reconnects to the same server"),
]


def _patch_file(path, patches, marker=MARKER):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    if marker in src:
        return "already"
    for _desc, orig, _new, count in patches:
        if src.count(orig) != count:
            return None   # signature absent or ambiguous: leave the file alone
    for _desc, orig, new, _count in patches:
        src = src.replace(orig, new)
    tmp = path + ".forge-tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(src)
    os.replace(tmp, path)
    return "patched"


def apply():
    try:
        import gradio
        assets = os.path.join(os.path.dirname(gradio.__file__), "templates", "frontend", "assets")
    except Exception as e:
        print(f"[frontend patch] skipped: {e}")
        return
    for pattern, marker, patches, what in PATCH_SETS:
        status = None
        for path in glob.glob(os.path.join(assets, pattern)):
            try:
                r = _patch_file(path, patches, marker)
            except OSError as e:
                print(f"[frontend patch] {os.path.basename(path)}: {e}")
                continue
            if r:
                status = (r, os.path.basename(path))
                PATCHED_ASSETS.add(status[1])
                break
        if status is None:
            print(f"[frontend patch] signature for '{what}' not found in this gradio build; running unpatched")
        elif status[0] == "patched":
            print(f"[frontend patch] {status[1]}: {what}")


class NoCachePatchedAssets:
    """Pure ASGI middleware: `Cache-Control: no-cache` on the patched bundles.

    Pure ASGI rather than BaseHTTPMiddleware, which buffers and can break
    streaming responses -- this one only touches the response-start headers
    of /assets/<patched file> requests and passes everything else through.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "") if scope.get("type") == "http" else ""
        if not (PATCHED_ASSETS and "/assets/" in path and path.rsplit("/", 1)[-1] in PATCHED_ASSETS):
            return await self.app(scope, receive, send)

        async def send_no_cache(message):
            if message.get("type") == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"cache-control"]
                headers.append((b"cache-control", b"no-cache"))
                message = dict(message, headers=headers)
            await send(message)

        return await self.app(scope, receive, send_no_cache)
