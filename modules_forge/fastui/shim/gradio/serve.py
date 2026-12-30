"""Putting a page on the network: its own small web server, sign-in, and files."""

import logging
import asyncio
import hmac
import mimetypes
import os
import secrets
import socket
import threading
import time
import webbrowser
from hashlib import sha256
from urllib.parse import parse_qs, urlsplit

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response

from . import files

# ---------------------------------------------------------------- sign-in

LOGIN_PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Sign in</title><style>
body{font:16px system-ui;display:grid;place-items:center;min-height:90vh;color-scheme:light dark}
form{display:grid;gap:12px;width:min(320px,90vw)}input,button{font:inherit;padding:10px;border-radius:8px;border:1px solid #8888}
p{color:#d33;margin:0}</style>
<form method="post"><b>Sign in</b><input name="username" placeholder="User name" autocomplete="username" autofocus required>
<input name="password" type="password" placeholder="Password" autocomplete="current-password" required>
<button>Sign in</button>%s</form>"""

_secret = secrets.token_bytes(32)       # sign-ins last until the program is closed


class Login:
    """Everything behind these addresses needs a signed-in user: the page, its files and the
    assistant, whose notes, profiles and model only the page asks for. The API keeps its own --api-auth."""
    COOKIE = "forge-login"
    GUARDED = ("/fast", "/gradio_api", "/file=", "/upload", "/internal", "/sd_extra_networks", "/forge-ai")

    def __init__(self, users):
        self.users = dict(users)

    def token(self, user):
        return hmac.new(_secret, f"{user}\0{self.users[user]}".encode(), sha256).hexdigest()

    def user(self, request):
        user, _, token = request.cookies.get(self.COOKIE, "").rpartition(":")
        user = bytes.fromhex(user).decode("utf-8", "replace") if len(user) % 2 == 0 and all(c in "0123456789abcdef" for c in user) else ""
        return user if user in self.users and hmac.compare_digest(token.encode(), self.token(user).encode()) else None

    def guards(self, path):
        return path == "/" or path.startswith(self.GUARDED)

    async def sign_in(self, request):
        form = parse_qs((await request.body())[:10000].decode("utf-8", "replace"))
        user, password = (form.get(k, [""])[0] for k in ("username", "password"))
        expected = self.users.get(user)
        if not hmac.compare_digest(password.encode(), (expected or secrets.token_hex()).encode()):
            await asyncio.sleep(1)      # makes guessing slow
            return HTMLResponse(LOGIN_PAGE % "<p>That user name or password is not right.</p>", status_code=401)
        answer = RedirectResponse((request.scope.get("root_path") or "") + "/", status_code=303)
        answer.set_cookie(self.COOKIE, f"{user.encode().hex()}:{self.token(user)}", httponly=True, samesite="lax",
                          secure=request.url.scheme == "https")
        return answer


class LoginMiddleware:
    def __init__(self, app, login):
        self.app, self.login = app, login

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            root = scope.get("root_path") or ""
            path = scope["path"]
            path = path[len(root):] if root and path.startswith(root + "/") else path
            request = Request(scope) if scope["type"] == "http" else None
            user = self.login.user(request) if request else None
            scope["forge_user"] = user
            if user is None and self.login.guards(path):
                if request is None:
                    return
                wants_page = "text/html" in request.headers.get("accept", "")
                answer = RedirectResponse(root + "/login") if wants_page else Response("Sign in first", 401)
                return await answer(scope, receive, send)
        await self.app(scope, receive, send)


# ---------------------------------------------------------------- files

# Shown by the browser as they are; anything else (a web page, say) is only offered for download.
SHOWN = ("image/", "video/", "audio/", "text/plain", "text/css", "text/javascript", "application/json")


def file_response(path):
    path = path.split("?", 1)[0]
    if not files.readable(path) or not os.path.isfile(path):
        raise HTTPException(404, "There is no such file, or it is not one this page may show.")
    kind = mimetypes.guess_type(path)[0] or "application/octet-stream"
    headers = {"Cache-Control": "private, no-cache", "X-Content-Type-Options": "nosniff"}
    if kind == "image/svg+xml":
        headers["Content-Security-Policy"] = "sandbox; default-src 'none'; style-src 'unsafe-inline'"
    return FileResponse(path, media_type=kind, headers=headers,
                        content_disposition_type="inline" if kind.startswith(SHOWN) else "attachment",
                        filename=os.path.basename(path))


def same_site(request):
    """Browsers say which site a request comes from; other sites may not send us anything."""
    origin = request.headers.get("origin")
    return not origin or urlsplit(origin).netloc == request.headers.get("host")


def add_files(app):
    async def get_file(path: str):
        return file_response(path)

    async def store(request: Request):
        if not same_site(request):
            raise HTTPException(403)
        async with request.form() as form:
            return [(await asyncio.to_thread(files.store_upload, f.filename, f.file))["path"] for f in form.getlist("files")]

    for prefix in ("/gradio_api", ""):
        app.add_api_route(prefix + "/file={path:path}", get_file, methods=["GET", "HEAD"], include_in_schema=False)
        app.add_api_route(prefix + "/upload", store, methods=["POST"], include_in_schema=False)


# ---------------------------------------------------------------- the web server

def open_port(host, port):
    """A listening socket on `port`, or on the first free one from 7860."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    for candidate in [port] if port else range(7860, 7960):
        sock = socket.socket(family, socket.SOCK_STREAM)
        if os.name == "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)   # never share a port with another program
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, candidate))
            return sock
        except OSError:
            sock.close()
    raise OSError(f"Port {port} is already in use. Close the program that uses it, or start with another --port."
                  if port else "No free port between 7860 and 7959.")


def _not_a_closed_page(record):
    """Windows reports a browser that closes its connection as an error, traceback and all."""
    return not (record.exc_info and isinstance(record.exc_info[1], (ConnectionResetError, ConnectionAbortedError)))


logging.getLogger("asyncio").addFilter(_not_a_closed_page)


class Server:
    def __init__(self, app, host, port, **ssl):
        self.socket = open_port(host, port)
        self.port = self.socket.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(
            app, log_level="warning", timeout_graceful_shutdown=2,
            # The page asks something about once a second during a run. Keeping
            # its connections open saves making a new one for each question.
            timeout_keep_alive=75, **ssl))
        self.failure = None
        self.thread = threading.Thread(target=self._serve, name="web-server", daemon=True)
        self.thread.start()
        while not self.server.started:
            if not self.thread.is_alive():
                raise RuntimeError("The web server could not start.") from self.failure
            time.sleep(0.01)

    def _serve(self):
        try:
            self.server.run(sockets=[self.socket])
        except BaseException as e:
            self.failure = e

    def close(self):
        self.server.should_exit = True
        self.thread.join(6)
        self.socket.close()


def launch(demo, server_name=None, server_port=None, auth=None, inbrowser=False, prevent_thread_lock=False, allowed_paths=(),
           program_paths=(), app_kwargs=None, root_path="", ssl_keyfile=None, ssl_certfile=None, ssl_keyfile_password=None, share=False,
           quiet=False, forge=False, **_other):
    """Returns (app, address, None), as gradio's launch did."""
    from modules_forge.fastui.server import setup
    if share:
        print("--share went through gradio's own servers and is not available any more. "
              "To reach this page from elsewhere, use --listen together with a VPN or a reverse proxy.")
    app = FastAPI(**{"docs_url": None, "redoc_url": None, "root_path": root_path or "", **(app_kwargs or {})})
    if auth:
        login = Login([auth] if isinstance(auth, tuple) else auth)
        from starlette.middleware import Middleware
        app.user_middleware.append(Middleware(LoginMiddleware, login=login))

        async def login_page():
            return HTMLResponse(LOGIN_PAGE % "")

        async def sign_in(request: Request):
            return await login.sign_in(request)

        app.add_api_route("/login", login_page, methods=["GET"], include_in_schema=False)
        app.add_api_route("/login", sign_in, methods=["POST"], include_in_schema=False)
    files.extra_folders.extend(os.path.abspath(p) for p in allowed_paths if p)
    files.program_folders.extend(os.path.abspath(p) for p in program_paths if p)
    add_files(app)
    if not forge:               # webui.py adds the page itself, once the extensions have started
        setup(demo, app, forge=False)
    host = server_name or "127.0.0.1"
    demo.server = Server(app, host, server_port, ssl_keyfile=ssl_keyfile, ssl_certfile=ssl_certfile,
                         ssl_keyfile_password=ssl_keyfile_password)
    shown = "localhost" if host in ("0.0.0.0", "::") else f"[{host}]" if ":" in host else host
    address = f"{'https' if ssl_certfile else 'http'}://{shown}:{demo.server.port}{root_path or ''}/"
    if not quiet:
        print(f"Running on {address}")
    if inbrowser:
        webbrowser.open(address)
    if not prevent_thread_lock:
        demo.server.thread.join()
    return app, address, None


def mount(app, demo, path):
    """Another page of the same server, at `path`."""
    from modules_forge.fastui.server import setup
    path = "/" + path.strip("/")
    part = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    add_files(part)
    setup(demo, part, forge="part", base="/".join([".."] * path.count("/")))

    async def add_slash(request: Request):
        return RedirectResponse((request.scope.get("root_path") or "") + path + "/")

    app.add_api_route(path, add_slash, methods=["GET"], include_in_schema=False)
    app.mount(path, part)
    return app
