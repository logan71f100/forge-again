"""Between server.py and the declared UI: which handlers there are, and running one.

    version                     changes whenever the UI is rebuilt
    user(request)               the signed-in user, if there are accounts
    graph()                     components, handlers and layout, as plain data
    has_handler(session, id)
    run(...)                    async generator of {"data", "changed_states", "render"?}
    store_upload(name, stream)  keep an uploaded file and return its reference
"""

import secrets

import gradio as gr
from gradio import calls, files


class Engine:
    UserError = gr.Error
    whole_site = True       # this page is the one at /

    def __init__(self, demo, app, on_message):
        self.demo = demo
        self.on_message = on_message
        self.version = secrets.token_hex(8)
        self.sessions = calls.Sessions(demo)

    async def user(self, request):
        return request.scope.get("forge_user")      # set by LoginMiddleware, which turns others away

    def graph(self):
        return self.demo.default_config.plain(self.demo)

    def has_handler(self, session, handler_id):
        handler = self.sessions[session].fns.get(handler_id)
        return handler is not None and handler.fn is not None

    def run(self, *, session, handler_id, data, trigger, event_data, request, user, run_id, should_stop):
        state = self.sessions[session]
        return calls.run(
            state, state.fns[handler_id], data, trigger=trigger, event_data=event_data,
            request=gr.Request(request=request, username=user, session_hash=session),
            message=lambda *said: self.on_message(run_id, *said), should_stop=should_stop)

    def store_upload(self, name, stream):
        return files.store_upload(name, stream)
