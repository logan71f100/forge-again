"""--gradio-auth: what a visitor who has not signed in can and cannot reach."""
import asyncio
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for folder in (ROOT, os.path.join(ROOT, "modules_forge", "fastui", "shim")):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from gradio.serve import Login, LoginMiddleware  # noqa: E402


class SignIn(unittest.TestCase):
    def setUp(self):
        self.login = Login([("ann", "a password")])

    def ask(self, path, cookie=""):
        """The status an address answers with; 200 means the visitor got through."""
        sent = []

        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "GET", "path": path, "query_string": b"", "headers": [(b"cookie", cookie.encode())]}
        asyncio.run(LoginMiddleware(app, self.login)(scope, receive, send))
        return sent[0]["status"]

    def cookie(self, user):
        return f"{Login.COOKIE}={user.encode().hex()}:{self.login.token(user)}"

    PRIVATE = ("/", "/fast/run", "/file=outputs/a.png", "/upload", "/internal/progress",
               "/forge-ai/status", "/forge-ai/memory", "/forge-ai/profiles", "/forge-ai/textgen/start")

    def test_a_stranger_is_turned_away(self):
        for path in self.PRIVATE:
            with self.subTest(path):
                self.assertEqual(self.ask(path), 401)

    def test_a_signed_in_visitor_gets_through(self):
        for path in self.PRIVATE:
            with self.subTest(path):
                self.assertEqual(self.ask(path, self.cookie("ann")), 200)

    def test_a_made_up_cookie_is_not_enough(self):
        self.assertEqual(self.ask("/", f"{Login.COOKIE}={b'ann'.hex()}:{'0' * 64}"), 401)
        self.assertEqual(self.ask("/", f"{Login.COOKIE}={b'eve'.hex()}:{'0' * 64}"), 401)

    def test_the_sign_in_page_and_the_api_stay_reachable(self):
        for path in ("/login", "/sdapi/v1/options"):       # the API has --api-auth
            with self.subTest(path):
                self.assertEqual(self.ask(path), 200)


if __name__ == "__main__":
    unittest.main()
