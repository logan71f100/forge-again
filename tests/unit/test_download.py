"""modules.util.load_file_from_url: what happens to a download when the connection does not hold.

A model that is only partly there would fail much later, in whatever loads it,
so an unfinished file must never take the place of a whole one.
"""
import http.server
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import requests  # noqa: F401  here, so that a test does not take it out of sys.modules again
import tqdm  # noqa: F401

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CONTENT = os.urandom(3_000_000)


class Server(http.server.BaseHTTPRequestHandler):
    breaks = 0              # how many answers end after a million bytes
    ranges = True
    asked = []

    def do_HEAD(self):
        if self.path.endswith("missing.pth"):
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Length", str(len(CONTENT)))
        self.end_headers()

    def do_GET(self):
        cls = type(self)
        cls.asked.append(self.headers.get("Range"))
        if self.path.endswith("missing.pth"):
            return self.send_error(404)
        start = int((self.headers.get("Range") or "bytes=0-")[6:-1]) if cls.ranges else 0
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(CONTENT) - start))
        self.end_headers()
        body = CONTENT[start:]
        if cls.breaks:
            cls.breaks -= 1
            body = body[:1_100_000]
        self.wfile.write(body)
        self.close_connection = True

    def log_message(self, *_):
        pass


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.said = []
        self.state = types.SimpleNamespace(textinfo=None, interrupted=False)
        shared = types.ModuleType("modules.shared")
        shared.state = self.state
        gradio = types.ModuleType("gradio")
        gradio.Info = lambda text, note=None: self.said.append((text, note))
        import modules
        sys.modules.pop("modules.util", None)
        patches = [mock.patch.dict(sys.modules, {"modules.shared": shared, "gradio": gradio}),
                   mock.patch.object(modules, "shared", shared, create=True)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        import modules.util as util
        self.util = util
        self.addCleanup(sys.modules.pop, "modules.util", None)
        sleep = mock.patch.object(util.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

        Server.breaks, Server.ranges, Server.asked = 0, True, []
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def get(self, name="model.pth"):
        return self.util.load_file_from_url(f"http://127.0.0.1:{self.server.server_port}/{name}", model_dir=self.folder, progress=False)

    def whole(self, path):
        with open(path, "rb") as f:
            self.assertEqual(f.read(), CONTENT)
        self.assertEqual(os.listdir(self.folder), ["model.pth"])

    def test_file_is_fetched_once(self):
        self.whole(self.get())
        self.whole(self.get())
        self.assertEqual(Server.asked, [None])
        self.assertIn("is downloaded", self.said[-1][0])

    def test_broken_connection_is_taken_up_where_it_broke(self):
        Server.breaks = 2
        self.whole(self.get())
        self.assertEqual(len(Server.asked), 3)
        self.assertTrue(all(Server.asked[1:]))

    def test_server_without_ranges_starts_over(self):
        Server.breaks, Server.ranges = 1, False
        self.whole(self.get())

    def test_failure_is_explained_and_leaves_nothing_behind(self):
        with self.assertRaisesRegex(RuntimeError, "missing.pth.*could not be downloaded"):
            self.get("missing.pth")
        self.assertEqual(os.listdir(self.folder), [])

    def test_full_disk_is_said_before_it_starts(self):
        with mock.patch.object(self.util.shutil, "disk_usage", return_value=types.SimpleNamespace(free=1000)):
            with self.assertRaisesRegex(RuntimeError, "does not have that much room"):
                self.get()
        self.assertEqual(os.listdir(self.folder), [])

    def test_no_headway_ends_it(self):
        Server.breaks, Server.ranges = 1000, False
        with self.assertRaisesRegex(RuntimeError, "could not be downloaded"):
            self.get()
        self.assertLess(len(Server.asked), 10)
        self.assertEqual(os.listdir(self.folder), [])

    def test_interrupt_stops_it(self):
        def interrupt(text, note=None):
            self.state.interrupted = True
        sys.modules["gradio"].Info = interrupt
        with self.assertRaisesRegex(RuntimeError, "was stopped"):
            self.get()
        self.assertEqual(os.listdir(self.folder), [])

    def test_an_interrupt_from_before_does_not(self):
        self.state.interrupted = True
        self.whole(self.get())

    def test_two_at_once_share_one_download(self):
        threads = [threading.Thread(target=self.get) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(Server.asked), 1)

    def test_nothing_is_fetched_without_a_yes(self):
        asked = []

        def ask(text, **how):
            asked.append((text, how["about"]))
            return False
        sys.modules["gradio"].ask = ask
        with self.assertRaises(self.util.NotDownloaded):
            self.get()
        self.assertEqual((Server.asked, os.listdir(self.folder)), ([], []))
        self.assertRegex(asked[0][0], r'"model.pth" \(3\.0 MB, from 127\.0\.0\.1\)')
        self.assertIsNone(self.state.textinfo)

    def test_yes_fetches_it_and_a_file_that_is_there_is_not_asked_about(self):
        asked = []
        sys.modules["gradio"].ask = lambda text, **how: asked.append(text) or True
        self.whole(self.get())
        self.whole(self.get())
        self.assertEqual(len(asked), 1)

    def test_without_a_page_it_is_fetched_as_before(self):
        sys.modules["gradio"].ask = lambda text, **how: None
        self.whole(self.get())

    def test_progress_note_goes_away(self):
        self.get()
        notes = [text for text, note in self.said if note]
        self.assertIn("of 3 MB", notes[0])
        self.assertEqual(notes[-1], "")
        self.assertIsNone(self.state.textinfo)


if __name__ == "__main__":
    unittest.main()
