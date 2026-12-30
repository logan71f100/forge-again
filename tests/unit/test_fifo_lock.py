"""Whoever waits for the GPU gets it in order, and can step out of the line."""
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from modules.fifo_lock import FIFOLock  # noqa: E402


class FifoLock(unittest.TestCase):
    def line(self, lock, names):
        """Threads that wait under these names, in this order; what they got ends up in `got`."""
        got = []

        def wait(name):
            if lock.acquire(name=name):
                got.append(name)
                lock.release()
            else:
                got.append("-" + name)

        threads = [threading.Thread(target=wait, args=(n,), daemon=True) for n in names]
        for i, t in enumerate(threads):
            t.start()
            while len(lock._pending_threads) <= i:
                time.sleep(0.001)
        return got, threads

    def test_leaving_the_line(self):
        lock = FIFOLock()
        lock.acquire()
        got, threads = self.line(lock, ["a", "b", "c"])
        self.assertTrue(lock.leave("b"))
        threads[1].join(5)
        self.assertEqual(got, ["-b"], "the one who left must not wait for its turn")
        lock.release()
        for t in threads:
            t.join(5)
        self.assertEqual(sorted(got), ["-b", "a", "c"])
        self.assertTrue(lock.acquire(blocking=False), "somebody still has the lock")

    def test_nobody_by_that_name(self):
        lock = FIFOLock()
        self.assertFalse(lock.leave("x"))
        with lock:
            self.assertFalse(lock.leave("x"))
        self.assertTrue(lock.acquire(blocking=False))


if __name__ == "__main__":
    unittest.main()
