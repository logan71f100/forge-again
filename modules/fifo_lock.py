import threading
import collections


# reference: https://gist.github.com/vitaliyp/6d54dd76ca2c3cdfc1149d33007dc34a
class FIFOLock(object):
    def __init__(self):
        self._lock = threading.Lock()
        self._inner_lock = threading.Lock()
        self._pending_threads = collections.deque()

    def acquire(self, blocking=True, name=None):
        """False when not blocking and taken, or when `leave(name)` was called while waiting."""
        with self._inner_lock:
            lock_acquired = self._lock.acquire(False)
            if lock_acquired:
                return True
            elif not blocking:
                return False

            release_event = threading.Event()
            release_event.name = name
            release_event.left = False
            self._pending_threads.append(release_event)

        release_event.wait()
        if release_event.left:
            return False
        return self._lock.acquire()

    def leave(self, name):
        """Take the one waiting under this name out of the line. False if there is none."""
        with self._inner_lock:
            for event in self._pending_threads:
                if event.name == name:
                    self._pending_threads.remove(event)
                    event.left = True
                    event.set()
                    return True
        return False

    def release(self):
        with self._inner_lock:
            if self._pending_threads:
                release_event = self._pending_threads.popleft()
                release_event.set()

            self._lock.release()

    __enter__ = acquire

    def __exit__(self, t, v, tb):
        self.release()
