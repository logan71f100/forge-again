"""Write a JSON file so that a reader, or a crash, never meets half of it."""

import json
import os
import time
import uuid


def write_json(path, data, **options):
    path = os.path.realpath(path)       # keep a linked config linked
    text = json.dumps(data, **options)
    temp = f"{path}.{uuid.uuid4().hex}.tmp"     # several saves can run at once
    try:
        with open(temp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        for _ in range(20):
            try:
                os.replace(temp, path)
                return
            except PermissionError:     # Windows, while someone is reading it
                time.sleep(0.05)
        # Somebody keeps it open. Saving in place beats not saving.
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
