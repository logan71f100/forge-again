import os
import re
import shutil
import threading
import time

from modules import shared
from modules.paths_internal import script_path, cwd


def natural_sort_key(s, regex=re.compile('([0-9]+)')):
    return [int(text) if text.isdigit() else text.lower() for text in regex.split(s)]


def listfiles(dirname):
    filenames = [os.path.join(dirname, x) for x in sorted(os.listdir(dirname), key=natural_sort_key) if not x.startswith(".")]
    return [file for file in filenames if os.path.isfile(file)]


def html_path(filename):
    return os.path.join(script_path, "html", filename)


def html(filename):
    path = html_path(filename)

    try:
        with open(path, encoding="utf8") as file:
            return file.read()
    except OSError:
        return ""


def walk_files(path, allowed_extensions=None):
    if not os.path.exists(path):
        return

    if allowed_extensions is not None:
        allowed_extensions = set(allowed_extensions)

    items = list(os.walk(path, followlinks=True))
    items = sorted(items, key=lambda x: natural_sort_key(x[0]))

    for root, _, files in items:
        for filename in sorted(files, key=natural_sort_key):
            if allowed_extensions is not None:
                _, ext = os.path.splitext(filename)
                if ext.lower() not in allowed_extensions:
                    continue

            if not shared.opts.list_hidden_files and ("/." in root or "\\." in root):
                continue

            yield os.path.join(root, filename)


def ldm_print(*args, **kwargs):
    if shared.opts.hide_ldm_prints:
        return

    print(*args, **kwargs)


def truncate_path(target_path, base_path=cwd):
    abs_target, abs_base = os.path.abspath(target_path), os.path.abspath(base_path)
    try:
        if os.path.commonpath([abs_target, abs_base]) == abs_base:
            return os.path.relpath(abs_target, abs_base)
    except ValueError:
        pass
    return abs_target


class MassFileListerCachedDir:
    """A class that caches file metadata for a specific directory."""

    def __init__(self, dirname):
        self.files = None
        self.files_cased = None
        self.dirname = dirname

        stats = ((x.name, x.stat(follow_symlinks=False)) for x in os.scandir(self.dirname))
        files = [(n, s.st_mtime, s.st_ctime) for n, s in stats]
        self.files = {x[0].lower(): x for x in files}
        self.files_cased = {x[0]: x for x in files}

    def update_entry(self, filename):
        """Add a file to the cache"""
        file_path = os.path.join(self.dirname, filename)
        try:
            stat = os.stat(file_path)
            entry = (filename, stat.st_mtime, stat.st_ctime)
            self.files[filename.lower()] = entry
            self.files_cased[filename] = entry
        except FileNotFoundError as e:
            print(f'MassFileListerCachedDir.add_entry: "{file_path}" {e}')


class MassFileLister:
    """A class that provides a way to check for the existence and mtime/ctile of files without doing more than one stat call per file."""

    def __init__(self):
        self.cached_dirs = {}

    def find(self, path):
        """
        Find the metadata for a file at the given path.

        Returns:
            tuple or None: A tuple of (name, mtime, ctime) if the file exists, or None if it does not.
        """

        dirname, filename = os.path.split(path)

        cached_dir = self.cached_dirs.get(dirname)
        if cached_dir is None:
            cached_dir = MassFileListerCachedDir(dirname)
            self.cached_dirs[dirname] = cached_dir

        stats = cached_dir.files_cased.get(filename)
        if stats is not None:
            return stats

        stats = cached_dir.files.get(filename.lower())
        if stats is None:
            return None

        try:
            os_stats = os.stat(path, follow_symlinks=False)
            return filename, os_stats.st_mtime, os_stats.st_ctime
        except Exception:
            return None

    def exists(self, path):
        """Check if a file exists at the given path."""

        return self.find(path) is not None

    def mctime(self, path):
        """
        Get the modification and creation times for a file at the given path.

        Returns:
            tuple: A tuple of (mtime, ctime) if the file exists, or (0, 0) if it does not.
        """

        stats = self.find(path)
        return (0, 0) if stats is None else stats[1:3]

    def reset(self):
        """Clear the cache of all directories."""
        self.cached_dirs.clear()

    def update_file_entry(self, path):
        """Update the cache for a specific directory."""
        dirname, filename = os.path.split(path)
        if cached_dir := self.cached_dirs.get(dirname):
            cached_dir.update_entry(filename)

def topological_sort(dependencies):
    """Accepts a dictionary mapping name to its dependencies, returns a list of names ordered according to dependencies.
    Ignores errors relating to missing dependencies or circular dependencies
    """

    visited = {}
    result = []

    def inner(name):
        visited[name] = True

        for dep in dependencies.get(name, []):
            if dep in dependencies and dep not in visited:
                inner(dep)

        result.append(name)

    for depname in dependencies:
        if depname not in visited:
            inner(depname)

    return result


def open_folder(path):
    """Open a folder in the file manager of the respect OS."""
    # import at function level to avoid potential issues
    import gradio as gr
    import platform
    import sys
    import subprocess

    if not os.path.exists(path):
        msg = f'Folder "{path}" does not exist. after you save an image, the folder will be created.'
        print(msg)
        gr.Info(msg)
        return
    elif not os.path.isdir(path):
        msg = f"""
WARNING
An open_folder request was made with an path that is not a folder.
This could be an error or a malicious attempt to run code on your computer.
Requested path was: {path}
"""
        print(msg, file=sys.stderr)
        gr.Warning(msg)
        return

    path = os.path.normpath(path)
    if platform.system() == "Windows":
        os.startfile(path)
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", path])
    elif "microsoft-standard-WSL2" in platform.uname().release:
        subprocess.Popen(["explorer.exe", subprocess.check_output(["wslpath", "-w", path])])
    else:
        subprocess.Popen(["xdg-open", path])


downloads = {}                  # path -> lock: two that need the same file at once share one download
downloads_lock = threading.Lock()


class NotDownloaded(RuntimeError):
    """The person at the page did not want the file."""


def may_download(what, size, source, about=None, why="This needs a file that is not installed:"):
    """Ask in the page before something is downloaded. True, or None when there is
    no page to ask (the API, the command line); raises NotDownloaded for a no."""
    import gradio as gr

    ask, state = getattr(gr, "ask", None), shared.state
    if ask is None:
        return None
    was_stopped, before = state.interrupted, state.textinfo
    size = f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{max(size / 1e6, 0.1):.{0 if size >= 1e7 else 1}f} MB" if size else "size unknown"
    state.textinfo = "Waiting for your answer: download or not"
    try:
        answer = ask(f'{why} "{what}" ({size}, from {source}). Download it now? It is needed once.',
                     yes="Download", no="Not now", about=about, stop=lambda: state.interrupted and not was_stopped)
    finally:
        state.textinfo = before
    if answer is False:
        raise NotDownloaded(f'"{what}" was not downloaded, so this did not run.')
    return answer


def load_file_from_url(
    url: str,
    *,
    model_dir: str,
    progress: bool = True,
    file_name: str | None = None,
    hash_prefix: str | None = None,
    re_download: bool = False,
    ask: bool = True,
    about: str | None = None,
    why: str = "This needs a file that is not installed:",
) -> str:
    """Download a file from `url` into `model_dir`, using the file present if possible.
    Returns the path to the downloaded file. The page that asked for it shows how far it is.

    file_name: if specified, it will be used as the filename, otherwise the filename will be extracted from the url.
        file is downloaded to {file_name}.tmp then moved to the final location after download is complete.
    hash_prefix: sha256 hex string, if provided, the hash of the downloaded file will be checked against this prefix.
        if the hash does not match, the temporary file is deleted and a ValueError is raised.
    re_download: forcibly re-download the file even if it already exists.
    ask: whether the person at the page is asked first; about, why: see may_download.
    """
    from urllib.parse import urlparse

    if not file_name:
        parts = urlparse(url)
        file_name = os.path.basename(parts.path)

    cached_file = os.path.abspath(os.path.join(model_dir, file_name))
    with downloads_lock:
        lock = downloads.setdefault(cached_file, threading.Lock())

    with lock:
        if re_download or not os.path.exists(cached_file):
            if ask:
                may_download(file_name, download_size(url, file_name), urlparse(url).hostname, about=about or cached_file, why=why)
            os.makedirs(model_dir, exist_ok=True)
            temp_file = os.path.join(model_dir, f"{file_name}.tmp")
            print(f'\nDownloading: "{url}" to {cached_file}')
            try:
                download(url, temp_file, file_name, progress)
                if hash_prefix and not compare_sha256(temp_file, hash_prefix):
                    print(f"Hash mismatch for {temp_file}. Deleting the temporary file.")
                    raise ValueError(f"File hash does not match the expected hash prefix {hash_prefix}!")
                os.replace(temp_file, cached_file)
            finally:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
    return cached_file


def cannot_download(name, url, error):
    return RuntimeError(f'"{name}" is not installed, and could not be downloaded: {type(error).__name__}. Address: {url}')


def download_size(url, name):
    import requests

    try:
        with requests.head(url, timeout=30, allow_redirects=True, headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            return int(response.headers.get("content-length", 0))
    except requests.RequestException as e:
        raise cannot_download(name, url, e) from e


def download(url, path, name, progress=True):
    """Fetch `url` into `path`. A connection that breaks is taken up again where it broke."""
    import gradio as gr         # shown in the page that asked for it; without a page it goes to the console
    import requests
    from tqdm import tqdm

    note, state = f"download {name}", shared.state
    before, was_stopped = state.textinfo, state.interrupted
    done = total = furthest = failures = 0
    told = 0.0
    try:
        with open(path, "wb") as file, tqdm(unit="B", unit_scale=True, desc=name, disable=not progress) as bar:
            while True:
                try:
                    headers = {"Accept-Encoding": "identity", **({"Range": f"bytes={done}-"} if done else {})}
                    with requests.get(url, stream=True, timeout=30, headers=headers) as response:
                        response.raise_for_status()
                        if done and response.status_code != 206:        # it can only be had from the start
                            done = 0
                            file.seek(0)
                            file.truncate()
                        total = done + int(response.headers.get("content-length", 0))
                        if shutil.disk_usage(os.path.dirname(path)).free < total - done:
                            raise RuntimeError(f'"{name}" needs {total / 1e9:.1f} GB, and the disk does not have that much room left.')
                        bar.total = total
                        for chunk in response.iter_content(chunk_size=1 << 20):
                            file.write(chunk)
                            done += len(chunk)
                            if done > furthest:         # it gets on, so it may break as often as it likes
                                furthest, failures = done, 0
                            bar.n = done
                            bar.update(0)
                            if state.interrupted and not was_stopped:
                                raise RuntimeError(f'The download of "{name}" was stopped.')
                            if time.monotonic() - told > 0.7:
                                told = time.monotonic()
                                far = f"{done / 1e6:.0f} of {total / 1e6:.0f} MB" if total else f"{done / 1e6:.0f} MB"
                                gr.Info(f'Downloading "{name}": {far}. This is needed once.', note=note)
                                state.textinfo = f"Downloading {name}: {far}"
                    if done < total:
                        raise requests.ConnectionError("the file ended early")
                    break
                except requests.RequestException as e:
                    failures += 1
                    if not done or failures > 4:
                        raise cannot_download(name, url, e) from e
                    print(f"The connection broke at {done / 1e6:.0f} MB, trying again: {e}")
                    time.sleep(failures)
    finally:
        gr.Info("", note=note)
        state.textinfo = before
    gr.Info(f'"{name}" is downloaded.')


def ask_first_download(what, size, present):
    """Before a library fetches files from Hugging Face with a downloader of its own."""
    import gradio as gr

    if not present:
        may_download(what, size, "huggingface.co", why="This needs the files for")
        gr.Info(f"Downloading the files for {what}. That can take a while.")


def compare_sha256(file_path: str, hash_prefix: str) -> bool:
    """Check if the SHA256 hash of the file matches the given prefix."""
    import hashlib
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(blksize), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest().startswith(hash_prefix.strip().lower())
