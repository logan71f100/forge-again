"""Forge AI Assistant — local LLM copilot for dialing in inpainting.

Adds API endpoints under /forge-ai/* that:
  - start/stop a patched llama-server directly (freeing Forge VRAM first)
  - hibernate/wake the LLM's VRAM around Forge generations (/sleep, /wake —
    weights + KV cache move to pinned host RAM in ~1.7s, restore in ~1.5s,
    with the encoded conversation incl. image embeddings fully preserved)
  - proxy chat requests to llama-server's OpenAI-compatible API
  - report status (server health, VRAM)

The server binary is a llama.cpp llama-server; the VRAM hibernate feature
expects a build patched with /sleep and /wake endpoints (optional — without
it the assistant still works but shares VRAM with generations). Binary and
GGUF model paths are configured under Settings > AI Assistant.

The chat UI itself is injected by javascript/forge_ai_assistant.js.
"""

import os
import re
import sys
import glob
import json
import time
import base64
import shlex
import ctypes
import signal
import threading
import subprocess
from ctypes import wintypes

import gradio as gr
import requests
from fastapi import Body

import modules.scripts as scripts_mod
from modules import script_callbacks, shared

# Self-contained defaults so the assistant works out of the box in a fresh copy:
#   - the patched llama-server binary is bundled at <project>/forge-llm/
#   - the vision GGUF model auto-downloads to <models>/llm/ on first launch (see the start scripts)
# Both are overridable in Settings > AI Assistant. <project> is this repo's root
# (…/extensions/forge-ai-assistant/scripts/this_file → up 4).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_LLAMA_EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


def _default_server_bin():
    """Locate the llama-server binary.

    Windows ships a prebuilt one at forge-llm/. On Linux/macOS start.sh compiles
    it per backend into forge-llm/<backend>/, so look there too -- otherwise the
    freshly built server is invisible and the assistant reports "binary not
    found" pointing at the bare forge-llm/ path. Ordered by preference: a
    discrete-GPU backend beats the CPU-ish fallbacks.
    """
    root = os.path.join(_PROJECT_ROOT, "forge-llm")
    for sub in ("", "cuda", "rocm", "vulkan", "metal"):
        cand = os.path.join(root, sub, _LLAMA_EXE) if sub else os.path.join(root, _LLAMA_EXE)
        if os.path.isfile(cand):
            return cand
    return os.path.join(root, _LLAMA_EXE)   # nothing built yet: report the canonical path


DEFAULT_SERVER_BIN = _default_server_bin()
# follow FORGE_MODELS_DIR (set by the launchers) so the LLM lives beside the SD models
DEFAULT_MODELS_DIR = os.path.join(os.environ.get("FORGE_MODELS_DIR", os.path.join(_PROJECT_ROOT, "models")), "llm")
DEFAULT_API_URL = "http://127.0.0.1:5000"
DEFAULT_MODEL = "Qwen3.8-9B-Distill/Qwen3.8-9B-Q5_K_M.gguf"
CLAUDE_MODEL = "claude-sonnet-5-6"
OLD_CLAUDE_MODEL = "claude-sonnet-4-6"      # the default until it was replaced: a saved copy of it was nobody's choice

_proc = {"popen": None}
_auto = {"stopped_for_gen": False, "restoring": False}
_restore_lock = threading.Lock()
_start_lock = threading.Lock()   # serializes ALL launch paths (button, auto-start, restore thread)


# ---------------------------------------------------------------- settings

def on_ui_settings():
    section = ("forge_ai", "AI Assistant")
    shared.opts.add_option(
        "forge_ai_task_guidance",
        shared.OptionInfo(
            "Typical task: replacing an object or garment in a photo (e.g. swapping a shirt's "
            "color, removing sunglasses, changing a hairstyle). Detection prompt names what "
            "EXISTS in the source photo (\"sunglasses\", \"red shirt\"); the positive prompt "
            "describes what should appear instead; the negative prompt lists what must not "
            "come back. For full object replacement use high denoising (0.85-1.0); for "
            "restyling the same object use 0.4-0.6.",
            "Task guidance injected into the assistant's system prompt — describe YOUR typical "
            "workflow, with worked example prompts. The assistant follows this when deciding "
            "what to write into the prompt fields.",
            gr.Textbox,
            {"lines": 8},
            section=section,
        ),
    )
    shared.opts.add_option(
        "forge_ai_checkpoint_notes",
        shared.OptionInfo(
            "",
            "Your own per-checkpoint tuning notes, as a JSON array: "
            "[{\"match\": \"modelfilename\", \"notes\": \"sampler/steps/CFG/prompt style...\"}]. "
            "\"match\" is matched case-insensitively as a substring of the loaded checkpoint's "
            "filename; the notes are injected into the assistant's system prompt so it tunes for "
            "that model. Merged with the built-in notes for common public models — yours take "
            "priority on a conflict. Leave blank to use only the built-ins.",
            gr.Textbox,
            {"lines": 8},
            section=section,
        ),
    )
    shared.opts.add_option(
        "forge_ai_server_bin",
        shared.OptionInfo(DEFAULT_SERVER_BIN, "llama-server binary (patched build with /sleep + /wake)", section=section),
    )
    shared.opts.add_option(
        "forge_ai_models_dir",
        shared.OptionInfo(DEFAULT_MODELS_DIR, "GGUF models folder", section=section),
    )
    shared.opts.add_option(
        "forge_ai_api_url",
        shared.OptionInfo(DEFAULT_API_URL, "llama-server API base URL", section=section),
    )
    shared.opts.add_option(
        "forge_ai_model",
        shared.OptionInfo(
            DEFAULT_MODEL,
            "Default GGUF model to load (path relative to models dir; blank = pick in chat panel)",
            section=section,
        ),
    )
    shared.opts.add_option(
        "forge_ai_extra_args",
        shared.OptionInfo(
            # --parallel 2: exactly one slot for the conversation + one for the
            # judge; 4 idle slots sharing the unified KV caused eviction fights
            # (symptom: prompt processing looping with progress > 1.0)
            '--ctx-size 65536 --cache-type-k q8_0 --cache-type-v q8_0 --threads 8 '
            '--flash-attn on --image-min-tokens 1024 --parallel 2',
            "Extra llama-server launch args (--model/--mmproj/--host/--port are added automatically)",
            section=section,
        ),
    )
    shared.opts.add_option(
        "forge_ai_auto_start",
        shared.OptionInfo(True, "Start the LLM together with Forge (it always shuts down with Forge)", section=section),
    )
    shared.opts.add_option(
        "forge_ai_auto_unload",
        shared.OptionInfo(True, "Unload Forge model weights before starting the LLM", section=section),
    )
    shared.opts.add_option(
        "forge_ai_auto_restore",
        shared.OptionInfo(True, "Auto-restart the LLM after a generation that stopped it to free VRAM", section=section),
    )
    shared.opts.add_option(
        "forge_ai_max_tokens",
        shared.OptionInfo(16000, "Max tokens per assistant reply (a model that thinks first needs room for that)", section=section),
    )
    shared.opts.add_option(
        "forge_ai_temperature",
        shared.OptionInfo(0.7, "LLM temperature", gr.Slider, {"minimum": 0.0, "maximum": 2.0, "step": 0.05}, section=section),
    )
    shared.opts.add_option(
        "forge_ai_thinking",
        shared.OptionInfo(True, "Let the local model think before it answers (slower, better with several steps)", section=section),
    )
    shared.opts.add_option(
        "forge_ai_caption",
        shared.OptionInfo(False, "Caption pictures (the Interrogate button) with the assistant's model, not BLIP: fuller captions, "
                                 "but slower, because the image model moves off the card while it looks", section=section),
    )
    shared.opts.add_option(
        "forge_ai_provider",
        shared.OptionInfo("local", "AI provider: 'local' (llama-server on this computer), 'claude' (Anthropic API) or 'claude_code'", section=section),
    )
    shared.opts.add_option(
        "forge_ai_claude_model",
        shared.OptionInfo(CLAUDE_MODEL, "Claude model id (when provider=claude)", section=section),
    )


def _opt(name, default):
    val = getattr(shared.opts, name, None)
    if val is None or (isinstance(val, str) and val.strip() == ""):
        return default
    return val


# ------------------------------------------------------------- providers

def _provider():
    return str(_opt("forge_ai_provider", "local")).strip().lower()


def _anthropic_key():
    """Read the Anthropic key from env or a key file — never from Forge config
    (which is world-readable). The user supplies their own key."""
    k = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if k:
        return k
    keyfile = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "anthropic_key.txt")
    try:
        with open(keyfile, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def _claude_model():
    model = str(_opt("forge_ai_claude_model", CLAUDE_MODEL)).strip()
    return CLAUDE_MODEL if model == OLD_CLAUDE_MODEL else model


def _call_args(call):
    """The arguments of a tool call as a dict (they travel as JSON text)."""
    args = (call.get("function") or {}).get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except ValueError:
            args = {}
    return args if isinstance(args, dict) else {}


def _to_anthropic(messages):
    """OpenAI-style messages (what the page keeps) as Claude's: the system prompt
    apart, pictures as image blocks, tool calls and their results as blocks, and
    one message per speaker in a row."""
    system, out = [], []

    def add(role, blocks):
        if not blocks or (not out and role == "assistant"):
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"] += blocks
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role == "system":
            system.append(_content_text_full(content))
            continue
        if role == "tool":
            add("user", [{"type": "tool_result", "tool_use_id": m.get("tool_call_id"), "content": _content_text_full(content) or "(done)",
                          **({"is_error": True} if m.get("is_error") else {})}])
            continue
        blocks = []
        for part in [{"type": "text", "text": content}] if isinstance(content, str) else content or []:
            if part.get("type") == "text" and str(part.get("text") or "").strip():
                blocks.append({"type": "text", "text": part["text"]})
            elif part.get("type") == "image_url":
                head, _, data = str((part.get("image_url") or {}).get("url", "")).partition(",")
                if head.startswith("data:") and data:
                    blocks.append({"type": "image", "source": {"type": "base64", "media_type": head[5:].split(";")[0] or "image/jpeg", "data": data}})
        for call in m.get("tool_calls") or []:
            blocks.append({"type": "tool_use", "id": call.get("id"), "name": call["function"]["name"], "input": _call_args(call)})
        add("assistant" if role == "assistant" else "user", blocks)
    return "\n".join(system).strip(), out


def _without_tool_calls(messages, tools):
    """The same conversation for an operator who only reads and writes text."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "tool":
            m = {"role": "tool result", "content": _content_text_full(m.get("content"))}
        for call in m.pop("tool_calls", None) or []:
            line = json.dumps({"tool": call["function"]["name"], **_call_args(call)}, ensure_ascii=False)
            m["content"] = (_content_text_full(m.get("content")) + "\n```json\n" + line + "\n```").strip()
        out.append(m)
    if tools:
        lines = [f"- {t['function']['name']} {json.dumps(list(t['function']['parameters']['properties']))}: {t['function']['description']}" for t in tools]
        out.append({"role": "system", "content": 'Use a tool by writing a fenced json block with one object, for example {"tool":"set","label":"Sampling steps","value":"28"}.\nTools:\n' + "\n".join(lines)})
    return out


def _content_text_full(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


BRIDGE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bridge")


def _takeover_active():
    return os.path.exists(os.path.join(BRIDGE_DIR, "takeover_active"))


def _bridge_chat(messages, max_tokens, tools=None):
    """Route a chat turn to a live Claude Code session via files. The extension
    writes the flattened conversation + image files, then waits for the Claude
    Code operator to write response.json. Lets a human-driven Claude Code agent
    'take over' the assistant with no API key."""
    messages = _without_tool_calls(messages, tools)
    os.makedirs(BRIDGE_DIR, exist_ok=True)
    if not _takeover_active():
        return {"error": "Claude Code takeover is not active. In your Claude Code session, tell it to take over the Forge session (it starts the bridge loop)."}

    for f in glob.glob(os.path.join(BRIDGE_DIR, "img*.jpg")):
        try:
            os.remove(f)
        except Exception:
            pass

    rid = str(int(time.time() * 1000))
    img_idx = 0
    lines = []
    for m in messages:
        role = str(m.get("role", "user")).upper()
        content = m.get("content")
        if isinstance(content, str):
            lines.append(f"{role}: {content}")
        elif isinstance(content, list):
            parts = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif p.get("type") == "image_url":
                    url = (p.get("image_url") or {}).get("url", "")
                    if url.startswith("data:") and "," in url:
                        try:
                            with open(os.path.join(BRIDGE_DIR, f"img{img_idx}.jpg"), "wb") as fh:
                                fh.write(base64.b64decode(url.split(",", 1)[1]))
                            parts.append(f"[IMAGE {img_idx} — file img{img_idx}.jpg]")
                            img_idx += 1
                        except Exception:
                            pass
            lines.append(f"{role}: " + "\n".join(parts))

    full_prompt = "\n\n".join(lines)
    req = {"id": rid, "ts": time.strftime("%H:%M:%S"), "n_images": img_idx, "prompt": full_prompt}
    resp_path = os.path.join(BRIDGE_DIR, "response.json")
    try:
        os.remove(resp_path)
    except Exception:
        pass
    with open(os.path.join(BRIDGE_DIR, "request.json"), "w", encoding="utf-8") as f:
        json.dump(req, f, ensure_ascii=False, indent=1)
    # also write the operator-friendly plain-text view: the request id header,
    # then the conversation. Lets the Claude Code operator just Read one file.
    with open(os.path.join(BRIDGE_DIR, "request.txt"), "w", encoding="utf-8") as f:
        f.write(f"REQUEST id={rid}  images={img_idx}  ts={req['ts']}\n")
        f.write("To respond: write response.json = {\"id\":\"" + rid + "\",\"reply\":\"...tool blocks...\"}\n")
        f.write("=" * 70 + "\n")
        f.write(full_prompt)

    deadline = time.time() + 1800
    while time.time() < deadline:
        if os.path.exists(resp_path):
            try:
                with open(resp_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if str(data.get("id")) == rid:
                    os.remove(resp_path)
                    reply = data.get("reply", "")
                    _log_chat(messages, reply)
                    return {"reply": reply, "finish_reason": "stop"}
            except Exception:
                pass
        if not _takeover_active():
            return {"error": "Claude Code takeover ended before responding."}
        time.sleep(0.5)
    return {"error": "Claude Code operator did not respond in 30 min."}


def _claude_chat(messages, max_tokens, tools=None):
    key = _anthropic_key()
    if not key:
        return {"error": "no Anthropic API key. Set ANTHROPIC_API_KEY in the environment, or put your key in extensions/forge-ai-assistant/anthropic_key.txt, then switch provider to claude.", "final": True}
    system, conv = _to_anthropic(messages)
    model = _claude_model()
    body = {
        "model": model,
        "max_tokens": int(max_tokens),
        "system": system,
        "messages": conv,
        "cache_control": {"type": "ephemeral"},
    }
    if tools:
        body["tools"] = [{"name": t["function"]["name"], "description": t["function"]["description"],
                          "input_schema": t["function"]["parameters"]} for t in tools]
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    # a declined request is answered by the model Anthropic names for that case
    if re.search(r"(opus|sonnet|fable)-5-\d$", model):
        body["fallbacks"] = "default"
        headers["anthropic-beta"] = "server-side-fallback-2026-07-01"
    r = None
    try:
        r = requests.post("https://api.anthropic.com/v1/messages", json=body, headers=headers, timeout=600)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        detail = ""
        if r is not None:
            try:
                detail = r.json()["error"]["message"]
            except Exception:
                detail = r.text[:300]
        _log_chat(messages, f"<CLAUDE ERROR: {e} {detail}>")
        # asking again cannot help when the request itself was turned down
        return {"error": f"Claude request failed: {detail or e}", "final": r is not None and 400 <= r.status_code < 500 and r.status_code not in (408, 409, 429)}
    blocks = data.get("content") or []
    reply = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    stop = data.get("stop_reason")
    if stop == "refusal":
        _log_chat(messages, "<CLAUDE DECLINED>")
        return {"error": "Claude declined this request." + (f" {reply}" if reply else ""), "final": True}
    calls = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}}
             for b in blocks if b.get("type") == "tool_use"] if stop == "tool_use" else []
    _log_chat(messages, reply, calls)
    return {"reply": reply, "tool_calls": calls, "finish_reason": "length" if stop == "max_tokens" else stop}


# ---------------------------------------------------------------- helpers

def _api_base():
    return str(_opt("forge_ai_api_url", DEFAULT_API_URL)).rstrip("/")


def _api_port():
    base = _api_base()
    try:
        return int(base.rsplit(":", 1)[1].split("/")[0])
    except Exception:
        return 5000


_api_ready_cache = {"t": 0.0, "v": False}


def _api_ready(max_age=5.0):
    # /health responds even while the server is hibernated.
    # CACHED + short-circuited: the UI watchdog polls status on a timer, and
    # with no llama-server running every probe used to burn a full 2s timeout
    # on a threadpool worker. If we never launched a process and nothing is
    # listening, the answer is no -- cheaply.
    now = time.time()
    if now - _api_ready_cache["t"] < max_age:
        return _api_ready_cache["v"]
    ok = False
    try:
        if _proc_alive() or _pid_on_port(_api_port()):
            r = requests.get(_api_base() + "/health", timeout=1)
            ok = r.status_code == 200
    except Exception:
        ok = False
    _api_ready_cache.update(t=now, v=ok)
    return ok


def _proc_alive():
    p = _proc["popen"]
    return p is not None and p.poll() is None


_atexit_registered = False


def _register_atexit_kill():
    """POSIX counterpart to the Windows job object: kill the server when Forge exits.

    The job object handles every Windows exit path, but POSIX has no equivalent,
    so without this a clean shutdown leaves llama-server running and holding
    several GB of VRAM. Registered once, on first launch.
    """
    global _atexit_registered
    if _atexit_registered or os.name == "nt":
        return
    _atexit_registered = True
    import atexit

    def _kill_llm_atexit():
        p = _proc.get("popen")
        if p is None or p.poll() is not None:
            return
        try:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        except Exception:
            pass

    atexit.register(_kill_llm_atexit)


def _kill_process_or_pid(pid):
    """Kill a process by PID (cross-platform)."""
    try:
        if os.name == "nt":
            subprocess.call(["taskkill", "/PID", str(pid), "/T", "/F"], creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.kill(pid, signal.SIGTERM)
    except Exception as e:
        print(f"[forge-ai] kill process {pid} failed: {e}")


def _pid_on_port(port):
    """Find the PID listening on a TCP port (covers a text-gen we didn't spawn)."""
    try:
        if os.name == "nt":
            out = subprocess.check_output(
                ["netstat", "-ano", "-p", "tcp"], text=True, creationflags=subprocess.CREATE_NO_WINDOW
            )
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and "LISTENING" in line and parts[1].endswith(f":{port}"):
                    return int(parts[-1])
        else:
            # psutil, not `fuser`: fuser lives in psmisc and is absent on plenty
            # of distros (and in slim containers), where it would fail silently
            # and we'd never reap a stale server. psutil is already a hard
            # dependency of this project.
            import psutil
            for c in psutil.net_connections(kind="tcp"):
                if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port and c.pid:
                    return int(c.pid)
    except Exception:
        pass
    return None


def _unload_forge_model():
    try:
        from modules import sd_models
        sd_models.unload_model_weights()
        return True
    except Exception as e:
        print(f"[forge-ai] sd_models.unload_model_weights failed: {e}")
    try:
        from backend import memory_management
        memory_management.unload_all_models()
        memory_management.soft_empty_cache()
        return True
    except Exception as e:
        print(f"[forge-ai] backend memory unload failed: {e}")
        return False


def _vram():
    try:
        import torch
        free, total = torch.cuda.mem_get_info()
        return {"free_gb": round(free / 2**30, 2), "total_gb": round(total / 2**30, 2)}
    except Exception:
        return None


# ---------------------------------------------------------------- actions

def _cuda_runtime_dirs(torch_dir):
    """The folders of the PyTorch install in torch_dir that hold NVIDIA's CUDA runtime.

    PyTorch built for CUDA 13 gets it from NVIDIA's own packages, installed next to it
    (nvidia/cu13/bin/x86_64 on Windows); PyTorch built for CUDA 12 carries it in torch/lib."""
    found = []
    nvidia = os.path.join(os.path.dirname(torch_dir), "nvidia")
    if os.path.isdir(nvidia):
        for package in sorted(os.listdir(nvidia)):
            for sub in (os.path.join("bin", "x86_64"), "bin"):
                folder = os.path.join(nvidia, package, sub)
                if os.path.isdir(folder):
                    found.append(folder)
    torch_lib = os.path.join(torch_dir, "lib")
    if os.path.isdir(torch_lib):
        found.append(torch_lib)
    return found


def _llm_env():
    """Environment for the llama-server subprocess with PyTorch's CUDA runtime
    libs on PATH. llama-server needs cudart, cublas and cublasLt; rather than bundle
    those ~750 MB NVIDIA redistributables in the repo (they also blow past GitHub's
    100 MB file limit), we reuse the ones the PyTorch install already brought. The
    shipped llama-server is built for CUDA 13, like the PyTorch that card_setup.py
    installs for RTX 20-series and newer."""
    env = os.environ.copy()
    try:
        import torch
        dirs = _cuda_runtime_dirs(os.path.dirname(torch.__file__))
        if dirs:
            env["PATH"] = os.pathsep.join(dirs) + os.pathsep + env.get("PATH", "")
    except Exception:
        pass
    if os.name != "nt":
        # Where our per-backend llama.cpp .so files live. PREPEND to any existing
        # LD_LIBRARY_PATH rather than replacing it, and never fold PATH into it:
        # PATH holds executable dirs, and mixing it in makes the dynamic linker
        # stat every one of them looking for shared objects.
        _lib_dirs = [
            os.path.join(_PROJECT_ROOT, "forge-llm", "vulkan"),
            os.path.join(_PROJECT_ROOT, "forge-llm", "rocm"),
            os.path.join(_PROJECT_ROOT, "forge-llm", "cuda"),
            os.path.join(_PROJECT_ROOT, "forge-llm"),
        ]
        _existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [d for d in _lib_dirs if os.path.isdir(d)] + ([_existing] if _existing else [])
        )
        env["LLAMA_VK_EXCLUSIVE_FILL"] = "1"
    return env


def _models_dir():
    return str(_opt("forge_ai_models_dir", DEFAULT_MODELS_DIR))


def _is_mmproj(name):
    return "mmproj" in name.lower() and name.lower().endswith(".gguf")


def _list_models():
    d = _models_dir()
    files = sorted(glob.glob(os.path.join(d, "**", "*.gguf"), recursive=True))
    return [os.path.relpath(f, d).replace("\\", "/") for f in files if not _is_mmproj(os.path.basename(f))]


def _find_mmproj(model):
    """If exactly one mmproj file sits next to the model, return its path."""
    if not model:
        return None
    folder = os.path.dirname(os.path.join(_models_dir(), model))
    try:
        candidates = [f for f in os.listdir(folder) if _is_mmproj(f)]
    except OSError:
        return None
    if len(candidates) == 1:
        return os.path.join(folder, candidates[0])
    return None


_lora_families = {}   # path -> (mtime, family)


def _lora_family(path):
    """Which models a LoRA file is made for, from the names and sizes of what is
    in it (its header only; few files say it in words). "" when it is unclear."""
    try:
        when = os.path.getmtime(path)
        known = _lora_families.get(path)
        if known and known[0] == when:
            return known[1]
        family = ""
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size)) if size < 50_000_000 else {}
        for key, info in header.items():
            if "double_blocks" in key or "single_transformer_blocks" in key:
                family = "Flux/Chroma"
                break
            if "attn2" in key and "to_k" in key and key.endswith(("lora_down.weight", "lora_A.weight")):
                family = {768: "SD 1.5", 1024: "SD 2", 2048: "SDXL"}.get(info["shape"][1], "")
                break
        _lora_families[path] = (when, family)
        return family
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return ""


def _start_textgen(model=None):
    # One launch at a time: the panel button, message auto-start, and the
    # server-side restore thread can all fire together — without this lock two
    # server instances boot and the second fails on the taken port.
    with _start_lock:
        return _start_textgen_locked(model)


def _server_log_path():
    return os.path.join(os.path.dirname(str(_opt("forge_ai_server_bin", DEFAULT_SERVER_BIN))), "server.log")


_tail = {"thread": None}


def _start_log_tail():
    """Mirror server.log into the Forge console (prefixed [llama]).

    The server writes the log file directly (inherited handle — keeps logging
    even if Forge restarts), so tailing the FILE works for servers this Forge
    spawned AND for one adopted from a previous Forge process."""
    if _tail["thread"] is not None and _tail["thread"].is_alive():
        return

    def run():
        path = _server_log_path()
        f = None
        pos = 0
        while True:
            try:
                if f is None:
                    if not os.path.exists(path):
                        time.sleep(1.0)
                        continue
                    f = open(path, "rb")
                    f.seek(0, 2)          # attach at end — don't replay history
                    pos = f.tell()
                if os.path.getsize(path) < pos:   # file truncated (fresh boot)
                    f.close()
                    f = open(path, "rb")
                    pos = 0
                line = f.readline()
                if not line:
                    time.sleep(0.5)
                    continue
                pos = f.tell()
                txt = line.decode("utf-8", "replace").rstrip()
                if not txt:
                    continue
                try:
                    print("[llama] " + txt)
                except UnicodeEncodeError:
                    # Forge console may be cp1252 — degrade rather than die
                    print(("[llama] " + txt).encode("ascii", "replace").decode())
            except Exception:
                try:
                    if f:
                        f.close()
                except Exception:
                    pass
                f = None
                time.sleep(2.0)

    t = threading.Thread(target=run, daemon=True)
    _tail["thread"] = t
    t.start()
    print("[forge-ai] relaying llama-server log to this console ([llama] lines)")


# --- tie llama-server's lifetime to Forge's (Windows job object) -----------
# The child is assigned to a kill-on-close job owned by this process: when
# Forge exits — cleanly, crashed, or console closed with X — Windows kills the
# server too. No more orphaned llama-servers holding VRAM/binaries.

_job = {"handle": None}

if os.name == "nt":
    def _make_kill_on_close_job():
        k32 = ctypes.windll.kernel32

        class _BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in
                        ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                         "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class _EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _BASIC),
                        ("IoInfo", _IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000   # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(job)
            return None
        return job

    def _assign_to_job(popen):
        try:
            if _job["handle"] is None:
                _job["handle"] = _make_kill_on_close_job()
            if _job["handle"]:
                ctypes.windll.kernel32.AssignProcessToJobObject(_job["handle"], int(popen._handle))
                return True
        except Exception as e:
            print(f"[forge-ai] job-object attach failed ({e}) — server will not auto-die with Forge")
        return False
else:
    def _make_kill_on_close_job(): pass
    def _assign_to_job(popen): pass  # no-op on Linux (process groups handle this)


def _has_draft_head(path):
    """True for a model file that carries its own draft head (tensors named blk.N.nextn.*)."""
    try:
        with open(path, "rb") as f:
            return b".nextn." in f.read(32 << 20)   # shortcut: the tensor names sit in the first MBs, read the GGUF header properly if a file ever puts them later
    except OSError:
        return False


def _sanitize_extra_args(raw):
    """Translate legacy text-gen-era args into native llama-server flags.

    The extra_args setting persisted in config.json may predate the switch off
    text-gen (2026-07-07); unknown flags make llama-server exit instantly, so
    convert what has an equivalent and drop what doesn't.
    """
    tokens = shlex.split(str(raw))
    out = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if t in ("--nowebui", "--api", "--listen"):
            i += 1
            continue
        if t in ("--api-port", "--listen-port"):
            i += 2
            continue
        if t == "--cache-type" and nxt:
            out += ["--cache-type-k", nxt, "--cache-type-v", nxt]
            i += 2
            continue
        if t == "--extra-flags" and nxt:
            # text-gen's comma format: flag=value,flag2
            for part in nxt.split(","):
                part = part.strip()
                if not part:
                    continue
                if "=" in part:
                    k, v = part.split("=", 1)
                    out += ["--" + k.lstrip("-"), v]
                else:
                    out.append("--" + part.lstrip("-"))
            i += 2
            continue
        out.append(t)
        i += 1
    return out


def _start_textgen_locked(model=None):
    want = model or str(_opt("forge_ai_model", "")) or None

    # fast path: server already up — wake it (or restart for a model switch)
    if _api_ready():
        current = _model_name_loaded()
        if current and (not want or _same_model(current, want)):
            if _llm_sleeping():
                _make_room_for_llm(want)
                _llm_wake()
            # the hibernate path never respawns, so the park flag must be
            # cleared HERE too — otherwise the restore watchdog loops forever
            _auto["stopped_for_gen"] = False
            return {"ok": True, "already_running": True}
        # different model requested: llama-server loads one model per process,
        # so a switch is a restart
        print(f"[forge-ai] switching model {current} -> {want} (server restart)")
        _stop_textgen("kill")
        _wait_textgen_gone(8.0)

    # a boot we launched is still coming up — don't start a second instance
    if _proc_alive():
        return {"ok": True, "already_starting": True}

    # something unresponsive is squatting on the API port (half-dead boot)
    zombie = _pid_on_port(_api_port())
    if zombie:
        print(f"[forge-ai] killing unresponsive process on port {_api_port()} (pid {zombie})")
        _kill_process_or_pid(zombie)
        _wait_textgen_gone(8.0)

    if bool(_opt("forge_ai_auto_unload", True)):
        _unload_forge_model()

    exe = str(_opt("forge_ai_server_bin", DEFAULT_SERVER_BIN))
    if not os.path.isfile(exe):
        return {"ok": False, "error": f"llama-server binary not found: {exe}"}
    if not want:
        return {"ok": False, "error": "no model selected"}
    model_path = os.path.join(_models_dir(), want)
    if not os.path.isfile(model_path):
        return {"ok": False, "error": f"model file not found: {model_path}"}

    args = [exe, "--model", model_path, "--host", "127.0.0.1", "--port", str(_api_port())]
    args += _sanitize_extra_args(_opt("forge_ai_extra_args", ""))
    if "--parallel" not in args:
        # 2 slots (conversation + judge) even with a stale saved setting —
        # more slots = unified-KV eviction fights and prompt-processing thrash
        args += ["--parallel", "2"]
    if "--spec-type" not in args and _has_draft_head(model_path):
        # the model guesses its next two tokens and checks them in one pass: same answers,
        # about 1.5x the writing speed, about 0.5 GB more of the card ("--spec-type none" turns it off)
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
        print("[forge-ai] this model can draft ahead: on (faster writing)")
    mmproj = _find_mmproj(want)
    if mmproj:
        args += ["--mmproj", mmproj]
        print(f"[forge-ai] vision: using mmproj {os.path.basename(mmproj)}")

    # server writes server.log directly via an inherited handle (keeps working
    # across Forge restarts); the tail thread mirrors it into this console
    log_path = os.path.join(os.path.dirname(exe), "server.log")
    _start_log_tail()
    with open(log_path, "ab") as log_f:
        popen_kwargs = dict(
            args=args, cwd=os.path.dirname(exe), stdout=log_f, stderr=subprocess.STDOUT,
            env=_llm_env(),
        )
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        # POSIX: do NOT pass start_new_session=True here. setsid() detaches the
        # server from our process group, which is the opposite of what we want --
        # it would survive Forge exiting and keep holding its VRAM. Staying in
        # the group means a Ctrl-C / terminal hangup reaches it too, and
        # _kill_llm_atexit below covers the clean-exit path.
        _proc["popen"] = subprocess.Popen(**popen_kwargs)
    _assign_to_job(_proc["popen"])   # Windows: dies with Forge however Forge exits
    _register_atexit_kill()          # POSIX equivalent
    _auto["stopped_for_gen"] = False
    print(f"[forge-ai] launched llama-server (pid {_proc['popen'].pid}): {' '.join(args[1:])}")

    # instant-exit means bad args / missing DLLs — surface the log right away
    time.sleep(1.5)
    if _proc["popen"].poll() is not None:
        tail = ""
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                tail = "".join(f.readlines()[-8:]).strip()
        except Exception:
            pass
        _proc["popen"] = None
        print(f"[forge-ai] llama-server exited immediately:\n{tail}")
        return {"ok": False, "error": f"llama-server exited immediately — see {log_path}", "log_tail": tail}
    return {"ok": True, "pid": _proc["popen"].pid}


def _same_model(loaded_path, want):
    """Compare the server's reported model path against a models-dir-relative name."""
    if not loaded_path or not want:
        return False
    return os.path.normcase(os.path.basename(str(loaded_path))) == \
           os.path.normcase(os.path.basename(str(want)))


def _model_name_loaded():
    """Basename of the model the server is running (survives hibernate), or None."""
    try:
        r = requests.get(_api_base() + "/props", timeout=2)
        if r.status_code == 200:
            path = r.json().get("model_path")
            if path:
                return os.path.basename(path)
    except Exception:
        pass
    return None


def _llm_sleeping():
    try:
        r = requests.get(_api_base() + "/props", timeout=2)
        return r.status_code == 200 and r.json().get("is_sleeping") is True
    except Exception:
        return False


def _llm_sleep():
    """Fast VRAM hibernate (patched llama-server): weights + KV cache move to
    pinned host RAM and ALL VRAM is freed (~1.7s). The encoded conversation,
    including image embeddings, survives — wake needs no reload or re-encode."""
    try:
        r = requests.post(_api_base() + "/sleep", timeout=120)
        return r.status_code == 200 and r.json().get("is_sleeping") is True
    except Exception:
        return False


def _llm_needs(model):
    """About how much of the card the model wants: its files, plus the
    conversation and working space. Measuring it does not work, see below."""
    files = [os.path.join(_models_dir(), model), _find_mmproj(model)]
    return sum(os.path.getsize(f) for f in files if f) + (1500 << 20)


def _make_room_for_llm(model):
    """Move Forge's model off the card if the sleeping one would not fit beside
    it. Windows does not refuse memory it hasn't got, it swaps (and reports the
    swapped part as free): looking at one picture then takes 6 s instead of 0.3.
    Forge puts its model back by itself."""
    from modules import shared as sh
    if not bool(_opt("forge_ai_auto_unload", True)) or sh.state.job or sh.state.job_count > 0:
        return
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < _llm_needs(model):
            _unload_forge_model()
    except Exception as e:
        print(f"[forge-ai] could not make room for the model: {e}")


def _llm_wake():
    """Reclaim VRAM after a hibernate (~1.5s). No-op if not sleeping. Any chat
    request also auto-wakes the server; calling this early just hides latency."""
    try:
        r = requests.post(_api_base() + "/wake", timeout=120)
        return r.status_code == 200 and r.json().get("is_sleeping") is False
    except Exception:
        return False


CAPTION_ASK = {
    True: "Describe this picture in two or three plain sentences, as a prompt for an image generator: the subject, what they are "
          "doing and wearing, the setting, the light, and the kind of picture (photo, drawing and so on). Give only the description.",
    False: "Describe this picture as a comma-separated list of short tags, as a prompt for an image generator: subject, clothing, "
           "pose, setting, light, style. At most 30 tags. Give only the tags.",
}


def _caption(pil_image):
    """A caption from the assistant's model: sentences in Flux mode, tags otherwise.
    The engine is left as it was found (asleep, awake or not running). Raises when it cannot answer."""
    import io
    want = str(_opt("forge_ai_model", "")) or None
    running = _api_ready(0) and bool(_model_name_loaded())
    asleep = running and _llm_sleeping()
    if asleep or not running:
        try:        # a caption runs as a job, which is when _make_room_for_llm stands back
            import torch
            if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < _llm_needs(want):
                _unload_forge_model()
        except Exception as e:
            print(f"[forge-ai] could not make room for the model: {e}")
    try:
        started = _start_textgen()
        if not started.get("ok"):
            raise RuntimeError(started.get("error") or "the model did not start")
        until = time.time() + 120
        while not (_api_ready(0) and _model_name_loaded()):
            if time.time() > until:
                raise RuntimeError("the model was not ready after 120 s")
            time.sleep(0.5)
        picture = pil_image.convert("RGB")
        picture.thumbnail((1024, 1024))
        jpeg = io.BytesIO()
        picture.save(jpeg, "JPEG", quality=92)
        ask = CAPTION_ASK[shared.opts.data.get("forge_preset") == "flux"]
        r = requests.post(_api_base() + "/v1/chat/completions", timeout=300, json={
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": ask},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode()}}]}],
            "max_tokens": 300, "temperature": 0.3, "top_p": 0.95, "top_k": 20, "min_p": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "id_slot": 1,       # not the conversation's slot: its saved pictures stay where they are
        })
        r.raise_for_status()
        text = " ".join((r.json()["choices"][0]["message"].get("content") or "").split()).strip('"')
        if not text:
            raise RuntimeError("the model gave no text")
        return text
    finally:
        if not running:
            _stop_textgen("kill")
        elif asleep:
            _stop_textgen("soft")


def _caption_or_blip(blip):
    def interrogate(pil_image):
        if bool(_opt("forge_ai_caption", False)) and _provider() == "local":
            try:
                return _caption(pil_image)
            except Exception as e:
                print(f"[forge-ai] the assistant's model could not caption the picture ({e}); BLIP does it")
        return blip(pil_image)
    interrogate.by_assistant = True
    return interrogate


def _wait_textgen_gone(timeout=8.0):
    """Block until the server process is dead (VRAM released)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _proc_alive() and _pid_on_port(_api_port()) is None:
            return True
        time.sleep(0.3)
    return False


def _wait_llm_parked(timeout=30.0):
    """Block until the LLM has ACTUALLY released its VRAM.

    /sleep answering 200 does not mean the memory is back. llama-server will not
    hibernate while a completion is in flight, and a long vision reply runs for
    tens of seconds: the console shows the sleep request, then twenty more
    seconds of `n_decoded` climbing. Returning immediately on that 200 let Forge
    start a generation into a card that was still 94% full -- which is how a run
    sat at progress 0.0, and how another died mid-sampling with "weight is on
    cpu, different from other tensors on cuda:0" after the memory manager
    evicted weights under the pressure.

    Poll /props, which reports the real hibernation state, rather than trusting
    the acknowledgement.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _llm_sleeping():
            return True
        time.sleep(0.4)
    return False


def _stop_textgen(mode="soft"):
    # soft: hibernate — ALL VRAM freed in ~1.7s, server stays up, KV cache
    # (incl. encoded images) kept in pinned host RAM for a ~1.5s wake.
    if mode == "soft" and _api_ready():
        if _llm_sleep():
            print("[forge-ai] LLM hibernated (VRAM freed, KV cache kept in RAM)")
            return {"ok": True, "soft": True}
    killed = []
    if _proc_alive():
        pid = _proc["popen"].pid
        _kill_process_or_pid(pid)
        killed.append(pid)
        _proc["popen"] = None
    else:
        # maybe the user started the server themselves — find it by port
        pid = _pid_on_port(_api_port())
        if pid:
            _kill_process_or_pid(pid)
            killed.append(pid)
    return {"ok": True, "killed": killed}


# ------------------------------------------------------------- AI memory

MEMORY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ai_memory.json")

# The bot's own state (chat, run log, best/reference images) — autosaved and
# auto-restored every session until the user clears it with the 🗑 button.
BOT_STATE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bot_state.json")

# Named settings profiles ({name: {ts, uiSnapshots, uiActiveTab}}) — saved via
# the 💾 button next to the profile dropdown in Forge's top bar.
PROFILES_FILE = os.environ.get("FORGE_AI_PROFILES_FILE") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui_profiles.json")


def _profiles_load():
    if not os.path.exists(PROFILES_FILE):
        return {}
    with open(PROFILES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _profiles_store(p):
    tmp = PROFILES_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(p, f)
    os.replace(tmp, PROFILES_FILE)


CHAT_LOG_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chat_log.jsonl")
GUIDANCE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "live_guidance.txt")
_memory_lock = threading.Lock()


def _read_guidance():
    try:
        with open(GUIDANCE_FILE, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def _write_guidance(text):
    try:
        with open(GUIDANCE_FILE, "w", encoding="utf-8") as f:
            f.write(str(text))
    except Exception:
        pass


def _content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _log_chat(messages, reply, calls=None):
    """Append the exchange to a reviewable transcript (no images)."""
    try:
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = _content_text(m.get("content"))
                break
        with open(CHAT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "user": last_user[:2000],
                "reply": str(reply)[:4000],
                **({"tools": [{"name": c["function"]["name"], **_call_args(c)} for c in calls]} if calls else {}),
            }, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _load_memory():
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            notes = json.load(f)
            return notes if isinstance(notes, list) else []
    except Exception:
        return []


def _add_memory(note, checkpoint=None, tab=None):
    with _memory_lock:
        notes = _load_memory()
        notes.append({
            "ts": time.strftime("%Y-%m-%d"),
            "checkpoint": (checkpoint or "")[:80],
            "tab": (tab or "")[:40],
            "note": str(note)[:400],
        })
        notes = notes[-200:]   # keep the most recent 200
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(notes, f, ensure_ascii=False, indent=1)
        return len(notes)


# ---------------------------------------------------- server-side restore

def _restore_worker():
    """Wait for the generation queue to go idle, then reload the LLM.

    Runs server-side so restore works even if no browser tab is open/awake.
    """
    try:
        idle = 0
        deadline = time.time() + 3600
        while idle < 2 and time.time() < deadline:
            time.sleep(3)
            try:
                busy = (getattr(shared.state, "job_count", 0) or 0) > 0
            except Exception:
                busy = False
            idle = 0 if busy else idle + 1
        if _auto["stopped_for_gen"] and bool(_opt("forge_ai_auto_restore", True)):
            print("[forge-ai] generations finished — auto-restoring the LLM")
            result = _start_textgen(None)
            print(f"[forge-ai] auto-restore: {result}")
    except Exception as e:
        print(f"[forge-ai] auto-restore failed: {e}")
    finally:
        _auto["restoring"] = False


def _spawn_restore_thread():
    if not bool(_opt("forge_ai_auto_restore", True)):
        return
    with _restore_lock:
        if _auto["restoring"]:
            return
        _auto["restoring"] = True
    threading.Thread(target=_restore_worker, daemon=True).start()


# ------------------------------------------------- generation VRAM guard

class ForgeAIAssistantScript(scripts_mod.Script):
    """Runs at the start of every generation (UI, Replacer, API — anything).

    If the LLM is holding the VRAM, kill it and wait for the release so the
    Forge model can load. The browser-side watchdog restarts the LLM after
    the job finishes (if 'auto restore' is enabled).
    """

    def title(self):
        return "Forge AI Assistant"

    def show(self, is_img2img):
        return scripts_mod.AlwaysVisible

    def process(self, p, *args):
        if _api_ready():
            if _model_name_loaded():
                # Already hibernated (idle since boot or a previous run) — Forge
                # already owns the VRAM. Arming the restore worker here would
                # wake the LLM after EVERY generation, evicting the Forge model
                # and making every back-to-back run pay a full weight re-upload.
                # Leave it parked; the first chat message auto-wakes it.
                if _llm_sleeping():
                    return
                print("[forge-ai] generation starting — soft-unloading LLM to free VRAM")
                result = _stop_textgen("soft")
                if not result.get("soft"):
                    _wait_textgen_gone(8.0)
                elif not _wait_llm_parked(30.0):
                    # Still holding VRAM after 30s: it is mid-completion and
                    # will not park. Generating alongside it means paging at
                    # best and an evicted-weights crash at worst, so take the
                    # memory back the blunt way -- the KV cache is worth less
                    # than the run the user is waiting on.
                    print("[forge-ai] LLM did not hibernate (busy generating) — killing it to free VRAM")
                    _stop_textgen("kill")
                    _wait_textgen_gone(8.0)
                _auto["stopped_for_gen"] = True
                _spawn_restore_thread()
        elif _proc_alive():
            # process exists but API not up (mid-boot) — can't soft-unload
            print("[forge-ai] generation starting — killing booting llama-server to free VRAM")
            _stop_textgen("kill")
            _wait_textgen_gone(8.0)
            _auto["stopped_for_gen"] = True
            _spawn_restore_thread()


# ---------------------------------------------------------------- routes

def _auto_start_worker():
    """Start the LLM with Forge: replace any leftover server with one whose
    lifetime is tied to THIS Forge, then hibernate it so Forge keeps all VRAM
    until the first chat message wakes it (~1.5s)."""
    try:
        time.sleep(4.0)   # let Forge finish wiring its UI/queues
        if _provider() != "local":
            return
        # a server from a previous Forge run isn't in our job object and would
        # outlive us — replace it with one that stops and starts with Forge
        pid = _pid_on_port(_api_port())
        if pid:
            print(f"[forge-ai] replacing leftover llama-server (pid {pid}) with one tied to this Forge")
            _kill_process_or_pid(pid)
            _wait_textgen_gone(8.0)
        result = _start_textgen(None)
        print(f"[forge-ai] auto-start with Forge: {result}")
        if not result.get("ok"):
            return
        for _ in range(120):   # wait for the model to finish loading
            if _api_ready() and _model_name_loaded():
                break
            time.sleep(2)
        # park it: VRAM goes back to Forge, KV stays warm in pinned RAM
        if _llm_sleep():
            print("[forge-ai] LLM ready and hibernated — first chat message wakes it in ~1.5s")
    except Exception as e:
        print(f"[forge-ai] auto-start failed: {e}")


def on_app_started(demo, app):

    # if a llama-server from a previous Forge run is still alive (hibernate
    # keeps it up across restarts), start relaying its log right away
    _start_log_tail()

    # one-time fix: SAM's GroundingDINO pip-build always fails in this venv
    # (no pip module inside build isolation) — the extension's own fallback
    # then kicks in anyway. Setting this skips the doomed 30s install attempt.
    try:
        if not shared.opts.data.get("sam_use_local_groundingdino", False):
            shared.opts.set("sam_use_local_groundingdino", True)
            shared.opts.save(shared.config_filename)
            print("[forge-ai] enabled sam_use_local_groundingdino (skips the failing pip build)")
    except Exception as e:
        print(f"[forge-ai] could not set sam_use_local_groundingdino: {e}")

    if not getattr(shared.interrogator.interrogate, "by_assistant", False):
        shared.interrogator.interrogate = _caption_or_blip(shared.interrogator.interrogate)

    # start the LLM alongside Forge (it dies with Forge via the job object)
    if bool(_opt("forge_ai_auto_start", True)):
        threading.Thread(target=_auto_start_worker, daemon=True).start()

    @app.get("/forge-ai/status")
    def status():
        prov = _provider()
        if prov == "claude_code":
            return {
                "provider": "claude_code",
                "claude_ready": _takeover_active(),
                "model_loaded": "claude-code (you)" if _takeover_active() else None,
                "textgen_proc": False,
                "textgen_api_ready": _takeover_active(),
                "stopped_for_gen": False,
                "auto_restore": False,
                "vram": _vram(),
            }
        if prov == "claude":
            return {
                "provider": "claude",
                "claude_model": _claude_model(),
                "claude_ready": bool(_anthropic_key()),
                # claude runs in the cloud — no local model / no VRAM juggle needed
                "textgen_proc": False,
                "textgen_api_ready": True,
                "model_loaded": "claude:" + _claude_model(),
                "stopped_for_gen": False,
                "auto_restore": False,
                "vram": _vram(),
            }
        api_ready = _api_ready()
        return {
            "provider": "local",
            "textgen_proc": _proc_alive(),
            "textgen_api_ready": api_ready,
            "model_loaded": _model_name_loaded() if api_ready else None,
            "sleeping": _llm_sleeping() if api_ready else False,
            "stopped_for_gen": _auto["stopped_for_gen"],
            "auto_restore": bool(_opt("forge_ai_auto_restore", True)),
            "vram": _vram(),
        }

    @app.post("/forge-ai/provider")
    def set_provider(payload: dict = Body(...)):
        p = str(payload.get("provider", "")).strip().lower()
        if p not in ("local", "claude", "claude_code"):
            return {"ok": False, "error": "provider must be 'local', 'claude', or 'claude_code'"}
        shared.opts.set("forge_ai_provider", p)
        shared.opts.save(shared.config_filename)
        ready = None
        if p == "claude":
            ready = bool(_anthropic_key())
        elif p == "claude_code":
            ready = _takeover_active()
        return {"ok": True, "provider": p, "claude_ready": ready}

    # operator convenience: check whether a request is waiting, and respond
    @app.get("/forge-ai/bridge/pending")
    def bridge_pending():
        req_path = os.path.join(BRIDGE_DIR, "request.json")
        if not os.path.exists(req_path):
            return {"pending": False, "active": _takeover_active()}
        try:
            with open(req_path, "r", encoding="utf-8") as f:
                req = json.load(f)
            resp_path = os.path.join(BRIDGE_DIR, "response.json")
            answered = os.path.exists(resp_path)
            return {"pending": not answered, "active": _takeover_active(),
                    "id": req.get("id"), "n_images": req.get("n_images"), "ts": req.get("ts")}
        except Exception as e:
            return {"pending": False, "error": str(e)}

    @app.post("/forge-ai/bridge/respond")
    def bridge_respond(payload: dict = Body(...)):
        rid = str(payload.get("id", ""))
        reply = str(payload.get("reply", ""))
        if not rid:
            return {"ok": False, "error": "id required"}
        with open(os.path.join(BRIDGE_DIR, "response.json"), "w", encoding="utf-8") as f:
            json.dump({"id": rid, "reply": reply}, f, ensure_ascii=False)
        return {"ok": True}

    # let the Claude Code operator arm/disarm takeover and poll the bridge
    @app.post("/forge-ai/takeover")
    def takeover(payload: dict = Body(default={})):
        os.makedirs(BRIDGE_DIR, exist_ok=True)
        on = bool(payload.get("active", True))
        flag = os.path.join(BRIDGE_DIR, "takeover_active")
        if on:
            open(flag, "w").close()
            shared.opts.set("forge_ai_provider", "claude_code")
            shared.opts.save(shared.config_filename)
        else:
            try:
                os.remove(flag)
            except Exception:
                pass
            shared.opts.set("forge_ai_provider", "local")
            shared.opts.save(shared.config_filename)
        return {"ok": True, "active": on}

    @app.get("/forge-ai/models")
    def models():
        return {"models": _list_models()}

    @app.post("/forge-ai/textgen/start")
    def start(payload: dict = Body(default={})):
        return _start_textgen(payload.get("model") or None)

    @app.post("/forge-ai/textgen/stop")
    def stop(payload: dict = Body(default={})):
        result = _stop_textgen(payload.get("mode", "soft"))
        _auto["stopped_for_gen"] = False   # deliberate stop — don't auto-restore
        return result

    @app.post("/forge-ai/forge/unload")
    def unload():
        return {"ok": _unload_forge_model(), "vram": _vram()}

    @app.get("/forge-ai/guidance")
    def guidance_get():
        return {"guidance": _read_guidance()}

    @app.post("/forge-ai/guidance")
    def guidance_set(payload: dict = Body(...)):
        _write_guidance(str(payload.get("guidance", "")))
        return {"ok": True}

    @app.get("/forge-ai/profiles")
    def profiles_list():
        try:
            return {"profiles": sorted(_profiles_load().keys())}
        except Exception as e:
            return {"profiles": [], "error": str(e)}

    @app.post("/forge-ai/profiles/delete")
    def profiles_delete(payload: dict = Body(...)):
        name = str(payload.get("name", ""))
        try:
            p = _profiles_load()
            if name not in p:
                return {"ok": False, "error": f"no profile named '{name}'"}
            del p[name]
            _profiles_store(p)
            return {"ok": True, "profiles": sorted(p.keys())}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    @app.get("/forge-ai/profiles/get")
    def profiles_get(name: str = ""):
        try:
            p = _profiles_load()
            if name not in p:
                return {"ok": False, "error": f"no profile named '{name}'"}
            return {"ok": True, "state": p[name]}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    @app.post("/forge-ai/botstate/save")
    def botstate_save(payload: dict = Body(...)):
        try:
            tmp = BOT_STATE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp, BOT_STATE_FILE)
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    @app.get("/forge-ai/botstate/latest")
    def botstate_latest():
        try:
            if not os.path.exists(BOT_STATE_FILE):
                return {"exists": False}
            with open(BOT_STATE_FILE, "r", encoding="utf-8") as f:
                return {"exists": True, "state": json.load(f)}
        except Exception as e:
            return {"exists": False, "error": str(e)}

    @app.post("/forge-ai/botstate/clear")
    def botstate_clear():
        try:
            if os.path.exists(BOT_STATE_FILE):
                os.remove(BOT_STATE_FILE)
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    @app.get("/forge-ai/memory")
    def memory():
        return {"notes": _load_memory()}

    @app.post("/forge-ai/memory")
    def memory_add(payload: dict = Body(...)):
        note = str(payload.get("note", "")).strip()
        if not note:
            return {"ok": False, "error": "empty note"}
        count = _add_memory(note, payload.get("checkpoint"), payload.get("tab"))
        return {"ok": True, "count": count}

    @app.get("/forge-ai/loras")
    def loras(search: str = ""):
        """The LoRA files, with what their own notes say about using them."""
        networks = sys.modules.get("networks")
        words, found = search.lower().split(), []
        for name, item in sorted((getattr(networks, "available_networks", None) or {}).items(), key=lambda x: x[0].lower()):
            note = {}
            try:
                with open(os.path.splitext(item.filename)[0] + ".json", encoding="utf-8") as f:
                    note = json.load(f)
            except (OSError, ValueError):
                pass
            note = note if isinstance(note, dict) else {}
            row = {"name": name, "folder": os.path.basename(os.path.dirname(item.filename)), "for": _lora_family(item.filename) or str(note.get("sd version") or ""),
                   "trigger": str(note.get("activation text") or "")[:160], "weight": note.get("preferred weight") or None}
            if all(w in " ".join(str(v) for v in row.values()).lower() for w in words):
                found.append({k: v for k, v in row.items() if v})
        return {"total": len(found), "loras": found[:60]}

    @app.post("/forge-ai/chat")
    def chat(payload: dict = Body(...)):
        messages, tools = payload.get("messages", []), payload.get("tools") or None
        max_tokens = int(payload.get("max_tokens", _opt("forge_ai_max_tokens", 800)))
        temperature = float(payload.get("temperature", _opt("forge_ai_temperature", 0.7)))

        # route to a live Claude Code session (file bridge) — no API key
        if _provider() == "claude_code":
            return _bridge_chat(messages, max_tokens, tools)
        # route to Claude (cloud API) when selected
        if _provider() == "claude":
            return _claude_chat(messages, max_tokens, tools)

        if not _api_ready():
            return {"error": "llama-server is not running. Start the LLM first."}
        if not _model_name_loaded():
            return {"error": "llama-server is up but no model is loaded. Wait for the auto-restore or press Start."}
        body = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            # what Qwen recommends for its models; harmless for others
            "top_p": 0.95, "top_k": 20, "min_p": 0,
            "chat_template_kwargs": {"enable_thinking": bool(payload.get("think", _opt("forge_ai_thinking", True)))},
            # keep the longest shared prefix (system prompt + encoded images) in
            # the KV cache across turns — critical for skipping image re-encodes
            "cache_prompt": True,
            # PIN slots: the main conversation always lives in slot 0, blind-judge
            # calls in slot 1. Without this, llama-server's LCP/LRU routing bounces
            # the two prompt families across slots, evicting the conversation's
            # cached images and forcing a full ~70s re-read (seen in server.log).
            "id_slot": 1 if payload.get("judge") else 0,
        }
        if tools:
            body.update(tools=tools, tool_choice="auto", parallel_tool_calls=True)
        # a freshly (re)loaded model can 5xx for a few seconds while warming up;
        # retry a couple of times before surfacing the error
        last_err = None
        for attempt in range(3):
            try:
                r = requests.post(_api_base() + "/v1/chat/completions", json=body, timeout=890)
                if 400 <= r.status_code < 500:
                    detail = r.text[:400]
                    _log_chat(messages, f"<ERROR: {r.status_code} {detail}>")
                    return {"error": f"the model turned the request down: {detail}", "too_long": "exceed" in detail and "context" in detail, "final": True}
                if r.status_code >= 500:
                    last_err = f"{r.status_code} from llama-server: {r.text[:300]}"
                    time.sleep(4)
                    continue
                choice = r.json()["choices"][0]
                message = choice["message"]
                reply, calls = message.get("content") or "", message.get("tool_calls") or []
                _log_chat(messages, reply, calls)
                return {"reply": reply, "reasoning": message.get("reasoning_content") or "", "tool_calls": calls, "finish_reason": choice.get("finish_reason")}
            except Exception as e:
                last_err = str(e)
                time.sleep(4)
        _log_chat(messages, f"<ERROR: {last_err}>")
        return {"error": f"chat request failed after retries: {last_err}"}


script_callbacks.on_app_started(on_app_started)
script_callbacks.on_ui_settings(on_ui_settings)
