#!/usr/bin/env python3
"""What to install for the graphics card in this machine.

Three things depend on the card, and this is the one place that decides them:

    1. which PyTorch build runs on it                       PLANS
    2. which compiled extras make it faster                  PARTS
    3. whether an extra is fetched ready-made or compiled here

The launchers call it; every command is safe to run on every start and does
nothing when there is nothing to do:

    python card_setup.py show     what was detected and what follows from it
    python card_setup.py torch    install the PyTorch build for this card,
                                  unless it is the one already installed
    python card_setup.py parts    install the compiled extras for this card
                                  (needs PyTorch; never fatal)
    python card_setup.py build DIR   for a release: compile this card's parts
                                  for the installed PyTorch into DIR and print
                                  the row each one needs under "builds"

It runs before PyTorch exists, so it uses only the standard library and reads
the card from nvidia-smi.

How a card gets its plan
------------------------
The card's name puts it in a generation (GENERATIONS), and the generation
picks a plan (plan_for). A card whose name is not in the table gets the
current plan. Whatever was picked is then checked against what the installed
PyTorch says about the card (verify_torch), so a wrong guess from a name
corrects itself instead of leaving a PyTorch that cannot use the card.

A plan names the oldest driver it runs on. A card on an older driver gets no
other PyTorch: the start stops and says to update the driver (driver_too_old).

Compiled extras
---------------
An extra (a "part") is a piece of GPU code that has to be compiled for one
Python, one PyTorch and one generation of cards. For each part that suits the
card, in this order:

    - a copy that is already installed is kept
    - a ready-made copy for exactly this system is downloaded, checked against
      the SHA-256 written here, and installed
    - otherwise it is compiled here from the project's source at a pinned
      commit, when the CUDA toolkit and a C++ compiler are in the machine
    - otherwise one line says what to install to have it compiled

A failure is one line on the console and Forge starts without the part; it is
tried again a day later.

Build instructions for a card
-----------------------------
A part lists its targets: one entry per kind of card it is built for. A target
says which cards it is for (generations, and a pattern on the card's name when
it is narrower than a generation), what is set while compiling for them, and
the ready-made copies there are for them. So one part can be compiled one way
for a 20-series card and another way for a 10-series card, and a part that
only one model of card can use is a target with a name pattern. To add:

    - a part: an entry in PARTS with the project, its licence, the source at a
      pinned commit, and one target
    - a card to a part: a target in that part
    - a generation of cards: a row in GENERATIONS, and a plan in PLANS if it
      needs a PyTorch of its own

Environment:
    FORGE_GPU                 nvidia | rocm | mps | vulkan | cpu, set by start.sh
    FORGE_TORCH_PLAN          force a plan by name (see PLANS), for testing
    FORGE_CARD_GENERATION     force the generation (see GENERATIONS), for testing
    TORCH_COMMAND             a full pip command: this then installs no PyTorch
                              and leaves the one that is installed alone
    TORCH_ROCM_INDEX          another ROCm level for AMD cards
    FORGE_BUILD_PARTS=1       compile parts here even when a ready-made copy fits
    FORGE_NO_PARTS=1          install no parts at all
    FORGE_NO_FLASH_KERNEL=1   skip the FlashAttention part
"""
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PYPI = "https://pypi.org/simple"
RELEASES = "https://github.com/logan71f100/forge-again/releases/download"


# ----------------------------------------------------------------------------- the card

# NVIDIA generations as nvidia-smi names their cards, newest first; the first
# match wins. capability is what PyTorch reports for the generation (get_device_capability).
# The consumer lines are told apart by "GeForce": a Quadro RTX 5000 is a 20-series card.
GENERATIONS = [
    dict(name="50-series", capability=(12, 0), cards=r"GeForce RTX 50\d\d|RTX PRO \d000 Blackwell"),
    dict(name="40-series", capability=(8, 9), cards=r"GeForce RTX 40\d\d|RTX \d000 Ada|\bL4\b|\bL40S?\b"),
    # the RTX 2050 is a 30-series chip
    dict(name="30-series", capability=(8, 6), cards=r"GeForce RTX 30\d\d|GeForce RTX 2050|RTX A\d000|\bA(?:2|10|16|40)\b"),
    dict(name="20-series", capability=(7, 5), cards=r"RTX 20[678]0|TITAN RTX|Quadro RTX [3-8]000|\bT4\b"),
    # same chip family as the 20-series without its half-precision hardware
    dict(name="GTX 16-series", capability=(7, 5), cards=r"GTX 16\d\d|\bT(?:400|500|550|600|1000|1200|2000)\b|MX[45]50"),
    dict(name="10-series or older", capability=(6, 1),
         cards=r"GTX 10\d\d|GTX [4-9]\d\d|GT \d{3,4}|TITAN (?:X|Xp|V|Z|Black)\b|GTX TITAN|Quadro [KMP]\d+|Tesla [KMPV]\d+|MX[123]\d0"),
]


def tell(text):
    """One line for the console, at once: pip's own lines must not overtake it in a log."""
    print(text, flush=True)


def generation_of(name):
    """The GENERATIONS row for a card name, or None when the name is not in the table."""
    forced = os.environ.get("FORGE_CARD_GENERATION")
    if forced:
        return next((g for g in GENERATIONS if g["name"] == forced), None)
    for g in GENERATIONS:
        if re.search(rf"(?:{g['cards']})(?!\d)", name, re.IGNORECASE):
            return g
    return None


def version_tuple(text):
    """'617.42' -> (617, 42); what is not a number ends it."""
    out = []
    for piece in str(text).strip().split("."):
        if not piece.isdigit():
            break
        out.append(int(piece))
    return tuple(out)


def nvidia_cards(run=subprocess.run, which=shutil.which):
    """The NVIDIA cards in the machine: [{name, memory_mb, driver}], [] when nvidia-smi cannot say."""
    exe = which("nvidia-smi")
    if exe is None:
        return []
    try:
        out = run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                  capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    cards = []
    for line in out.stdout.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 3 or not fields[0] or re.search(r"not supported|no data|unavailable", fields[0], re.IGNORECASE):
            continue
        cards.append(dict(name=fields[0], memory_mb=int(fields[1]) if fields[1].isdigit() else None,
                          driver=version_tuple(fields[2])))
    return cards


def family(cards, environ=None, system=None):
    """nvidia | rocm | mps | cpu: start.sh's answer when it gave one, else what is in the machine."""
    environ = os.environ if environ is None else environ
    system = sys.platform if system is None else system
    said = environ.get("FORGE_GPU", "").strip().lower()
    if said in ("nvidia", "rocm", "mps", "cpu"):
        return said
    if said == "vulkan":        # a card PyTorch cannot use: the images are made on the processor
        return "cpu"
    if cards:
        return "nvidia"
    return "mps" if system == "darwin" else "cpu"


# ----------------------------------------------------------------------------- PyTorch

# One PyTorch build per kind of machine. torch and torchvision are what pip is
# asked for; a build installed from an index adds its own suffix ("+rocm7.1"),
# which same_torch() allows for. index None is PyPI.
CUDA13 = "https://download.pytorch.org/whl/cu132"
PLANS = {
    # 20-series and newer. CUDA 13 does not run on older generations.
    "cuda13": dict(what="PyTorch 2.16.0 for CUDA 13.2", torch="2.16.0+cu132", torchvision="0.29.2+cu132",
                   index=CUDA13, also=PYPI, min_capability=(7, 5), min_driver=(580,)),
    # What forge-again 2.0 ran on for every NVIDIA card. It stays for the cards CUDA 13 left behind
    # (GTX 10-series and older). Nothing ready-made is kept for it:
    # a part that suits such a machine is compiled there.
    "cuda12": dict(what="PyTorch 2.13.0 for CUDA 12.6", torch="2.13.0+cu126", torchvision="0.28.0+cu126",
                   index="https://download.pytorch.org/whl/cu126", also=None, min_capability=(5, 0), min_driver=(525, 60)),
    "rocm": dict(what="PyTorch 2.13.0 for AMD cards (ROCm 7.1)", torch="2.13.0", torchvision="0.28.0",
                 index="https://download.pytorch.org/whl/rocm7.1", also=None),
    "mps": dict(what="PyTorch 2.13.0 for Apple silicon", torch="2.13.0", torchvision="0.28.0", index=None, also=None),
    "cpu": dict(what="PyTorch 2.13.0 without a graphics card (slow)", torch="2.13.0+cpu", torchvision="0.28.0+cpu",
                index="https://download.pytorch.org/whl/cpu", also=None),
}
NEWEST = "cuda13"
OLDER = "cuda12"


def plan_for(kind, cards, environ=None):
    """(plan name, a note for the console or None) for this kind of machine and its cards."""
    environ = os.environ if environ is None else environ
    forced = environ.get("FORGE_TORCH_PLAN")
    if forced:
        if forced not in PLANS:
            raise ValueError(f"FORGE_TORCH_PLAN={forced}: no such plan, there are {', '.join(PLANS)}")
        return forced, f"plan {forced} forced by FORGE_TORCH_PLAN"
    if kind != "nvidia":
        return kind, None
    if not cards:
        return NEWEST, None
    card = cards[0]
    newest = PLANS[NEWEST]
    generation = generation_of(card["name"])
    if generation is not None and generation["capability"] < newest["min_capability"]:
        return OLDER, f"{card['name']} is older than the 20-series, which is the oldest {newest['what']} runs on"
    return NEWEST, None


DRIVERS = "https://www.nvidia.com/drivers"


def driver_too_old(kind, cards, environ=None):
    """The lines to print when the card's driver is older than its plan runs on, or []. The project
    does not keep a second PyTorch for old drivers: the driver has to be updated. A driver whose
    version is not known is not held against the card, and FORGE_TORCH_PLAN and TORCH_COMMAND are
    the user's own choice."""
    environ = os.environ if environ is None else environ
    if kind != "nvidia" or not cards or environ.get("FORGE_TORCH_PLAN") or environ.get("TORCH_COMMAND"):
        return []
    card = cards[0]
    plan = PLANS[plan_for(kind, cards, environ)[0]]
    if not card["driver"] or card["driver"] >= plan["min_driver"]:
        return []
    return [f"{card['name']}: the NVIDIA driver is {'.'.join(map(str, card['driver']))}, and {plan['what']} needs "
            f"{'.'.join(map(str, plan['min_driver']))} or newer.",
            f"Update the driver ({DRIVERS}, or your system's driver package on Linux) and start again. Nothing was changed."]


def installed_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return ""


def same_torch(installed, wanted):
    """Whether the installed version is the one a plan asks for; an index's own suffix does not count."""
    return bool(installed) and (installed == wanted or ("+" not in wanted and installed.split("+")[0] == wanted))


def torch_pip_args(plan, environ=None):
    environ = os.environ if environ is None else environ
    index = plan["index"]
    if plan is PLANS["rocm"] and environ.get("TORCH_ROCM_INDEX"):
        index = environ["TORCH_ROCM_INDEX"]
    args = ["install", f"torch=={plan['torch']}", f"torchvision=={plan['torchvision']}"]
    if index:
        args += ["--index-url", index]
        if plan.get("also"):
            args += ["--extra-index-url", plan["also"]]
    return args


def pip(args, quiet=False, run=subprocess.run):
    """Run pip in this Python. Returns its last line of output when it failed, else None."""
    cmd = [sys.executable, "-m", "pip", *args, "--disable-pip-version-check"]
    if not quiet:
        return None if run(cmd).returncode == 0 else "pip did not finish"
    done = run(cmd + ["--quiet"], capture_output=True, text=True)
    if done.returncode == 0:
        return None
    lines = ((done.stderr or "") + (done.stdout or "")).strip().splitlines()
    return lines[-1] if lines else "pip did not finish"


VERIFY = ("import torch, json; ok = torch.cuda.is_available(); "
          "print(json.dumps(dict(ok=ok, capability=list(torch.cuda.get_device_capability(0)) if ok else None, "
          "built_for=torch.cuda.get_arch_list() if ok else [])))")


def verify_torch(run=subprocess.run):
    """What the installed PyTorch says about the first card: dict(ok, capability, built_for), or None when it cannot be asked."""
    try:
        done = run([sys.executable, "-c", VERIFY], capture_output=True, text=True, timeout=180)
        return json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def card_runs(found):
    """Whether verify_torch's answer says this PyTorch has code for the card."""
    if not found or not found.get("ok") or not found.get("capability"):
        return False
    major, minor = found["capability"]
    built = [version_tuple(a.replace("sm_", "")[:-1] + "." + a[-1]) for a in found.get("built_for", []) if a.startswith("sm_")]
    # a card runs the code of its own generation or of an older one with the same first number
    return not built or any(b[0] == major and b <= (major, minor) for b in built)


def normal(name):
    """A package name the way pip compares them."""
    return re.sub(r"[-_.]+", "-", name).lower()


RUNTIME = re.compile(r"^(?:nvidia-|cuda-toolkit$)")     # the CUDA runtime packages a PyTorch build brings along


def installed_packages():
    """{name: names it asks for} of every package in this Python. What a package asks for only on
    another system is included: that errs on the side of keeping."""
    importlib.invalidate_caches()
    found = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if name:
            asks = [re.match(r"[A-Za-z0-9_.-]+", line) for line in (dist.requires or [])]
            found[normal(name)] = {normal(m.group(0)) for m in asks if m}
    return found


def left_behind(before, now):
    """The CUDA runtime packages that were installed before PyTorch was replaced and that nothing
    installed now asks for. before: names; now: installed_packages()."""
    needed, look_at = set(), [name for name in now if not RUNTIME.match(name)]
    while look_at:
        for name in now.get(look_at.pop(), ()):
            if name not in needed:
                needed.add(name)
                look_at.append(name)
    return sorted(name for name in before if RUNTIME.match(name) and name in now and name not in needed)


def install_torch(environ=None, cards=None, say=tell, pip=pip, verify=verify_torch, installed=installed_version, here=HERE,
                  again=False, has_module=None, packages=installed_packages):
    """Install the PyTorch build for this machine unless it is installed (again=True: even then).
    Returns 0, or 1 when it could not, or when the card's driver is too old and has to be updated first."""
    environ = os.environ if environ is None else environ
    if environ.get("TORCH_COMMAND"):
        return 0                                # the user installs PyTorch their own way
    cards = nvidia_cards() if cards is None else cards
    kind = family(cards, environ)
    name, note = plan_for(kind, cards, environ)
    plan = PLANS[name]
    stop = driver_too_old(kind, cards, environ)
    if stop:
        for line in stop:
            say(f"[card] {line}")
        return 1
    if not again:
        if same_torch(installed("torch"), plan["torch"]) and same_torch(installed("torchvision"), plan["torchvision"]):
            return 0
        if name == "cpu" and installed("torch") and installed("torchvision") and not environ.get("FORGE_TORCH_PLAN"):
            # No card was found, but a PyTorch is installed. nvidia-smi fails for a moment while a
            # driver updates, and that must not swap a working PyTorch for the slow one.
            return 0
    card = cards[0]["name"] if cards and kind == "nvidia" else {"rocm": "AMD card", "mps": "Apple silicon"}.get(kind, "no graphics card")
    say(f"[card] {card}: installing {plan['what']}, a large download.")
    if note:
        say(f"[card] {note}.")
    have = installed("torch")
    before = set()
    if have:
        say(f"[card] It replaces PyTorch {have}.")
        forget_parts(say=say, pip=pip, here=here, has_module=has_module)
        before = set(packages())
    failed = pip(torch_pip_args(plan, environ))
    if failed:
        say(f"[card] PyTorch was not installed: {failed}")
        return 1
    if kind == "nvidia" and name == NEWEST and not environ.get("FORGE_TORCH_PLAN"):
        found = verify()
        if found is not None and not card_runs(found):
            older = PLANS[OLDER]
            say(f"[card] {plan['what']} cannot use this card; installing {older['what']} instead.")
            before = before or set(packages())
            failed = pip(torch_pip_args(older, environ))
            if failed:
                say(f"[card] PyTorch was not installed: {failed}")
                return 1
    # pip leaves the CUDA runtime of the PyTorch that went (2 GB and more) installed
    gone = left_behind(before, packages()) if before else []
    if gone:
        say(f"[card] Removing the CUDA runtime of the PyTorch that was replaced ({len(gone)} packages).")
        pip(["uninstall", "-y", *gone], quiet=True)
    return 0


# ----------------------------------------------------------------------------- compiled extras

RETRY_AFTER = 24 * 3600                     # seconds before a part that failed is tried again
STATE = os.path.join("tmp", "card_setup.json")      # what was installed for which PyTorch, and what failed when

PARTS = [
    dict(
        name="flash-attention-legacy", package="flash-attn-legacy", module="flash_attn_legacy",
        what="FlashAttention for RTX 20-series cards",
        gain="Attention on Chroma and Flux is about 1.5 times as fast from now on.",
        project="https://github.com/sirCamp/flash-attention-legacy", licence="MIT",
        skip_env="FORGE_NO_FLASH_KERNEL", skip_arg="--no-flash-legacy",
        # One entry per kind of card the part is built for; the first that fits a card is used.
        #   generations  rows of GENERATIONS it is for
        #   cards        a pattern on the card's name, when it is narrower than that (optional)
        #   environ      what is set while compiling for these cards
        #   builds       ready-made copies: one per system, Python and PyTorch
        targets=[
            dict(generations=("20-series",), environ={"FLASH_ATTN_LEGACY_ARCHS": "7.5"}, builds=[
                dict(system="win32", python=(3, 12), torch="2.16.0+cu132",
                     url=f"{RELEASES}/kernel-torch2.16.0-cu132/flash_attn_legacy-1.1.0-cp312-cp312-win_amd64.whl",
                     sha256="de6af54ff11a8d5256dac7cc1d33f0bcfab7901ba2c6f20a2a56cca0f4cd117f", size_mb=3.5),
                dict(system="linux", python=(3, 12), torch="2.16.0+cu132",
                     url=f"{RELEASES}/kernel-torch2.16.0-cu132/flash_attn_legacy-1.1.0-cp312-cp312-linux_x86_64.whl",
                     sha256="d4f0e887eeb3a7da4b24bd0ca2147eb80dc1e890674a26da5e14f73c04978d68", size_mb=3.6),
            ]),
        ],
        # What a copy is compiled from when no ready-made one fits.
        source=dict(
            archive="https://github.com/sirCamp/flash-attention-legacy/archive/160e04913e7d2f6b6ade86645485480254068a43.zip",
            folder="flash-attention-legacy-160e04913e7d2f6b6ade86645485480254068a43",
            # its examples would otherwise be installed as a package of their own
            edits=[("setup.py",
                    'find_packages(include=["flash_attn_legacy", "flash_attn_legacy.*", "examples"])',
                    'find_packages(include=["flash_attn_legacy", "flash_attn_legacy.*"])'),
                   # newer PyTorch needs C++20 for its own headers; without this flag PyTorch's
                   # build helper picks the standard that goes with it
                   ("setup.py", 'cxx_flags = ["-O3", "-std=c++17", *ARCH_DEFINES]', 'cxx_flags = ["-O3", *ARCH_DEFINES]')],
        ),
    ),
]


def read_state(here=HERE):
    try:
        with open(os.path.join(here, STATE), encoding="utf-8") as f:
            state = json.load(f)
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def write_state(state, here=HERE):
    path = os.path.join(here, STATE)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".new", "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(path + ".new", path)
    except OSError:
        pass


def module_installed(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def forget_parts(say=tell, pip=pip, here=HERE, has_module=None):
    """Remove the parts that are installed, whoever installed them: a part is compiled for one PyTorch,
    and that one is about to be replaced. What suits the new one is installed again on this start."""
    has_module = module_installed if has_module is None else has_module
    state = read_state(here)
    for part in PARTS:
        if part["name"] in state.get("installed", {}) or has_module(part["module"]):
            pip(["uninstall", "-y", part["package"]], quiet=True)
    if state.pop("installed", None):
        write_state(state, here)


def build_for(target, system, python, torch_version):
    """The ready-made copy of a part's target for this system, Python (major, minor) and PyTorch, or None."""
    for b in target.get("builds", []):
        if b["system"] == system and tuple(b["python"]) == tuple(python[:2]) and b["torch"] == torch_version:
            return b
    return None


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, out):
    request = urllib.request.Request(url, headers={"User-Agent": "forge-again-card-setup/1.0"})
    with urllib.request.urlopen(request, timeout=60) as answer, open(out, "wb") as f:
        shutil.copyfileobj(answer, f)


def fetch(build, folder, download=download):
    """Download a ready-made copy into folder and check it. Returns its path; raises when it is not the file expected."""
    out = os.path.join(folder, build["url"].rsplit("/", 1)[1])
    download(build["url"], out)
    found = sha256_of(out)
    if found != build["sha256"]:
        os.remove(out)
        raise IOError(f"the download is not the file expected (SHA-256 {found[:16]}..., wanted {build['sha256'][:16]}...)")
    return out


# --- compiling a part here

def cuda_of(torch_version):
    """The CUDA release a PyTorch version string names: '2.16.0+cu132' -> (13, 2); None when it names none."""
    found = re.search(r"\+cu(\d\d)(\d)$", torch_version)
    return (int(found.group(1)), int(found.group(2))) if found else None


def nvcc_release(nvcc, run=subprocess.run):
    """(major, minor) of an nvcc, or None."""
    try:
        out = run([nvcc, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"release (\d+)\.(\d+)", out.stdout or "")
    return (int(found.group(1)), int(found.group(2))) if found else None


def cuda_toolkits(environ=None, system=None, exists=os.path.exists, listdir=os.listdir):
    """Folders that may hold a CUDA toolkit, the likeliest first."""
    environ = os.environ if environ is None else environ
    system = sys.platform if system is None else system
    found = [environ[k] for k in sorted(environ, reverse=True) if k.upper().startswith("CUDA_PATH_V")]
    found += [environ[k] for k in ("CUDA_HOME", "CUDA_PATH") if environ.get(k)]
    if system != "win32":
        try:
            found += sorted((os.path.join("/usr/local", d) for d in listdir("/usr/local") if d.startswith("cuda")), reverse=True)
        except OSError:
            pass
    on_path = shutil.which("nvcc")
    if on_path:
        found.append(os.path.dirname(os.path.dirname(on_path)))
    seen, out = set(), []
    for folder in found:
        key = os.path.normcase(os.path.normpath(folder))
        if key not in seen and exists(os.path.join(folder, "bin", "nvcc.exe" if system == "win32" else "nvcc")):
            seen.add(key)
            out.append(folder)
    return out


def toolkit_for(cuda, toolkits=None, release=nvcc_release, system=None):
    """The CUDA toolkit to compile for a PyTorch built with this CUDA (major, minor): the same major
    release, the nearest minor. None when there is none."""
    system = sys.platform if system is None else system
    best = None
    for folder in cuda_toolkits(system=system) if toolkits is None else toolkits:
        found = release(os.path.join(folder, "bin", "nvcc.exe" if system == "win32" else "nvcc"))
        if found and found[0] == cuda[0] and (best is None or abs(found[1] - cuda[1]) < abs(best[1][1] - cuda[1])):
            best = (folder, found)
    return best[0] if best else None


VSWHERE = r"Microsoft Visual Studio\Installer\vswhere.exe"
VS_VERSIONS = "[16.0,18.0)"     # Visual Studio 2019 and 2022: the ones the CUDA compiler works with


def vcvars(run=subprocess.run, environ=None, exists=os.path.exists):
    """The vcvars64.bat of a Visual Studio with the C++ tools, or None. Windows only."""
    environ = os.environ if environ is None else environ
    exe = os.path.join(environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), VSWHERE)
    if not exists(exe):
        return None
    try:
        out = run([exe, "-products", "*", "-version", VS_VERSIONS, "-latest",
                   "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                  capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in (out.stdout or "").splitlines():
        bat = os.path.join(line.strip(), "VC", "Auxiliary", "Build", "vcvars64.bat")
        if line.strip() and exists(bat):
            return bat
    return None


def tools_for(torch_version, system=None):
    """(dict(cuda=folder, vcvars=bat or None), None) when this machine can compile for that PyTorch,
    else (None, what is missing, in words)."""
    system = sys.platform if system is None else system
    cuda = cuda_of(torch_version)
    if cuda is None:
        return None, "this PyTorch is not a CUDA build"
    missing = []
    toolkit = toolkit_for(cuda, system=system)
    if toolkit is None:
        missing.append(f"the CUDA toolkit {cuda[0]}.{cuda[1]} (developer.nvidia.com/cuda-downloads)")
    bat = None
    if system == "win32":
        bat = vcvars()
        if bat is None:
            missing.append('the Visual Studio 2022 Build Tools with "Desktop development with C++"')
    elif shutil.which("g++") is None:
        missing.append("g++ (the C++ compiler of your distribution)")
    if missing:
        return None, " and ".join(missing)
    return dict(cuda=toolkit, vcvars=bat), None


def unpack_source(source, folder, download=download):
    """Download a part's source at its pinned commit into folder and apply its edits. Returns the source folder."""
    archive = os.path.join(folder, "source.zip")
    download(source["archive"], archive)
    with zipfile.ZipFile(archive) as z:
        root = os.path.realpath(folder)
        for name in z.namelist():
            if not os.path.realpath(os.path.join(folder, name)).startswith(root + os.sep):
                raise IOError("the source archive holds a path outside its folder")
        z.extractall(folder)
    unpacked = os.path.join(folder, source["folder"])
    if not os.path.isdir(unpacked):
        raise IOError("the source archive is not laid out as expected")
    src = os.path.join(folder, "s")             # a short name: see DEEPEST
    os.rename(unpacked, src)
    for file, old, new in source.get("edits", []):
        path = os.path.join(src, file)
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        if text.count(old) != 1:
            raise IOError(f"{file} of the source is not as expected, so it is not compiled")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text.replace(old, new))
    return src


def compile_command(src, out, tools, extra, system=None, environ=None):
    """(command, environment) that builds the wheel of the source in src into out."""
    system = sys.platform if system is None else system
    env = dict(os.environ if environ is None else environ)
    env.update(extra)
    env.update(CUDA_HOME=tools["cuda"], CUDA_PATH=tools["cuda"], DISTUTILS_USE_SDK="1")
    env["PATH"] = os.path.join(tools["cuda"], "bin") + os.pathsep + env.get("PATH", "")
    env.setdefault("MAX_JOBS", str(max(1, min(8, (os.cpu_count() or 2) // 2))))
    if system != "win32":
        env.setdefault("CFLAGS", "-g0")         # no debugging tables: they double the size of the result
        env.setdefault("LDFLAGS", "-s")
    build = [sys.executable, "-m", "pip", "wheel", src, "--no-deps", "--no-build-isolation",
             "--disable-pip-version-check", "-w", out]
    if system == "win32":
        # The compiler's own environment has to be set up in the same shell. One string, not a list:
        # as a list the quotes around the path would be escaped, and cmd does not read escaped quotes.
        return f'cmd /d /s /c "call "{tools["vcvars"]}" >nul && {subprocess.list2cmdline(build)}"', env
    return build, env


# Windows build tools stop at paths of 260 characters, and a build names its files by the whole
# path of the source inside the build folder, so the source folder's path counts twice.
DEEPEST = 85


def compile_part(part, target, folder, tools, run=subprocess.run, download=download, system=None, here=HERE):
    """Compile a part from its source, the way its target says, into folder. Returns the wheel's path;
    raises with the reason when it fails."""
    system = sys.platform if system is None else system
    src = unpack_source(part["source"], folder, download)
    if system == "win32" and len(src) > DEEPEST:
        raise IOError(f"the folder for temporary files is too deep for the compiler ({len(src)} characters: {src}). "
                      "Set TEMP to a short folder such as C:\\Temp and start again")
    out = os.path.join(folder, "out")
    os.makedirs(out)
    command, env = compile_command(src, out, tools, target.get("environ", {}))
    done = run(command, env=env, cwd=folder, capture_output=True, text=True)
    wheels = [f for f in os.listdir(out) if f.endswith(".whl")]
    if done.returncode != 0 or len(wheels) != 1:
        log = os.path.join(here, "tmp", f"{part['name']}-build.log")
        try:
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, "w", encoding="utf-8", errors="replace") as f:
                f.write((done.stdout or "") + (done.stderr or ""))
        except OSError:
            log = None
        raise IOError("it did not compile" + (f" (the compiler's output is in {os.path.relpath(log, here)})" if log else ""))
    return os.path.join(out, wheels[0])


def target_for(part, cards, kind):
    """(card name, target) for the first card here that one of the part's targets is for, else (None, None)."""
    if kind != "nvidia":
        return None, None
    for card in cards:
        generation = generation_of(card["name"])
        if generation is None:
            continue
        for target in part["targets"]:
            if generation["name"] in target["generations"] and (
                    not target.get("cards") or re.search(target["cards"], card["name"], re.IGNORECASE)):
                return card["name"], target
    return None, None


def failed_lately(state, part, torch_version, now):
    last = state.get("failed", {}).get(part["name"])
    return bool(last) and last.get("torch") == torch_version and now - last.get("when", 0) < RETRY_AFTER


def install_part(part, cards, kind, argv, environ, here=HERE, say=tell, now=None,
                 torch_version=None, installed=module_installed, fetch=fetch, pip=pip,
                 tools_for=tools_for, compile_part=compile_part):
    """Install one part if it suits the machine and is not there. Never raises; returns what it did:
    skipped | present | fetched | compiled | missing-tools | failed."""
    if environ.get("FORGE_NO_PARTS") or environ.get(part["skip_env"]) or part["skip_arg"] in argv:
        return "skipped"
    card, target = target_for(part, cards, kind)
    if card is None:
        return "skipped"
    torch_version = installed_version("torch") if torch_version is None else torch_version
    if not torch_version:
        return "skipped"
    state = read_state(here)
    made_for = state.get("installed", {}).get(part["name"])
    if installed(part["module"]) and made_for in (None, torch_version):
        return "present"                        # ours for this PyTorch, or one the user put there
    now = time.time() if now is None else now
    if failed_lately(state, part, torch_version, now):
        return "skipped"

    tag = f"[card] {part['name']}:"
    build = None if environ.get("FORGE_BUILD_PARTS") else build_for(target, sys.platform, sys.version_info, torch_version)
    tools = why = None
    if build is None:
        tools, why = tools_for(torch_version)
    say(f"[card] {card}: {part['what']} ({part['name']}, {part['licence']} licence: {part['project']}).")
    folder = tempfile.mkdtemp(prefix="fp-")
    try:
        if build is not None:
            say(f"{tag} downloading the ready-made copy ({build['size_mb']} MB, once). Set {part['skip_env']}=1 to skip.")
            wheel, did = fetch(build, folder), "fetched"
        elif tools is not None:
            say(f"{tag} there is no ready-made copy for PyTorch {torch_version} on this system, so it is compiled here, "
                f"once. This takes a minute or so. Set {part['skip_env']}=1 to skip.")
            wheel, did = compile_part(part, target, folder, tools, here=here), "compiled"
        else:
            say(f"{tag} there is no ready-made copy for PyTorch {torch_version} on this system. To have it compiled "
                f"here on a later start, install {why}. Forge runs without it.")
            state.setdefault("failed", {})[part["name"]] = dict(torch=torch_version, when=now)
            write_state(state, here)
            return "missing-tools"
        if made_for is not None:
            pip(["uninstall", "-y", part["package"]], quiet=True)
        failed = pip(["install", "--no-deps", "--force-reinstall", wheel], quiet=True)
        if failed:
            raise IOError("pip could not install it: " + failed)
        importlib.invalidate_caches()
        state.setdefault("installed", {})[part["name"]] = torch_version
        state.get("failed", {}).pop(part["name"], None)
        write_state(state, here)
        say(f"{tag} installed. {part['gain']}")
        return did
    except Exception as e:
        say(f"{tag} WARNING: not installed, Forge starts without it: {e}")
        state.setdefault("failed", {})[part["name"]] = dict(torch=torch_version, when=now)
        write_state(state, here)
        return "failed"
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def install_parts(argv=None, environ=None, cards=None, find_cards=nvidia_cards, **how):
    """Install every part that suits this machine. Always returns 0: a part is never worth stopping a start for."""
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    if environ.get("FORGE_NO_PARTS"):
        return 0
    if cards is None:
        # the usual start: every part is there, and asking nvidia-smi for the card would be a third of a second for nothing
        made_for = read_state(how.get("here", HERE)).get("installed", {})
        torch_version = how.get("torch_version") or installed_version("torch")
        there = how.get("installed", module_installed)
        if all(made_for.get(part["name"]) == torch_version and there(part["module"]) for part in PARTS):
            return 0
        cards = find_cards()
    kind = family(cards, environ)
    for part in PARTS:
        install_part(part, cards, kind, argv, environ, **how)
    return 0


# ----------------------------------------------------------------------------- commands

def show(say=tell):
    cards = nvidia_cards()
    kind = family(cards)
    name, note = plan_for(kind, cards)
    for card in cards:
        generation = generation_of(card["name"])
        say(f"card        {card['name']}, {generation['name'] if generation else 'generation not in the table'}, "
            f"{card['memory_mb']} MB, driver {'.'.join(map(str, card['driver'])) or 'unknown'}")
    if not cards:
        say(f"card        none that nvidia-smi reports ({kind})")
    say(f"plan        {name}: {PLANS[name]['what']}" + (f" ({note})" if note else ""))
    for line in driver_too_old(kind, cards):
        say(f"driver      {line}")
    say(f"installed   torch {installed_version('torch') or 'none'}, torchvision {installed_version('torchvision') or 'none'}")
    torch_version = installed_version("torch")
    for part in PARTS:
        suits, target = target_for(part, cards, kind)
        if suits is None:
            say(f"part        {part['name']}: not for this card")
            continue
        have = "installed" if module_installed(part["module"]) else "not installed"
        build = build_for(target, sys.platform, sys.version_info, torch_version)
        tools, why = (None, None) if build else tools_for(torch_version) if torch_version else (None, "PyTorch first")
        way = "a ready-made copy fits" if build else "would be compiled here" if tools else f"cannot be compiled here: needs {why}"
        say(f"part        {part['name']}: {have}; {way}")
    return 0


def build(out, say=tell, cards=None, compile_part=compile_part, tools_for=tools_for, torch_version=None):
    """Compile every part that suits this machine into the folder out, for publishing as ready-made copies.
    Says the row each one needs in its target's builds. Returns 0, or 1 when one did not compile."""
    cards = nvidia_cards() if cards is None else cards
    torch_version = installed_version("torch") if torch_version is None else torch_version
    tools, why = tools_for(torch_version)
    if tools is None:
        say(f"cannot compile here: needs {why}")
        return 1
    os.makedirs(out, exist_ok=True)
    failed = 0
    for part in PARTS:
        card, target = target_for(part, cards, family(cards))
        if card is None:
            say(f"{part['name']}: not for this card")
            continue
        folder = tempfile.mkdtemp(prefix="fp-")
        try:
            wheel = compile_part(part, target, folder, tools)
            kept = os.path.join(out, os.path.basename(wheel))
            shutil.copyfile(wheel, kept)
            say(f"{part['name']} for {', '.join(target['generations'])}: {kept}")
            say(f'    dict(system="{sys.platform}", python=({sys.version_info[0]}, {sys.version_info[1]}), torch="{torch_version}",')
            say(f'         url=f"{{RELEASES}}/<release tag>/{os.path.basename(kept)}",')
            say(f'         sha256="{sha256_of(kept)}", size_mb={os.path.getsize(kept) / 1e6:.1f}),')
        except Exception as e:
            say(f"{part['name']}: {e}")
            failed = 1
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    return failed


def main(argv=None):
    argv = sys.argv if argv is None else argv
    command = argv[1] if len(argv) > 1 else "show"
    if command == "build" and len(argv) > 2:
        return build(argv[2])
    if command == "show":
        return show()
    if command == "torch":
        return install_torch()
    if command == "parts":
        return install_parts(argv)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
