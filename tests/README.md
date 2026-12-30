# Pre-merge test harness

Run this on `testing` before folding it into `main`. Every tier but the UI one
is plain stdlib, so it works anywhere Forge itself runs; the UI tier needs
Playwright and skips itself when it isn't installed.

Day to day on `testing`, targeted checks are enough — a syntax pass, a `--static`
run, a browser spot-check. The full suite is the **fold gate**: run it before
merging into `main`, not per commit.

```
run-tests.bat                          # Windows, everything
python tests/run_tests.py              # everything (~5 min)
python tests/run_tests.py --static     # tier 1 only (~1 s)
python tests/run_tests.py --boot       # tier 2 only
python tests/run_tests.py --ui         # tier 5 only (browser; needs playwright)
python tests/run_tests.py --gpu        # tier 3 only (needs a free GPU)
python tests/run_tests.py --clean      # tier 4 only
python tests/run_tests.py --quick      # static + clean, no server start
python tests/run_tests.py --all-modes  # also generate in every mode (a minute each)
python tests/run_tests.py --deep       # also exercise the portable-git bootstrap
python tests/run_tests.py --list       # show checks, run nothing
```

Exit code is non-zero if anything failed, so it can gate a merge. On a pass it
prints `All good -- safe to fold testing into main.`

Redirect the output if you want to read it as it goes: Python buffers stdout
through a pipe, so `python -u` is what gives you live progress rather than
everything at the end.

## Tier 1 — static (~1 s, no GPU)

| Check | Catches |
|---|---|
| `syntax` | Any maintained `.py` that no longer compiles. Vendored trees are excluded. |
| `deps` | New dependency conflicts. `ACCEPTED_CONFLICTS` in the runner lists the ones we've knowingly taken; anything else fails. This is the guard against a transitive install quietly bumping a pinned package. |
| `json` | Malformed JSON, and **UTF-8 BOMs** — a BOM in `config.json` makes Forge fail to read it and silently reset every setting to defaults. |
| `eol` | `.bat` that isn't CRLF (cmd misparses labels) and `.sh` that isn't LF (bash rejects it). |
| `privacy` | Personal or generated files becoming tracked by git — `config.json`, `outputs/`, `extra-args.txt` and friends. |
| `unit` | The First Block Cache protocol (`tests/unit/test_first_block_cache.py`) and the ported solvers (`tests/unit/test_samplers.py`) — pure-torch unit tests on CPU. Skips when torch is not importable, so run this tier from the venv to get it. |
| `pins` | Installed versions drifting from the `==` pins. Extension installers run on every startup and pull packages past their caps, so this drifts silently on a working machine. |
| `classify` | The model downloader sorting a file into the wrong folder. Cases include the real regressions: `Kataragi_inpaintXL` (a ControlNet the "xl" rule used to claim as a checkpoint), `ae.safetensors` (the Flux VAE, which contains no "vae"), and the `JuggernautXL`-style names that broke when the XL match was made too strict. |
| `error-tips` | A recognizable runtime error losing its plain-language tip, and the tip losing the field it highlights. |
| `hints` | The `generation_hints` rule registry and `error_tips.register_tip` staying usable — these exist so failure messages can be extended without touching the generation path. |
| `session` | The saved session growing back into a copy of the whole page. Asserts the pruning drops values that only look different from their `ui-config.json` default (`"1"` vs `1.0`, a slider quantized to its step, an empty multiselect vs `[]`), drops a tab nothing was configured in (restoring one *builds* it), and never alters or loses a value the user actually changed. |
| `filesafety` | The downloader's move/delete escaping their folder or clobbering files. Asserts path traversal is rejected, a move never overwrites an existing destination, and delete removes exactly the target. |
| `dl-e2e` | The download path end to end: actually fetches a file and confirms it lands in the right folder. |

## Tier 2 — boot (~15 s, no GPU needed)

Starts the real server on a spare port and interrogates it. **It uses its own
config fixture, copied to a temp file — your real `config.json` is never read
or written.**

| Check | Catches |
|---|---|
| `boot` | The server failing to start at all. |
| `no tracebacks` | Any exception during startup. Missing extension dependencies show up exactly this way. |
| `all scripts load` | `Error loading script` / callback failures, which Forge otherwise prints and carries on from. |
| `core options round-trip` | A core setting being renamed, dropped, or silently reset — the fixture uses deliberately non-default values, so a match proves the server really read them. |
| `settings survive a lifecycle` | Options being pruned from the config file across a start/stop, including extension options. |
| `sd-models responds` | The API not coming up with the UI. |

## The config fixture

`tests/fixtures/test-config.json` is the harness's own config. Values are
non-default on purpose — if the server ignored the file, the round-trip check
would see defaults and fail.

Add a `"key": value` entry there to bring another option under test. Core
options are additionally verified through `/sdapi/v1/options`; extension
options are verified for persistence only, because **Forge does not expose
extension-registered settings through that endpoint at all**. That was confirmed
against a real 425-key config: 33 `replacer_*` and 14 `forge_ai_*` options were
present in the file and absent from the API response. It's long-standing Forge
behaviour rather than a regression, so the harness works with it instead of
failing on it.

## Tier 3 — GPU (~60 s, needs a free GPU)

Asserts images are **correct**, not merely that the endpoint returned 200. One
server session is shared, so the checkpoint load is paid once.

| Check | Catches |
|---|---|
| `txt2img size` | The requested resolution being ignored. |
| `not blank` | Black frames / VAE overflow — a 200 with a useless image. |
| `same seed` | Seed handling regressions. Compared with a tolerance, not byte-equality: Forge offloads dynamically, so an identical request can land a few LSBs apart under VRAM pressure. A real regression moves the mean diff into the tens. |
| `hires fix` | Hires returning the base resolution or a wrong aspect. Found a live bug: every API hires request 500'd. |
| `inpaint` | A mask being **ignored or inverted**. Compares the masked region against the untouched one, so a plausible-but-wrong image still fails. This is the operation Replacer is built on. |
| `img2img` | The input being passed through unchanged. |
| `generation hints` | Hints stopping at the console instead of reaching the user — asserts a rule fires and its text arrives in the result's `comments`, which is what the UI renders under the image. |
| `deepbooru` | The interrogator returning nothing, which is how its model-loading breaks present. |
| `every mode` | `--all-modes` only: generates in every mode that has a checkpoint, so an sd- or flux-specific break shows up while you're working in xl. |

## Tier 4 — clean install (~30 s)

| Check | Catches |
|---|---|
| `guards` | The launchers losing their git bootstrap, exit-code check, or `pause` — the regression that made `start.bat` exit silently. |
| `urls` | Link rot in the hardcoded Python/MinGit downloads. Invisible on a working machine, fatal on a new one. |
| `release` | Boots the server from a `git archive` export — no `.git`, no dev files — which is what a downloader actually runs. Verified to fail when the "fatal: not a git repository" fix is reverted. Note it exports **committed HEAD**, so an uncommitted fix looks broken here. |
| `gitboot` | `--deep` only: fetches portable git with git hidden and clones with it. |

## Tier 5 — UI (browser)

Uses the page through Playwright (`pip install playwright && playwright install
chromium`; the tier skips itself if it isn't installed). The checks are in
[`ui_checks.py`](ui_checks.py), which can also be pointed at a server that is
already running: `python tests/ui_checks.py http://127.0.0.1:7860`.

| Group | Catches |
|---|---|
| `typing`, `last_session` | A control that loses its value, and settings that are gone after a refresh or in a new window. |
| `panels` | A panel such as Hires. fix that does not switch its feature on and off; an error that does not point at its control. |
| `every_tab` | A tab that cannot be built, or that comes up with every field disabled. |
| `Send to ...` | Send-to losing the picture or the settings, for all four destinations, each in a page where that tab was never opened. |
| `canvas` | A picture that is shown but never reaches the server; detect-size; sub-tab numbers, which decide what kind of img2img runs. |
| `networks` | Cards missing, or a search that does not filter. |
| `modes` | The sd/xl/flux switch keeping the size, sampler or checkpoint list of the mode before. |
| `profiles` | A saved profile that is not applied or cannot be deleted. |
| `generate` | Pressing Generate without a picture arriving, and two visitors getting each other's. Needs an SD checkpoint. |

Every group has a page of its own, so it can leave things as they are. An error in
the page's scripts anywhere fails `no errors in the page's scripts`.

## Not covered yet

Deliberate gaps, in rough priority order:

- **Docker image** — building and booting the container as part of the suite.
- **Extension surfaces** — Replacer and Segment Anything have their own tabs and
  neither is driven by the UI tier.

## Adding a check

Write a function that calls `record(name, PASS|FAIL|SKIP, detail)`, then add it
to `CHECKS` under the right tier. A check that raises is reported as a failure
rather than taking the run down.
