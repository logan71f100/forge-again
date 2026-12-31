"""Run tracing for picking a slow or odd generation apart. Off unless Forge is
started with --debug.

What it records, for every generation:

- a timeline of the stages (reading the prompt, loading and unloading models,
  every pass through the model, the last step) with how long each took;
- card memory at each of those moments: what the driver reports free, what
  Windows counts as used on the card ("dedicated") and what has gone to
  system memory ("shared", which also holds pinned memory);
- the decisions made along the way and the numbers behind them (how much of
  a model went on the card, whether prompt and negative prompt ran together,
  whether a pass was skipped by First Block Cache, how the last step was
  done).

At the end of a run it prints a summary, names the passes that were much
slower than the rest, and writes the whole trace to debug-runs/ as one JSON
object per line.

Nothing about the picture itself is recorded: no prompt text, no image data.

Use:
    with debug_trace.span('pass', batch=2): ...      # a timed stage
    debug_trace.add(skipped=True)                    # a fact about the open stage
    debug_trace.count('sent_mb', 12.5)               # a running total on the open stage
    debug_trace.note('unload', model='KModel')       # something that happened at a moment

Every one of these returns at once when tracing is off.
"""
import contextlib
import json
import os
import statistics
import sys
import threading
import time

from backend.args import args

enabled = bool(getattr(args, 'debug', False))

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDER = os.path.join(ROOT, 'debug-runs')
KEEP_FILES = 40
SLOW_PASS = 1.5         # a pass this many times the fastest of its size is reported as slow
SAMPLE_SECONDS = 0.5

events = []
open_spans = []
run = None
lock = threading.Lock()


# -- Windows' own view of the card ------------------------------------------

class WindowsGpuMemory:
    """Dedicated and shared GPU memory as Task Manager shows them, read from
    Windows' performance counters. torch cannot see either: its own numbers
    stop at what it allocated, and whether that sits on the card or has been
    moved to system memory is the driver's business."""

    COUNTERS = {
        'dedicated_mb': r'\GPU Adapter Memory(*)\Dedicated Usage',
        'shared_mb': r'\GPU Adapter Memory(*)\Shared Usage',
    }

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        self.ctypes = ctypes
        self.pdh = ctypes.WinDLL('pdh')

        class Value(ctypes.Structure):
            _fields_ = [('status', wintypes.DWORD), ('large', ctypes.c_longlong)]

        class Item(ctypes.Structure):
            _fields_ = [('name', wintypes.LPWSTR), ('value', Value)]

        self.Item = Item
        self.query = wintypes.HANDLE()
        self.pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)]
        self.pdh.PdhAddEnglishCounterW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)]
        self.pdh.PdhCollectQueryData.argtypes = [wintypes.HANDLE]
        self.pdh.PdhGetFormattedCounterArrayW.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)) != 0:
            raise OSError('PdhOpenQuery failed')
        self.handles = {}
        for name, path in self.COUNTERS.items():
            handle = wintypes.HANDLE()
            if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(handle)) != 0:
                raise OSError('no counter ' + path)
            self.handles[name] = handle
        self.read()

    def read(self):
        """The busiest adapter's numbers, in MB."""
        ctypes = self.ctypes
        from ctypes import wintypes
        if self.pdh.PdhCollectQueryData(self.query) != 0:
            return {}
        out = {}
        for name, handle in self.handles.items():
            size, count = wintypes.DWORD(0), wintypes.DWORD(0)
            self.pdh.PdhGetFormattedCounterArrayW(handle, 0x400, ctypes.byref(size), ctypes.byref(count), None)
            if size.value == 0:
                continue
            buffer = ctypes.create_string_buffer(size.value)
            if self.pdh.PdhGetFormattedCounterArrayW(handle, 0x400, ctypes.byref(size), ctypes.byref(count), buffer) != 0:
                continue
            items = ctypes.cast(buffer, ctypes.POINTER(self.Item))
            out[name] = round(max(items[i].value.large for i in range(count.value)) / 1048576)
        return out


latest_gpu = {}


def sample_gpu_forever(reader):
    global latest_gpu
    while True:
        try:
            latest_gpu = reader.read()
        except Exception:
            return
        time.sleep(SAMPLE_SECONDS)


def start():
    """Called once at startup."""
    if not enabled:
        return
    os.makedirs(FOLDER, exist_ok=True)
    if sys.platform == 'win32':
        try:
            threading.Thread(target=sample_gpu_forever, args=(WindowsGpuMemory(),), daemon=True, name='debug-gpu-memory').start()
        except Exception as e:
            print(f'[debug] Windows GPU memory counters are not available ({e}); the trace will have torch\'s numbers only.')
    print(f'[debug] Run tracing is on. Each generation prints a summary and writes its trace to {FOLDER}')


# -- recording ----------------------------------------------------------------

def memory():
    """Card memory right now. Cheap: no synchronisation with the card."""
    out = dict(latest_gpu)
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out['driver_free_mb'] = round(free / 1048576)
            out['torch_mb'] = round(torch.cuda.memory_allocated() / 1048576)
    except Exception:
        pass
    return out


def note(kind, **fields):
    """Something that happened at one moment."""
    if not enabled:
        return
    with lock:
        events.append(dict(t=round(time.perf_counter(), 3), kind=kind, **fields, mem=memory()))


@contextlib.contextmanager
def span(kind, **fields):
    """A stage with a start and an end. Facts can be added while it is open."""
    if not enabled:
        yield None
        return
    record = dict(t=round(time.perf_counter(), 3), kind=kind, **fields)
    outer = open_spans[-1] if open_spans else None
    open_spans.append(record)
    try:
        yield record
    except BaseException:
        record['cut_short'] = True  # Interrupt lands in the middle of a pass
        raise
    finally:
        open_spans.remove(record)
        if kind == 'pass':
            wait_for_card()
        record['seconds'] = round(time.perf_counter() - record['t'], 3)
        record['mem'] = memory()
        if outer is not None:
            # so that a stage's own time can be told from what happened inside it
            record['inside'] = outer['kind']
            outer['inner_seconds'] = round(outer.get('inner_seconds', 0) + record['seconds'], 3)
        with lock:
            events.append(record)


def wait_for_card():
    """A pass is only over when the card has finished it; without this its
    time would be charged to whatever comes next."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def add(**fields):
    """Facts about the innermost open stage."""
    if enabled and open_spans:
        open_spans[-1].update(fields)


def count(name, value):
    """A running total on the innermost open stage."""
    if enabled and open_spans:
        open_spans[-1][name] = round(open_spans[-1].get(name, 0) + value, 3)


def peak(name, value):
    """A running maximum on the innermost open stage."""
    if enabled and open_spans:
        open_spans[-1][name] = max(open_spans[-1].get(name, 0), value)


# -- one generation -----------------------------------------------------------

def begin_run(**settings):
    global run
    if not enabled:
        return
    with lock:
        events.clear()
    run = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), t=time.perf_counter(), **settings)
    note('run starts')


def end_run(stopped_early=False):
    global run
    if not enabled or run is None:
        return
    note('run ends')
    if stopped_early:
        run['stopped_early'] = True
    seconds = time.perf_counter() - run.pop('t')
    with lock:
        trace = list(events)
    try:
        for line in summary(run, trace, seconds):
            print('[debug] ' + line)
        path = os.path.join(FOLDER, 'run-' + run['started'].replace('-', '').replace(':', '').replace(' ', '-') + '.jsonl')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(dict(kind='run', seconds=round(seconds, 2), **run)) + '\n')
            for e in sorted(trace, key=lambda e: e['t']):
                f.write(json.dumps(e, default=str) + '\n')
        print(f'[debug]   full trace: {path}')
        forget_old_files()
    except Exception as e:
        print(f'[debug] could not write the trace: {e!r}')
    run = None


def forget_old_files():
    files = sorted(f for f in os.listdir(FOLDER) if f.startswith('run-') and f.endswith('.jsonl'))
    for name in files[:-KEEP_FILES]:
        os.remove(os.path.join(FOLDER, name))


def summary(settings, trace, seconds):
    """The lines printed after a run. Kept free of side effects so it can be tested."""
    def total(kind):
        # a stage's own time: a model loaded while the prompt is read counts as loading
        return sum(e.get('seconds', 0) - e.get('inner_seconds', 0) for e in trace if e['kind'] == kind)

    passes = [e for e in trace if e['kind'] == 'pass']
    computed = [e for e in passes if not e.get('skipped') and not e.get('cut_short')]
    lines = ['run: ' + ', '.join(f'{k} {v}' for k, v in settings.items() if k not in ('started', 'stopped_early')) + f' -- {seconds:.1f} s']
    if settings.get('stopped_early'):
        lines.append('  STOPPED EARLY (interrupted or skipped): the numbers cover only the part that ran')

    stages = [('reading the prompt', total('prompt')), ('loading models', total('load')), ('unloading models', total('unload')),
              ('sampling', total('pass')), ('last step (decode)', total('decode'))]
    for name, s in stages:
        if s:
            lines.append(f'  {name:<20}{s:7.1f} s')
    lines.append(f'  {"everything else":<20}{max(seconds - sum(s for _, s in stages), 0):7.1f} s')

    for e in trace:
        if e['kind'] == 'load':
            lines.append(f"  loaded {e.get('model')}: {e.get('on_card_mb', 0):.0f} MB on the card, {e.get('waiting_mb', 0):.0f} MB waiting in system memory"
                         + (' (pinned)' if e.get('pinned') else '') + f", {e.get('seconds', 0):.1f} s")

    slow = []
    if computed:
        times = [e['seconds'] for e in computed]
        median = statistics.median(times)
        # Against the fastest pass of the same size, not the median: when the
        # card overflows early, most of the run is slow and the median with it.
        fastest = {}
        for e in computed:
            alike = (e.get('batch', 1), tuple(e.get('latent', ())))
            fastest[alike] = min(fastest.get(alike, e['seconds']), e['seconds'])
        slow = [e for e in computed if e['seconds'] > fastest[(e.get('batch', 1), tuple(e.get('latent', ())))] * SLOW_PASS]
        together = sum(1 for e in computed if e.get('batch', 1) > 1)
        cut_short = sum(1 for e in passes if e.get('cut_short'))
        lines.append(f'  passes: {len(passes)} in all, {sum(1 for e in passes if e.get("skipped"))} skipped by First Block Cache, {len(computed)} computed '
                     f'(median {median:.2f} s, fastest {min(times):.2f} s, slowest {max(times):.2f} s)'
                     + (f'; {together} ran prompt and negative prompt together' if together else '')
                     + (f'; {cut_short} cut short by Interrupt or Skip' if cut_short else ''))

    with_memory = [e for e in trace if e.get('mem')]
    dedicated = [e['mem']['dedicated_mb'] for e in with_memory if 'dedicated_mb' in e['mem']]
    if dedicated:
        lines.append(f'  card memory in use, as Windows counts it: {min(dedicated)} to {max(dedicated)} MB')
    sampling = [e for e in passes if 'shared_mb' in e.get('mem', {})]
    if sampling:
        start = sampling[0]['mem']['shared_mb']
        most = max(sampling, key=lambda e: e['mem']['shared_mb'])
        grew = most['mem']['shared_mb'] - start
        # Other programs move this figure by 100 MB or so on their own. It is an
        # overflow when passes slowed down with it, or when it is too much to be them.
        if grew > 64 and (slow or grew > 256):
            lines.append(f'  OVERFLOW: {grew} MB more went to system memory while sampling (first seen at pass '
                         f'{next(i for i, e in enumerate(passes, 1) if e in sampling and e["mem"]["shared_mb"] - start > 64)})')
    if slow:
        numbers = ', '.join(str(passes.index(e) + 1) for e in slow[:12]) + (' ...' if len(slow) > 12 else '')
        lines.append(f'  SLOW PASSES (over {SLOW_PASS}x the fastest of their size): {len(slow)} -- pass {numbers}')
    return lines
