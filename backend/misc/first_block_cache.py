"""First Block Cache (FBCache): skip most of a diffusion model's forward pass
when the step is predicted to change little.

The idea (TeaCache / WaveSpeed "First Block Cache"): run only the first
transformer block (or the first UNet input stage), compare its residual with
the residual seen on the previous computed step, and if the relative change is
below a threshold assume the rest of the network would also change little --
reuse the cached residual of the remaining blocks instead of computing them.
On a low-VRAM card this also skips the weight swap-ins for every block that is
not run, which is where most of the wall-clock goes when the model does not
fit.

State lives in one process-wide cache (Forge runs one generation at a time).
The script in extensions-builtin/sd_forge_first_block_cache configures it per
run and resets it before every sampling pass, so hires-fix passes never see
residuals from the first pass.

Cond and uncond may arrive in one batched call or as separate calls at the
same timestep. The sampler says which prompts the coming pass carries
(`stream`), and calls are numbered within a timestep per stream, so a slot is
only ever compared with the same prompts' slot of the step before. Numbering
every call in one row is not enough: when the negative prompt is left out for
part of a run (CFG 1 steps, "Ignore negative prompt during early sampling",
NGMS) the prompt would land in the negative prompt's slot and be given its
saved result -- a wrong picture, or a crash where the two have a different
number of text tokens. A mismatch that remains (different batch shape, a
different number of tokens) just computes the step in full -- the cache can
only skip work, never produce output from the wrong stream.

Heun asks twice at each noise level: once to finish a step, once to start the
next. The second of the two is far closer to the first (about 2% apart on
Chroma) than either is to the same pass one step back (about 10%), so it is
compared with the pass just made and takes its result. A run that has such
pairs skips only those: adding skips from the step before on top cost three
times the picture change for no extra speed (Chroma, 16 steps). Pairs wait
for `start` like every other skip: before it they are harmless on Chroma but
move the composition on Flux and SDXL.
"""
import torch

from backend.misc import debug_trace


class FirstBlockCache:
    def __init__(self):
        self.enabled = False
        self.threshold = 0.12
        self.start = 0.0
        self.end = 1.0
        self.max_consecutive = -1
        self.reset()

    def configure(self, enabled, threshold=0.12, start=0.0, end=1.0, max_consecutive=-1):
        self.enabled = bool(enabled)
        self.threshold = float(threshold)
        self.start = float(start)
        self.end = float(end)
        self.max_consecutive = int(max_consecutive)
        self.reset()

    def disable(self):
        self.enabled = False
        self.reset()

    def reset(self):
        self.entries = {}
        self.last_t = None
        self.stream = None  # which prompts the coming pass carries; the sampler sets it
        self.seen = {}      # stream -> calls so far at this timestep
        self.paired = set() # streams the sampler asks for twice at one noise level
        self.hits = 0
        self.calls = 0

    # -- per-forward protocol ---------------------------------------------

    def begin_call(self, progress, t_key):
        """Called once per model forward. `progress` is 0.0 at pure noise and
        1.0 at the end of sampling; `t_key` identifies the timestep (its value
        as a float) so calls within one step can be numbered.

        Returns a slot key, or None when the cache must not be used for this
        call (disabled, or outside the configured progress window)."""
        if not self.enabled:
            return None
        if self.last_t is None or t_key != self.last_t:
            if self.last_t is not None and t_key > self.last_t:
                # timesteps only decrease within a run: a jump back up means a
                # new sampling pass started without reset() -- drop everything
                self.entries = {}
            self.last_t = t_key
            self.seen = {}
        index = self.seen.get(self.stream, 0)
        self.seen[self.stream] = index + 1
        self.calls += 1
        if progress < self.start or progress > self.end:
            return None
        return (self.stream, index)

    def should_use_cache(self, key, first_residual, tag=None):
        """Decide from the first block's residual whether the rest of the
        network can be skipped. On a miss the new residual becomes the
        reference; on a hit the reference is kept, so drift accumulates until
        it crosses the threshold (this is what bounds the error). `tag` names
        what else is at work in this pass, such as a ControlNet or the number
        of text tokens: once that changes, the cached result no longer applies."""
        if key is None:
            return False

        def fits(e):
            return e is not None and e['hidden_residual'] is not None and e['first_residual'].shape == first_residual.shape and e['tag'] == tag

        pair = self.entries.get((key[0], key[1] - 1))
        if fits(pair) and pair['t'] == self.last_t:             # computed in full a moment ago, at this noise level
            diff = relative_l1_distance(pair['first_residual'], first_residual)
            debug_trace.add(cache_change=round(diff, 4), cache_limit=self.threshold, same_noise_level=True)
            if diff < self.threshold:
                # only a real match marks the run: a batch computed in two parts also asks twice, for different pictures
                self.paired.add(key[0])
                self.entries[key] = dict(pair)
                self.hits += 1
                debug_trace.add(skipped=True)
                return True
        entry = self.entries.get(key)
        if not fits(entry):
            self.entries[key] = {'first_residual': first_residual, 'hidden_residual': None, 'hits': 0, 'tag': tag, 't': self.last_t}
            return False
        if key[0] in self.paired or self.max_consecutive >= 0 and entry['hits'] >= self.max_consecutive:
            entry.update(first_residual=first_residual, hits=0, t=self.last_t)
            return False
        prev = entry['first_residual']
        diff = relative_l1_distance(prev, first_residual)
        debug_trace.add(cache_change=round(diff, 4), cache_limit=self.threshold)
        if diff < self.threshold:
            entry['hits'] += 1
            self.hits += 1
            debug_trace.add(skipped=True, skips_in_a_row=entry['hits'])
            return True
        entry.update(first_residual=first_residual, hits=0, t=self.last_t)
        return False

    def store(self, key, hidden_residual):
        if key is None:
            return
        entry = self.entries.get(key)
        if entry is not None:
            entry['hidden_residual'] = hidden_residual

    def apply(self, key, hidden):
        return hidden + self.entries[key]['hidden_residual']

    def summary(self):
        if self.calls == 0:
            return "First Block Cache: no forward passes recorded"
        return f"First Block Cache: skipped {self.hits} of {self.calls} model forward passes ({100.0 * self.hits / self.calls:.0f}%)"


def relative_l1_distance(prev, cur):
    """mean|cur - prev| / mean|prev|, computed in float32 so fp16 residuals do
    not overflow the reduction."""
    prev32 = prev.float()
    denom = prev32.abs().mean()
    if denom == 0:
        return float('inf')
    return ((cur.float() - prev32).abs().mean() / denom).item()


cache = FirstBlockCache()
