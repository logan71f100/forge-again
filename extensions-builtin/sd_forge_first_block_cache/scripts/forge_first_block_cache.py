from modules import scripts
from modules_forge import main_entry
from backend.misc.first_block_cache import cache as first_block_cache


class FirstBlockCacheForForge(scripts.Script):
    """First Block Cache (TeaCache / WaveSpeed-style step caching).

    Runs only the first transformer block (Flux, Chroma) or the first UNet
    stage (SD1.x, SD2.x, SDXL) and, when its output has barely changed since
    the last fully computed step, reuses that step's cached residual for the
    rest of the network. Typical: 1.3x-2x faster at the same step count, at a
    small cost in fine detail that grows with the threshold. On a card where
    the model does not fit in VRAM the skipped blocks are also skipped
    swap-ins, so the saving is larger than the compute share alone.
    """

    sorting_priority = 13

    def title(self):
        return "First Block Cache (faster sampling: SD, SDXL, Flux, Chroma)"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        # These render in the top bar and serve both tabs, so nothing is drawn here.
        # Without a UI (--nowebui) the same objects still give the API their defaults.
        controls = main_entry.make_speed_boost_controls()
        enabled, threshold, start, end, max_consecutive = controls

        self.infotext_fields = [
            (enabled, lambda d: d.get("fbcache_threshold", None) is not None),
            (threshold, "fbcache_threshold"),
            (start, "fbcache_start"),
            (end, "fbcache_end"),
            (max_consecutive, "fbcache_max_consecutive"),
        ]

        return enabled, threshold, start, end, max_consecutive

    def process_before_every_sampling(self, p, *script_args, **kwargs):
        # called once per sampling pass (twice with hires fix): reconfiguring
        # also resets the cache, so a pass never reuses the other pass's residuals
        enabled, threshold, start, end, max_consecutive = script_args

        if not enabled:
            first_block_cache.disable()
            return

        first_block_cache.configure(
            True,
            threshold=threshold,
            start=start,
            end=end,
            max_consecutive=max_consecutive,
        )

        p.extra_generation_params.update(
            dict(
                fbcache_threshold=threshold,
                fbcache_start=start,
                fbcache_end=end,
                fbcache_max_consecutive=max_consecutive,
            )
        )

    def postprocess(self, p, processed, *args):
        if first_block_cache.enabled:
            print(first_block_cache.summary())
        first_block_cache.disable()
