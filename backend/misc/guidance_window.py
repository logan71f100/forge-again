"""Stop CFG part-way through a run ("Stop CFG at").

With CFG above 1 every sampler step runs the model twice, once for the prompt
and once for the negative prompt. What a picture shows is decided in the early,
noisy part of a run; later steps only refine it. Stopping CFG after that point
lets the rest of the run use one pass a step instead of two.

Measured on Chroma (16 Heun steps, CFG 1.4, three LoRAs, 2080 Ti): stopping at
0.44 gave the same picture with slightly different fine detail in 70 s instead
of 96 s. Leaving CFG out of the *early* steps instead gave a different picture,
which is why there is an end here and no start.
"""


def run_progress(schedule, now):
    """How far through its noise levels a run is when a pass is made at level
    `now`: 0.0 at the first level, rising by one step's worth for each level
    passed.

    `schedule` holds the run's levels, sigmas or timesteps, in any order.
    Samplers that ask twice a step (Heun asks again at the next level) and those
    that ask between levels are placed by the level they ask at.
    """
    if schedule is None:
        return 0.0
    levels = [float(v) for v in schedule]
    if levels and min(levels) == 0.0:
        levels.remove(0.0)  # where the run ends: nothing is asked there
    if not levels:
        return 0.0
    slack = 1e-4 * max(levels)
    return sum(1 for v in levels if v > float(now) + slack) / len(levels)


def cfg_has_ended(cfg_end, schedule, now):
    """Whether a pass at noise level `now` falls after the point where CFG stops.
    None, or 1 and above, means CFG stays on for the whole run."""
    if cfg_end is None or cfg_end >= 1.0:
        return False
    return run_progress(schedule, now) >= cfg_end
