"""Physical Hb calibration for the retained fixed-span tokenizer input."""

import math


def hb_native_scale(site_scale, task_gain):
    """Return native Hb units per tokenizer unit from a fixed panel site scale."""
    gain = float(task_gain)
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("the retained Hb task gain must be positive and finite")
    return site_scale / gain
