"""time_pause_glide - quantise a continuous position into "hold, then glide" steps.

With N rows per step and hold fraction h:
    q = p / N,  k = floor(q),  f = q - k
    f' = 0                         if f < h
       = curve((f - h) / (1 - h))  otherwise
    p' = N * (k + f')
Direction-agnostic (works while reversing). Speed still sets how long each cycle takes.

Signal: position -> position. Stateless.
"""
import math

from curves import GLIDE_CURVES
from gfx_core import Param, SignalStage, register


@register
class PauseGlide(SignalStage):
    NAME = "time_pause_glide"
    PARAMS = {
        "hold": Param(0.6, 0, 0.95, 0.01, "fraction of each step spent stopped"),
        "rows": Param(1.0, 1, 20, 1, "position units per step"),
        "curve": Param("smoothstep", choices=tuple(GLIDE_CURVES), doc="glide easing"),
    }

    def step(self, p, frame):
        n, hold = self.rows, self.hold
        q = p / n
        k = math.floor(q)
        f = q - k
        f = 0.0 if f < hold else GLIDE_CURVES[self.curve]((f - hold) / (1 - hold))
        return n * (k + f)
