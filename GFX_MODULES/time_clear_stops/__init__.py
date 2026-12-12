"""time_clear_stops - slot-machine reels that always stop on whole rows.

Time-based schedule (so the stop length is guaranteed, not just a fraction of speed):
    T       = rows / |v|                    time a full step takes at velocity v (rows/s)
    hold_t  = max(hold * T, min_hold)       stopped time, at least min_hold seconds
    glide_t = (1 - hold) * T
    g       = clamp((t_in_step - hold_t) / glide_t)        overall glide progress 0..1
    p       = rows * (k + dir * curve(g))                  k = completed steps

Per reel c of `cols` (reels may spin different whole-row distances m_c and offsets o_c):
    g_c      = clamp((g - stagger * c / (cols - 1)) / (1 - stagger))   staggered stopping
    p_c      = m_c * (k + dir * curve(g_c)) + o_c
    activity = sin(pi * g_c)        0 at rest -> chained ItemEffects draw the reel clean
Integer m_c, o_c and k  =>  every stop lands on whole rows.
At v = 0 the reels freeze where they are (no snap back).

Signal: velocity (rows/s) -> position (rows). Stateful. Use reel() for per-column output.
"""
import math

from curves import GLIDE_CURVES, clamp
from gfx_core import Param, SignalStage, register


@register
class ClearStops(SignalStage):
    NAME = "time_clear_stops"
    PARAMS = {
        "rows": Param(1.0, 1, 20, 1, "rows per step"),
        "hold": Param(0.6, 0, 0.95, 0.01, "hold fraction of a step at current speed"),
        "min_hold": Param(2.0, 0, 30, 0.1, "minimum stop time (s)"),
        "stagger": Param(0.0, 0, 0.9, 0.01, "reels stop one after another (0 = together)"),
        "curve": Param("smoothstep", choices=tuple(GLIDE_CURVES), doc="glide easing"),
    }

    def __init__(self, enabled=True, **params):
        super().__init__(enabled=enabled, **params)
        self.reset()

    def reset(self, value=0.0):
        """`value` = current position (rows) to start from; snapped to the nearest step."""
        self.k = round(value / self.rows)
        self.t_in = 0.0
        self.dir = 1
        self.glide = 0.0

    def step(self, v, frame):
        rows_per_s = abs(v)
        if rows_per_s > 1e-9:
            T = self.rows / rows_per_s
            hold_t = max(self.hold * T, self.min_hold)
            glide_t = max(1e-3, (1 - self.hold) * T)
            if self.t_in < hold_t <= self.t_in + frame.dt:   # leaving the stop: commit direction
                self.dir = 1 if v > 0 else -1
            self.t_in += frame.dt
            if self.t_in >= hold_t + glide_t:
                self.k += self.dir
                self.t_in = 0.0
            self.glide = clamp((self.t_in - hold_t) / glide_t)
        return self.rows * (self.k + self.dir * GLIDE_CURVES[self.curve](self.glide))

    def reel(self, c, cols, speed=1.0, offset=0.0):
        """(position, activity) for reel c. speed/offset come from e.g. space_parallax."""
        stagger = self.stagger if cols > 1 else 0.0
        g = clamp((self.glide - stagger * c / max(1, cols - 1)) / (1 - stagger))
        m = round(self.rows * speed)
        return m * (self.k + self.dir * GLIDE_CURVES[self.curve](g)) + round(offset), math.sin(math.pi * g)
