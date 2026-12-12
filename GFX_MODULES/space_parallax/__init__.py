"""space_parallax - per-column scroll speed and phase.

    s_c = 1 + spread * (2 c / (cols - 1) - 1)        speeds from 1 - spread to 1 + spread
    s_c = -s_c for odd c                             (alternate directions)
    p_c = s_c * p + c * phase                        column scroll position (rows)

Layout helper (KIND "layout"): call speeds(cols) / positions(p, cols). With
time_clear_stops, pass speeds()[c] and c * phase into ClearStops.reel() instead.
"""
from gfx_core import Module, Param, register


@register
class Parallax(Module):
    NAME = "space_parallax"
    KIND = "layout"
    PARAMS = {
        "spread": Param(0.3, 0, 2, 0.01, "speed spread across columns"),
        "alternate": Param(False, doc="odd columns scroll the other way"),
        "phase": Param(0.0, -3, 3, 0.01, "position offset per column (rows)"),
    }

    def speeds(self, cols):
        if not self.enabled:
            return [1.0] * cols
        s = [1 + self.spread * ((c / (cols - 1) - 0.5) * 2 if cols > 1 else 0) for c in range(cols)]
        if self.alternate:
            s = [v if c % 2 == 0 else -v for c, v in enumerate(s)]
        return s

    def offsets(self, cols):
        return [c * self.phase if self.enabled else 0.0 for c in range(cols)]

    def positions(self, p, cols):
        return [s * p + o for s, o in zip(self.speeds(cols), self.offsets(cols))]
