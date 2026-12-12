"""space_edge_fade - fade items out near the top and bottom of the screen.

    a  = smoothstep(0, top * H, y) * smoothstep(0, bottom * H, H - y)
    a' = a + (1 - a) * (1 - activity)     if the whole item is on screen   (resting = fully clear)
    alpha *= a';  culled when a' <= 0
"""
from curves import smoothstep_range
from gfx_core import ItemEffect, Param, register


@register
class EdgeFade(ItemEffect):
    NAME = "space_edge_fade"
    PARAMS = {
        "top": Param(0.15, 0, 0.5, 0.01, "top margin (x screen height)"),
        "bottom": Param(0.15, 0, 0.5, 0.01, "bottom margin (x screen height)"),
    }

    def prepare(self, frame):
        self.frame = frame
        self._H = frame.height
        self._t, self._b = self.top * frame.height, self.bottom * frame.height

    def apply(self, it):
        a = smoothstep_range(0, self._t, it.y) * smoothstep_range(0, self._b, self._H - it.y)
        if it.top >= -0.5 and it.bottom <= self._H + 0.5:
            a += (1 - a) * (1 - it.activity)
        if a <= 0:
            it.visible = False
        it.alpha *= a
        return it
