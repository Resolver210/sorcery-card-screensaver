"""space_perspective_tilt - the screen as a plane tilted away from the viewer.

Distance up the plane from the bottom edge z = H - y; vanishing point vp (screen y):
    d  = H - vp
    k  = d / (kappa * z + d)                  perspective scale (1 at the bottom edge)
    y' = H - d * (1 - k)                      -> vp as z -> infinity, slope 1 at the bottom
    x' = cx + (x - cx) * k,  w' = w * k
Edges are mapped separately, so far rows compress smoothly. expand_range() adds `depth`
extra rows above the screen so the plane recedes all the way to the vanishing point.
Blended by item.activity.
"""
from gfx_core import ItemEffect, Param, register


@register
class PerspectiveTilt(ItemEffect):
    NAME = "space_perspective_tilt"
    PARAMS = {
        "vp": Param(0.1, -2, 0.9, 0.01, "vanishing point (x screen height)"),
        "kappa": Param(1.0, 0.1, 5, 0.01, "depth compression"),
        "depth": Param(10.0, 0, 40, 1, "extra rows generated above the screen"),
    }

    def prepare(self, frame):
        self.frame = frame
        self._H = frame.height
        self._d = frame.height - self.vp * frame.height

    def _warp(self, y):
        d = self._d
        k = d / max(d * 0.02, self.kappa * (self._H - y) + d)
        return self._H - d * (1 - k), k

    def expand_range(self, v0, v1, frame):
        return v0 - self.depth * frame.extra.get("row_h", frame.height / 2), v1

    def apply(self, it):
        a = it.activity
        if a <= 0:
            return it
        yt, yb = it.top, it.bottom
        wt, _ = self._warp(yt)
        wb, _ = self._warp(yb)
        _, k = self._warp(it.y)
        wt, wb = yt + (wt - yt) * a, yb + (wb - yb) * a
        k = 1 + (k - 1) * a
        it.y, it.h = (wt + wb) / 2, wb - wt
        it.x = self.frame.cx + (it.x - self.frame.cx) * k
        it.w *= k
        if it.h < 1:
            it.visible = False
        return it
