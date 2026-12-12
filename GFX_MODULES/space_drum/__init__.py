"""space_drum - items wrapped around a horizontal rotating cylinder (orthographic).

For screen y, with R = radius * H / 2 and u = clamp((y - H/2) / R, -pi/2, pi/2):
    y' = H/2 + R sin(u)                         edges mapped separately -> height compresses
    s  = 1 - pinch * (1 - cos(u))               width scale toward the screen centre
    x' = cx + (x - cx) * s
Rows beyond +-pi/2 collapse to zero height (the back of the drum) and are culled.
Blended by item.activity.
"""
import math

from gfx_core import HALF_PI, ItemEffect, Param, register


@register
class Drum(ItemEffect):
    NAME = "space_drum"
    PARAMS = {
        "radius": Param(1.0, 0.3, 4, 0.01, "radius (x half screen height)"),
        "pinch": Param(0.0, 0, 1, 0.01, "width pinch toward the edges"),
    }

    def prepare(self, frame):
        self.frame = frame
        self._R = self.radius * frame.height / 2
        self._mid = frame.height / 2

    def _warp(self, y):
        u = max(-HALF_PI, min(HALF_PI, (y - self._mid) / self._R))
        return self._mid + self._R * math.sin(u), 1 - self.pinch * (1 - math.cos(u))

    def expand_range(self, v0, v1, frame):
        R = self.radius * frame.height / 2
        return min(v0, frame.height / 2 - HALF_PI * R), max(v1, frame.height / 2 + HALF_PI * R)

    def apply(self, it):
        a = it.activity
        if a <= 0:
            return it
        yt, yb = it.top, it.bottom
        wt, _ = self._warp(yt)
        wb, _ = self._warp(yb)
        _, s = self._warp(it.y)
        wt, wb = yt + (wt - yt) * a, yb + (wb - yb) * a
        s = 1 + (s - 1) * a
        it.y, it.h = (wt + wb) / 2, wb - wt
        it.x = self.frame.cx + (it.x - self.frame.cx) * s
        it.w *= s
        if it.h < 1:
            it.visible = False
        return it
