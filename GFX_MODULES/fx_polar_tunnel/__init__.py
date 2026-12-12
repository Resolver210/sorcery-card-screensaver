"""fx_polar_tunnel - conformal log-polar map: the grid becomes an endless tunnel.

Complex exponential z' = c + R * exp((x + i y) / L) with L = grid_w / (2 pi turns):
    theta = (x - x_left) / L + 2 pi * spin * t
    r     = R * exp((y - H) / L)            flow inward   (card top faces the centre)
          = R * exp(-y / L)                 flow outward
    x', y' = c + r (cos theta, sin theta)
    scale  = r / L                          conformal: angular width == radial height,
                                            so items keep their aspect ratio at every ring
    angle  = theta -+ 90 deg
Everything is lerped from the flat layout by item.activity (rest = flat grid).
Needs frame.extra["grid_w"] and ["x_left"] (layout_scrolling_grid sets them; defaults W, 0).
"""
import math

from curves import wrap_degrees
from gfx_core import TAU, ItemEffect, Param, register


@register
class PolarTunnel(ItemEffect):
    NAME = "fx_polar_tunnel"
    PARAMS = {
        "turns": Param(1.0, 1, 6, 1, "times the grid wraps around"),
        "radius": Param(1.0, 0.2, 3, 0.01, "outer radius (x half diagonal)"),
        "spin": Param(0.02, -1, 1, 0.005, "rotation (rev/s)"),
        "inward": Param(True, doc="rings flow toward the centre as the grid scrolls"),
        "cx": Param(0.0, -1, 1, 0.01, "centre x offset (x half width)"),
        "cy": Param(0.0, -1, 1, 0.01, "centre y offset (x half height)"),
    }

    def prepare(self, frame):
        self.frame = frame
        grid_w = frame.extra.get("grid_w", frame.width)
        self._L = grid_w / (TAU * int(self.turns))
        self._R = self.radius * frame.half_diag
        self._cx = frame.cx + self.cx * frame.width / 2
        self._cy = frame.cy + self.cy * frame.height / 2
        self._spin = TAU * self.spin * frame.t
        self._x0 = frame.extra.get("x_left", 0.0)
        self._H = frame.height

    def expand_range(self, v0, v1, frame):
        L = frame.extra.get("grid_w", frame.width) / (TAU * int(self.turns))
        R = self.radius * frame.half_diag
        near, far = math.log(3 / R), math.log(1.2 * frame.half_diag / R)
        row_h = frame.extra.get("row_h", 0)
        if self.inward:
            return min(v0, frame.height + L * near), max(v1, frame.height + L * far + row_h)
        return min(v0, -L * far - row_h), max(v1, -L * near)

    def apply(self, it):
        a = it.activity
        if a <= 0:
            return it
        L = self._L
        theta = (it.x - self._x0) / L + self._spin
        if self.inward:
            rad = self._R * math.exp((it.y - self._H) / L)
            pa = math.degrees(theta) - 90
        else:
            rad = self._R * math.exp(-it.y / L)
            pa = math.degrees(theta) + 90
        k = 1 + (rad / L - 1) * a
        it.x += (self._cx + rad * math.cos(theta) - it.x) * a
        it.y += (self._cy + rad * math.sin(theta) - it.y) * a
        it.w, it.h = it.w * k, it.h * k
        it.angle += wrap_degrees(pa) * a
        return it
