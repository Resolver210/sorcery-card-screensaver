"""fx_orbit_field - every item circles its own home on an ellipse, phase-shifted by grid position.

    phi    = 2 pi f t + kr * row + kc * col              phase field over the grid
    x'     = x + A * activity * cos(phi)
    y'     = y + A * ratio * activity * sin(phi)
    angle += wobble * activity * sin(phi)
kr = kc = 0 -> the whole grid circles in unison; kr = pi -> neighbouring rows counter-rotate;
small kr, kc -> slow diagonal "waves" sweep the grid.
"""
import math

from gfx_core import TAU, ItemEffect, Param, register


@register
class OrbitField(ItemEffect):
    NAME = "fx_orbit_field"
    PARAMS = {
        "radius": Param(40.0, 0, 400, 1, "orbit radius A (px)"),
        "freq": Param(0.25, -3, 3, 0.01, "frequency f (Hz)"),
        "kr": Param(0.8, -3.14, 3.14, 0.01, "phase per row (rad)"),
        "kc": Param(0.5, -3.14, 3.14, 0.01, "phase per column (rad)"),
        "ratio": Param(1.0, 0, 2, 0.01, "ellipse ratio y/x"),
        "wobble": Param(0.0, 0, 45, 0.5, "item rotation swing (deg)"),
    }

    def prepare(self, frame):
        self.frame = frame
        self._w = TAU * self.freq * frame.t

    def expand_range(self, v0, v1, frame):
        return v0 - self.radius, v1 + self.radius

    def apply(self, it):
        a = it.activity
        ph = self._w + self.kr * it.row + self.kc * it.col
        it.x += self.radius * a * math.cos(ph)
        it.y += self.radius * self.ratio * a * math.sin(ph)
        it.angle += self.wobble * a * math.sin(ph)
        return it
