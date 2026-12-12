"""fx_vortex - Gaussian swirl about the screen centre.

    phi(r) = 2 pi * S * exp(-(r / R)^2) * osc * activity      osc = cos(2 pi f t), or 1 if f = 0
    (x', y') = c + Rot(phi) (x - cx, y - cy);   angle += phi
Strongest in the middle, fading to nothing beyond ~2R.
"""
import math

from gfx_core import TAU, ItemEffect, Param, register


@register
class Vortex(ItemEffect):
    NAME = "fx_vortex"
    PARAMS = {
        "strength": Param(0.5, -3, 3, 0.01, "twist at the centre (turns)"),
        "radius": Param(0.6, 0.05, 3, 0.01, "radius R (x half diagonal)"),
        "osc": Param(0.05, 0, 2, 0.01, "oscillation frequency f (Hz, 0 = static)"),
    }

    def prepare(self, frame):
        self.frame = frame
        o = self.osc
        self._s = TAU * self.strength * (math.cos(TAU * o * frame.t) if o > 0 else 1.0)
        self._r2 = (self.radius * frame.half_diag) ** 2
        self._cx, self._cy = frame.cx, frame.cy

    def expand_range(self, v0, v1, frame):
        return min(v0, frame.cy - frame.half_diag), max(v1, frame.cy + frame.half_diag)

    def apply(self, it):
        dx, dy = it.x - self._cx, it.y - self._cy
        phi = self._s * math.exp(-(dx * dx + dy * dy) / self._r2) * it.activity
        if phi:
            cs, sn = math.cos(phi), math.sin(phi)
            it.x, it.y = self._cx + dx * cs - dy * sn, self._cy + dx * sn + dy * cs
            it.angle += math.degrees(phi)
        return it
