"""fx_roaming_lens - Gaussian magnifier travelling a Lissajous path.

Lens centre (phase ph = 2 pi * speed * t):
    lx = cx + pw * W/2 * sin(a ph + pi/2),   ly = cy + ph_ * H/2 * sin(b ph)
Per item:
    m       = 1 + M * exp(-|p - l|^2 / R^2) * activity
    p'      = l + (p - l) * m          items near the lens bulge outward
    size   *= m
Integer a, b give closed figures (3:2 = pretzel, 1:2 = figure eight, 1:1 = ellipse).
"""
import math

from gfx_core import HALF_PI, TAU, ItemEffect, Param, register


@register
class RoamingLens(ItemEffect):
    NAME = "fx_roaming_lens"
    PARAMS = {
        "mag": Param(1.0, 0, 4, 0.01, "extra magnification M at the centre"),
        "radius": Param(450.0, 50, 2000, 10, "lens radius R (px)"),
        "path_w": Param(0.7, 0, 1, 0.01, "path width (x half width)"),
        "path_h": Param(0.6, 0, 1, 0.01, "path height (x half height)"),
        "a": Param(3.0, 1, 7, 1, "Lissajous x frequency"),
        "b": Param(2.0, 1, 7, 1, "Lissajous y frequency"),
        "speed": Param(0.03, 0, 1, 0.005, "path speed (Hz)"),
    }

    def prepare(self, frame):
        self.frame = frame
        ph = TAU * self.speed * frame.t
        self.lens_x = frame.cx + self.path_w * frame.width / 2 * math.sin(self.a * ph + HALF_PI)
        self.lens_y = frame.cy + self.path_h * frame.height / 2 * math.sin(self.b * ph)
        self._r2 = self.radius ** 2

    def apply(self, it):
        dx, dy = it.x - self.lens_x, it.y - self.lens_y
        m = 1 + self.mag * math.exp(-(dx * dx + dy * dy) / self._r2) * it.activity
        it.x, it.y = self.lens_x + dx * m, self.lens_y + dy * m
        it.w, it.h = it.w * m, it.h * m
        return it
