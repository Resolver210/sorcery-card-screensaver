"""fx_ripple - damped travelling radial wave from the screen centre.

    d     = |p - c|
    wave  = sin(2 pi (d - v t) / lambda) * exp(-d / D) * activity
    p'    = p + A * wave * (p - c) / d          push along the radius
    size *= 1 + scale * wave                    the same wave pulses the item size
"""
import math

from gfx_core import TAU, ItemEffect, Param, register


@register
class Ripple(ItemEffect):
    NAME = "fx_ripple"
    PARAMS = {
        "amp": Param(60.0, 0, 400, 1, "amplitude A (px)"),
        "wavelength": Param(600.0, 50, 4000, 10, "wavelength lambda (px)"),
        "speed": Param(300.0, -2000, 2000, 10, "wave speed v (px/s, negative = inward)"),
        "decay": Param(1.0, 0.05, 5, 0.01, "decay length D (x half diagonal)"),
        "scale": Param(0.15, 0, 1, 0.01, "size pulse"),
    }

    def prepare(self, frame):
        self.frame = frame
        self._k = TAU / self.wavelength
        self._shift = self.speed * frame.t
        self._D = self.decay * frame.half_diag
        self._cx, self._cy = frame.cx, frame.cy

    def expand_range(self, v0, v1, frame):
        return v0 - self.amp, v1 + self.amp

    def apply(self, it):
        dx, dy = it.x - self._cx, it.y - self._cy
        d = math.hypot(dx, dy)
        if d > 1e-6 and it.activity > 0:
            wave = math.sin(self._k * (d - self._shift)) * math.exp(-d / self._D) * it.activity
            push = self.amp * wave / d
            it.x, it.y = it.x + dx * push, it.y + dy * push
            k = 1 + self.scale * wave
            it.w, it.h = it.w * k, it.h * k
        return it
