"""space_sway - horizontal travelling sine displacement.

    x' = x + A * activity * sin(2 pi y / lambda + 2 pi f t)
"""
import math

from gfx_core import TAU, ItemEffect, Param, register


@register
class Sway(ItemEffect):
    NAME = "space_sway"
    PARAMS = {
        "amp": Param(40.0, 0, 600, 1, "amplitude A (px)"),
        "wavelength": Param(1500.0, 50, 8000, 10, "wavelength lambda (px)"),
        "freq": Param(0.1, -2, 2, 0.01, "frequency f (Hz)"),
    }

    def prepare(self, frame):
        self.frame = frame
        self._k = TAU / self.wavelength
        self._w = TAU * self.freq * frame.t

    def apply(self, it):
        it.x += self.amp * it.activity * math.sin(self._k * it.y + self._w)
        return it
