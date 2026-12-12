"""fx_flip_wave - items turn about their vertical axis in a travelling wave (fake 3D).

    theta = 2 pi f t - 2 pi (x / lx + y / ly)              plane wave over the screen
    turn  = theta                       if max >= 180 deg (continuous spinning)
          = max * sin(theta)            otherwise (rocking)
    turn *= activity
    w'    = w * |cos(turn)|             orthographic projection of the turned item
    mirror = cos(turn) < 0              back face shows mirrored
    tint *= 1 - shade * (1 - |cos(turn)|)   darker when edge-on / facing away
"""
import math

from gfx_core import TAU, ItemEffect, Param, register


@register
class FlipWave(ItemEffect):
    NAME = "fx_flip_wave"
    PARAMS = {
        "freq": Param(0.2, -3, 3, 0.01, "frequency f (Hz)"),
        "lx": Param(2000.0, 100, 10000, 10, "wavelength along x (px)"),
        "ly": Param(4000.0, 100, 10000, 10, "wavelength along y (px)"),
        "max_turn": Param(180.0, 0, 180, 1, "max turn (deg); 180 = full spins"),
        "shade": Param(0.6, 0, 1, 0.01, "back-face darkening"),
    }

    def prepare(self, frame):
        self.frame = frame
        self._w = TAU * self.freq * frame.t
        self._kx, self._ky = TAU / self.lx, TAU / self.ly
        self._max = math.radians(self.max_turn)
        self._full = self.max_turn >= 179.5

    def apply(self, it):
        th = self._w - self._kx * it.x - self._ky * it.y
        turn = (th if self._full else self._max * math.sin(th)) * it.activity
        cv = math.cos(turn)
        it.w *= abs(cv)
        if cv < 0:
            it.mirror = not it.mirror
        sh = 1 - self.shade * (1 - abs(cv))
        it.r, it.g, it.b = it.r * sh, it.g * sh, it.b * sh
        if it.w < 0.5:
            it.visible = False
        return it
