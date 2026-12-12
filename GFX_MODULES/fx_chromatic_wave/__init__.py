"""fx_chromatic_wave - three-phase RGB tint on a travelling plane wave, plus a brightness pulse.

    phase = k (x cos(alpha) + y sin(alpha)) - 2 pi f t        k = 2 pi / lambda
    R *= B * (1 - s (1 - sin(phase))          / 2)
    G *= B * (1 - s (1 - sin(phase + 2pi/3))  / 2)            channels 120 deg apart
    B *= B * (1 - s (1 - sin(phase + 4pi/3))  / 2)            -> a hue rotating across space
    B  = 1 - pulse * (1 - sin(2 pi fp t)) / 2                  global brightness breathing
s and the pulse are scaled by item.activity. Uses only colour modulation (no extra draws).
"""
import math

from gfx_core import TAU, ItemEffect, Param, register

THIRD = TAU / 3


@register
class ChromaticWave(ItemEffect):
    NAME = "fx_chromatic_wave"
    PARAMS = {
        "strength": Param(0.6, 0, 1, 0.01, "tint strength s"),
        "wavelength": Param(2500.0, 100, 10000, 10, "wavelength lambda (px)"),
        "direction": Param(30.0, -180, 180, 1, "wave direction alpha (deg)"),
        "speed": Param(0.1, -2, 2, 0.01, "travel frequency f (Hz)"),
        "pulse": Param(0.0, 0, 1, 0.01, "brightness pulse depth"),
        "pulse_freq": Param(0.5, 0, 5, 0.01, "brightness pulse frequency fp (Hz)"),
    }

    def prepare(self, frame):
        self.frame = frame
        k = TAU / self.wavelength
        a = math.radians(self.direction)
        self._kx, self._ky = k * math.cos(a), k * math.sin(a)
        self._w = TAU * self.speed * frame.t
        self._bright = 1 - self.pulse * (0.5 - 0.5 * math.sin(TAU * self.pulse_freq * frame.t))

    def apply(self, it):
        act = it.activity
        if act <= 0:
            return it
        ph = self._kx * it.x + self._ky * it.y - self._w
        s, b = self.strength * act, 1 - (1 - self._bright) * act
        it.r *= b * (1 - s * (0.5 - 0.5 * math.sin(ph)))
        it.g *= b * (1 - s * (0.5 - 0.5 * math.sin(ph + THIRD)))
        it.b *= b * (1 - s * (0.5 - 0.5 * math.sin(ph + 2 * THIRD)))
        return it
