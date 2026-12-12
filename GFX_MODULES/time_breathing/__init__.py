"""time_breathing - modulate a velocity with a slow sine "breath".

    v_eff = v * (1 + a * sin(2 pi t / T))
a < 1 keeps the direction; a > 1 makes the motion briefly reverse each period.

Signal: velocity -> velocity. Stateless (uses frame.t).
"""
import math

from gfx_core import Param, SignalStage, register


@register
class Breathing(SignalStage):
    NAME = "time_breathing"
    PARAMS = {
        "amp": Param(0.5, 0, 2, 0.01, "amplitude a"),
        "period": Param(12.0, 0.5, 300, 0.1, "period T (s)"),
    }

    def step(self, v, frame):
        return v * (1 + self.amp * math.sin(2 * math.pi * frame.t / self.period))
