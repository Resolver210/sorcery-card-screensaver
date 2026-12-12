"""time_easing - smooth a target value (usually a velocity) toward its goal.

Exponential approach, frame-rate independent:
    v <- v + (target - v) * (1 - exp(-dt / tau))
After tau seconds the gap has closed by 63 %, after 3 tau by 95 %.

Signal: target -> smoothed value. Stateful (remembers v).
"""
import math

from gfx_core import Param, SignalStage, register


@register
class Easing(SignalStage):
    NAME = "time_easing"
    PARAMS = {"tau": Param(0.5, 0.01, 10, 0.01, "time constant (s)")}

    def __init__(self, enabled=True, initial=0.0, **params):
        super().__init__(enabled=enabled, **params)
        self.value = initial

    def reset(self, value=0.0):
        self.value = value

    def step(self, target, frame):
        self.value += (target - self.value) * (1 - math.exp(-frame.dt / self.tau))
        return self.value
