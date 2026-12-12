"""time_integrate - turn a velocity into a position.

    p <- p + v * dt * scale
Use scale = 1 / row_height to integrate px/s into "rows", so zoom changes keep your place.

Signal: velocity -> position. Stateful (remembers p).
"""
from gfx_core import Param, SignalStage, register


@register
class Integrate(SignalStage):
    NAME = "time_integrate"
    PARAMS = {"scale": Param(1.0, None, None, None, "units of position per unit of velocity*second")}

    def __init__(self, enabled=True, initial=0.0, **params):
        super().__init__(enabled=enabled, **params)
        self.value = initial

    def reset(self, value=0.0):
        self.value = value

    def step(self, v, frame):
        self.value += v * frame.dt * self.scale
        return self.value
