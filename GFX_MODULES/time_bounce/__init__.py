"""time_bounce - fold an ever-growing position into a back-and-forth motion.

    p' = anchor + L * wave((p - anchor) / L)
wave = cosine (eases at the ends) or triangle (constant speed, sharp turn), period 2.
The anchor is captured the first time the stage runs (or on reset), so enabling it
mid-flight starts the bounce from wherever the scroll currently is.

Signal: position -> position. Stateful (anchor).
"""
from curves import WAVES
from gfx_core import Param, SignalStage, register


@register
class Bounce(SignalStage):
    NAME = "time_bounce"
    PARAMS = {
        "range": Param(10.0, 0.5, 500, 0.5, "travel L (position units, e.g. rows)"),
        "shape": Param("cosine", choices=tuple(WAVES), doc="wave shape"),
    }

    def __init__(self, enabled=True, **params):
        super().__init__(enabled=enabled, **params)
        self.anchor = None

    def reset(self, value=0.0):
        self.anchor = None

    def step(self, p, frame):
        if self.anchor is None:
            self.anchor = p
        L = self.params["range"]
        return self.anchor + L * WAVES[self.shape]((p - self.anchor) / L)
