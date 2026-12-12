"""fx_feedback_echo - video feedback: each frame starts from the previous one, transformed.

Frame-rate independent parameters (dt = seconds per frame):
    keep  = 0.5 ** (dt / half_life) * activity     opacity of the previous frame
    z     = zoom_per_s ** dt                       per-frame zoom about the centre (>1 = tunnel)
    rot   = rot_deg_per_s * dt                     per-frame rotation
    shift = (drift_x, drift_y) * dt
    next = draw(prev, scale z, rotate rot, offset shift, alpha keep) then draw items on top
Repeated every frame this is an iterated function system: trails, spirals and infinite
tunnels emerge. activity comes from frame.extra["activity"] (default 1): 0 = no trails.

Two layers:
  EchoMath            pure maths (any renderer): transform(frame) -> dict
  FeedbackEcho        PostEffect for pygame._sdl2 (Renderer created with target_texture=True)
                      begin(frame) before drawing items, end(frame) after.
"""
from gfx_core import Param, PostEffect, register

PARAMS = {
    "half_life": Param(0.35, 0, 3, 0.01, "trail half-life (s)"),
    "zoom": Param(1.08, 0.5, 2, 0.005, "zoom per second"),
    "rotation": Param(6.0, -180, 180, 0.5, "rotation (deg/s)"),
    "drift_x": Param(0.0, -500, 500, 1, "drift x (px/s)"),
    "drift_y": Param(0.0, -500, 500, 1, "drift y (px/s)"),
}


class EchoMath:
    """Shared maths; mixed into backends."""
    PARAMS = PARAMS

    def transform(self, frame):
        hl = self.half_life
        keep = (0.5 ** (frame.dt / hl) if hl > 0 else 0.0) * frame.extra.get("activity", 1.0)
        z = self.zoom ** frame.dt
        w, h = frame.width * z, frame.height * z
        return {
            "keep": keep,
            "rect": (round(frame.width / 2 - w / 2 + self.drift_x * frame.dt),
                     round(frame.height / 2 - h / 2 + self.drift_y * frame.dt), round(w), round(h)),
            "angle": self.rotation * frame.dt,
        }


@register
class FeedbackEcho(EchoMath, PostEffect):
    NAME = "fx_feedback_echo"
    PARAMS = PARAMS

    def __init__(self, renderer=None, background=(12, 12, 16, 255), enabled=True, **params):
        super().__init__(enabled=enabled, **params)
        self.renderer, self.background = renderer, background
        self._tex, self._size = None, None

    def _ensure(self, frame):
        from pygame._sdl2.video import Texture
        size = (frame.width, frame.height)
        if self._size != size:
            self._tex = [Texture(self.renderer, size, target=True) for _ in range(2)]
            for t in self._tex:
                t.blend_mode = 1                  # SDL_BLENDMODE_BLEND
                self.renderer.target = t
                self.renderer.draw_color = self.background
                self.renderer.clear()
            self._size = size

    def begin(self, frame):
        import pygame
        self._ensure(frame)
        r = self.renderer
        r.target = self._tex[0]
        r.draw_color = self.background
        r.clear()
        tf = self.transform(frame)
        if tf["keep"] > 0.004:
            prev = self._tex[1]
            prev.alpha = round(255 * tf["keep"])
            prev.draw(dstrect=pygame.Rect(*tf["rect"]), angle=tf["angle"])

    def end(self, frame):
        self.renderer.target = None
        self._tex[0].alpha = 255
        self._tex[0].draw()
        self._tex.reverse()

    def release(self):
        self._tex, self._size = None, None
