"""curves - easing curves, waves and small maths helpers shared by the other modules.

All curves map x in [0, 1] -> [0, 1] with f(0) = 0 and f(1) = 1.

  smoothstep(x)    = 3x^2 - 2x^3                       (C1: zero slope at both ends)
  smootherstep(x)  = 6x^5 - 15x^4 + 10x^3              (C2: zero slope and curvature)
  sine(x)          = (1 - cos(pi x)) / 2               (cosine ease in-out)
  linear(x)        = x

Waves (period 2, range 0..1, wave(0) = 0, wave(1) = 1):
  cosine(x)        = (1 - cos(pi x)) / 2
  triangle(x)      = 1 - |(x mod 2) - 1|
"""
import math

__all__ = ["smoothstep_range", "smoothstep", "smootherstep", "sine", "linear", "GLIDE_CURVES",
           "cosine_wave", "triangle_wave", "WAVES", "lerp", "clamp", "wrap_degrees"]


def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def lerp(a, b, t):
    return a + (b - a) * t


def wrap_degrees(a):
    """Map any angle to [-180, 180) so blending takes the short way round."""
    return (a + 180.0) % 360.0 - 180.0


def smoothstep_range(e0, e1, x):
    """GLSL-style smoothstep: 0 below e0, 1 above e1, smooth in between."""
    if e1 <= e0:
        return 1.0 if x >= e0 else 0.0
    t = clamp((x - e0) / (e1 - e0))
    return t * t * (3 - 2 * t)


def smoothstep(x):
    return x * x * (3 - 2 * x)


def smootherstep(x):
    return x * x * x * (x * (6 * x - 15) + 10)


def sine(x):
    return (1 - math.cos(math.pi * x)) / 2


def linear(x):
    return x


GLIDE_CURVES = {"smoothstep": smoothstep, "smootherstep": smootherstep, "sine": sine, "linear": linear}


def cosine_wave(x):
    return (1 - math.cos(math.pi * x)) / 2


def triangle_wave(x):
    return 1 - abs((x % 2) - 1)


WAVES = {"cosine": cosine_wave, "triangle": triangle_wave}
