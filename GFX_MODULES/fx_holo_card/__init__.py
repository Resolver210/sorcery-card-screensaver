"""fx_holo_card - one card shown as a holographic foil trading card that tilts in light.

Tilt (Lissajous, degrees; f = tilt_speed Hz, A = tilt):
    ry = A sin(2 pi f t),   rx = 0.6 A sin(2 pi 0.73 f t + 1.1)       ry turns about the vertical axis
Perspective (camera at distance D = 2.6 card heights, card half size a x b):
    strip at card x = u:  X = u cos ry,  Z = u sin ry,  s = D / (D + Z)
    screen x = cx + X s,   strip height = 2 b cos(rx) s               drawn as n vertical strips
Edges (SDL only draws whole-pixel rectangles, so smoothness comes from filtering):
    steps: the height changes by dh = 2 hy D 2a|sin ry| / (D^2 - a^2 sin^2 ry) across the card;
           n = ceil(dh) strips keep every top/bottom step <= 1/2 px
    seams: strip bounds are whole source columns; each projected bound is shared by both neighbours
    silhouette: a GUTTER of transparent texels, so the edge is an alpha ramp that bilinear filtering
           turns into fractional coverage; colours are premultiplied (rgb a), so filtering against
           the transparent gutter is exact and "over" is out = src + dst (1 - a_src)
    supersample: drawn at SSAA = 2x into a stage, shrunk exactly 2:1 (each screen pixel samples
           between 4 texels: an exact 2x2 box filter, 4 coverage samples per pixel)
Foil (composited per frame into a card-sized target, alpha of the card kept):
    s     = slide (0.8 ry + 0.6 rx) / A                               view parameter; the pattern itself
                                                                      stays fixed on the card, like the
                                                                      embossing on real foil stock
    foil(s): hue += disp s per element (colour flows through it), and each element glints when
             cos 2pi(freq s + phase) peaks; pre-lit at FOIL_FRAMES steps of s, crossfaded
    card *= lerp(1, foil(s), 0.3 strength)                            MUL: colour the print
    card += card * (foil(s) * 0.6 strength + glitter)                 ADD: foil under the ink shines
                                                                      through it (dark ink hides it)
    card += glare at centre - (sin ry, sin rx) * 1.4 (a, b)            ADD: moving specular spot
    card += glitter_i * max(0, cos(9 ry + 7 rx + phase_i))^3          ADD: 3 layers that twinkle in turn
    art (art_only): the art is full-bleed, so the foil covers the whole card except its text panels:
    foil and glitter are multiplied by a mask m (0 inside rounded, feathered panel rects), the MUL
    layer becomes foil m + (1 - m); the glare is surface gloss and still covers the whole card
Patterns: "rainbow" (diagonal bands + fine foil lines), "cosmos" (swirling nebula blobs),
"prism" (faceted diamonds), plus the holographic hot-foil stock of foilco.com (finish = holographic),
named by look (Foilco product in brackets):
    diagonal_pillar (Aslant)   broad diagonal rainbow bands     pillar (Bifrost)          vertical pillars
    mini_pillar (Beam)         fine pastel vertical pillars     sparkle (Celebration)     packed coloured dots
    stars (Cosmic)             4-8 point stars over dim grain   security (Genuine Orig.)  rainbow plaid lines
    cracked_ice (Iceberg)      flat-coloured Voronoi shards     glitter (Party)           fine multicolour grain
    confetti (Pop)             triangular flakes over grain     liquid (Prism)            smooth oil-slick rainbow
    micro_glitter (Shimmer)    per-pixel speckle
Foil colour (the stock's base): foil rgb *= 0.25 + 0.75 tint; "clear" lifts it to 0.55 + 0.45 rgb.
Hold / flip (Showcase): each card holds `hold` s, then turns edge-on (90 deg, smoothstep) and the
next card turns in from the other edge.

Two layers:
  HoloMath / Showcase  pure maths (any renderer)
  SDL2HoloCard         pygame._sdl2 backend (Renderer created with target_texture=True)
                       draw(card_texture, frame) draws the card centred on the frame.
"""
import math
import os
import random

from gfx_core import TAU, Module, Param, register

BUILTIN_PATTERNS = ("rainbow", "cosmos", "prism", "diagonal_pillar", "mini_pillar", "pillar", "sparkle", "stars",
                    "security", "cracked_ice", "glitter", "confetti", "liquid", "micro_glitter")
# Custom patterns: foil structure maps painted in tool_holo_editor, saved as patterns/<name>.npz and
# offered as 'custom_<name>'. FIELDS are the maps; ADJUST are non-destructive tweaks stored with them.
CUSTOM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patterns")
CUSTOM_PREFIX = "custom_"
FIELDS = ("hue", "sat", "val", "glint", "phase", "freq", "disp")
ADJUST = {"hue_offset": 0.0, "hue_spread": 1.0, "sat": 1.0, "val": 1.0, "glint": 1.0}
_LIVE = {}                   # name -> (maps, adjust): patterns being edited, not saved
_FILE_CACHE = {}             # path -> (mtime, (maps, adjust, meta))


def custom_patterns():
    """'custom_<name>' for every saved pattern file."""
    try:
        files = os.listdir(CUSTOM_DIR)
    except OSError:
        return ()
    return tuple(sorted(CUSTOM_PREFIX + f[:-4] for f in files if f.endswith(".npz")))


PATTERNS = BUILTIN_PATTERNS + custom_patterns()
FOIL_COLOURS = {"silver": (1.0, 1.0, 1.0), "gold": (1.0, 0.80, 0.42), "copper": (0.95, 0.58, 0.40),
                "red": (0.95, 0.30, 0.30), "pink": (1.0, 0.55, 0.75), "blue": (0.40, 0.60, 1.0),
                "green": (0.45, 0.90, 0.55), "black": (0.35, 0.35, 0.38), "clear": None}
CAMERA_D = 2.6               # camera distance in card heights
GLITTER_LAYERS = 3
CARD_UNITS = 1 / 1.8         # card height in pattern units (sets the size of the foil's features)
FOIL_SCALE = 0.75            # foil layer resolution relative to the card
FOIL_FRAMES = 16             # foil lit at s = i / FOIL_FRAMES, crossfaded in between
FOIL_UPLOADS_PER_FRAME = 4   # finished foil frames uploaded to the GPU per drawn frame
BLEND_NONE, BLEND_BLEND, BLEND_ADD, BLEND_MOD, BLEND_MUL = 0, 1, 2, 4, 8
GUTTER = 2                   # transparent texels around the composite: edges become filtered alpha ramps
SSAA = 2                     # supersampling factor: drawn at 2x, shrunk 2:1 = exact 2x2 box filter
SHADOW_STRIPS = 48           # the soft shadow needs no fine perspective strips

PARAMS = {
    "size": Param(0.88, 0.2, 1.0, 0.01, "card height (x screen height)"),
    "tilt": Param(18.0, 0, 45, 0.5, "max tilt A (deg)"),
    "tilt_speed": Param(0.08, 0, 1, 0.005, "tilt frequency f (Hz)"),
    "strength": Param(0.6, 0, 1, 0.01, "foil strength"),
    "slide": Param(0.5, 0, 2, 0.01, "colour shift: spectrum turns per tilt of A degrees"),
    "glare": Param(0.55, 0, 1, 0.01, "specular glare"),
    "glitter": Param(0.6, 0, 1, 0.01, "glitter sparkle"),
    "pattern": Param("rainbow", choices=PATTERNS, doc="foil pattern"),
    "colour": Param("silver", choices=tuple(FOIL_COLOURS), doc="foil base colour"),
    "art_only": Param(True, doc="foil and glitter only on the art: everywhere but the panels passed to draw()"),
    "shadow": Param(0.6, 0, 1, 0.01, "drop shadow"),
    "backglow": Param(0.25, 0, 1, 0.01, "colour glow behind the card"),
    "hold": Param(20.0, 0, 600, 0.5, "seconds per card (0 = keep this card)"),
    "flip": Param(1.2, 0.1, 5, 0.05, "flip to next card (s)"),
    "strips": Param(384.0, 8, 1024, 1, "max perspective strips (adaptive: n = ceil(dh), <= 1/2 px steps)"),
    "supersample": Param(True, doc="draw the tilted card at 2x and shrink 2:1 (smoother edges, more GPU fill)"),
}


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class HoloMath:
    """Shared maths; mixed into backends."""
    PARAMS = PARAMS

    def tilt_angles(self, t):
        w = TAU * self.tilt_speed * t
        return self.tilt * math.sin(w), 0.6 * self.tilt * math.sin(0.73 * w + 1.1)

    def strips_layout(self, ry, rx, cx, cy, card_w, card_h, tex_w, cap, d=None):
        """Whole-pixel strips for a card of card_w x card_h centred on (cx, cy), texture tex_w wide:
        [(src_x, src_w, dst_x, dst_y, dst_w, dst_h)]. n = clamp(ceil(dh), 8, cap) strips (steps <= 1/2 px);
        bounds are whole source columns, and each projected bound is shared by both neighbours, so the
        strips tile with no gap or overlap. `d`: camera distance in px (default CAMERA_D card heights)."""
        a, b = card_w / 2, card_h / 2
        d = d or CAMERA_D * card_h
        cr, sr = math.cos(math.radians(ry)), math.sin(math.radians(ry))
        hy = b * math.cos(math.radians(rx))
        dh = 2 * hy * d * 2 * a * abs(sr) / max(1e-6, d * d - (a * sr) ** 2)
        n = max(8, min(int(cap), math.ceil(dh)))
        cols = sorted({round(i * tex_w / n) for i in range(n + 1)})
        us = [-a + 2 * a * c / tex_w for c in cols]
        xs = [round(cx + u * cr * d / (d + u * sr)) for u in us]
        out = []
        for i in range(len(cols) - 1):
            if xs[i + 1] <= xs[i]:                    # edge-on or turned away: nothing to draw
                continue
            hh = 2 * hy * d / (d + (us[i] + us[i + 1]) / 2 * sr)
            top, bottom = round(cy - hh / 2), round(cy + hh / 2)
            out.append((cols[i], cols[i + 1] - cols[i], xs[i], top, xs[i + 1] - xs[i], bottom - top))
        return out

    def lighting(self, ry, rx):
        """Foil view parameter s, glare centre (card fractions, 0.5 = middle), glitter weights."""
        A = max(self.tilt, 1.0)
        s = self.slide * (0.8 * ry + 0.6 * rx) / A
        glare = (0.5 - 0.7 * math.sin(math.radians(ry)) * 45 / A,
                 0.5 - 0.7 * math.sin(math.radians(rx)) * 45 / A)
        tw = [max(0.0, math.cos(math.radians(9 * ry + 7 * rx) + i * TAU / GLITTER_LAYERS)) ** 3
              for i in range(GLITTER_LAYERS)]
        return s, glare, tw


class Showcase:
    """Which card is shown and the flip between cards.
    step(dt, hold, flip) -> (index, flip_deg): index counts cards shown so far (add to a sequence),
    flip_deg is the extra turn about the vertical axis (0 at rest, +-90 edge-on)."""

    def __init__(self):
        self.index, self.age, self.flipping, self.q, self.dir = 0, 0.0, False, 0.0, 1

    def skip(self, direction):
        if not self.flipping:
            self.flipping, self.q, self.dir = True, 0.0, 1 if direction >= 0 else -1

    def step(self, dt, hold, flip):
        if self.flipping:
            before = self.q
            self.q = min(1.0, self.q + dt / flip)
            if before < 0.5 <= self.q:
                self.index += self.dir
            if self.q >= 1.0:
                self.flipping, self.age = False, 0.0
        else:
            self.age += dt
            if hold > 0 and self.age >= hold:
                self.skip(1)
        if not self.flipping:
            return self.index, 0.0
        q = self.q
        deg = 90 * smoothstep(q * 2) if q < 0.5 else -90 * (1 - smoothstep(q * 2 - 1))
        return self.index, deg * self.dir

    def upcoming(self):
        """Card index offsets worth preloading (current, next, previous)."""
        return [self.index, self.index + 1, self.index - 1]


# --------------------------------------------------------------------------- foil layers (numpy)

def _hsv(h, s, v):
    import numpy as np
    h = (h % 1.0) * 6
    i = np.floor(h).astype(np.int32) % 6
    f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def _rgba(rgb, alpha=None):
    import numpy as np
    out = np.empty(rgb.shape[:2] + (4,), np.uint8)
    out[..., :3] = np.clip(rgb * 255 + 0.5, 0, 255)
    out[..., 3] = 255 if alpha is None else np.clip(alpha * 255 + 0.5, 0, 255)
    return out


def _hash(ix, iy, k=0):
    """Per-cell pseudo-random 0..1 (float64 so large cell indices stay stable)."""
    import numpy as np
    v = np.sin(ix * 12.9898 + iy * 78.233 + k * 37.719) * 43758.5453
    return v - np.floor(v)


def _cells(x, y, c):
    """Grid of cell size c: integer cell indices and the position inside the cell (0..1)."""
    import numpy as np
    gx, gy = x / c, y / c
    ix, iy = np.floor(gx), np.floor(gy)
    return ix, iy, gx - ix, gy - iy


def _pillars(x, y, k, angle=0.0, gap=0.75, grain=0.0, rng=None):
    """Parallel rainbow pillars: each band runs through the spectrum across its width, dark seams.
    Returns hue, val and the band index (one diffraction element per band)."""
    import numpy as np
    u = x * math.cos(angle) + y * math.sin(angle)
    t = u * k + 0.6 * np.sin(u * 7.0)                 # bands breathe a little in width
    f = t - np.floor(t)
    hue = f * 0.9 + 0.12 * np.floor(t)
    val = (1 - gap) + gap * np.sin(math.pi * f) ** 1.5
    if grain:
        val = val * (1 - grain + grain * rng.random(x.shape))
    return hue, val, np.floor(t)


def _elements(ix, iy):
    """Per-element optics from cell indices: glint phase, glint lobes per s cycle, hue direction."""
    import numpy as np
    return (_hash(ix, iy, 11), 1 + np.floor(_hash(ix, iy, 12) * 2),
            np.where(_hash(ix, iy, 13) < 0.5, -1.0, 1.0))


def foil_structure(w, h, pattern, seed=1, scale=1.0):
    """The foil's embossed microstructure, fixed to the card: dict of (h, w) arrays
    hue, sat, val (as seen at s = 0), glint (0..1, how strongly the element flashes), phase and freq
    (when it flashes as s turns) and disp (hue turns per s cycle, +-1 or 2: integers close the cycle).
    Built-in patterns are generated (`seed` moves the layout, `scale` multiplies the feature size);
    custom ones (saved 'custom_<name>' files, or live ones from register_pattern) are resampled."""
    import numpy as np
    if pattern in _LIVE or pattern.startswith(CUSTOM_PREFIX):
        maps, adjust = _LIVE[pattern] if pattern in _LIVE else load_pattern(pattern)[:2]
        return adjust_structure(resample_structure(maps, w, h), adjust)
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    x = x / max(w, h) * CARD_UNITS / scale + (seed - 1) * 13.7    # seed 1 = the original layout
    y = y / max(w, h) * CARD_UNITS / scale + (seed - 1) * 7.9
    one = np.ones_like(x)
    glint, phase, freq, disp = 0.0 * one, 0.0 * one, one, one
    sat = 0.75 * one

    def pixels():                                     # per-pixel grain: random phase and direction
        return (rng.random(x.shape), 1 + (rng.random(x.shape) < 0.5),
                np.where(rng.random(x.shape) < 0.5, -1.0, 1.0))

    if pattern == "cosmos":
        n = np.zeros_like(x)
        m = np.zeros_like(x)
        for k in range(7):
            ang, fr, ph = rng.uniform(0, TAU), rng.uniform(2, 7), rng.uniform(0, TAU)
            n += np.sin(fr * TAU * (x * math.cos(ang) + y * math.sin(ang)) + ph) / (k + 2)
            ang, fr, ph = rng.uniform(0, TAU), rng.uniform(3, 11), rng.uniform(0, TAU)
            m += np.sin(fr * TAU * (x * math.cos(ang) + y * math.sin(ang)) + ph)
        hue = 0.55 * n + 0.6 * (x + y)
        val = 0.35 + 0.65 * (0.5 + 0.5 * np.tanh(m * 0.9)) ** 1.5
        sat = 0.85 * one
        glint, phase = 0.3 * one, 0.5 * n
    elif pattern == "prism":
        k = 16.0
        u, v = (x + y) * k, (x - y) * k
        fu, fv = np.floor(u), np.floor(v)
        cell = (fu * 73856093.0 + fv * 19349663.0) % 997 / 997
        edge = np.minimum(np.minimum(u - fu, 1 - (u - fu)), np.minimum(v - fv, 1 - (v - fv)))
        hue = cell * 0.15 + 1.2 * (x + y) + 0.1 * (u - fu)
        val = 0.6 + 0.3 * cell + 0.4 * np.exp(-(edge / 0.04) ** 2)
        sat = 0.7 * one
        glint, (phase, freq, disp) = 0.6 * one, _elements(fu, fv)
    elif pattern in ("diagonal_pillar", "mini_pillar", "pillar"):
        if pattern == "diagonal_pillar":              # Aslant: broad soft diagonal bands
            hue, val, band = _pillars(x, y, 11.0, angle=math.radians(-35), gap=0.7)
            sat = 0.8 * one
        elif pattern == "mini_pillar":                # Beam: fine pastel vertical pillars
            hue, val, band = _pillars(x, y, 140.0, gap=0.45, grain=0.25, rng=rng)
            sat = 0.45 * one
        else:                                         # Bifrost: wider vertical pillars
            hue, val, band = _pillars(x, y, 45.0, gap=0.6, grain=0.15, rng=rng)
            sat = 0.7 * one
        glint, phase = 0.3 * one, _hash(band, 0.0, 11)   # whole bands light up together
    elif pattern == "sparkle":                        # Celebration: packed round coloured dots
        ix, iy, fx, fy = _cells(x, y, 0.011)
        jx, jy = 0.5 + 0.16 * (_hash(ix, iy, 1) - 0.5), 0.5 + 0.16 * (_hash(ix, iy, 2) - 0.5)
        dot = np.clip((0.42 - np.hypot(fx - jx, fy - jy)) / 0.06, 0, 1)
        hue, sat = _hash(ix, iy, 3), 0.75 * dot
        val = 0.3 + dot * (0.45 + 0.55 * _hash(ix, iy, 4))
        glint, (phase, freq, disp) = 0.85 * dot, _elements(ix, iy)
    elif pattern == "stars":                          # Cosmic: scattered stars over dim grain
        ix, iy, fx, fy = _cells(x, y, 0.032)
        on = _hash(ix, iy, 1) < 0.8
        dx, dy = fx - (0.3 + 0.4 * _hash(ix, iy, 2)), fy - (0.3 + 0.4 * _hash(ix, iy, 3))
        points = np.choose(np.minimum(3, (_hash(ix, iy, 5) * 4).astype(int)), [4, 5, 6, 8])
        th = np.arctan2(dy, dx) + TAU * _hash(ix, iy, 6)
        rs = (0.16 + 0.2 * _hash(ix, iy, 4)) * (0.3 + 0.7 * np.abs(np.cos(points * th / 2)) ** 6)
        star = np.clip((rs - np.hypot(dx, dy)) / 0.03, 0, 1) * on
        base = 0.22 + 0.25 * rng.random(x.shape) ** 4
        hue = np.where(star > 0, _hash(ix, iy, 7), rng.random(x.shape))
        sat, val = 0.25 + 0.35 * star, base + (1 - base) * star
        glint = 0.9 * one
        phase, freq, disp = (np.where(star > 0, a, b) for a, b in zip(_elements(ix, iy), pixels()))
    elif pattern == "security":                       # Genuine Original: rainbow plaid of fine lines
        def lines(t, width):
            return np.exp(-((t - np.round(t)) / width) ** 2)
        hor = lines(y * 55, 0.12) + 0.6 * lines(y * 21 + 0.3, 0.08)
        ver = lines(x * 55, 0.12) + 0.6 * lines(x * 23 + 0.1, 0.08)
        dia = 0.35 * lines((x + y) * 30, 0.1)
        total = hor + ver + dia + 1e-6                # each pixel takes the hue of its strongest line set
        hue = (hor * x * 2.5 + ver * (y * 2.5 + 0.33) + dia * ((x - y) * 2 + 0.66)) / total
        sat, val = 0.75 * np.clip(total, 0, 1), 0.32 + 0.45 * total
        disp = np.where(ver > hor, -1.0, 1.0)         # crossing gratings shift opposite ways
    elif pattern == "cracked_ice":                    # Iceberg: Voronoi shards, one flat colour each
        ix, iy, fx, fy = _cells(x, y, 0.035)
        d1, d2 = np.full_like(x, 9.0), np.full_like(x, 9.0)
        idx, idy = ix.copy(), iy.copy()
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                nx, ny = ix + ox, iy + oy
                d = np.hypot(ox + _hash(nx, ny, 1) - fx, oy + _hash(nx, ny, 2) - fy)
                closer = d < d1
                d2 = np.where(closer, d1, np.minimum(d2, d))
                idx, idy = np.where(closer, nx, idx), np.where(closer, ny, idy)
                d1 = np.minimum(d1, d)
        edge = np.clip((d2 - d1) / 0.05, 0, 1)        # darker cracks between shards
        hue = _hash(idx, idy, 3) * 0.7 + 0.4 * (x + y)
        val = (0.25 + 0.75 * _hash(idx, idy, 4) ** 0.8) * (0.55 + 0.45 * edge)
        sat = 0.6 * one
        glint, (phase, freq, disp) = 0.85 * one, _elements(idx, idy)   # each shard is a mirror
    elif pattern == "glitter":                        # Party: fine multicolour grain
        ix, iy, _, _ = _cells(x, y, 0.004)
        hue, sat, val = _hash(ix, iy, 2), 0.45 * one, 0.3 + 0.7 * _hash(ix, iy, 1) ** 2
        glint, (phase, freq, disp) = 0.9 * one, _elements(ix, iy)
    elif pattern == "confetti":                       # Pop: triangular flakes over dim grain
        ix, iy, fx, fy = _cells(x, y, 0.016)
        on = _hash(ix, iy, 1) < 0.7
        px, py = fx - (0.35 + 0.3 * _hash(ix, iy, 2)), fy - (0.35 + 0.3 * _hash(ix, iy, 3))
        rot = TAU * _hash(ix, iy, 4)
        tri = np.full_like(x, -9.0)                   # triangle distance: max over 3 edge normals
        for k in range(3):
            a = rot + k * TAU / 3
            tri = np.maximum(tri, px * np.cos(a) + py * np.sin(a))
        flake = np.clip((0.12 + 0.12 * _hash(ix, iy, 5) - tri) / 0.03, 0, 1) * on
        base = 0.28 + 0.3 * rng.random(x.shape) ** 3
        hue = np.where(flake > 0, _hash(ix, iy, 6), rng.random(x.shape))
        sat = 0.35 + 0.35 * flake
        val = base + (1 - base) * flake * (0.6 + 0.4 * _hash(ix, iy, 7))
        glint = 0.9 * one
        phase, freq, disp = (np.where(flake > 0, a, b) for a, b in zip(_elements(ix, iy), pixels()))
    elif pattern == "liquid":                         # Prism stock: smooth oil-slick rainbow
        warp = np.sin(x * 4.1 + np.sin(y * 3.3) * 1.5) + np.sin(y * 2.7 + np.sin(x * 5.2))
        hue = 0.45 * (x + y) + 0.18 * warp
        val = 0.72 + 0.28 * np.sin(x * 3.0 - y * 2.2 + warp)
        sat = 0.55 * one
    elif pattern == "micro_glitter":                  # Shimmer: per-pixel speckle
        hue, sat, val = rng.random(x.shape), 0.5 * one, 0.4 + 0.6 * rng.random(x.shape) ** 3
        glint, (phase, freq, disp) = 0.9 * one, pixels()
    else:                                             # rainbow
        diag = x * 0.8 + y * 0.6
        hue = diag * 1.4 + 0.03 * np.sin(y * 23)
        val = 0.88 + 0.12 * np.sin((x - y) * 180)     # fine holographic foil lines
    # built in float64 (the cell hashes need it); shaded 16x in float32, half the work
    return {k: np.asarray(v, np.float32) for k, v in
            (("hue", hue), ("sat", sat), ("val", val), ("glint", glint), ("phase", phase), ("freq", freq),
             ("disp", disp))}


def pattern_path(pattern):
    return os.path.join(CUSTOM_DIR, pattern[len(CUSTOM_PREFIX):] + ".npz")


def save_pattern(name, maps, adjust=None, meta=None):
    """Save structure maps (+ adjustments, metadata) as patterns/<name>.npz; returns 'custom_<name>'."""
    import json
    import numpy as np
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip()).strip("_") or "pattern"
    os.makedirs(CUSTOM_DIR, exist_ok=True)
    path = os.path.join(CUSTOM_DIR, safe + ".npz")
    info = {"adjust": {**ADJUST, **(adjust or {})}, **(meta or {})}
    np.savez_compressed(path, info=np.array(json.dumps(info)),
                        **{k: np.asarray(maps[k], np.float32) for k in FIELDS})
    _FILE_CACHE.pop(path, None)
    return CUSTOM_PREFIX + safe


def load_pattern(pattern):
    """(maps, adjust, meta) of a saved 'custom_<name>' pattern (cached until the file changes)."""
    import json
    import numpy as np
    path = pattern_path(pattern)
    mtime = os.path.getmtime(path)
    hit = _FILE_CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    with np.load(path) as z:
        info = json.loads(str(z["info"]))
        maps = {k: z[k].astype(np.float32) for k in FIELDS}
    out = (maps, {**ADJUST, **info.get("adjust", {})}, {k: v for k, v in info.items() if k != "adjust"})
    _FILE_CACHE[path] = (mtime, out)
    return out


def register_pattern(name, maps, adjust=None):
    """Make unsaved maps usable as a pattern name (the editor's live preview)."""
    _LIVE[name] = (maps, {**ADJUST, **(adjust or {})})


def unregister_pattern(name):
    _LIVE.pop(name, None)


def adjust_structure(st, adjust):
    """Non-destructive tweaks: hue = hue spread + offset, sat / val / glint scaled (sat, glint <= 1)."""
    import numpy as np
    a = {**ADJUST, **(adjust or {})}
    out = dict(st)
    out["hue"] = (st["hue"] * np.float32(a["hue_spread"]) + np.float32(a["hue_offset"])).astype(np.float32)
    out["sat"] = np.clip(st["sat"] * np.float32(a["sat"]), 0, 1).astype(np.float32)
    out["val"] = (st["val"] * np.float32(a["val"])).astype(np.float32)
    out["glint"] = np.clip(st["glint"] * np.float32(a["glint"]), 0, 1).astype(np.float32)
    return out


def resample_structure(st, w, h):
    """Structure maps resized to (w, h): sat / val / glint bilinear (filtered when shrinking), hue and
    phase as unit vectors (they wrap at 1), freq and disp nearest (they are discrete)."""
    import numpy as np
    from PIL import Image
    sh, sw = st["hue"].shape
    if (sw, sh) == (w, h):
        return st

    def rs(a, mode):
        return np.asarray(Image.fromarray(np.ascontiguousarray(a, np.float32)).resize((w, h), mode), np.float32)

    out = {k: rs(st[k], Image.BILINEAR) for k in ("sat", "val", "glint")}
    for k in ("hue", "phase"):
        ang = st[k] * np.float32(TAU)
        out[k] = (np.arctan2(rs(np.sin(ang), Image.BILINEAR), rs(np.cos(ang), Image.BILINEAR)) / np.float32(TAU)) % 1
    for k in ("freq", "disp"):
        out[k] = rs(st[k], Image.NEAREST)
    return out


def foil_shade(st, s, colour="silver"):
    """RGBA uint8 array: the fixed foil structure `st` lit at view parameter s (period 1).
    hue += disp s (diffraction colour shift), val *= 1 - g + g (0.3 + 1.1 max(0, cos 2pi(freq s + phase))^3)."""
    import numpy as np
    s = np.float32(s)
    tw = np.maximum(0.0, np.cos(np.float32(TAU) * (st["freq"] * s + st["phase"]))) ** 3
    g = st["glint"]
    rgb = _hsv(st["hue"] + st["disp"] * s, st["sat"], st["val"] * (1 - g + g * (0.3 + 1.1 * tw)))
    tint = FOIL_COLOURS.get(colour, FOIL_COLOURS["silver"])
    if tint is None:                                  # clear: a faint, light rainbow
        rgb = 0.55 + 0.45 * rgb
    else:
        rgb = rgb * (0.25 + 0.75 * np.array(tint, np.float32))
    return _rgba(rgb)


def foil_layer(w, h, pattern, seed=1, colour="silver", s=0.0):
    """RGBA uint8 array (h, w): the foil covering a card of that size, lit at view parameter s."""
    return foil_shade(foil_structure(w, h, pattern, seed), s, colour)


def glitter_layer(w, h, seed, density=0.0009):
    """RGBA uint8 array (h, w): sparse 4-point star sparkles, faintly coloured."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = int(w * h * density)
    ys, xs = rng.integers(2, h - 2, n), rng.integers(2, w - 2, n)
    inten = rng.uniform(0.4, 1.0, n) ** 2
    hue = rng.random(n)
    col = (0.6 + 0.4 * _hsv(hue, np.full(n, 0.6), np.ones(n))) * inten[:, None]   # per sparkle colour
    rgb = np.zeros((h, w, 3), np.float32)
    for dy, dx, k in ((0, 0, 1.0), (1, 0, 0.55), (-1, 0, 0.55), (0, 1, 0.55), (0, -1, 0.55),
                      (2, 0, 0.18), (-2, 0, 0.18), (0, 2, 0.18), (0, -2, 0.18)):   # 4-point star
        np.maximum.at(rgb, (ys + dy, xs + dx), col * k)   # only the ~9 n touched pixels
    return _rgba(rgb)


def art_mask(w, h, panels, feather=0.004, radius=0.012):
    """RGBA uint8 array (h, w): white over the art, black over the text panels. The art is the whole
    card (full-bleed) minus `panels`, a tuple of (x0, y0, x1, y1) rects in 0..1 fractions. Panels are
    rounded rectangles (corner radius `radius` x max(w, h) px) with a smoothstep edge `feather` x
    max(w, h) px wide, from the signed distance d = |max(q, 0)| + min(max(qx, qy), 0) - r."""
    import numpy as np
    f, rad = feather * max(w, h), radius * max(w, h)
    m = np.ones((h, w), np.float32)
    for x0, y0, x1, y1 in panels:
        cx, cy, hx, hy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h, (x1 - x0) / 2 * w, (y1 - y0) / 2 * h
        r = min(rad, hx, hy)
        # only the panel's bounding box plus the feather can be non-zero
        bx0, bx1 = max(0, int(cx - hx - f) - 1), min(w, int(cx + hx + f) + 2)
        by0, by1 = max(0, int(cy - hy - f) - 1), min(h, int(cy + hy + f) + 2)
        py, px = np.mgrid[by0:by1, bx0:bx1].astype(np.float32) + 0.5
        qx, qy = np.abs(px - cx) - hx + r, np.abs(py - cy) - hy + r
        d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
        inside = np.clip(0.5 - d / f, 0, 1)
        m[by0:by1, bx0:bx1] = np.minimum(m[by0:by1, bx0:bx1], 1 - inside * inside * (3 - 2 * inside))
    return _rgba(np.repeat(m[..., None], 3, -1))


def glare_layer(size):
    """RGBA uint8 array (size, size): soft white Gaussian spot (premultiplied-style: rgb falls off)."""
    import numpy as np
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    r2 = ((x - size / 2) ** 2 + (y - size / 2) ** 2) / (size / 2) ** 2
    v = np.exp(-r2 * 3.2) * (r2 < 1)
    return _rgba(np.dstack([v, v, v]))


# --------------------------------------------------------------------------- pygame._sdl2 backend

def premultiplied_modes():
    """SDL custom blend modes for premultiplied alpha, composed in the SDL2 library pygame ships
    (pygame._sdl2 does not wrap SDL_ComposeCustomBlendMode). None if it can't be loaded.
        copy  : rgb = src_rgb src_a,   a = src_a                 premultiply while copying
        over  : rgb = src + dst (1 - src_a), same for a          premultiplied "over"
        gloss : rgb = src dst_a + dst,  a = dst_a                additive light, only where covered"""
    import ctypes
    import ctypes.util
    import os
    import pygame
    zero, one, src_a, inv_src_a, dst_a, op_add = 1, 2, 5, 6, 9, 1
    lib = None
    for path in (os.path.join(os.path.dirname(pygame.__file__), "SDL2.dll"), ctypes.util.find_library("SDL2")):
        try:
            lib = ctypes.CDLL(path) if path else None
        except OSError:
            lib = None
        if lib:
            break
    if lib is None or not hasattr(lib, "SDL_ComposeCustomBlendMode"):
        return None
    compose = lib.SDL_ComposeCustomBlendMode
    compose.restype = ctypes.c_int
    return {"copy": compose(src_a, zero, op_add, one, zero, op_add),
            "over": compose(one, inv_src_a, op_add, one, inv_src_a, op_add),
            "gloss": compose(dst_a, one, op_add, zero, one, op_add)}


@register
class SDL2HoloCard(HoloMath, Module):
    NAME = "fx_holo_card"
    KIND = "render"
    PARAMS = PARAMS

    def __init__(self, renderer=None, enabled=True, **params):
        super().__init__(enabled=enabled, **params)
        self.renderer = renderer
        self._layers_for = None          # (card size, pattern, colour) the foil textures were built for
        self._target = self._mul = self._add = None
        self._foil = self._glitter = self._glare = None
        self._job = None                 # foil being built off-thread: [key, arrays or None, textures]
        self._masks = {}                 # text panels -> (mask, inverse mask) textures
        self._stage = None               # SSAA x the card's screen box, premultiplied
        self._modes = None               # premultiplied blend modes (or the plain SDL ones)

    def _tex(self, arr):
        import pygame
        from pygame._sdl2.video import Texture
        surf = pygame.image.frombuffer(arr.tobytes(), (arr.shape[1], arr.shape[0]), "RGBA")
        return Texture.from_surface(self.renderer, surf)

    def _ensure(self, size):
        """Card-sized targets now; the foil frames for (size, pattern, colour) are built on a worker
        thread (numpy releases the GIL) and uploaded FOIL_UPLOADS_PER_FRAME per call, so changing the
        pattern never stalls the animation. The previous foil stays up until the new one is complete."""
        from pygame._sdl2.video import Texture
        key = (size, self.pattern, self.colour)
        if self._layers_for != key and (self._job is None or self._job[0] != key):
            self._start_job(key)
        self._advance_job()
        if self._modes is None:
            self._modes = premultiplied_modes() or {"copy": BLEND_NONE, "over": BLEND_BLEND, "gloss": BLEND_ADD}
        w, h = size
        padded = (w + 2 * GUTTER, h + 2 * GUTTER)
        if self._target is None or (self._target.width, self._target.height) != padded:
            self._target = Texture(self.renderer, padded, target=True)   # card + GUTTER, premultiplied
            self._mul = Texture(self.renderer, size, target=True)    # foil, white outside the art box
            self._mul.blend_mode = BLEND_MUL
            self._add = Texture(self.renderer, size, target=True)    # foil + glitter, black outside
            self._add.blend_mode = BLEND_ADD
            self._masks = {}
            self._glitter = [self._tex(glitter_layer(w, h, seed=11 + i)) for i in range(GLITTER_LAYERS)]
            for g in self._glitter:
                g.blend_mode = BLEND_ADD
            self._glare = self._tex(glare_layer(256))
            self._glare.blend_mode = BLEND_ADD

    def _start_job(self, key):
        import threading
        (w, h), pattern, colour = key
        job = [key, None, []]

        def work():
            st = foil_structure(round(w * FOIL_SCALE), round(h * FOIL_SCALE), pattern)
            job[1] = [foil_shade(st, i / FOIL_FRAMES, colour) for i in range(FOIL_FRAMES)]

        self._job = job                  # a superseded job finishes unseen and is dropped
        threading.Thread(target=work, name="holo-foil", daemon=True).start()

    def _advance_job(self):
        job = self._job
        if job is None or job[1] is None:
            return
        while len(job[2]) < FOIL_FRAMES and len(job[2]) < len(job[1]):
            job[2].append(self._tex(job[1][len(job[2])]))
            if len(job[2]) % FOIL_UPLOADS_PER_FRAME == 0:
                break
        if len(job[2]) == FOIL_FRAMES:
            self._foil, self._layers_for, self._job = job[2], job[0], None

    def _mask(self, panels):
        if panels not in self._masks:
            w, h = self._add.width, self._add.height
            m = art_mask(w, h, panels)
            inv = m.copy()
            inv[..., :3] = 255 - m[..., :3]               # 1 - mask, alpha stays opaque
            mask, inv = self._tex(m), self._tex(inv)
            inv.blend_mode = BLEND_ADD
            mask.blend_mode = BLEND_MOD
            self._masks[panels] = (mask, inv)
        return self._masks[panels]

    def _compose(self, card, ry, rx, panels=None):
        """Card + foil + glitter (everywhere but the text `panels`, or the whole card) + glare into
        the padded target: premultiplied, with a transparent GUTTER around the card."""
        import pygame
        r = self.renderer
        w, h = self._add.width, self._add.height
        full = pygame.Rect(0, 0, w, h)
        inner = pygame.Rect(GUTTER, GUTTER, w, h)
        view, glare, twinkle = self.lighting(ry, rx)
        mask = self._mask(tuple(map(tuple, panels))) if panels else None
        r.target = self._target
        r.draw_color = (0, 0, 0, 0)
        r.clear()
        card.blend_mode, card.alpha, card.color = self._modes["copy"], 255, (255, 255, 255)
        card.draw(dstrect=inner)                          # premultiplied copy: rgb a, a
        card.blend_mode = BLEND_BLEND                     # shared with grid mode: restore
        s = self.strength if self._foil else 0.0          # first foil still building: card only
        pos = (view % 1.0) * FOIL_FRAMES                  # the two pre-lit foil frames around s
        f0 = f1 = None
        if self._foil:
            f0 = self._foil[int(pos) % FOIL_FRAMES]
            f1 = self._foil[(int(pos) + 1) % FOIL_FRAMES]
        q = pos - int(pos)
        r.draw_color = (0, 0, 0, 255)
        if s > 0:                                         # MUL layer: foil * mask + (1 - mask)
            r.target = self._mul
            r.clear()
            f0.blend_mode, f0.alpha = BLEND_NONE, 255
            f0.draw(dstrect=full)
            f1.blend_mode, f1.alpha = BLEND_BLEND, round(255 * q)
            f1.draw(dstrect=full)
            if mask:
                mask[0].draw(dstrect=full)
                mask[1].draw(dstrect=full)
            r.target = self._target
            self._mul.alpha = round(255 * 0.3 * s)
            self._mul.draw(dstrect=inner)                 # scales rgb only: stays premultiplied
        if s > 0 or self.glitter > 0:                     # ADD layer: (foil + glitter) * mask
            r.target = self._add
            r.clear()
            if s > 0:
                for tex, wgt in ((f0, 1 - q), (f1, q)):
                    tex.blend_mode, tex.alpha = BLEND_ADD, round(255 * 0.6 * s * wgt)
                    tex.draw(dstrect=full)
            for g, tw in zip(self._glitter, twinkle):
                a = round(255 * self.glitter * tw)
                if a > 2:
                    g.alpha = a
                    g.draw(dstrect=full)
            self._target.blend_mode = BLEND_MOD           # the foil lies under the ink: light reflected
            self._target.draw(srcrect=inner, dstrect=full)   # off it is tinted by the (premultiplied)
            if mask:                                      # print, and dark ink or no card hides it
                mask[0].draw(dstrect=full)
            r.target = self._target
            self._add.draw(dstrect=inner)
        if self.glare > 0:                                # surface gloss: the whole card, only where covered
            gs = round(1.3 * max(w, h))
            g = round(255 * self.glare)
            self._glare.blend_mode, self._glare.alpha, self._glare.color = self._modes["gloss"], 255, (g, g, g)
            self._glare.draw(dstrect=pygame.Rect(GUTTER + round(glare[0] * w - gs / 2),
                                                 GUTTER + round(glare[1] * h - gs / 2), gs, gs))
            self._glare.color = (255, 255, 255)
        r.target = None

    def _strips(self, ry, rx, cx, cy, card_w, card_h, cap, angle, color=(255, 255, 255), alpha=255):
        """The padded composite as perspective strips, premultiplied "over" the current target.
        card_w x card_h is the card itself; the gutter is laid out in the same plane around it."""
        import pygame
        tex = self._target
        tex.blend_mode, tex.color, tex.alpha = self._modes["over"], color, alpha
        tw, th = tex.width, tex.height
        k = tw / (tw - 2 * GUTTER)                        # padded size / card size
        for sx, sw, dx, dy, dw, dh in self.strips_layout(ry, rx, cx, cy, card_w * k, card_h * k, tw, cap,
                                                         d=CAMERA_D * card_h):
            src, dst = pygame.Rect(sx, 0, sw, th), pygame.Rect(dx, dy, dw, dh)
            if angle:
                tex.draw(srcrect=src, dstrect=dst, angle=angle, origin=(cx - dx, cy - dy))
            else:
                tex.draw(srcrect=src, dstrect=dst)

    def draw(self, card, frame, flip_deg=0.0, size=None, panels=None):
        """Draw `card` (a Texture) as a holo card centred on the frame. `size`: the composite's
        resolution (default the card's); keep it fixed so lower mip levels don't rebuild layers.
        `panels`: text panels as (x0, y0, x1, y1) fractions of the card; with art_only on they stay
        clean and the foil covers the rest of the (full-bleed) art."""
        import pygame
        if card is None:
            return
        size = tuple(size or (card.width, card.height))
        self._ensure(size)
        ry, rx = self.tilt_angles(frame.t)
        ry_total = ry + flip_deg
        angle = 0.08 * ry * math.sin(TAU * self.tilt_speed * 0.41 * frame.t)   # slight in-plane roll
        card_h = self.size * frame.height
        card_w = card_h * size[0] / size[1]
        if card_w > 0.96 * frame.width:
            card_w = 0.96 * frame.width
            card_h = card_w * size[1] / size[0]
        cx, cy = frame.cx, frame.cy
        if self.backglow > 0:
            hue = (frame.t * 0.03 + ry / 180) % 1.0
            rgb = [round(255 * (0.5 + 0.5 * math.cos(TAU * (hue + k / 3)))) for k in range(3)]
            gs = round(1.9 * max(card_w, card_h))
            self._glare.blend_mode = BLEND_ADD
            self._glare.color, self._glare.alpha = rgb, round(255 * 0.6 * self.backglow)
            self._glare.draw(dstrect=pygame.Rect(round(cx - gs / 2), round(cy - gs / 2), gs, gs))
            self._glare.color = (255, 255, 255)
        self._compose(card, ry_total, rx, panels if self.art_only else None)
        r, k = self.renderer, SSAA if self.supersample else 1
        if k > 1:                                         # card + shadow into the k x stage around it
            bw, bh = math.ceil(card_w * 1.4) + 2, math.ceil(card_h * 1.4) + 2
            if self._stage is None or (self._stage.width, self._stage.height) != (k * bw, k * bh):
                from pygame._sdl2.video import Texture
                self._stage = Texture(self.renderer, (k * bw, k * bh), target=True)
            x0, y0 = round(cx - bw / 2), round(cy - bh / 2)
            r.target = self._stage
            r.draw_color = (0, 0, 0, 0)
            r.clear()
            cx, cy = k * (cx - x0), k * (cy - y0)
            card_w, card_h = k * card_w, k * card_h
        cap = int(self.strips)
        if self.shadow > 0:
            sx = -math.sin(math.radians(ry_total)) * 0.06 * card_w
            for i, grow in enumerate((1.06, 1.03, 1.0)):
                self._strips(ry_total, rx, cx + sx, cy + 0.025 * card_h, card_w * grow, card_h * grow,
                             SHADOW_STRIPS, angle, color=(0, 0, 0), alpha=round(70 * self.shadow * (i + 1) / 2))
        self._strips(ry_total, rx, cx, cy, card_w, card_h, cap, angle)
        self._target.color, self._target.alpha = (255, 255, 255), 255
        if k > 1:                                         # shrink exactly k:1 = k x k box filter
            r.target = None
            self._stage.blend_mode = self._modes["over"]
            self._stage.draw(dstrect=pygame.Rect(x0, y0, bw, bh))

    def release(self):
        self._target = self._mul = self._add = self._foil = self._glitter = self._glare = None
        self._stage = None
        self._masks = {}
        self._layers_for = self._job = None
