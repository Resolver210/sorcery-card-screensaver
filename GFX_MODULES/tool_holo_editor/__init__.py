"""tool_holo_editor - paint and tune a holographic foil pattern, with a live tilting-card preview.

Run:   python GFX_MODULES/tool_holo_editor [base_pattern]

A foil (fx_holo_card) is a set of per-pixel structure maps, fixed to the card:
    hue, sat, val        colour of each spot as seen at view s = 0
    glint                how strongly the spot flashes as the card tilts (0..1)
    phase                when it flashes:  val *= 1 - g + g (0.3 + 1.1 max(0, cos 2pi(freq s + phase))^3)
    disp                 which way its colour runs with tilt: hue += disp s  (+1 / -1)
The editor shows those maps lit at one view angle (centre) and paints them directly. Each dab of a
brush of radius r, hardness k and strength a has the weight
    w = a smoothstep(clip((1 - d / r) / (1 - k), 0, 1))           d = distance to the dab centre
and per mode:   set      m = lerp(m, value, w)          (hue and phase along the shorter way round)
                add      m += (value - 1/2) w
                smooth   m = lerp(m, 3x3 mean of m, w)  (hue and phase as unit vectors)
                noise    m = lerp(m, random, w)
                restore  m = lerp(m, base, w)           base = the generated pattern before painting
disp is discrete (+-1): each pixel takes the new sign with probability w.
Adjustments (hue offset / spread, saturation, brightness, glint) are non-destructive and saved with
the maps. Save writes fx_holo_card/patterns/<name>.npz; the screensaver lists it as 'custom_<name>'
in "Foil pattern" the next time it starts.

Controls: left drag = paint, right drag = restore (eraser), wheel over the canvas = brush size,
[ / ] brush size, Ctrl+Z / Ctrl+Y undo / redo, Ctrl+S save, N next preview card, Esc quit.
Panel: drag sliders (wheel = fine step), click the left / right half of a choice to step it. Changing
the base pattern, seed or scale regenerates (undoable); "Preview pattern" puts your live edit, any
built-in or any saved pattern on the preview card; picking an "Open saved" pattern loads it.
"""
import math
import os
import random
import struct
import sys
import time

from gfx_core import Module, register

GFX_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.dirname(GFX_DIR)              # the screensaver's folder (card PNGs under it)
CELL = (744, 1039)                                  # the screensaver's card cell
PREVIEW_SIZE = (372, 519)                           # preview composite: half size, fast rebuilds
CHANNELS = {"colour (hue)": "hue", "brightness": "val", "saturation": "sat", "glint": "glint",
            "glint timing": "phase", "shift direction": "disp"}
MODES = ("set", "add", "smooth", "noise", "restore")
CIRCULAR = ("hue", "phase")
LIMITS = {"sat": (0.0, 1.0), "val": (0.0, 2.0), "glint": (0.0, 1.0)}
VALUE_RANGE = {"val": 1.5}                          # brush value 0..1 -> 0..1.5 for brightness
UNDO_LIMIT = 40
COMMIT_EVERY_S = 0.15                               # preview picks up an edit after this (and its last build)
REGEN_DELAY_S = 0.3                                 # base / seed / scale settle this long before regenerating
LIVE_PREVIEW = "my pattern (live)"
BG, PANEL_BG, TEXT, DIM, ACCENT = (14, 14, 18), (26, 27, 33), (225, 225, 232), (140, 142, 155), (110, 170, 255)


def _screensaver():
    """card_screensaver (for its measured text-panel layout), or None: the editor works without it."""
    if IMAGES_DIR not in sys.path:
        sys.path.append(IMAGES_DIR)
    try:
        import card_screensaver
        return card_screensaver
    except Exception:
        return None


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24]) if head[:8] == b"\x89PNG\r\n\x1a\n" else (0, 0)


def find_cards(root, limit=4000):
    """Portrait card PNGs under root (the preview uses portrait cards)."""
    out = []
    for dirpath, _, files in os.walk(root):
        if os.sep + "GFX_MODULES" in dirpath or "correction_screenshots" in dirpath:
            continue
        out += [os.path.join(dirpath, f) for f in files if f.lower().endswith(".png")]
        if len(out) >= limit:
            break
    return [p for p in out if (lambda wh: wh[1] > wh[0] > 0)(png_size(p))]


# --------------------------------------------------------------------------- brush maths (numpy)

def brush_weight(shape, origin, centre, radius, hardness, strength):
    """w over a (h, w) region whose top-left is `origin`, for a dab at `centre` (map px)."""
    import numpy as np
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    d = np.hypot(xx + origin[0] + 0.5 - centre[0], yy + origin[1] + 0.5 - centre[1]) / max(radius, 0.5)
    f = np.clip((1 - d) / max(1e-3, 1 - hardness), 0, 1)
    return (f * f * (3 - 2 * f) * strength).astype(np.float32)


def apply_dab(maps, base, field, mode, value, x, y, radius, hardness, strength, rng):
    """Paint one dab into maps[field] (in place). Returns the touched rect (x0, y0, x1, y1) or None."""
    import numpy as np
    m = maps[field]
    h, w = m.shape
    r = radius + 1
    x0, y0 = max(0, int(x - r)), max(0, int(y - r))
    x1, y1 = min(w, int(x + r) + 1), min(h, int(y + r) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    wgt = brush_weight((y1 - y0, x1 - x0), (x0, y0), (x, y), radius, hardness, strength)
    reg = m[y0:y1, x0:x1]
    if field == "disp":                                   # discrete +-1
        hit = rng.random(reg.shape) < wgt
        if mode == "restore":
            new = base[field][y0:y1, x0:x1]
        elif mode == "noise":
            new = np.where(rng.random(reg.shape) < 0.5, -1.0, 1.0)
        elif mode == "smooth":
            new = np.sign(_box3(m, x0, y0, x1, y1) + 1e-6)
        else:
            new = 1.0 if value >= 0.5 else -1.0
        reg[...] = np.where(hit, new, reg)
        return x0, y0, x1, y1
    target = value * VALUE_RANGE.get(field, 1.0)
    if mode == "set":
        if field in CIRCULAR:
            reg += (((target - reg + 0.5) % 1.0) - 0.5) * wgt
        else:
            reg += (target - reg) * wgt
    elif mode == "add":
        reg += (value - 0.5) * VALUE_RANGE.get(field, 1.0) * wgt
    elif mode == "smooth":
        if field in CIRCULAR:
            ang = m * np.float32(math.tau)
            c, s = _box3(np.cos(ang), x0, y0, x1, y1), _box3(np.sin(ang), x0, y0, x1, y1)
            mean = np.arctan2(s, c) / np.float32(math.tau)
            reg += (((mean - reg + 0.5) % 1.0) - 0.5) * wgt
        else:
            reg += (_box3(m, x0, y0, x1, y1) - reg) * wgt
    elif mode == "noise":
        rnd = rng.random(reg.shape).astype(np.float32) * VALUE_RANGE.get(field, 1.0)
        if field in CIRCULAR:
            reg += (((rnd - reg + 0.5) % 1.0) - 0.5) * wgt
        else:
            reg += (rnd - reg) * wgt
    elif mode == "restore":
        b = base[field][y0:y1, x0:x1]
        if field in CIRCULAR:
            reg += (((b - reg + 0.5) % 1.0) - 0.5) * wgt
        else:
            reg += (b - reg) * wgt
    if field in LIMITS:
        np.clip(reg, *LIMITS[field], out=reg)
    return x0, y0, x1, y1


def _box3(m, x0, y0, x1, y1):
    """3x3 mean of m over the region (edges clamped)."""
    import numpy as np
    h, w = m.shape
    p = m[max(0, y0 - 1):min(h, y1 + 1), max(0, x0 - 1):min(w, x1 + 1)]
    p = np.pad(p, ((1 - (y0 - max(0, y0 - 1)), 1 - (min(h, y1 + 1) - y1)),
                   (1 - (x0 - max(0, x0 - 1)), 1 - (min(w, x1 + 1) - x1))), mode="edge")
    acc = sum(p[dy:dy + y1 - y0, dx:dx + x1 - x0] for dy in range(3) for dx in range(3))
    return acc / np.float32(9)


# --------------------------------------------------------------------------- panel widgets

class Widget:
    rows = 1.0

    def __init__(self, label, key=None):
        self.label, self.key, self.rect = label, key, None

    def press(self, ed, x, y, button):
        pass

    def drag(self, ed, x, y):
        pass

    def wheel(self, ed, d):
        pass


class Header(Widget):
    rows = 1.25

    def draw(self, ed, surf):
        r = self.rect
        surf.blit(ed.font_b.render(self.label, True, ACCENT), (r.x, r.y + r.h - ed.font_b.get_height() - 2))


class Slider(Widget):
    def __init__(self, label, key, lo, hi, step, fmt="{:.2f}"):
        super().__init__(label, key)
        self.lo, self.hi, self.step, self.fmt = lo, hi, step, fmt

    def track(self, ed):
        r = self.rect
        return r.x + int(r.w * 0.46), r.w - int(r.w * 0.46)

    def draw(self, ed, surf):
        import pygame
        r = self.rect
        surf.blit(ed.font.render(self.label, True, TEXT), (r.x, r.y + 3))
        tx, tw = self.track(ed)
        v = ed.v[self.key]
        f = (v - self.lo) / (self.hi - self.lo)
        bar = pygame.Rect(tx, r.y + 4, tw, r.h - 8)
        pygame.draw.rect(surf, (44, 46, 56), bar, border_radius=4)
        pygame.draw.rect(surf, (70, 100, 160), pygame.Rect(tx, bar.y, max(2, round(tw * f)), bar.h), border_radius=4)
        if self.key == "value" and ed.channel == "hue":       # brush hue swatch
            import colorsys
            c = [round(255 * k) for k in colorsys.hsv_to_rgb(v % 1, 0.8, 1)]
            pygame.draw.rect(surf, c, pygame.Rect(tx - 14, bar.y, 10, bar.h), border_radius=2)
        t = ed.font.render(self.fmt.format(v), True, TEXT)
        surf.blit(t, (tx + tw - t.get_width() - 6, r.y + 3))

    def _set_x(self, ed, x):
        tx, tw = self.track(ed)
        v = self.lo + min(1, max(0, (x - tx) / tw)) * (self.hi - self.lo)
        ed.set(self.key, round(v / self.step) * self.step)

    def press(self, ed, x, y, button):
        if x >= self.track(ed)[0]:
            self._set_x(ed, x)

    def drag(self, ed, x, y):
        self._set_x(ed, x)

    def wheel(self, ed, d):
        ed.set(self.key, min(self.hi, max(self.lo, ed.v[self.key] + d * self.step)))


class Choice(Widget):
    def __init__(self, label, key, options):
        super().__init__(label, key)
        self._options = options

    def options(self, ed):
        return list(self._options(ed) if callable(self._options) else self._options) or [""]

    def draw(self, ed, surf):
        r = self.rect
        surf.blit(ed.font.render(self.label, True, TEXT), (r.x, r.y + 3))
        t = ed.font.render(f"<  {ed.v[self.key]}  >", True, TEXT)
        surf.blit(t, (r.right - t.get_width() - 4, r.y + 3))

    def step(self, ed, d):
        opts = self.options(ed)
        i = opts.index(ed.v[self.key]) if ed.v[self.key] in opts else 0
        ed.set(self.key, opts[(i + d) % len(opts)])

    def press(self, ed, x, y, button):
        left = x < self.rect.right - self.rect.w * 0.27          # left half of the "< value >" area
        self.step(ed, -1 if left or button == 3 else 1)

    def wheel(self, ed, d):
        self.step(ed, -d)


class Toggle(Widget):
    def draw(self, ed, surf):
        import pygame
        r = self.rect
        surf.blit(ed.font.render(self.label, True, TEXT), (r.x, r.y + 3))
        box = pygame.Rect(r.right - r.h + 4, r.y + 4, r.h - 8, r.h - 8)
        pygame.draw.rect(surf, (70, 100, 160) if ed.v[self.key] else (44, 46, 56), box, border_radius=3)

    def press(self, ed, x, y, button):
        ed.set(self.key, not ed.v[self.key])


class Button(Widget):
    def __init__(self, label, action):
        super().__init__(label)
        self.action = action

    def draw(self, ed, surf):
        import pygame
        r = self.rect.inflate(0, -4)
        pygame.draw.rect(surf, (52, 60, 82), r, border_radius=5)
        t = ed.font.render(self.label, True, TEXT)
        surf.blit(t, (r.centerx - t.get_width() // 2, r.centery - t.get_height() // 2))

    def press(self, ed, x, y, button):
        self.action()


class TextField(Widget):
    def draw(self, ed, surf):
        import pygame
        r = self.rect
        surf.blit(ed.font.render(self.label, True, TEXT), (r.x, r.y + 3))
        box = pygame.Rect(r.x + int(r.w * 0.46), r.y + 2, r.w - int(r.w * 0.46), r.h - 4)
        pygame.draw.rect(surf, (44, 46, 56), box, border_radius=4)
        if ed.focus is self:
            pygame.draw.rect(surf, ACCENT, box, 1, border_radius=4)
        caret = "|" if ed.focus is self and int(time.time() * 2) % 2 else ""
        surf.blit(ed.font.render(ed.v[self.key] + caret, True, TEXT), (box.x + 6, r.y + 3))

    def press(self, ed, x, y, button):
        ed.focus = self


# --------------------------------------------------------------------------- the editor

class Editor:
    """State + UI + drawing. step(events, now) runs one frame (testable without real input)."""

    def __init__(self, renderer, window_size, ui_scale=1.0, base="cracked_ice", cards=None):
        import numpy as np
        import pygame
        from fx_holo_card import FOIL_SCALE, SDL2HoloCard
        self.np, self.pg = np, pygame
        self.r, self.size, self.s = renderer, window_size, ui_scale
        self.font = pygame.font.SysFont("segoeui,arial", round(14 * ui_scale))
        self.font_b = pygame.font.SysFont("segoeui,arial", round(14 * ui_scale), bold=True)
        self.W, self.H = round(CELL[0] * FOIL_SCALE), round(CELL[1] * FOIL_SCALE)   # = the screensaver's foil
        self.screensaver = _screensaver()
        self.rng = np.random.default_rng(7)
        self.v = {"base": base, "seed": 1, "scale": 1.0,
                  "paint": "glint", "mode": "set", "value": 1.0, "radius": 24.0, "hardness": 0.5, "strength": 0.6,
                  "hue_offset": 0.0, "hue_spread": 1.0, "sat": 1.0, "val": 1.0, "glint": 1.0,
                  "light": 0.0, "show_panels": True, "preview": LIVE_PREVIEW,
                  "colour": "silver", "fstrength": 0.8, "tilt": 18.0, "speed": 0.08, "ssaa": True,
                  "name": "my_foil", "saved": ""}
        self.focus = None
        self.status, self.status_t = "", 0.0
        self.undo, self.redo = [], []
        self.stroke = None                    # (button, last x, last y) while painting
        self.dragging = None                  # widget being dragged
        self.dirty_rect = None                # canvas region to re-shade
        self.panel_dirty = True
        self.commit_due = None                # perf_counter time the preview should pick up the edit
        self.regen_due = None                 # ... and the base pattern / seed / scale be regenerated
        self.live_name = None                 # the editor's current maps, as registered for the preview
        self.live_names = []
        self.live_n = 0
        self.cards = cards if cards is not None else find_cards(IMAGES_DIR)
        self.card_tex = self.card_panels = None
        self.holo = SDL2HoloCard(renderer)
        self.holo.set(size=0.86, hold=0.0, backglow=0.2, shadow=0.5)
        self._layout()
        self.canvas = None
        self.maps = self.base = None
        self.generate(record=False)
        self.next_card()
        self.apply_preview_params()

    # ---- layout -----------------------------------------------------------------------------
    def _widgets(self):
        from fx_holo_card import BUILTIN_PATTERNS, FOIL_COLOURS, custom_patterns
        return [
            Header("Start from a pattern"),
            Choice("Base pattern", "base", BUILTIN_PATTERNS),
            Slider("Seed", "seed", 1, 99, 1, "{:.0f}"),
            Slider("Feature scale", "scale", 0.25, 4.0, 0.05),
            Button("Regenerate  (replaces painting)", self.generate),
            Header("Brush"),
            Choice("Paint", "paint", list(CHANNELS)),
            Choice("Mode", "mode", MODES),
            Slider("Value", "value", 0.0, 1.0, 0.01),
            Slider("Size (px)", "radius", 1.0, 200.0, 1.0, "{:.0f}"),
            Slider("Hardness", "hardness", 0.0, 0.99, 0.01),
            Slider("Strength", "strength", 0.01, 1.0, 0.01),
            Header("Adjust whole foil (kept separately)"),
            Slider("Hue offset", "hue_offset", -0.5, 0.5, 0.01),
            Slider("Hue spread", "hue_spread", 0.0, 3.0, 0.01),
            Slider("Saturation", "sat", 0.0, 2.0, 0.01),
            Slider("Brightness", "val", 0.0, 2.0, 0.01),
            Slider("Glint", "glint", 0.0, 2.0, 0.01),
            Header("View"),
            Choice("Preview pattern", "preview", lambda ed: ed.preview_options()),
            Slider("Canvas light angle", "light", 0.0, 1.0, 0.005, "{:.3f}"),
            Toggle("Show text boxes", "show_panels"),
            Choice("Foil colour", "colour", list(FOIL_COLOURS)),
            Slider("Preview foil strength", "fstrength", 0.0, 1.0, 0.01),
            Slider("Preview tilt (deg)", "tilt", 0.0, 45.0, 0.5, "{:.1f}"),
            Slider("Preview tilt speed", "speed", 0.0, 0.5, 0.005, "{:.3f}"),
            Toggle("Preview supersampling", "ssaa"),
            Button("Next preview card  (N)", self.next_card),
            Header("File"),
            TextField("Name", "name"),
            Button("Save  (Ctrl+S)", self.save),
            Choice("Open saved", "saved", lambda ed: [p[len("custom_"):] for p in custom_patterns()]),
            Button("Undo (Ctrl+Z)    Redo (Ctrl+Y)", self.do_undo),
        ]

    def _layout(self):
        pg = self.pg
        W, H = self.size
        m = round(12 * self.s)
        self.panel = pg.Rect(0, 0, round(360 * self.s), H)
        self.widgets = self._widgets()
        row = round(25 * self.s)
        y = m
        for wd in self.widgets:
            h = round(row * wd.rows)
            wd.rect = pg.Rect(m, y, self.panel.w - 2 * m, h)
            y += h
        self.status_y = y + m
        ch = H - 2 * m
        cw = round(ch * self.W / self.H)
        self.canvas_rect = pg.Rect(self.panel.right + m, m, cw, ch)
        self.preview_rect = pg.Rect(self.canvas_rect.right + m, 0, W - self.canvas_rect.right - m, H)
        self.panel_surf = pg.Surface(self.panel.size)
        self.panel_tex = None

    # ---- state changes -----------------------------------------------------------------------
    @property
    def channel(self):
        return CHANNELS[self.v["paint"]]

    def adjust(self):
        return {k: self.v[a] for k, a in (("hue_offset", "hue_offset"), ("hue_spread", "hue_spread"),
                                          ("sat", "sat"), ("val", "val"), ("glint", "glint"))}

    def set(self, key, value):
        if self.v.get(key) == value:
            return
        self.v[key] = value
        self.panel_dirty = True
        if key in ("hue_offset", "hue_spread", "sat", "val", "glint"):
            self.mark_dirty()
            self.schedule_commit()
        elif key == "colour":                         # the card follows holo.colour by itself
            self.mark_dirty()
        elif key == "light":
            self.mark_dirty()
        if key in ("colour", "fstrength", "tilt", "speed", "show_panels", "ssaa"):
            self.apply_preview_params()
        if key in ("base", "seed", "scale"):          # regenerate once the choice settles
            self.regen_due = time.perf_counter() + REGEN_DELAY_S
        if key == "preview":
            self.show_preview_pattern()
        if key == "saved":
            self.load()

    def say(self, text):
        self.status, self.status_t = text, time.perf_counter()
        self.panel_dirty = True

    def mark_dirty(self, rect=None):
        rect = rect or (0, 0, self.W, self.H)
        d = self.dirty_rect
        self.dirty_rect = rect if d is None else (min(d[0], rect[0]), min(d[1], rect[1]),
                                                  max(d[2], rect[2]), max(d[3], rect[3]))

    def schedule_commit(self, delay=COMMIT_EVERY_S):
        """The maps or adjustments changed: show the live edit on the card again, soon."""
        if self.v["preview"] != LIVE_PREVIEW:
            self.v["preview"] = LIVE_PREVIEW
            self.panel_dirty = True
            self.show_preview_pattern()
        due = time.perf_counter() + delay
        if self.commit_due is None or due < self.commit_due:
            self.commit_due = due

    def apply_preview_params(self):
        h = self.holo
        h.set(colour=self.v["colour"], strength=self.v["fstrength"], tilt=self.v["tilt"],
              tilt_speed=self.v["speed"], art_only=self.v["show_panels"], supersample=self.v["ssaa"])

    def snapshot(self, fields):
        self.undo.append({k: self.maps[k].copy() for k in fields})
        del self.undo[:-UNDO_LIMIT]
        self.redo.clear()

    def _swap(self, src, dst):
        if not src:
            return False
        entry = src.pop()
        dst.append({k: self.maps[k].copy() for k in entry})
        for k, a in entry.items():
            if a.shape != self.maps[k].shape:
                return False
            self.maps[k][...] = a
        self.mark_dirty()
        self.schedule_commit(0)
        return True

    def do_undo(self):
        self.say("undone" if self._swap(self.undo, self.redo) else "nothing to undo")

    def do_redo(self):
        self.say("redone" if self._swap(self.redo, self.undo) else "nothing to redo")

    # ---- actions -----------------------------------------------------------------------------
    def generate(self, record=True):
        from fx_holo_card import FIELDS, foil_structure
        if record and self.maps:
            self.snapshot(FIELDS)
        st = foil_structure(self.W, self.H, self.v["base"], seed=int(self.v["seed"]), scale=self.v["scale"])
        self.maps = {k: self.np.array(st[k], self.np.float32) for k in FIELDS}
        self.base = {k: a.copy() for k, a in self.maps.items()}
        self.mark_dirty()
        self.schedule_commit(0)
        self.say(f"generated {self.v['base']} (seed {int(self.v['seed'])}, scale {self.v['scale']:.2f})")

    def save(self):
        from fx_holo_card import save_pattern
        name = save_pattern(self.v["name"], self.maps, self.adjust(),
                            {"base": self.v["base"], "seed": int(self.v["seed"]), "scale": self.v["scale"]})
        self.v["saved"] = name[len("custom_"):]
        self.say(f"saved as '{name}' (screensaver: Foil pattern, after restart)")

    def load(self):
        from fx_holo_card import FIELDS, load_pattern, resample_structure
        if not self.v["saved"]:
            self.say("no saved patterns yet")
            return
        try:
            maps, adjust, meta = load_pattern("custom_" + self.v["saved"])
        except (OSError, KeyError, ValueError) as e:
            self.say(f"could not load: {e}")
            return
        self.snapshot(FIELDS)
        maps = resample_structure(maps, self.W, self.H)
        self.maps = {k: self.np.array(maps[k], self.np.float32) for k in FIELDS}
        self.base = {k: a.copy() for k, a in self.maps.items()}
        for k, v in adjust.items():
            if k in self.v:
                self.v[k] = v
        self.v["name"] = self.v["saved"]
        for k in ("base", "seed", "scale"):
            if k in meta:
                self.v[k] = meta[k]
        self.mark_dirty()
        self.schedule_commit(0)
        self.say(f"loaded '{self.v['saved']}'")

    def next_card(self):
        pg = self.pg
        from pygame._sdl2.video import Texture
        if not self.cards:
            surf = pg.Surface(PREVIEW_SIZE, pg.SRCALPHA)
            surf.fill((90, 90, 100, 255))
            path = None
        else:
            path = random.choice(self.cards)
            img = pg.image.load(path)
            rgba = pg.Surface(img.get_size(), pg.SRCALPHA)   # 32-bit without a display mode
            rgba.blit(img, (0, 0))
            surf = pg.transform.smoothscale(rgba, PREVIEW_SIZE)
        self.card_tex = Texture.from_surface(self.r, surf)
        ss = self.screensaver
        self.card_panels = ss.text_panels(png_size(path) if path else PREVIEW_SIZE, PREVIEW_SIZE, False) if ss else None

    def preview_options(self):
        from fx_holo_card import BUILTIN_PATTERNS, custom_patterns
        return [LIVE_PREVIEW, *BUILTIN_PATTERNS, *custom_patterns()]

    def show_preview_pattern(self):
        """Point the preview card at the chosen pattern: the live edit, a built-in or a saved one."""
        choice = self.v["preview"]
        name = self.live_name if choice == LIVE_PREVIEW else choice
        if name:
            self.holo.__dict__["pattern"] = name      # set directly: live names aren't screensaver choices

    def commit(self):
        """Hand the current maps to the preview renderer under a fresh name (it rebuilds off-thread)."""
        from fx_holo_card import register_pattern, unregister_pattern
        self.live_n += 1
        name = f"~editor{self.live_n}"
        register_pattern(name, {k: a.copy() for k, a in self.maps.items()}, self.adjust())
        self.live_name = name
        self.show_preview_pattern()
        self.live_names.append(name)
        while len(self.live_names) > 3:               # a build may still be reading the previous ones
            unregister_pattern(self.live_names.pop(0))
        self.commit_due = None

    # ---- painting ----------------------------------------------------------------------------
    def to_map(self, x, y):
        c = self.canvas_rect
        return (x - c.x) * self.W / c.w, (y - c.y) * self.H / c.h

    def paint_to(self, x, y, button):
        mode = "restore" if button == 3 else self.v["mode"]
        field = self.channel
        _, lx, ly = self.stroke
        mx, my = self.to_map(x, y)
        r = self.v["radius"]
        n = max(1, int(math.hypot(mx - lx, my - ly) / max(1.0, r / 4)))
        for i in range(1, n + 1):
            px, py = lx + (mx - lx) * i / n, ly + (my - ly) * i / n
            rect = apply_dab(self.maps, self.base, field, mode, self.v["value"], px, py, r,
                             self.v["hardness"], self.v["strength"], self.rng)
            if rect:
                self.mark_dirty(rect)
        self.stroke = (button, mx, my)
        self.schedule_commit()

    def start_stroke(self, x, y, button):
        self.snapshot([self.channel])
        mx, my = self.to_map(x, y)
        self.stroke = (button, mx, my)
        rect = apply_dab(self.maps, self.base, self.channel, "restore" if button == 3 else self.v["mode"],
                         self.v["value"], mx, my, self.v["radius"], self.v["hardness"], self.v["strength"], self.rng)
        if rect:
            self.mark_dirty(rect)

    # ---- frame -------------------------------------------------------------------------------
    def handle(self, ev):
        """Returns False to quit."""
        pg = self.pg
        if ev.type == pg.QUIT:
            return False
        if ev.type == pg.KEYDOWN:
            ctrl = ev.mod & pg.KMOD_CTRL
            if self.focus is not None:
                if ev.key in (pg.K_RETURN, pg.K_KP_ENTER, pg.K_ESCAPE, pg.K_TAB):
                    self.focus = None
                elif ev.key == pg.K_BACKSPACE:
                    self.v[self.focus.key] = self.v[self.focus.key][:-1]
                elif ev.unicode and ev.unicode.isprintable() and len(self.v[self.focus.key]) < 40:
                    self.v[self.focus.key] += ev.unicode
                self.panel_dirty = True
                return True
            if ev.key == pg.K_ESCAPE:
                return False
            if ctrl and ev.key == pg.K_z:
                self.do_undo()
            elif ctrl and ev.key == pg.K_y:
                self.do_redo()
            elif ctrl and ev.key == pg.K_s:
                self.save()
            elif ev.key == pg.K_n:
                self.next_card()
            elif ev.key == pg.K_LEFTBRACKET:
                self.set("radius", max(1.0, self.v["radius"] / 1.2))
            elif ev.key == pg.K_RIGHTBRACKET:
                self.set("radius", min(200.0, self.v["radius"] * 1.2))
        elif ev.type == pg.MOUSEBUTTONDOWN and ev.button in (1, 3):
            self.focus = None
            if self.panel.collidepoint(ev.pos):
                for wd in self.widgets:
                    if wd.rect.collidepoint(ev.pos):
                        wd.press(self, ev.pos[0], ev.pos[1], ev.button)
                        self.dragging = wd if isinstance(wd, Slider) else None
                        break
                self.panel_dirty = True
            elif self.canvas_rect.collidepoint(ev.pos):
                self.start_stroke(ev.pos[0], ev.pos[1], ev.button)
        elif ev.type == pg.MOUSEBUTTONUP and ev.button in (1, 3):
            if self.stroke:
                self.stroke = None
                self.schedule_commit(0)
            self.dragging = None
        elif ev.type == pg.MOUSEMOTION:
            if self.dragging:
                self.dragging.drag(self, ev.pos[0], ev.pos[1])
            elif self.stroke:
                self.paint_to(ev.pos[0], ev.pos[1], self.stroke[0])
        elif ev.type == pg.MOUSEWHEEL:
            pos = pg.mouse.get_pos()
            if self.panel.collidepoint(pos):
                for wd in self.widgets:
                    if wd.rect.collidepoint(pos):
                        wd.wheel(self, ev.y)
                        break
            elif self.canvas_rect.collidepoint(pos):
                self.set("radius", min(200.0, max(1.0, self.v["radius"] * (1.15 if ev.y > 0 else 1 / 1.15))))
        return True

    def _shade_dirty(self):
        from fx_holo_card import adjust_structure, foil_shade
        pg = self.pg
        from pygame._sdl2.video import Texture
        if self.canvas is None:
            self.canvas = Texture(self.r, (self.W, self.H), streaming=True)
            self.dirty_rect = (0, 0, self.W, self.H)
        if self.dirty_rect is None:
            return
        x0, y0, x1, y1 = self.dirty_rect
        self.dirty_rect = None
        sub = {k: a[y0:y1, x0:x1] for k, a in self.maps.items()}
        rgba = foil_shade(adjust_structure(sub, self.adjust()), self.v["light"], self.v["colour"])
        surf = pg.image.frombuffer(rgba.tobytes(), (x1 - x0, y1 - y0), "RGBA")
        self.canvas.update(surf, pg.Rect(x0, y0, x1 - x0, y1 - y0))

    def _draw_panel(self):
        from pygame._sdl2.video import Texture
        if not self.panel_dirty and not (self.focus is not None):
            return
        surf = self.panel_surf
        surf.fill(PANEL_BG)
        for wd in self.widgets:
            wd.draw(self, surf)
        if self.status and time.perf_counter() - self.status_t < 8:
            for i, line in enumerate(self._wrap(self.status, self.panel.w - 24)):
                surf.blit(self.font.render(line, True, DIM), (12, self.status_y + i * self.font.get_height()))
        self.panel_tex = Texture.from_surface(self.r, surf)
        self.panel_dirty = False

    def _wrap(self, text, width):
        words, lines, cur = text.split(), [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if self.font.size(t)[0] > width and cur:
                lines.append(cur)
                cur = w
            else:
                cur = t
        return lines + [cur] if cur else lines

    def _draw_overlays(self):
        pg = self.pg
        r, c = self.r, self.canvas_rect
        if self.v["show_panels"] and self.screensaver:
            r.draw_color = (255, 255, 255, 255)
            for x0, y0, x1, y1 in self.screensaver.PANELS_PORTRAIT:
                r.draw_rect(pg.Rect(c.x + round(x0 * c.w), c.y + round(y0 * c.h),
                                    round((x1 - x0) * c.w), round((y1 - y0) * c.h)))
        mx, my = pg.mouse.get_pos()
        if c.collidepoint(mx, my):                    # brush outline
            rad = self.v["radius"] * c.w / self.W
            r.draw_color = (255, 255, 255, 255)
            pts = [(mx + rad * math.cos(a * math.tau / 40), my + rad * math.sin(a * math.tau / 40)) for a in range(41)]
            for p, q in zip(pts, pts[1:]):
                r.draw_line(p, q)

    def step(self, events, now, present=True):
        """One frame. Returns False to quit. present=False leaves the frame in the back buffer
        (e.g. to read it back: after a present its contents are undefined)."""
        pg = self.pg
        for ev in events:
            if not self.handle(ev):
                return False
        clock = time.perf_counter()                     # timers run on real time; `now` drives the animation
        if self.regen_due is not None and clock >= self.regen_due and not self.stroke:
            self.regen_due = None
            self.generate()
        # Hand the edit over only once the previous preview build is done: builds never pile up, so
        # the card keeps refreshing (every build time + COMMIT_EVERY_S) even during a long stroke.
        if self.commit_due is not None and clock >= self.commit_due and self.holo._job is None:
            self.commit()
        self._shade_dirty()
        self._draw_panel()
        r = self.r
        r.draw_color = (*BG, 255)
        r.clear()
        pv = self.preview_rect

        class F:
            t, width, height, cx, cy = now, pv.w, pv.h, pv.centerx, pv.centery

        self.holo.draw(self.card_tex, F, size=PREVIEW_SIZE, panels=self.card_panels)
        self.panel_tex.draw(dstrect=self.panel)
        self.canvas.draw(dstrect=self.canvas_rect)
        self._draw_overlays()
        if present:
            r.present()
        return True


def main(argv=None):
    """Open the editor window. argv: [base_pattern]."""
    argv = sys.argv[1:] if argv is None else argv
    os.environ.setdefault("SDL_RENDER_DRIVER", "direct3d11")
    os.environ.setdefault("SDL_RENDER_SCALE_QUALITY", "1")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    # The preview foil builds on a worker thread as hundreds of short numpy calls, each re-taking the GIL
    # from the render loop; at the default 5 ms switch interval a 0.25 s build took 2-5 s, at 0.5 ms ~0.5 s.
    sys.setswitchinterval(0.0005)
    import pygame
    from pygame._sdl2.video import Renderer, Window
    from fx_holo_card import BUILTIN_PATTERNS
    from infra_hw_budgets import enable_dpi_awareness
    base = argv[0] if argv and argv[0] in BUILTIN_PATTERNS else "cracked_ice"
    scale = enable_dpi_awareness()
    pygame.init()
    dw, dh = pygame.display.get_desktop_sizes()[0]
    size = (min(round(dw * 0.92), round(1900 * scale)), min(round(dh * 0.88), round(1150 * scale)))
    window = Window("Holo Pattern Editor", size=size)
    renderer = Renderer(window, vsync=True, target_texture=True)
    ed = Editor(renderer, size, scale, base=base)
    clock = pygame.time.Clock()
    while ed.step(pygame.event.get(), time.perf_counter()):
        clock.tick(240)
    pygame.quit()


@register
class HoloPatternEditor(Module):
    """Registry entry for the editor; HoloPatternEditor.run() opens the window."""
    NAME = "tool_holo_editor"
    KIND = "tool"

    @staticmethod
    def run(argv=None):
        main(argv)
