"""Card grid screensaver.

Recursively collects every PNG under ROOT (default: this script's folder), lays
them out in a grid of uniform cells sized to the largest card resolution found,
and scrolls slowly downward forever, wrapping back to the first card.

Performance / quality model (budgets target ~half of the machine's spare capacity):
  * DPI-aware, native-resolution Direct3D 11 renderer, vsync at the monitor's refresh.
  * Cards are decoded in a pool of worker *processes* (cpu_count / 4, below-normal
    priority), resampled with Lanczos to the cell size, and turned into a mip pyramid
    (1, 1/2, 1/4, 1/8) so zoomed-out or distant cards are drawn from a pre-filtered
    level instead of aliasing on the GPU.
  * Decoded pyramids live in a RAM cache (half of free RAM) and are uploaded to GPU
    textures per mip level on demand (half of VRAM), within a per-frame time budget.

Scroll model (p = scroll position in rows, H = row height in px):
  time   v -> [easing] -> [breathing] -> integrate p -> [bounce] -> [pause & glide]
  space  p_c = s_c * p + c * phase  ->  y = gap + (r - p_c) * H
         -> [drum] -> [perspective] -> [sway] -> [edge fade]
  fx     per card (FrameFX): [polar tunnel] -> [orbit] -> [ripple] -> [lens] -> [vortex]
         -> [flip wave] -> [chromatic wave];  whole frame: [feedback echo]
  order  card(r, c) = perm[(r * cols + c') mod n]   (c' mirrored on odd rows if snake)
Every module is tuned live from the settings panel (Tab); settings persist in
card_screensaver.json next to this script.

Keys:
  Tab / F1         show / hide settings panel
  Ctrl+S           save current settings as a new preset file (presets/ folder)
  [ / ]            load previous / next preset
  Down / Up        faster / slower (negative = reverse)
  1-9, 0           speed presets (0 = stop)
  Space            pause / resume
  + / -            zoom in / out
  Z                reset zoom to native 1:1
  R                toggle rotating landscape cards to fit portrait cells
  F                toggle fullscreen
  Esc / Q          quit

Panel mouse controls:
  drag slider / wheel = adjust,  Shift+wheel = x10,  right-click = reset to default,
  click a value = type an exact number (Enter to apply, Esc to cancel),
  click a section title = expand/collapse, its checkbox = enable/disable module.

Presets: any *.json next to this script (e.g. slots.json) or in presets/ is a preset;
[ / ] cycle through them, or start with one:
  python card_screensaver.py [ROOT] [--preset slots.json]
"Slots: clear stops" makes every stop of a pause & glide cycle land each column on whole
rows, centred, with every on-screen card fully visible, unfaded and unwarped.
"""
import ctypes
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from collections import OrderedDict
import multiprocessing

os.environ.setdefault("SDL_RENDER_SCALE_QUALITY", "1")  # linear filtering on GPU scaling
os.environ.setdefault("SDL_RENDER_DRIVER", "direct3d11")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame
from pygame._sdl2.video import Renderer, Texture, Window
from PIL import Image

BG = (12, 12, 16, 255)
PLACEHOLDER = (28, 28, 36, 255)
SPEED_STEP = 10           # px/s per arrow press
SPEED_PRESETS = [0, 10, 20, 35, 50, 80, 120, 200, 400, 800]
OSD_SECONDS = 1.5
MAX_ROWS_PER_COL = 120    # safety cap when warps make many rows visible
MAX_FPS = 360             # safety cap only; vsync paces frames at the monitor's refresh
MIP_LEVELS = 4            # 1, 1/2, 1/4, 1/8 of the cell size
UPLOAD_BUDGET_S = 0.002   # max time per frame spent uploading textures to the GPU
RECV_BUDGET_S = 0.0015    # max time per frame spent receiving decoded cards from workers
GPU_AHEAD_ROWS = 2        # rows past the screen edge kept as textures
RAM_AHEAD_ROWS = 24       # rows past the screen edge decoded into RAM
HALF_PI = math.pi / 2
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(SCRIPT_DIR, "card_screensaver.json")
PRESET_DIR = os.path.join(SCRIPT_DIR, "presets")


# --------------------------------------------------------------------------- hardware budgets

class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
               [(n, ctypes.c_ulonglong) for n in ("total_phys", "avail_phys", "total_page", "avail_page",
                                                  "total_virtual", "avail_virtual", "avail_ext_virtual")]


def ram_budget_bytes():
    """Half of the physical RAM free at startup."""
    if os.name == "nt":
        ms = _MemoryStatus()
        ms.dwLength = ctypes.sizeof(ms)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return ms.avail_phys // 2
    return 4 << 30


def vram_budget_bytes():
    """Half of the GPU's dedicated memory (NVIDIA via nvidia-smi), else 2 GB."""
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            return int(out.split()[0]) * (1 << 20) // 2
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
    return 2 << 30


def decode_workers():
    """cpu_count counts SMT threads, so /4 is half of the physical cores."""
    return max(2, (os.cpu_count() or 4) // 4)


def enable_dpi_awareness():
    """Render at native resolution instead of being bitmap-stretched by Windows scaling.
    Returns the UI scale factor (e.g. 1.25 at 125% display scaling)."""
    if os.name != "nt":
        return 1.0
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor aware
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            return 1.0
    try:
        return ctypes.windll.user32.GetDpiForSystem() / 96
    except (AttributeError, OSError):
        return 1.0


# --------------------------------------------------------------------------- settings schema

class Slider:
    def __init__(self, key, label, lo, hi, step, default):
        self.key, self.label, self.lo, self.hi, self.step, self.default = key, label, lo, hi, step, default
        self.decimals = max(0, math.ceil(-math.log10(step) - 1e-9))

    def clamp(self, v):
        v = min(self.hi, max(self.lo, v))
        return round(v, self.decimals)

    def snap(self, v):
        return self.clamp(self.lo + round((v - self.lo) / self.step) * self.step)

    def fmt(self, v):
        return f"{v:.{self.decimals}f}"


class Toggle:
    def __init__(self, key, label, default):
        self.key, self.label, self.default = key, label, default


class Choice:
    def __init__(self, key, label, options, default):
        self.key, self.label, self.options, self.default = key, label, options, default


class Button:
    key = None

    def __init__(self, label, action):
        self.label, self.action = label, action


class Section:
    def __init__(self, sid, title, enable_key, widgets):
        self.id, self.title, self.enable_key, self.widgets = sid, title, enable_key, widgets


SECTIONS = [
    Section("general", "General", None, [
        Slider("speed", "Speed (px/s)", -1000, 1000, 1, 20),
        Slider("zoom", "Zoom", 0.1, 3.0, 0.01, 1.0),
        Slider("gap", "Gap (px)", 0, 200, 1, 16),
        Toggle("rotate", "Rotate landscape", True),
        Button("Reset everything to defaults", "reset"),
    ]),
    Section("presets", "Presets", None, [
        Button("Save current as preset  (Ctrl+S)", "preset_save"),
        Button("Load previous preset  ( [ )", "preset_prev"),
        Button("Load next preset  ( ] )", "preset_next"),
    ]),
    # ---- time: how p(t) advances
    Section("ease", "Time: smooth speed changes", "ease_on", [
        Slider("ease_tau", "Time constant tau (s)", 0.01, 10, 0.01, 0.5),
    ]),
    Section("breath", "Time: breathing speed", "breath_on", [
        Slider("breath_amp", "Amplitude a", 0, 2, 0.01, 0.5),
        Slider("breath_period", "Period (s)", 0.5, 300, 0.1, 12),
    ]),
    Section("bounce", "Time: bounce back & forth", "bounce_on", [
        Slider("bounce_range", "Range L (rows)", 0.5, 500, 0.5, 10),
        Choice("bounce_shape", "Wave shape", ["cosine", "triangle"], "cosine"),
    ]),
    Section("step", "Time: pause & glide", "step_on", [
        Slider("step_hold", "Hold fraction", 0, 0.95, 0.01, 0.6),
        Slider("step_rows", "Rows per step", 1, 20, 1, 1),
        Choice("step_curve", "Glide curve", ["smoothstep", "smootherstep", "sine", "linear"], "smoothstep"),
    ]),
    Section("clear", "Slots: clear stops", "clear_on", [
        # Uses the pause & glide rows/hold/curve. Every stop lands each column on whole rows
        # with all cards fully on screen, unfaded and unwarped; parallax becomes per-reel spin
        # distance. Overrides bounce.
        Slider("clear_min_hold", "Min stop time (s)", 0, 30, 0.1, 2.0),
        Slider("clear_stagger", "Reel stop stagger", 0, 0.9, 0.01, 0.0),
        Toggle("clear_fit", "Shrink to fit full card", True),
        Toggle("clear_center", "Center rows on screen", True),
    ]),
    # ---- space: where cards are drawn
    Section("parallax", "Space: column parallax", "parallax_on", [
        Slider("par_spread", "Speed spread", 0, 2, 0.01, 0.3),
        Toggle("par_alt", "Alternate directions", False),
        Slider("par_phase", "Phase / column (rows)", -3, 3, 0.01, 0.0),
    ]),
    Section("drum", "Space: rotating drum", "drum_on", [
        Slider("drum_radius", "Radius (x half height)", 0.3, 4, 0.01, 1.0),
        Slider("drum_pinch", "Width pinch", 0, 1, 0.01, 0.0),
    ]),
    Section("tilt", "Space: perspective tilt", "tilt_on", [
        Slider("tilt_vp", "Vanishing pt (x height)", -2, 0.9, 0.01, 0.1),
        Slider("tilt_k", "Depth compression", 0.1, 5, 0.01, 1.0),
        Slider("tilt_depth", "Extra rows drawn", 0, 40, 1, 10),
    ]),
    Section("sway", "Space: horizontal sway", "sway_on", [
        Slider("sway_amp", "Amplitude A (px)", 0, 600, 1, 40),
        Slider("sway_len", "Wavelength (px)", 50, 8000, 10, 1500),
        Slider("sway_freq", "Frequency (Hz)", -2, 2, 0.01, 0.1),
    ]),
    Section("fade", "Space: edge fade", "fade_on", [
        Slider("fade_top", "Top (x height)", 0, 0.5, 0.01, 0.15),
        Slider("fade_bottom", "Bottom (x height)", 0, 0.5, 0.01, 0.15),
    ]),
    # ---- fx: per-card maths applied after layout and warps (see FrameFX)
    Section("polar", "FX: polar tunnel", "polar_on", [
        Slider("polar_turns", "Turns (columns wrap)", 1, 6, 1, 1),
        Slider("polar_radius", "Outer radius (x diag)", 0.2, 3, 0.01, 1.0),
        Slider("polar_spin", "Spin (rev/s)", -1, 1, 0.005, 0.02),
        Toggle("polar_inward", "Flow inward", True),
        Slider("polar_cx", "Centre X (x half w)", -1, 1, 0.01, 0.0),
        Slider("polar_cy", "Centre Y (x half h)", -1, 1, 0.01, 0.0),
    ]),
    Section("vortex", "FX: vortex swirl", "vortex_on", [
        Slider("vortex_strength", "Twist (turns)", -3, 3, 0.01, 0.5),
        Slider("vortex_radius", "Radius (x half diag)", 0.05, 3, 0.01, 0.6),
        Slider("vortex_osc", "Oscillate (Hz, 0=off)", 0, 2, 0.01, 0.05),
    ]),
    Section("ripple", "FX: ripple", "ripple_on", [
        Slider("ripple_amp", "Amplitude (px)", 0, 400, 1, 60),
        Slider("ripple_len", "Wavelength (px)", 50, 4000, 10, 600),
        Slider("ripple_speed", "Wave speed (px/s)", -2000, 2000, 10, 300),
        Slider("ripple_decay", "Decay (x half diag)", 0.05, 5, 0.01, 1.0),
        Slider("ripple_scale", "Scale pulse", 0, 1, 0.01, 0.15),
    ]),
    Section("lens", "FX: roaming lens", "lens_on", [
        Slider("lens_mag", "Magnification", 0, 4, 0.01, 1.0),
        Slider("lens_radius", "Radius (px)", 50, 2000, 10, 450),
        Slider("lens_path_w", "Path width (x half w)", 0, 1, 0.01, 0.7),
        Slider("lens_path_h", "Path height (x half h)", 0, 1, 0.01, 0.6),
        Slider("lens_a", "Lissajous a", 1, 7, 1, 3),
        Slider("lens_b", "Lissajous b", 1, 7, 1, 2),
        Slider("lens_speed", "Path speed (Hz)", 0, 1, 0.005, 0.03),
    ]),
    Section("orbit", "FX: orbit field", "orbit_on", [
        Slider("orbit_r", "Radius (px)", 0, 400, 1, 40),
        Slider("orbit_freq", "Frequency (Hz)", -3, 3, 0.01, 0.25),
        Slider("orbit_kr", "Phase / row (rad)", -3.14, 3.14, 0.01, 0.8),
        Slider("orbit_kc", "Phase / column (rad)", -3.14, 3.14, 0.01, 0.5),
        Slider("orbit_ratio", "Ellipse ratio y/x", 0, 2, 0.01, 1.0),
        Slider("orbit_wobble", "Card wobble (deg)", 0, 45, 0.5, 0),
    ]),
    Section("flip", "FX: flip wave", "flip_on", [
        Slider("flip_freq", "Frequency (Hz)", -3, 3, 0.01, 0.2),
        Slider("flip_lx", "Wavelength X (px)", 100, 10000, 10, 2000),
        Slider("flip_ly", "Wavelength Y (px)", 100, 10000, 10, 4000),
        Slider("flip_max", "Max turn (deg)", 0, 180, 1, 180),
        Slider("flip_shade", "Back-face shading", 0, 1, 0.01, 0.6),
    ]),
    Section("color", "FX: chromatic wave", "color_on", [
        Slider("color_strength", "Tint strength", 0, 1, 0.01, 0.6),
        Slider("color_len", "Wavelength (px)", 100, 10000, 10, 2500),
        Slider("color_dir", "Direction (deg)", -180, 180, 1, 30),
        Slider("color_speed", "Speed (Hz)", -2, 2, 0.01, 0.1),
        Slider("color_pulse", "Brightness pulse", 0, 1, 0.01, 0.0),
        Slider("color_pulse_freq", "Pulse freq (Hz)", 0, 5, 0.01, 0.5),
    ]),
    Section("echo", "FX: feedback echo", "echo_on", [
        Slider("echo_halflife", "Trail half-life (s)", 0, 3, 0.01, 0.35),
        Slider("echo_zoom", "Zoom per second", 0.5, 2, 0.005, 1.08),
        Slider("echo_rot", "Rotation (deg/s)", -180, 180, 0.5, 6),
        Slider("echo_dx", "Drift X (px/s)", -500, 500, 1, 0),
        Slider("echo_dy", "Drift Y (px/s)", -500, 500, 1, 0),
    ]),
    # ---- order: which card goes in each slot
    Section("order", "Order: card sequence", None, [
        Choice("order", "Sort", ["path", "name", "shuffle"], "path"),
        Slider("seed", "Shuffle seed", 0, 9999, 1, 1),
        Button("Reshuffle", "reshuffle"),
        Toggle("snake", "Snake rows", False),
    ]),
]
WIDGETS = {w.key: w for s in SECTIONS for w in s.widgets if w.key}


def default_settings():
    cfg = {k: w.default for k, w in WIDGETS.items()}
    cfg.update({s.enable_key: False for s in SECTIONS if s.enable_key})
    return cfg


def apply_settings(cfg, data):
    """Copy validated values from `data` (e.g. parsed JSON) into `cfg`."""
    for k, v in data.items():
        if k not in cfg:
            continue
        w = WIDGETS.get(k)
        if isinstance(w, Slider) and isinstance(v, (int, float)) and not isinstance(v, bool):
            cfg[k] = w.clamp(v)
        elif isinstance(w, Choice) and v in w.options:
            cfg[k] = v
        elif isinstance(cfg[k], bool) and isinstance(v, bool):
            cfg[k] = v


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def load_settings():
    cfg = default_settings()
    apply_settings(cfg, read_json(SETTINGS_FILE) or {})
    return cfg


def save_settings(cfg, path=None):
    path = path or SETTINGS_FILE
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        return True
    except OSError as e:
        print(f"could not save settings to {path}: {e}", file=sys.stderr)
        return False


def list_presets():
    """Preset paths: *.json next to the script (e.g. slots.json), then presets/*.json."""
    paths = []
    for d in (SCRIPT_DIR, PRESET_DIR):
        try:
            names = sorted(f for f in os.listdir(d) if f.lower().endswith(".json"))
        except OSError:
            continue
        paths.extend(os.path.join(d, f) for f in names
                     if os.path.join(d, f) != SETTINGS_FILE)
    return paths


def find_preset(name):
    for p in (name, os.path.join(SCRIPT_DIR, name), os.path.join(PRESET_DIR, name)):
        if os.path.isfile(p):
            return os.path.abspath(p)
    return None


# --------------------------------------------------------------------------- easing helpers

def smoothstep(e0, e1, x):
    if e1 <= e0:
        return 1.0 if x >= e0 else 0.0
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


GLIDE_CURVES = {
    "smoothstep": lambda x: x * x * (3 - 2 * x),
    "smootherstep": lambda x: x * x * x * (x * (6 * x - 15) + 10),
    "sine": lambda x: (1 - math.cos(math.pi * x)) / 2,
    "linear": lambda x: x,
}
BOUNCE_WAVES = {
    "cosine": lambda x: (1 - math.cos(math.pi * x)) / 2,
    "triangle": lambda x: 1 - abs((x % 2) - 1),
}
TAU = 2 * math.pi
THIRD = TAU / 3


class FrameFX:
    """The FX modules, applied per card after layout and warps.

    Each takes the card centre (X, Y), size (W, H) and accumulates a rotation, mirror
    flag and RGB tint. Every effect is scaled by `act` (reel motion from clear stops;
    1.0 otherwise) so stopped reels are always drawn clean. Constants are computed once
    per frame in __init__; card() is the per-card hot path."""

    def __init__(self, cfg, t, sw, sh, grid_w, x_left):
        self.sw, self.sh = sw, sh
        self.cx, self.cy = sw / 2, sh / 2
        self.diag = math.hypot(sw, sh) / 2
        self.polar = cfg["polar_on"]
        self.orbit = cfg["orbit_on"]
        self.ripple = cfg["ripple_on"]
        self.lens = cfg["lens_on"]
        self.vortex = cfg["vortex_on"]
        self.flip = cfg["flip_on"]
        self.color = cfg["color_on"]
        self.moves = self.polar or self.orbit or self.ripple or self.lens or self.vortex
        self.any = self.moves or self.flip or self.color
        if self.polar:
            # Conformal log-polar map z' = c + R*exp((x + iy) / L): with L = grid_w / (2*pi*turns)
            # a card's angular width equals its radial height, so cards keep their shape.
            self.p_L = grid_w / (TAU * int(cfg["polar_turns"]))
            self.p_R = cfg["polar_radius"] * self.diag
            self.p_cx = self.cx + cfg["polar_cx"] * sw / 2
            self.p_cy = self.cy + cfg["polar_cy"] * sh / 2
            self.p_spin = TAU * cfg["polar_spin"] * t
            self.p_in = cfg["polar_inward"]
            self.p_x0 = x_left
        if self.orbit:
            self.o_r, self.o_w = cfg["orbit_r"], TAU * cfg["orbit_freq"] * t
            self.o_kr, self.o_kc = cfg["orbit_kr"], cfg["orbit_kc"]
            self.o_ratio, self.o_wob = cfg["orbit_ratio"], cfg["orbit_wobble"]
        if self.ripple:
            self.r_amp, self.r_k = cfg["ripple_amp"], TAU / cfg["ripple_len"]
            self.r_shift = cfg["ripple_speed"] * t
            self.r_decay = cfg["ripple_decay"] * self.diag
            self.r_scale = cfg["ripple_scale"]
        if self.lens:
            ph = TAU * cfg["lens_speed"] * t
            self.l_x = self.cx + cfg["lens_path_w"] * sw / 2 * math.sin(cfg["lens_a"] * ph + HALF_PI)
            self.l_y = self.cy + cfg["lens_path_h"] * sh / 2 * math.sin(cfg["lens_b"] * ph)
            self.l_mag, self.l_r2 = cfg["lens_mag"], cfg["lens_radius"] ** 2
        if self.vortex:
            osc = cfg["vortex_osc"]
            self.v_s = TAU * cfg["vortex_strength"] * (math.cos(TAU * osc * t) if osc > 0 else 1.0)
            self.v_r2 = (cfg["vortex_radius"] * self.diag) ** 2
        if self.flip:
            self.f_w = TAU * cfg["flip_freq"] * t
            self.f_kx, self.f_ky = TAU / cfg["flip_lx"], TAU / cfg["flip_ly"]
            self.f_max = math.radians(cfg["flip_max"])
            self.f_full = cfg["flip_max"] >= 179.5
            self.f_shade = cfg["flip_shade"]
        if self.color:
            k = TAU / cfg["color_len"]
            a = math.radians(cfg["color_dir"])
            self.c_kx, self.c_ky = k * math.cos(a), k * math.sin(a)
            self.c_w = TAU * cfg["color_speed"] * t
            self.c_str = cfg["color_strength"]
            self.c_bright = 1 - cfg["color_pulse"] * (0.5 - 0.5 * math.sin(TAU * cfg["color_pulse_freq"] * t))

    def row_range(self, v0, v1, row_h, cfg):
        """Widen the virtual y-range iterated, for effects that pull far rows on screen."""
        if self.polar:
            near, far = math.log(3 / self.p_R), math.log(1.2 * self.diag / self.p_R)
            if self.p_in:          # r = R * exp((y - sh) / L)
                v0, v1 = min(v0, self.sh + self.p_L * near), max(v1, self.sh + self.p_L * far + row_h)
            else:                  # r = R * exp(-y / L)
                v0, v1 = min(v0, -self.p_L * far - row_h), max(v1, -self.p_L * near)
        if self.vortex:
            v0, v1 = min(v0, self.cy - self.diag), max(v1, self.cy + self.diag)
        m = (cfg["orbit_r"] if self.orbit else 0) + (cfg["ripple_amp"] if self.ripple else 0)
        return v0 - m, v1 + m

    def card(self, X, Y, W, H, act, r, c):
        ang, mirror, tr, tg, tb = 0.0, False, 1.0, 1.0, 1.0
        if self.polar:
            L = self.p_L
            theta = (X - self.p_x0) / L + self.p_spin
            if self.p_in:
                rad = self.p_R * math.exp((Y - self.sh) / L)
                pa = math.degrees(theta) - 90      # card's top faces the centre
            else:
                rad = self.p_R * math.exp(-Y / L)
                pa = math.degrees(theta) + 90
            s = rad / L
            X += (self.p_cx + rad * math.cos(theta) - X) * act
            Y += (self.p_cy + rad * math.sin(theta) - Y) * act
            k = 1 + (s - 1) * act
            W, H = W * k, H * k
            ang += ((pa + 180) % 360 - 180) * act
        if self.orbit:
            ph = self.o_w + self.o_kr * r + self.o_kc * c
            X += self.o_r * act * math.cos(ph)
            Y += self.o_r * self.o_ratio * act * math.sin(ph)
            ang += self.o_wob * act * math.sin(ph)
        if self.ripple:
            dx, dy = X - self.cx, Y - self.cy
            d = math.hypot(dx, dy)
            if d > 1e-6:
                wave = math.sin(self.r_k * (d - self.r_shift)) * math.exp(-d / self.r_decay) * act
                push = self.r_amp * wave / d
                X, Y = X + dx * push, Y + dy * push
                k = 1 + self.r_scale * wave
                W, H = W * k, H * k
        if self.lens:
            dx, dy = X - self.l_x, Y - self.l_y
            m = 1 + self.l_mag * math.exp(-(dx * dx + dy * dy) / self.l_r2) * act
            X, Y, W, H = self.l_x + dx * m, self.l_y + dy * m, W * m, H * m
        if self.vortex:
            dx, dy = X - self.cx, Y - self.cy
            phi = self.v_s * math.exp(-(dx * dx + dy * dy) / self.v_r2) * act
            cs, sn = math.cos(phi), math.sin(phi)
            X, Y = self.cx + dx * cs - dy * sn, self.cy + dx * sn + dy * cs
            ang += math.degrees(phi)
        if self.flip:
            th = self.f_w - self.f_kx * X - self.f_ky * Y
            turn = (th if self.f_full else self.f_max * math.sin(th)) * act
            cv = math.cos(turn)
            W *= abs(cv)
            mirror = cv < 0
            shade = 1 - self.f_shade * (1 - abs(cv))
            tr, tg, tb = tr * shade, tg * shade, tb * shade
        if self.color:
            ph = self.c_kx * X + self.c_ky * Y - self.c_w
            k, b = self.c_str * act, 1 - (1 - self.c_bright) * act
            tr *= b * (1 - k * (0.5 - 0.5 * math.sin(ph)))
            tg *= b * (1 - k * (0.5 - 0.5 * math.sin(ph + THIRD)))
            tb *= b * (1 - k * (0.5 - 0.5 * math.sin(ph + 2 * THIRD)))
        return X, Y, W, H, ang, mirror, (round(255 * tr), round(255 * tg), round(255 * tb))


# --------------------------------------------------------------------------- card loading

def png_size(path):
    """Read width/height from the PNG IHDR chunk without decoding the image."""
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", head[16:24])


def collect(root):
    paths = []
    for d, dirs, files in os.walk(root):
        dirs.sort()
        paths.extend(os.path.join(d, f) for f in sorted(files) if f.lower().endswith(".png"))
    cards, cell_w, cell_h = [], 0, 0
    for p in paths:
        size = png_size(p)
        if not size:
            continue
        w, h = size
        # Normalise to portrait so landscape cards (Sites) share the same cell.
        cell_w, cell_h = max(cell_w, min(w, h)), max(cell_h, max(w, h))
        cards.append(p)
    return cards, cell_w, cell_h


def _worker_loop(conn):
    """Decode worker process: (card, gen, path, cell, rotate, levels) in, (card, gen, levels, err) out."""
    if os.name == "nt":   # yield to everything else on the machine
        BELOW_NORMAL_PRIORITY_CLASS = 0x4000
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break
        if msg is None:
            break
        card, gen, path, cell, rotate, levels = msg
        try:
            result, err = decode_card(path, cell, rotate, levels), None
        except Exception as e:
            result, err = None, repr(e)
        try:
            conn.send((card, gen, result, err))
        except (OSError, EOFError):
            break


class DecodePool:
    """Worker processes on duplex pipes, drained by the main thread itself.

    concurrent.futures relies on a result-handler *thread*, but pygame's vsync'd
    Renderer.present() holds the GIL while it waits, starving that thread (measured:
    ~1k vs ~3M wake-ups/s). Polling the pipes between frames avoids helper threads."""

    def __init__(self, n, depth=3):
        ctx = multiprocessing.get_context("spawn")
        self.depth = depth
        self.workers = []          # [process, connection, outstanding tasks]
        for _ in range(n):
            here, there = ctx.Pipe(duplex=True)
            proc = ctx.Process(target=_worker_loop, args=(there,), daemon=True)
            proc.start()
            there.close()
            self.workers.append([proc, here, 0])

    def free_slots(self):
        return sum(self.depth - w[2] for w in self.workers)

    def submit(self, msg):
        w = min(self.workers, key=lambda w: w[2])
        if w[2] >= self.depth:
            return False
        w[1].send(msg)             # small message: never blocks
        w[2] += 1
        return True

    def drain(self, deadline):
        """Receive finished results until `deadline` (always at least one if ready)."""
        out = []
        for w in self.workers:
            while w[2] and w[1].poll():
                out.append(w[1].recv())
                w[2] -= 1
                if time.perf_counter() > deadline:
                    return out
        return out

    def close(self):
        for proc, conn, _ in self.workers:
            try:
                conn.send(None)
            except OSError:
                pass
        for proc, conn, _ in self.workers:
            proc.join(0.5)
            if proc.is_alive():
                proc.terminate()
            conn.close()


def decode_card(path, cell, rotate, levels):
    """Runs in a worker process. Returns [(size, rgba_bytes), ...] for each mip level."""
    with Image.open(path) as im:
        im = im.convert("RGBA")
    if rotate and im.width > im.height:
        im = im.transpose(Image.Transpose.ROTATE_90)
    cw, ch = cell
    scale = min(cw / im.width, ch / im.height)
    size = (round(im.width * scale), round(im.height * scale))
    if size != im.size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    if size != cell:
        canvas = Image.new("RGBA", cell, (0, 0, 0, 0))
        canvas.paste(im, ((cw - size[0]) // 2, (ch - size[1]) // 2))
        im = canvas
    out = [(im.size, im.tobytes())]
    for lvl in range(1, levels):   # each level from the previous one: 2x Lanczos steps are cheap
        im = im.resize((max(1, cw >> lvl), max(1, ch >> lvl)), Image.Resampling.LANCZOS)
        out.append((im.size, im.tobytes()))
    return out


class CardCache:
    """Process-pool decode -> RAM cache of mip pyramids -> GPU textures per mip level."""

    def __init__(self, renderer, cards, cell, rotate, pool):
        self.renderer, self.cards, self.cell = renderer, cards, cell
        self.rotate = rotate
        self.generation = 0                 # bumps on rotate change; stale decodes are dropped
        self.pool = pool
        self.workers = len(pool.workers)
        self.warm_cursor = 0                # background pre-decode of the whole collection
        self.inflight = set()               # cards requested in the current generation
        self.ram = OrderedDict()            # card -> [(size, bytes)] per level (LRU)
        self.ram_bytes, self.ram_budget = 0, ram_budget_bytes()
        self.gpu = OrderedDict()            # (card, level) -> (Texture, nbytes) (LRU)
        self.gpu_bytes, self.gpu_budget = 0, vram_budget_bytes()
        self.bad = set()

    def describe(self):
        return (f"decode workers {self.workers}, RAM cache {self.ram_budget >> 20} MB, "
                f"VRAM budget {self.gpu_budget >> 20} MB")

    def level_bytes(self, level):
        return (self.cell[0] >> level) * (self.cell[1] >> level) * 4

    def get(self, card, level):
        """Best texture available now: the requested level, else the nearest loaded one."""
        for lv in sorted(range(MIP_LEVELS), key=lambda x: abs(x - level)):
            entry = self.gpu.get((card, lv))
            if entry:
                self.gpu.move_to_end((card, lv))
                return entry[0]
        return None

    def _collect(self):
        for card, gen, levels, err in self.pool.drain(time.perf_counter() + RECV_BUDGET_S):
            if gen != self.generation:          # decoded before a rotate toggle
                continue
            self.inflight.discard(card)
            if err:                             # corrupt file: keep a placeholder, never retry
                print(f"skip {self.cards[card]}: {err}", file=sys.stderr)
                self.bad.add(card)
                continue
            self.ram[card] = levels
            self.ram_bytes += sum(len(b) for _, b in levels)
        while self.ram_bytes > self.ram_budget and len(self.ram) > 1:
            _, levels = self.ram.popitem(last=False)
            self.ram_bytes -= sum(len(b) for _, b in levels)

    def _upload(self, card, level):
        size, data = self.ram[card][level]
        self.ram.move_to_end(card)
        surf = pygame.image.frombuffer(data, size, "RGBA")
        tex = Texture.from_surface(self.renderer, surf)
        nbytes = len(data)
        self.gpu[(card, level)] = (tex, nbytes)
        self.gpu_bytes += nbytes

    def service(self, wanted, prefetch):
        """`wanted`: (card, level) pairs needed as textures, highest priority first.
        `prefetch`: cards to decode into RAM when workers are otherwise idle."""
        self._collect()
        budget = self.gpu_budget * 3 // 4
        uploads, decodes, used = [], [], 0
        for card, level in wanted:
            used += self.level_bytes(level)
            if used > budget:
                break
            if (card, level) in self.gpu or card in self.bad:
                continue
            (uploads if card in self.ram else decodes).append((card, level))

        deadline = time.perf_counter() + UPLOAD_BUDGET_S
        for card, level in uploads:
            if time.perf_counter() > deadline:
                break
            if (card, level) not in self.gpu:
                self._upload(card, level)
        while self.gpu_bytes > self.gpu_budget and self.gpu:
            _, (_, nbytes) = self.gpu.popitem(last=False)
            self.gpu_bytes -= nbytes

        for card in dict.fromkeys([c for c, _ in decodes] + list(prefetch)):
            if not self._submit(card):
                break
        # Idle workers fill the RAM cache with the rest of the collection (stops at 90% of
        # budget so it never evicts), making later zooms, reshuffles and loops upload-only.
        # One slot per worker stays free for cards that are about to be on screen.
        n = len(self.cards)
        while (self.pool.free_slots() > self.workers and self.warm_cursor < n
               and self.ram_bytes < self.ram_budget * 9 // 10):
            self._submit(self.warm_cursor)
            self.warm_cursor += 1

    def _submit(self, card):
        """Returns False once the pool is full."""
        if card in self.inflight or card in self.ram or card in self.bad:
            return True
        if not self.pool.submit((card, self.generation, self.cards[card], self.cell, self.rotate, MIP_LEVELS)):
            return False
        self.inflight.add(card)
        return True

    def set_rotate(self, rotate):
        self.rotate = rotate
        self.generation += 1
        self.warm_cursor = 0
        self.inflight.clear()
        self.ram.clear()
        self.ram_bytes = 0
        self.gpu.clear()
        self.gpu_bytes = 0

    def close(self):
        self.pool.close()


# --------------------------------------------------------------------------- settings panel

# Base geometry at 100% display scaling; scale_ui() multiplies these for high-DPI screens.
PANEL_W = 420
ROW_H = 26
PAD = 10
LABEL_X = 22
TRACK_X, TRACK_W = 212, 110
VALUE_X, VALUE_W = 332, 78
CHECK_SIZE = 14
FONT_PX = 14
OSD_FONT_PX = 28
PANEL_BG = (16, 16, 22, 232)
HEADER_BG = (34, 34, 46, 255)
TEXT = (230, 230, 236)
DIM = (120, 120, 132)
ACCENT = (110, 170, 255)
TRACK = (70, 70, 86)
HINTS = ["Drag / wheel adjust   Shift+wheel x10",
         "Right-click default   Click value to type"]


def scale_ui(s):
    g = globals()
    for name in ("PANEL_W", "ROW_H", "PAD", "LABEL_X", "TRACK_X", "TRACK_W", "VALUE_X", "VALUE_W",
                 "CHECK_SIZE", "FONT_PX", "OSD_FONT_PX"):
        g[name] = round(g[name] * s)


class Panel:
    def __init__(self, renderer, cfg, on_button):
        self.renderer, self.cfg, self.on_button = renderer, cfg, on_button
        self.font = pygame.font.SysFont("consolas,couriernew", FONT_PX)
        self.font_b = pygame.font.SysFont("consolas,couriernew", FONT_PX, bold=True)
        self.collapsed = {s.id: s.id not in ("general", "presets") for s in SECTIONS}
        self.open = False
        self.scroll = 0
        self.x = 0
        self.vis_h = 0
        self.dirty = True
        self.tex = None
        self.height = 0
        self.drag = None          # Slider being dragged
        self.edit = None          # [Slider, text] while typing a value
        self.rows = []

    # ---- layout / drawing
    def _layout(self):
        self.rows = []
        for s in SECTIONS:
            self.rows.append((s, None))
            if not self.collapsed[s.id]:
                self.rows.extend((s, w) for w in s.widgets)

    def _text(self, surf, s, x, y, color=TEXT, bold=False, right=False):
        img = (self.font_b if bold else self.font).render(s, True, color)
        if right:
            x -= img.get_width()
        surf.blit(img, (x, y + (ROW_H - img.get_height()) // 2))

    def _checkbox(self, surf, x, y, on, enabled=True):
        r = pygame.Rect(x, y + (ROW_H - CHECK_SIZE) // 2, CHECK_SIZE, CHECK_SIZE)
        pygame.draw.rect(surf, ACCENT if on and enabled else DIM, r, 0 if on else 1, border_radius=3)

    def _render(self):
        self._layout()
        self.height = PAD * 2 + (len(self.rows) + len(HINTS)) * ROW_H
        surf = pygame.Surface((PANEL_W, self.height), pygame.SRCALPHA)
        surf.fill(PANEL_BG)
        cfg = self.cfg
        inset = max(2, ROW_H // 8)
        line_w = max(2, ROW_H // 9)
        for i, (s, w) in enumerate(self.rows):
            y = PAD + i * ROW_H
            active = s.enable_key is None or cfg[s.enable_key]
            if w is None:
                pygame.draw.rect(surf, HEADER_BG, (0, y + 1, PANEL_W, ROW_H - 2))
                arrow = "+ " if self.collapsed[s.id] else "- "
                self._text(surf, arrow + s.title, PAD, y, TEXT if active else DIM, bold=True)
                if s.enable_key:
                    self._checkbox(surf, PANEL_W - PAD - CHECK_SIZE, y, cfg[s.enable_key])
                continue
            color = TEXT if active else DIM
            if isinstance(w, Button):
                r = pygame.Rect(LABEL_X, y + inset, PANEL_W - LABEL_X - PAD, ROW_H - 2 * inset)
                pygame.draw.rect(surf, HEADER_BG, r, border_radius=4)
                pygame.draw.rect(surf, ACCENT, r, 1, border_radius=4)
                img = self.font.render(w.label, True, TEXT)
                surf.blit(img, img.get_rect(center=r.center))
                continue
            self._text(surf, w.label, LABEL_X, y, color)
            v = cfg[w.key]
            if isinstance(w, Slider):
                cy = y + ROW_H // 2
                pygame.draw.line(surf, TRACK, (TRACK_X, cy), (TRACK_X + TRACK_W, cy), line_w)
                frac = (v - w.lo) / (w.hi - w.lo)
                kx = TRACK_X + round(min(1, max(0, frac)) * TRACK_W)
                pygame.draw.line(surf, ACCENT if active else DIM, (TRACK_X, cy), (kx, cy), line_w)
                pygame.draw.circle(surf, ACCENT if active else DIM, (kx, cy), ROW_H // 4)
                if self.edit and self.edit[0] is w:
                    box = pygame.Rect(VALUE_X, y + inset, VALUE_W, ROW_H - 2 * inset)
                    pygame.draw.rect(surf, (0, 0, 0), box)
                    pygame.draw.rect(surf, ACCENT, box, 1)
                    self._text(surf, self.edit[1] + "|", VALUE_X + VALUE_W - 4, y, TEXT, right=True)
                else:
                    self._text(surf, w.fmt(v), VALUE_X + VALUE_W - 4, y, color, right=True)
            elif isinstance(w, Toggle):
                self._checkbox(surf, TRACK_X, y, v, active)
                self._text(surf, "on" if v else "off", TRACK_X + CHECK_SIZE + 8, y, color)
            elif isinstance(w, Choice):
                self._text(surf, f"< {v} >", TRACK_X, y, color)
        y = PAD + len(self.rows) * ROW_H
        for i, h in enumerate(HINTS):
            self._text(surf, h, PAD, y + i * ROW_H, DIM)
        self.tex = Texture.from_surface(self.renderer, surf)
        self.dirty = False

    def draw(self, sw, sh):
        if not self.open:
            return
        if self.dirty:
            self._render()
        self.x = sw - PANEL_W
        self.vis_h = min(self.height, sh)
        self.scroll = max(0, min(self.scroll, self.height - self.vis_h))
        self.tex.draw(srcrect=pygame.Rect(0, self.scroll, PANEL_W, self.vis_h),
                      dstrect=pygame.Rect(self.x, 0, PANEL_W, self.vis_h))

    # ---- interaction
    def _hit(self, pos):
        mx, my = pos
        px = mx - self.x
        if not (0 <= px < PANEL_W and 0 <= my < self.vis_h):
            return None, None, px
        i = (my + self.scroll - PAD) // ROW_H
        if 0 <= i < len(self.rows):
            s, w = self.rows[i]
            return s, w, px
        return None, None, px

    def contains(self, pos):
        return self.open and 0 <= pos[0] - self.x < PANEL_W and pos[1] < self.vis_h

    def _set(self, key, value):
        self.cfg[key] = value
        self.dirty = True

    def _slider_from_x(self, w, px):
        frac = (px - TRACK_X) / TRACK_W
        self._set(w.key, w.snap(w.lo + frac * (w.hi - w.lo)))

    def _commit_edit(self):
        w, text = self.edit
        self.edit = None
        try:
            self._set(w.key, w.clamp(float(text)))
        except ValueError:
            pass
        self.dirty = True

    def handle(self, ev):
        """Returns True when the event was consumed by the panel."""
        if self.edit:
            if ev.type == pygame.TEXTINPUT:
                self.edit[1] += "".join(ch for ch in ev.text if ch in "0123456789.-+e")
                self.dirty = True
                return True
            if ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                    self._commit_edit()
                elif ev.key == pygame.K_ESCAPE:
                    self.edit = None
                    self.dirty = True
                elif ev.key == pygame.K_BACKSPACE:
                    self.edit[1] = self.edit[1][:-1]
                    self.dirty = True
                return True
            if ev.type == pygame.MOUSEBUTTONDOWN:
                self._commit_edit()      # clicking elsewhere applies the typed value
        if not self.open:
            return False

        if ev.type == pygame.MOUSEMOTION and self.drag:
            self._slider_from_x(self.drag, ev.pos[0] - self.x)
            return True
        if ev.type == pygame.MOUSEBUTTONUP and self.drag:
            self.drag = None
            return True
        if ev.type == pygame.MOUSEWHEEL:
            pos = pygame.mouse.get_pos()
            if not self.contains(pos):
                return False
            s, w, px = self._hit(pos)
            mult = 10 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 1
            if isinstance(w, Slider):
                self._set(w.key, w.clamp(self.cfg[w.key] + ev.y * w.step * mult))
            elif isinstance(w, Choice):
                opts = w.options
                self._set(w.key, opts[(opts.index(self.cfg[w.key]) - ev.y) % len(opts)])
            else:
                self.scroll -= ev.y * ROW_H * 2
            return True
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3):
            if not self.contains(ev.pos):
                return False
            s, w, px = self._hit(ev.pos)
            if s is None:
                return True
            if w is None:                                    # section header
                if ev.button == 1:
                    if s.enable_key and px >= PANEL_W - PAD - CHECK_SIZE - 8:
                        self._set(s.enable_key, not self.cfg[s.enable_key])
                    else:
                        self.collapsed[s.id] = not self.collapsed[s.id]
                        self.dirty = True
                return True
            if ev.button == 3:                               # reset widget to default
                if w.key:
                    self._set(w.key, w.default)
                return True
            if isinstance(w, Button):
                self.on_button(w.action)
                self.dirty = True
            elif isinstance(w, Slider):
                if px >= VALUE_X:
                    self.edit = [w, ""]
                    self.dirty = True
                elif px >= TRACK_X - 8:
                    self.drag = w
                    self._slider_from_x(w, px)
            elif isinstance(w, Toggle):
                self._set(w.key, not self.cfg[w.key])
            elif isinstance(w, Choice):
                opts = w.options
                step = -1 if px < TRACK_X + TRACK_W // 3 else 1
                self._set(w.key, opts[(opts.index(self.cfg[w.key]) + step) % len(opts)])
            return True
        if ev.type == pygame.MOUSEBUTTONDOWN and self.contains(ev.pos):
            return True
        return False


# --------------------------------------------------------------------------- main loop

def poll_events():
    """pygame.event.get(), surviving events whose windowID 0 the _sdl2 Window bridge can't map
    (seen when other processes take focus); that batch is dropped instead of crashing."""
    try:
        return pygame.event.get()
    except (KeyError, SystemError):
        return []


def main():
    args = sys.argv[1:]
    preset_arg = None
    if "--preset" in args:
        i = args.index("--preset")
        if i + 1 >= len(args):
            sys.exit("--preset needs a file name, e.g. --preset slots.json")
        preset_arg = args[i + 1]
        del args[i:i + 2]
    preset_path = find_preset(preset_arg) if preset_arg else None
    if preset_arg and not preset_path:
        sys.exit(f"Preset not found: {preset_arg}")
    root = args[0] if args else SCRIPT_DIR
    cards, cell_w, cell_h = collect(root)
    if not cards:
        sys.exit(f"No PNG cards found under {root}")
    n = len(cards)

    # Start decode workers before the window exists so their spawn can't steal its focus.
    pool = DecodePool(decode_workers())
    ui_scale = enable_dpi_awareness()
    scale_ui(ui_scale)
    pygame.init()
    desktop = pygame.display.get_desktop_sizes()[0]
    window = Window("Card Screensaver", size=desktop, fullscreen_desktop=True)
    renderer = Renderer(window, vsync=True, target_texture=True)   # target textures: feedback echo
    font = pygame.font.SysFont("segoeui,arial", OSD_FONT_PX, bold=True)

    cfg = load_settings()
    if preset_path:
        data = read_json(preset_path)
        if data is None:
            sys.exit(f"Unreadable preset: {preset_path}")
        cfg = default_settings()
        apply_settings(cfg, data)
    cache = CardCache(renderer, cards, (cell_w, cell_h), cfg["rotate"], pool)
    print(f"{n} cards, cell {cell_w}x{cell_h}, screen {desktop[0]}x{desktop[1]} (UI x{ui_scale:g}), "
          f"{cache.describe()}")

    def build_order():
        idx = list(range(n))
        if cfg["order"] == "name":
            idx.sort(key=lambda i: (os.path.basename(cards[i]).lower(), cards[i]))
        elif cfg["order"] == "shuffle":
            random.Random(int(cfg["seed"])).shuffle(idx)
        return idx

    # index into list_presets() of the last loaded/saved preset
    preset_pos = list_presets().index(preset_path) if preset_path in list_presets() else -1

    def save_preset():
        nonlocal preset_pos
        stamp = time.strftime("preset_%Y-%m-%d_%H-%M-%S")
        name, i = stamp + ".json", 2
        while os.path.exists(os.path.join(PRESET_DIR, name)):   # same-second saves
            name, i = f"{stamp}_{i}.json", i + 1
        path = os.path.join(PRESET_DIR, name)
        if save_settings(cfg, path):
            preset_pos = list_presets().index(path)
            osd(f"Saved preset {name}")
        else:
            osd("Could not save preset")

    def load_preset(step):
        nonlocal preset_pos
        paths = list_presets()
        if not paths:
            osd("No presets saved yet (Ctrl+S)")
            return
        preset_pos = (preset_pos + step) % len(paths) if preset_pos >= 0 else (0 if step > 0 else len(paths) - 1)
        name = os.path.basename(paths[preset_pos])
        data = read_json(paths[preset_pos])
        if data is None:
            osd(f"Unreadable preset {name}")
            return
        cfg.clear()
        cfg.update(default_settings())
        apply_settings(cfg, data)
        panel.dirty = True
        osd(f"Loaded {name}  ({preset_pos + 1}/{len(paths)})")

    def on_button(action):
        if action == "reset":
            cfg.clear()
            cfg.update(default_settings())
        elif action == "reshuffle":
            cfg["seed"] = (int(cfg["seed"]) + 1) % 10000
            cfg["order"] = "shuffle"
        elif action == "preset_save":
            save_preset()
        elif action == "preset_prev":
            load_preset(-1)
        elif action == "preset_next":
            load_preset(1)

    panel = Panel(renderer, cfg, on_button)

    perm, order_key = build_order(), (cfg["order"], int(cfg["seed"]))
    paused = False
    fullscreen = True
    anim_t = 0.0        # animation clock (stops while paused)
    v = cfg["speed"]    # actual speed after easing, px/s
    p_base = 0.0        # integrated scroll position, rows
    p_prev = 0.0
    motion_dir = 1
    bounce_anchor, bounce_was = 0.0, cfg["bounce_on"]
    # clear stops: step index, time within the step, direction, glide progress
    clear_k, clear_t, clear_dir, clear_glide, clear_was = 0, 0.0, 1, 0.0, False
    echo_tex, echo_size = None, None   # feedback echo: [current, previous] screen-sized targets
    osd_tex, osd_until = None, 0
    clock = pygame.time.Clock()

    def osd(text):
        nonlocal osd_tex, osd_until
        osd_tex = Texture.from_surface(renderer, font.render(text, True, (240, 240, 240), (0, 0, 0)))
        osd_until = pygame.time.get_ticks() + OSD_SECONDS * 1000

    def speed_text():
        return f"Speed {cfg['speed']:+.0f} px/s" + ("  (paused)" if paused else "")

    def set_cfg(key, value):
        cfg[key] = WIDGETS[key].clamp(value) if isinstance(WIDGETS[key], Slider) else value
        panel.dirty = True

    running = True
    while running:
        dt = min(clock.tick(MAX_FPS) / 1000.0, 0.1)   # clamp so a stall doesn't jump the scroll
        for ev in poll_events():
            if ev.type == pygame.QUIT:
                running = False
                continue
            if panel.handle(ev):
                continue
            if ev.type != pygame.KEYDOWN:
                continue
            k = ev.key
            ctrl = ev.mod & pygame.KMOD_CTRL
            if k in (pygame.K_ESCAPE, pygame.K_q):
                running = False
            elif k == pygame.K_s and ctrl:
                save_preset()
            elif k == pygame.K_LEFTBRACKET:
                load_preset(-1)
            elif k == pygame.K_RIGHTBRACKET:
                load_preset(1)
            elif k in (pygame.K_TAB, pygame.K_F1):
                panel.open = not panel.open
            elif k == pygame.K_DOWN:
                set_cfg("speed", cfg["speed"] + SPEED_STEP); osd(speed_text())
            elif k == pygame.K_UP:
                set_cfg("speed", cfg["speed"] - SPEED_STEP); osd(speed_text())
            elif pygame.K_0 <= k <= pygame.K_9:
                set_cfg("speed", SPEED_PRESETS[k - pygame.K_0]); osd(speed_text())
            elif k == pygame.K_SPACE:
                paused = not paused; osd(speed_text())
            elif k in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                set_cfg("zoom", cfg["zoom"] * 1.1); osd(f"Zoom {cfg['zoom']:.0%}")
            elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                set_cfg("zoom", cfg["zoom"] / 1.1); osd(f"Zoom {cfg['zoom']:.0%}")
            elif k == pygame.K_z:
                set_cfg("zoom", 1.0); osd("Zoom 100%")
            elif k == pygame.K_r:
                set_cfg("rotate", not cfg["rotate"])
                osd("Rotate landscape: " + ("on" if cfg["rotate"] else "off"))
            elif k == pygame.K_f:
                fullscreen = not fullscreen
                if fullscreen:
                    window.set_fullscreen(desktop=True)
                else:
                    window.set_windowed()
                    window.size = (desktop[0] * 2 // 3, desktop[1] * 2 // 3)
                    window.position = pygame.WINDOWPOS_CENTERED
        pygame.mouse.set_visible(panel.open or not fullscreen)

        # ---- react to settings changed from keys, panel or presets
        if cfg["rotate"] != cache.rotate:
            cache.set_rotate(cfg["rotate"])
        if (cfg["order"], int(cfg["seed"])) != order_key:
            perm, order_key = build_order(), (cfg["order"], int(cfg["seed"]))
        if cfg["bounce_on"] and not bounce_was:
            bounce_anchor = p_base
        bounce_was = cfg["bounce_on"]

        # ---- grid geometry
        sw, sh = window.size
        clear = cfg["clear_on"]
        zoom = cfg["zoom"]
        if clear and cfg["clear_fit"]:
            zoom = min(zoom, 0.96 * sh / cell_h)     # a whole card always fits vertically
        cw, ch = max(1, round(cell_w * zoom)), max(1, round(cell_h * zoom))
        gap = round(cfg["gap"] * zoom)
        cols = max(1, (sw - gap) // (cw + gap))
        row_h = ch + gap
        x0 = (sw - (cols * cw + (cols - 1) * gap)) // 2
        y0 = gap                                     # screen y of row r when r == scroll position
        if clear and cfg["clear_center"]:
            rows_fit = max(1, (sh + gap) // row_h)
            y0 = (sh - (rows_fit * row_h - gap)) / 2

        def mip_for(h):
            """Smallest pre-filtered level that is still at least as tall as the drawn card."""
            if h <= 0:
                return MIP_LEVELS - 1
            return min(MIP_LEVELS - 1, max(0, int(math.log2(cell_h / h))))

        base_level = mip_for(ch)

        # ---- time modules: v -> easing -> breathing -> integrate -> bounce -> pause & glide
        if not paused:
            anim_t += dt
        target = 0.0 if paused else cfg["speed"]
        if cfg["ease_on"]:
            v += (target - v) * (1 - math.exp(-dt / cfg["ease_tau"]))
        else:
            v = target
        v_eff = v
        if cfg["breath_on"]:
            v_eff *= 1 + cfg["breath_amp"] * math.sin(2 * math.pi * anim_t / cfg["breath_period"])
        p_base += v_eff * dt / row_h
        p = p_base
        N = cfg["step_rows"]
        curve = GLIDE_CURVES[cfg["step_curve"]]
        glide = 0.0                                  # clear stops: overall glide progress 0..1
        if clear:
            # Time-based stop schedule: hold >= min stop time, glide at the current speed.
            if not clear_was:
                clear_k, clear_t, clear_glide = round(p_prev / N), 0.0, 0.0
            rows_per_s = abs(v_eff) / row_h
            if rows_per_s > 1e-6:                    # at speed 0 / paused the reels freeze in place
                T = N / rows_per_s
                hold_t = max(cfg["step_hold"] * T, cfg["clear_min_hold"])
                glide_t = max(1e-3, (1 - cfg["step_hold"]) * T)
                if clear_t < hold_t <= clear_t + dt:  # leaving the stop: commit direction
                    clear_dir = 1 if v_eff > 0 else -1
                clear_t += dt
                if clear_t >= hold_t + glide_t:
                    clear_k += clear_dir
                    clear_t = 0.0
                clear_glide = min(1.0, max(0.0, (clear_t - hold_t) / glide_t))
            glide = clear_glide
            p = N * (clear_k + clear_dir * curve(glide))
            p_base = p                               # so turning clear stops off doesn't jump
        clear_was = clear
        if cfg["bounce_on"] and not clear:
            L = cfg["bounce_range"]
            p = bounce_anchor + L * BOUNCE_WAVES[cfg["bounce_shape"]]((p_base - bounce_anchor) / L)
        if cfg["step_on"] and not clear:
            hold = cfg["step_hold"]
            q = p / N
            whole = math.floor(q)
            f = q - whole
            f = 0.0 if f < hold else curve((f - hold) / (1 - hold))
            p = N * (whole + f)
        if p != p_prev:
            motion_dir = 1 if p > p_prev else -1
        p_prev = p

        # ---- space modules: per-column position, then warps applied to each card's edges
        drum, tilt = cfg["drum_on"], cfg["tilt_on"]
        sway, fade = cfg["sway_on"], cfg["fade_on"]
        R = cfg["drum_radius"] * sh / 2
        pinch = cfg["drum_pinch"]
        vp = cfg["tilt_vp"] * sh
        depth_k = cfg["tilt_k"]
        cx = sw / 2

        def warp(y):
            """Screen y -> (warped y, horizontal scale toward centre)."""
            s = 1.0
            if drum:
                u = max(-HALF_PI, min(HALF_PI, (y - sh / 2) / R))
                y = sh / 2 + R * math.sin(u)
                s *= 1 - pinch * (1 - math.cos(u))
            if tilt:
                # Plane perspective: distance z up from the bottom edge converges on vp.
                d = sh - vp
                kz = depth_k * (sh - y)
                k = d / max(d * 0.02, kz + d)
                y = sh - d * (1 - k)
                s *= k
            return y, s

        v0, v1 = 0.0, float(sh)
        if drum:
            v0, v1 = sh / 2 - HALF_PI * R, sh / 2 + HALF_PI * R
            if clear:                                # stopped reels are drawn unwarped
                v0, v1 = min(v0, 0.0), max(v1, float(sh))
        if tilt:
            v0 -= cfg["tilt_depth"] * row_h

        if cfg["parallax_on"]:
            spread, phase = cfg["par_spread"], cfg["par_phase"]
            col_speed = [1 + spread * ((c / (cols - 1) - 0.5) * 2 if cols > 1 else 0) for c in range(cols)]
            if cfg["par_alt"]:
                col_speed = [s if c % 2 == 0 else -s for c, s in enumerate(col_speed)]
        else:
            spread, phase = 0.0, 0.0
            col_speed = [1.0] * cols
        col_active = [1.0] * cols                    # 0 = reel stopped (draw clean), 1 = in motion
        if clear:
            # Reels: whole-row spin distance and offset per column, so every stop is row-aligned.
            stagger = cfg["clear_stagger"] if cols > 1 else 0.0
            window_len = 1 - stagger
            col_p = []
            for c in range(cols):
                m_c = round(N * col_speed[c])
                f_c = min(1.0, max(0.0, (glide - stagger * c / max(1, cols - 1)) / window_len))
                col_p.append(m_c * (clear_k + clear_dir * curve(f_c)) + round(c * phase))
                col_active[c] = math.sin(math.pi * f_c)
        else:
            col_p = [col_speed[c] * p + c * phase for c in range(cols)]

        snake = cfg["snake"]

        def card_at(r, c):
            if snake and r % 2:
                c = cols - 1 - c
            return perm[(r * cols + c) % n]

        fx = FrameFX(cfg, anim_t, sw, sh, cols * (cw + gap), x0 - gap / 2)
        if fx.any:
            v0, v1 = fx.row_range(v0, v1, row_h, cfg)
        act_max = max(col_active)

        # Feedback echo: render into an offscreen target that starts with the previous frame,
        # faded (half-life), zoomed, rotated and drifted about the screen centre.
        echo = cfg["echo_on"]
        if echo:
            if echo_size != (sw, sh):
                echo_tex = [Texture(renderer, (sw, sh), target=True) for _ in range(2)]
                for et in echo_tex:
                    et.blend_mode = 1           # SDL_BLENDMODE_BLEND
                    renderer.target = et
                    renderer.draw_color = BG
                    renderer.clear()
                echo_size = (sw, sh)
            renderer.target = echo_tex[0]
        elif echo_tex:
            echo_tex, echo_size = None, None    # free the VRAM when the module is off
        renderer.draw_color = BG
        renderer.clear()
        if echo:
            hl = cfg["echo_halflife"]
            keep = (0.5 ** (dt / hl) if hl > 0 else 0.0) * act_max
            if keep > 0.004:
                z = cfg["echo_zoom"] ** dt
                ew, eh = sw * z, sh * z
                prev = echo_tex[1]
                prev.alpha = round(255 * keep)
                prev.draw(dstrect=pygame.Rect(round(sw / 2 - ew / 2 + cfg["echo_dx"] * dt),
                                              round(sh / 2 - eh / 2 + cfg["echo_dy"] * dt),
                                              round(ew), round(eh)),
                          angle=cfg["echo_rot"] * dt)

        visible, gpu_ahead, ram_ahead = [], [], []
        sway_a, sway_l, sway_w = cfg["sway_amp"], cfg["sway_len"], 2 * math.pi * cfg["sway_freq"] * anim_t
        fade_t, fade_b = cfg["fade_top"] * sh, cfg["fade_bottom"] * sh
        for c in range(cols):
            pc = col_p[c]
            act = col_active[c]
            r_start = math.floor(pc + (v0 - y0 - ch) / row_h)
            r_end = min(math.floor(pc + (v1 - y0) / row_h), r_start + MAX_ROWS_PER_COL)
            col_cx = x0 + c * (cw + gap) + cw / 2
            for r in range(r_start, r_end + 1):
                yt = y0 + (r - pc) * row_h
                yb = yt + ch
                if (drum or tilt) and act > 0:
                    # Warps blend in with reel motion (act), so stopped cards are undistorted.
                    wt, _ = warp(yt)
                    wb, _ = warp(yb)
                    yc, s = warp((yt + yb) / 2)
                    wt, wb = yt + (wt - yt) * act, yb + (wb - yb) * act
                    yc, s = (yt + yb) / 2 + (yc - (yt + yb) / 2) * act, 1 + (s - 1) * act
                else:
                    wt, wb, yc, s = yt, yb, (yt + yb) / 2, 1.0
                h_draw = wb - wt
                if h_draw < 1 or (not fx.moves and (wb < 0 or wt > sh)):
                    continue
                w_draw = cw * s
                xc = cx + (col_cx - cx) * s
                if sway:
                    xc += sway_a * act * math.sin(2 * math.pi * yc / sway_l + sway_w)
                alpha = 255
                if fade:
                    alpha = round(255 * smoothstep(0, fade_t, yc) * smoothstep(0, fade_b, sh - yc))
                    if clear and wt >= -0.5 and wb <= sh + 0.5:   # whole card on screen: fade only in motion
                        alpha = round(alpha + (255 - alpha) * (1 - act))
                    if alpha <= 0:
                        continue
                ang, mirror, tint = 0.0, False, (255, 255, 255)
                if fx.any:
                    xc, yc, w_draw, h_draw, ang, mirror, tint = fx.card(xc, yc, w_draw, h_draw, act, r, c)
                    if h_draw < 1 or w_draw < 0.5:
                        continue
                    if fx.moves:
                        rad = (w_draw + h_draw) / 2      # generous bound for a rotated card
                        if xc + rad < 0 or xc - rad > sw or yc + rad < 0 or yc - rad > sh:
                            continue
                    wt = yc - h_draw / 2
                rect = pygame.Rect(round(xc - w_draw / 2), round(wt), max(1, round(w_draw)), round(h_draw))
                idx = card_at(r, c)
                level = mip_for(h_draw)
                visible.append((h_draw, idx, level))
                tex = cache.get(idx, level)
                if tex:
                    tex.alpha = alpha
                    tex.color = tint
                    if ang or mirror:
                        tex.draw(dstrect=rect, angle=ang, flip_x=mirror)
                    else:
                        tex.draw(dstrect=rect)
                else:
                    a = alpha / 255
                    renderer.draw_color = tuple(round(b + (ph - b) * a) for b, ph in zip(BG, PLACEHOLDER))
                    renderer.fill_rect(rect)
            # look ahead past the edge this column is moving toward
            d = motion_dir * (1 if col_speed[c] >= 0 else -1)
            for i in range(1, RAM_AHEAD_ROWS + 1):
                r = r_end + i if d > 0 else r_start - i
                (gpu_ahead if i <= GPU_AHEAD_ROWS else ram_ahead).append(card_at(r, c))

        # Largest (nearest) cards first; then the rows about to scroll in.
        visible.sort(key=lambda t: -t[0])
        wanted = list(dict.fromkeys([(i, lv) for _, i, lv in visible] + [(i, base_level) for i in gpu_ahead]))
        cache.service(wanted, ram_ahead)

        if echo:
            renderer.target = None
            echo_tex[0].alpha = 255
            echo_tex[0].draw()
            echo_tex.reverse()                  # this frame becomes next frame's "previous"
        if osd_tex and pygame.time.get_ticks() < osd_until:
            osd_tex.draw(dstrect=pygame.Rect(20, 20, osd_tex.width, osd_tex.height))
        panel.draw(sw, sh)
        renderer.present()

    save_settings(cfg)
    cache.close()
    pygame.quit()


if __name__ == "__main__":
    main()
