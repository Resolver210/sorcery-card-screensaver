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
  * Decoded pyramids live in a RAM cache and are uploaded to GPU textures per mip level on
    demand, within a per-frame time budget. Half of free RAM / half of VRAM are only ceilings:
    both caches shrink back to max(soft cap, 2 x the working set on and near the screen), and
    the background pre-decode of the collection stops at WARM_RAM_BYTES (off in the showcase).

Scroll model (p = scroll position in rows, H = row height in px). Every stage is a
module from GFX_MODULES/ (folder next to this script; formulas in each docstring):
  time   v -> [time_easing] -> [time_breathing] -> time_integrate p
         -> [time_bounce] -> [time_pause_glide]        or  [time_clear_stops] reels
  space  p_c = s_c * p + c * phase (space_parallax) -> layout_scrolling_grid
         -> [space_drum] -> [space_perspective_tilt] -> [space_sway] -> [space_edge_fade]
  fx     [fx_polar_tunnel] -> [fx_orbit_field] -> [fx_ripple] -> [fx_roaming_lens]
         -> [fx_vortex] -> [fx_flip_wave] -> [fx_chromatic_wave];  whole frame: [fx_feedback_echo]
  showcase [fx_holo_card] replaces all of the above with one tilting holographic foil card
  order  card(r, c) = perm[(r * cols + c') mod n]   (order_sequence)
This file keeps only what is specific to the screensaver: card discovery, the texture
cache, the settings panel/presets and the mapping from settings to module parameters
(MODULE_SETTINGS). Every module is tuned live from the settings panel (Tab); settings
persist in card_screensaver.json next to this script.

Keys:
  Tab / F1         show / hide settings panel
  Left / Right     previous / next card (Showcase: single holo card)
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
import json
import math
import os
import struct
import sys
import time
from collections import OrderedDict

os.environ.setdefault("SDL_RENDER_SCALE_QUALITY", "1")  # linear filtering on GPU scaling
os.environ.setdefault("SDL_RENDER_DRIVER", "direct3d11")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
# numpy's BLAS would reserve a buffer per logical core in every process (main + each spawned
# decode worker, which inherits these) for matrix maths this program never does.
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GFX_DIR = os.path.join(SCRIPT_DIR, "GFX_MODULES")
if GFX_DIR not in sys.path:
    sys.path.insert(0, GFX_DIR)   # also inherited by the spawned decode workers

import pygame
from pygame._sdl2.video import Renderer, Texture, Window

from gfx_core import Frame, chain
from curves import GLIDE_CURVES, WAVES
from time_easing import Easing
from time_breathing import Breathing
from time_integrate import Integrate
from time_bounce import Bounce
from time_pause_glide import PauseGlide
from time_clear_stops import ClearStops
from space_parallax import Parallax
from layout_scrolling_grid import ScrollingGrid
from order_sequence import Sequence
from space_drum import Drum
from space_perspective_tilt import PerspectiveTilt
from space_sway import Sway
from space_edge_fade import EdgeFade
from fx_polar_tunnel import PolarTunnel
from fx_orbit_field import OrbitField
from fx_ripple import Ripple
from fx_roaming_lens import RoamingLens
from fx_vortex import Vortex
from fx_flip_wave import FlipWave
from fx_chromatic_wave import ChromaticWave
from fx_feedback_echo import FeedbackEcho
from fx_holo_card import FOIL_COLOURS as HOLO_COLOURS, PATTERNS as HOLO_PATTERNS, SDL2HoloCard, Showcase
from render_sdl2_items import SDL2ItemRenderer, mip_level
from render_mip_pyramid import build_pyramid
from infra_decode_pool import DecodePool
from infra_hw_budgets import decode_workers, enable_dpi_awareness, ram_budget_bytes, vram_budget_bytes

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
RAM_SOFT_CAP = 1536 << 20  # RAM cache shrinks back to max(this, 2 x working set), within the budget
GPU_SOFT_CAP = 512 << 20   # same for GPU textures
WARM_RAM_BYTES = 1536 << 20  # background pre-decode of the collection stops here
SETTINGS_FILE = os.path.join(SCRIPT_DIR, "card_screensaver.json")
PRESET_DIR = os.path.join(SCRIPT_DIR, "presets")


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
        Choice("bounce_shape", "Wave shape", list(WAVES), "cosine"),
    ]),
    Section("step", "Time: pause & glide", "step_on", [
        Slider("step_hold", "Hold fraction", 0, 0.95, 0.01, 0.6),
        Slider("step_rows", "Rows per step", 1, 20, 1, 1),
        Choice("step_curve", "Glide curve", list(GLIDE_CURVES), "smoothstep"),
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
    # ---- fx: per-card maths applied after layout and warps (fx_* in GFX_MODULES)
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
    # ---- showcase: replaces the grid with one holographic card (fx_holo_card)
    Section("holo", "Showcase: single holo card", "holo_on", [
        Slider("holo_size", "Card height (x screen)", 0.2, 1, 0.01, 0.88),
        Slider("holo_tilt", "Max tilt (deg)", 0, 45, 0.5, 18),
        Slider("holo_tilt_speed", "Tilt speed (Hz)", 0, 1, 0.005, 0.08),
        Choice("holo_pattern", "Foil pattern", list(HOLO_PATTERNS), "rainbow"),
        Choice("holo_colour", "Foil colour", list(HOLO_COLOURS), "silver"),
        Toggle("holo_art_only", "Foil on art only (not text boxes)", True),
        Slider("holo_strength", "Foil strength", 0, 1, 0.01, 0.6),
        Slider("holo_slide", "Colour shift", 0, 2, 0.01, 0.5),
        Slider("holo_glare", "Glare", 0, 1, 0.01, 0.55),
        Slider("holo_glitter", "Glitter", 0, 1, 0.01, 0.6),
        Slider("holo_shadow", "Shadow", 0, 1, 0.01, 0.6),
        Toggle("holo_ssaa", "Supersample edges (2x)", True),
        Slider("holo_backglow", "Back glow", 0, 1, 0.01, 0.25),
        Slider("holo_hold", "Seconds per card (0=keep)", 0, 600, 0.5, 20),
        Slider("holo_flip", "Flip time (s)", 0.1, 5, 0.05, 1.2),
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


# --------------------------------------------------------------------------- GFX modules

# module attribute -> (enable key or None, {module parameter: settings key}).
# The settings panel and presets keep their flat keys; sync() pushes them into the modules.
MODULE_SETTINGS = {
    "easing": ("ease_on", {"tau": "ease_tau"}),
    "breathing": ("breath_on", {"amp": "breath_amp", "period": "breath_period"}),
    "integrate": (None, {}),
    "bounce": ("bounce_on", {"range": "bounce_range", "shape": "bounce_shape"}),
    "pause_glide": ("step_on", {"hold": "step_hold", "rows": "step_rows", "curve": "step_curve"}),
    "clear_stops": ("clear_on", {"rows": "step_rows", "hold": "step_hold", "curve": "step_curve",
                                 "min_hold": "clear_min_hold", "stagger": "clear_stagger"}),
    "parallax": ("parallax_on", {"spread": "par_spread", "alternate": "par_alt", "phase": "par_phase"}),
    "grid": (None, {"zoom": "zoom", "gap": "gap"}),
    "sequence": (None, {"order": "order", "seed": "seed", "snake": "snake"}),
    "drum": ("drum_on", {"radius": "drum_radius", "pinch": "drum_pinch"}),
    "tilt": ("tilt_on", {"vp": "tilt_vp", "kappa": "tilt_k", "depth": "tilt_depth"}),
    "sway": ("sway_on", {"amp": "sway_amp", "wavelength": "sway_len", "freq": "sway_freq"}),
    "fade": ("fade_on", {"top": "fade_top", "bottom": "fade_bottom"}),
    "polar": ("polar_on", {"turns": "polar_turns", "radius": "polar_radius", "spin": "polar_spin",
                           "inward": "polar_inward", "cx": "polar_cx", "cy": "polar_cy"}),
    "orbit": ("orbit_on", {"radius": "orbit_r", "freq": "orbit_freq", "kr": "orbit_kr", "kc": "orbit_kc",
                           "ratio": "orbit_ratio", "wobble": "orbit_wobble"}),
    "ripple": ("ripple_on", {"amp": "ripple_amp", "wavelength": "ripple_len", "speed": "ripple_speed",
                             "decay": "ripple_decay", "scale": "ripple_scale"}),
    "lens": ("lens_on", {"mag": "lens_mag", "radius": "lens_radius", "path_w": "lens_path_w",
                         "path_h": "lens_path_h", "a": "lens_a", "b": "lens_b", "speed": "lens_speed"}),
    "vortex": ("vortex_on", {"strength": "vortex_strength", "radius": "vortex_radius", "osc": "vortex_osc"}),
    "flip": ("flip_on", {"freq": "flip_freq", "lx": "flip_lx", "ly": "flip_ly", "max_turn": "flip_max",
                         "shade": "flip_shade"}),
    "color": ("color_on", {"strength": "color_strength", "wavelength": "color_len", "direction": "color_dir",
                           "speed": "color_speed", "pulse": "color_pulse", "pulse_freq": "color_pulse_freq"}),
    "echo": ("echo_on", {"half_life": "echo_halflife", "zoom": "echo_zoom", "rotation": "echo_rot",
                         "drift_x": "echo_dx", "drift_y": "echo_dy"}),
    "holo": ("holo_on", {"size": "holo_size", "tilt": "holo_tilt", "tilt_speed": "holo_tilt_speed",
                         "pattern": "holo_pattern", "colour": "holo_colour", "art_only": "holo_art_only", "strength": "holo_strength", "slide": "holo_slide",
                         "glare": "holo_glare", "glitter": "holo_glitter", "shadow": "holo_shadow",
                         "backglow": "holo_backglow", "hold": "holo_hold", "flip": "holo_flip",
                         "supersample": "holo_ssaa"}),
}


class Modules:
    """One instance of every GFX module the screensaver uses, kept in sync with the settings."""

    def __init__(self, renderer, cell, n, sort_key):
        self.easing, self.breathing, self.integrate = Easing(), Breathing(), Integrate()
        self.bounce, self.pause_glide, self.clear_stops = Bounce(), PauseGlide(), ClearStops()
        self.parallax = Parallax()
        self.grid = ScrollingGrid(cell_w=cell[0], cell_h=cell[1], max_rows_per_col=MAX_ROWS_PER_COL)
        self.sequence = Sequence(n, key=sort_key)
        self.drum, self.tilt, self.sway, self.fade = Drum(), PerspectiveTilt(), Sway(), EdgeFade()
        self.polar, self.orbit, self.ripple, self.lens = PolarTunnel(), OrbitField(), Ripple(), RoamingLens()
        self.vortex, self.flip, self.color = Vortex(), FlipWave(), ChromaticWave()
        self.echo = FeedbackEcho(renderer, background=BG)
        self.holo, self.showcase = SDL2HoloCard(renderer), Showcase()
        self.draw = SDL2ItemRenderer(renderer, BG, PLACEHOLDER)
        # per-card pipeline: warps, then fx (a chain of two chains)
        self.items = chain(chain(self.drum, self.tilt, self.sway, self.fade),
                           chain(self.polar, self.orbit, self.ripple, self.lens, self.vortex,
                                 self.flip, self.color))

    def sync(self, cfg):
        for name, (enable_key, params) in MODULE_SETTINGS.items():
            m = getattr(self, name)
            m.enabled = cfg[enable_key] if enable_key else True
            m.set(**{p: cfg[k] for p, k in params.items()})
        clear = cfg["clear_on"]
        self.bounce.enabled &= not clear            # clear stops override bounce and pause & glide
        self.pause_glide.enabled &= not clear
        self.grid.set(fit_full=clear and cfg["clear_fit"], center_rows=clear and cfg["clear_center"])


def on_screen(it, sw, sh):
    if it.h < 1 or it.w < 0.5:
        return False
    if it.angle:                                    # generous bound for a rotated card
        rad = (it.w + it.h) / 2
        return not (it.x + rad < 0 or it.x - rad > sw or it.y + rad < 0 or it.y - rad > sh)
    return not (it.bottom < 0 or it.top > sh or it.x + it.w / 2 < 0 or it.x - it.w / 2 > sw)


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


# Text panels of a Sorcery card as (x0, y0, x1, y1) fractions of the image, measured on Alpha and
# Gothic cards with a small margin for the panels' drop shadow. The art is full-bleed: it runs behind
# and around these panels to the card edge, so the holo foil covers everything else.
PANELS_PORTRAIT = ((0.062, 0.024, 0.938, 0.098),      # title bar
                   (0.062, 0.713, 0.938, 0.958))      # type line + rules box
PANELS_LANDSCAPE = ((0.078, 0.816, 0.926, 0.977),)    # Sites: title/type/rules box


def text_panels(size, cell, rotate):
    """Text panels of an image of `size` as fractions of its decoded cell, following build_pyramid:
    optional 90 deg counter-clockwise turn of landscape cards, then fit and centre in the cell."""
    w, h = size
    panels = PANELS_LANDSCAPE if w > h else PANELS_PORTRAIT
    if rotate and w > h:                      # ROTATE_90: (u, v) -> (v, 1 - u)
        panels = [(y0, 1 - x1, y1, 1 - x0) for x0, y0, x1, y1 in panels]
        w, h = h, w
    s = min(cell[0] / w, cell[1] / h)
    fx, fy = w * s / cell[0], h * s / cell[1]
    ox, oy = (1 - fx) / 2, (1 - fy) / 2
    return tuple((round(ox + x0 * fx, 4), round(oy + y0 * fy, 4), round(ox + x1 * fx, 4), round(oy + y1 * fy, 4))
                 for x0, y0, x1, y1 in panels)


class CardCache:
    """Process-pool decode (infra_decode_pool + render_mip_pyramid) -> RAM cache of mip
    pyramids -> GPU textures per mip level."""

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
        # Working-set targets: caches shrink back to these (never above the budgets), so memory
        # follows what is on screen and about to be, not the whole machine.
        self.ram_target, self.gpu_target = min(RAM_SOFT_CAP, self.ram_budget), min(GPU_SOFT_CAP, self.gpu_budget)
        self.bad = set()

    def describe(self):
        return (f"decode workers {self.workers}, RAM cache {RAM_SOFT_CAP >> 20} MB "
                f"(up to {self.ram_budget >> 20} MB), VRAM {GPU_SOFT_CAP >> 20} MB (up to {self.gpu_budget >> 20} MB)")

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
        for (card, gen), levels, err in self.pool.drain(time.perf_counter() + RECV_BUDGET_S):
            if gen != self.generation:          # decoded before a rotate toggle
                continue
            self.inflight.discard(card)
            if err:                             # corrupt file: keep a placeholder, never retry
                print(f"skip {self.cards[card]}: {err}", file=sys.stderr)
                self.bad.add(card)
                continue
            self.ram[card] = levels
            self.ram_bytes += sum(len(b) for _, b in levels)
        while self.ram_bytes > self.ram_target and len(self.ram) > 1:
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

    def service(self, wanted, prefetch, warm=True):
        """`wanted`: (card, level) pairs needed as textures, highest priority first.
        `prefetch`: cards to decode into RAM when workers are otherwise idle.
        `warm`: let idle workers pre-decode the rest of the collection (up to WARM_RAM_BYTES)."""
        pyramid = sum(self.level_bytes(lv) for lv in range(MIP_LEVELS))
        working = len({c for c, _ in wanted} | set(prefetch))
        self.ram_target = min(self.ram_budget, max(RAM_SOFT_CAP, 2 * working * pyramid))
        self.gpu_target = min(self.gpu_budget, max(GPU_SOFT_CAP, 2 * sum(self.level_bytes(lv) for _, lv in wanted)))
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
        while self.gpu_bytes > self.gpu_target and self.gpu:
            _, (_, nbytes) = self.gpu.popitem(last=False)
            self.gpu_bytes -= nbytes

        for card in dict.fromkeys([c for c, _ in decodes] + list(prefetch)):
            if not self._submit(card):
                break
        # Idle workers pre-decode more of the collection (stops at 90% of the warm cap so it
        # never evicts), making later zooms, reshuffles and loops upload-only.
        # One slot per worker stays free for cards that are about to be on screen.
        n = len(self.cards)
        warm_cap = min(WARM_RAM_BYTES, self.ram_target) * 9 // 10
        while (warm and self.pool.free_slots() > self.workers and self.warm_cursor < n
               and self.ram_bytes < warm_cap):
            self._submit(self.warm_cursor)
            self.warm_cursor += 1

    def _submit(self, card):
        """Returns False once the pool is full."""
        if card in self.inflight or card in self.ram or card in self.bad:
            return True
        if not self.pool.submit((card, self.generation), self.cards[card], self.cell, self.rotate, MIP_LEVELS):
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
    pool = DecodePool(build_pyramid, decode_workers())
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
    mods = Modules(renderer, (cell_w, cell_h), n, lambda i: (os.path.basename(cards[i]).lower(), cards[i]))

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

    paused = False
    fullscreen = True
    anim_t = 0.0        # animation clock (stops while paused)
    mods.easing.reset(cfg["speed"])
    p_prev = 0.0
    motion_dir = 1
    clear_was = False
    panel_boxes = {}    # (card, rotate) -> text panel fractions for the holo showcase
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

    def finish_frame(sw, sh):
        """Overlays on top of the scene, then present."""
        if osd_tex and pygame.time.get_ticks() < osd_until:
            osd_tex.draw(dstrect=pygame.Rect(20, 20, osd_tex.width, osd_tex.height))
        panel.draw(sw, sh)
        renderer.present()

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
            elif k in (pygame.K_LEFT, pygame.K_RIGHT) and cfg["holo_on"]:
                mods.showcase.skip(1 if k == pygame.K_RIGHT else -1)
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
        mods.sync(cfg)
        clear = cfg["clear_on"]

        if not paused:
            anim_t += dt
        sw, sh = window.size
        frame = Frame(t=anim_t, dt=dt, width=sw, height=sh)

        # ---- showcase: one holo card instead of the grid (time/space/fx modules are skipped)
        if mods.holo.enabled:
            mods.echo.release()
            k, flip_deg = mods.showcase.step(0.0 if paused else dt, cfg["holo_hold"], cfg["holo_flip"])
            near = [mods.sequence.at(i, 0, 1) for i in mods.showcase.upcoming()]
            renderer.draw_color = BG
            renderer.clear()
            key = (near[0], cfg["rotate"])
            if key not in panel_boxes:
                panel_boxes[key] = text_panels(png_size(cards[near[0]]), (cell_w, cell_h), cfg["rotate"])
            mods.holo.draw(cache.get(near[0], 0), frame, flip_deg, size=(cell_w, cell_h), panels=panel_boxes[key])
            cache.service([(c, 0) for c in near], [mods.sequence.at(k + i, 0, 1) for i in range(2, 6)],
                          warm=False)              # one card at a time: no collection warm-up
            finish_frame(sw, sh)
            continue
        mods.holo.release()

        g = mods.grid.geometry(frame)
        cols, row_h = g["cols"], g["row_h"]
        base_level = mip_level(g["ch"], cell_h, MIP_LEVELS)

        # ---- time modules: v -> easing -> breathing -> integrate -> bounce -> pause & glide
        target = 0.0 if paused else cfg["speed"]
        if mods.easing.enabled:
            v = mods.easing.step(target, frame)
        else:
            v = target
            mods.easing.reset(v)                     # easing resumes from the current speed
        v_eff = mods.breathing.step(v, frame) if mods.breathing.enabled else v
        mods.integrate.set(scale=1 / row_h)          # px/s -> rows, so zoom keeps your place
        p = mods.integrate.step(v_eff, frame)
        if clear:
            if not clear_was:
                mods.clear_stops.reset(p_prev)
            p = mods.clear_stops.step(v_eff / row_h, frame)
            mods.integrate.reset(p)                  # so turning clear stops off doesn't jump
            mods.bounce.reset()
        else:
            if mods.bounce.enabled:
                p = mods.bounce.step(p, frame)
            else:
                mods.bounce.reset()                  # re-anchors where it is switched on again
            if mods.pause_glide.enabled:
                p = mods.pause_glide.step(p, frame)
        clear_was = clear
        if p != p_prev:
            motion_dir = 1 if p > p_prev else -1
        p_prev = p

        # ---- space: per-column position (parallax / clear-stop reels)
        col_speed, col_off = mods.parallax.speeds(cols), mods.parallax.offsets(cols)
        if clear:
            reels = [mods.clear_stops.reel(c, cols, col_speed[c], col_off[c]) for c in range(cols)]
            col_p = [pos for pos, _ in reels]
            col_active = [act for _, act in reels]   # 0 = reel stopped (drawn clean), 1 = in motion
        else:
            col_p = [s * p + o for s, o in zip(col_speed, col_off)]
            col_active = [1.0] * cols
        frame.extra["activity"] = max(col_active)

        # ---- layout -> warps -> fx (each card is a gfx_core.Item)
        rows_seen = [[None, None] for _ in range(cols)]
        items = []
        for it in mods.grid.items(frame, col_p, col_active, effects=mods.items):
            seen = rows_seen[it.col]
            if seen[0] is None:
                seen[0] = it.row
            seen[1] = it.row
            items.append(it)
        items = [it for it in mods.items.run(items, frame) if on_screen(it, sw, sh)]

        if mods.echo.enabled:
            mods.echo.begin(frame)                   # draws into an offscreen target
        else:
            mods.echo.release()                      # free the VRAM when the module is off
            renderer.draw_color = BG
            renderer.clear()

        visible = []

        def texture_for(it):
            idx = mods.sequence.at(it.row, it.col, cols)
            level = mip_level(it.h, cell_h, MIP_LEVELS)
            visible.append((it.h, idx, level))
            return cache.get(idx, level)

        mods.draw.draw(items, texture_for)

        # look ahead past the edge each column is moving toward
        gpu_ahead, ram_ahead = [], []
        for c, (r_start, r_end) in enumerate(rows_seen):
            if r_start is None:
                continue
            d = motion_dir * (1 if col_speed[c] >= 0 else -1)
            for i in range(1, RAM_AHEAD_ROWS + 1):
                r = r_end + i if d > 0 else r_start - i
                (gpu_ahead if i <= GPU_AHEAD_ROWS else ram_ahead).append(mods.sequence.at(r, c, cols))

        # Largest (nearest) cards first; then the rows about to scroll in.
        visible.sort(key=lambda t: -t[0])
        wanted = list(dict.fromkeys([(i, lv) for _, i, lv in visible] + [(i, base_level) for i in gpu_ahead]))
        cache.service(wanted, ram_ahead)

        if mods.echo.enabled:
            mods.echo.end(frame)                     # composite; this frame becomes the next "previous"
        finish_frame(sw, sh)

    save_settings(cfg)
    cache.close()
    pygame.quit()


if __name__ == "__main__":
    main()
