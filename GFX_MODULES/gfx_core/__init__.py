"""gfx_core - shared contracts for every GFX_MODULES package.

Three kinds of module, all chainable:

  SignalStage  scalar -> scalar per frame (velocity / scroll position).   step(value, frame)
  ItemEffect   Item -> Item per frame (position, size, angle, tint...).    prepare(frame); apply(item)
  PostEffect   whole-frame effects that need a renderer backend.          begin(frame); end(frame)

Modules of the same kind compose with `chain(a, b, ...)` or `a | b`. A chain is itself
a module of that kind, so chains nest and can be chained onto other modules or chains.
`build(spec)` creates modules/chains from plain dicts (e.g. JSON presets) using the registry.

Contract every ItemEffect honours: an Item with `activity == 0` is returned unchanged,
and effects scale their strength by `activity` (0..1). That lets a caller "rest" items
(e.g. stopped slot reels) and have every chained effect fade out cleanly.

Usage (add the GFX_MODULES folder to sys.path):
    import sys; sys.path.insert(0, "path/to/GFX_MODULES")
    from gfx_core import Item, Frame, chain
    from fx_ripple import Ripple
    from fx_vortex import Vortex
    fx = Ripple(amp=80) | Vortex(strength=0.4)
    items = fx.run(items, Frame(t=1.0, dt=1/60, width=1920, height=1080))
"""
import importlib
import math
import os
import pkgutil
from dataclasses import dataclass, field

__all__ = ["Item", "Frame", "Param", "Module", "SignalStage", "ItemEffect", "PostEffect",
           "SignalChain", "ItemChain", "PostChain", "chain", "register", "REGISTRY",
           "discover", "build", "describe", "TAU", "HALF_PI"]

TAU = 2 * math.pi
HALF_PI = math.pi / 2


# --------------------------------------------------------------------------- data

@dataclass(slots=True)
class Item:
    """One drawable thing (a card, sprite, tile). Centre-based geometry in pixels."""
    x: float
    y: float
    w: float
    h: float
    angle: float = 0.0          # degrees, clockwise on screen (SDL convention)
    mirror: bool = False        # horizontal mirror (e.g. back face of a flip)
    r: float = 1.0              # tint multipliers 0..1
    g: float = 1.0
    b: float = 1.0
    alpha: float = 1.0          # 0..1
    activity: float = 1.0       # 0 = at rest: effects leave the item untouched
    row: int = 0                # grid coordinates (phase fields, ordering)
    col: int = 0
    visible: bool = True        # effects may cull; chains drop invisible items in run()
    data: object = None         # caller payload (texture, card id, ...)

    @property
    def top(self):
        return self.y - self.h / 2

    @property
    def bottom(self):
        return self.y + self.h / 2

    def rect(self):
        """(left, top, width, height) rounded for integer-rect renderers."""
        return (round(self.x - self.w / 2), round(self.y - self.h / 2),
                max(1, round(self.w)), max(1, round(self.h)))

    def tint255(self):
        return (round(255 * self.r), round(255 * self.g), round(255 * self.b))


@dataclass
class Frame:
    """Per-frame context shared by every module in a chain."""
    t: float                    # animation time, seconds
    dt: float                   # seconds since last frame
    width: int                  # render target size, px
    height: int
    extra: dict = field(default_factory=dict)   # layout facts, e.g. grid_w, x_left, row_h

    @property
    def cx(self):
        return self.width / 2

    @property
    def cy(self):
        return self.height / 2

    @property
    def half_diag(self):
        return math.hypot(self.width, self.height) / 2


@dataclass
class Param:
    """Parameter spec: enough to validate values and auto-generate a UI slider/toggle/choice."""
    default: object
    lo: float = None
    hi: float = None
    step: float = None
    doc: str = ""
    choices: tuple = None

    def coerce(self, v):
        if self.choices is not None:
            if v not in self.choices:
                raise ValueError(f"{v!r} not in {self.choices}")
            return v
        if isinstance(self.default, bool):
            return bool(v)
        if isinstance(self.default, (int, float)):
            v = float(v)
            if self.lo is not None:
                v = max(self.lo, v)
            if self.hi is not None:
                v = min(self.hi, v)
            return v
        return v


# --------------------------------------------------------------------------- modules

class Module:
    NAME = "module"             # registry key (= folder name)
    KIND = "module"             # "signal" | "item" | "post" | "layout" | ...
    PARAMS = {}                 # name -> Param

    def __init__(self, enabled=True, **params):
        self.enabled = enabled
        self.params = {}
        self.set(**{k: p.default for k, p in self.PARAMS.items()})
        self.set(**params)

    def set(self, **params):
        """Update parameters live (validated, clamped). Returns self for fluent use."""
        for k, v in params.items():
            if k not in self.PARAMS:
                raise KeyError(f"{self.NAME}: unknown parameter {k!r}; known: {sorted(self.PARAMS)}")
            self.params[k] = self.__dict__[k] = self.PARAMS[k].coerce(v)   # self.amp: plain attribute (fast)
        return self

    def to_spec(self):
        return {"module": self.NAME, "enabled": self.enabled, **self.params}

    def __or__(self, other):
        return chain(self, other)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in self.params.items())})"


class SignalStage(Module):
    """Scalar stage: velocity -> velocity, velocity -> position, or position -> position."""
    KIND = "signal"

    def reset(self, value=0.0):
        """Clear internal state (stateful stages override)."""

    def step(self, value, frame):
        raise NotImplementedError


class ItemEffect(Module):
    """Per-item transform. prepare() runs once per frame, apply() once per item."""
    KIND = "item"

    def prepare(self, frame):
        self.frame = frame

    def apply(self, item):
        raise NotImplementedError

    def expand_range(self, v0, v1, frame):
        """Widen the virtual y-range a layout should generate (effects that pull far items on screen)."""
        return v0, v1

    def run(self, items, frame):
        """Convenience: prepare once, apply to every item, drop culled ones."""
        if not self.enabled:
            return list(items)
        self.prepare(frame)
        out = []
        for it in items:
            it = self.apply(it)
            if it.visible:
                out.append(it)
        return out


class PostEffect(Module):
    """Whole-frame effect around the drawing of items (needs a renderer backend)."""
    KIND = "post"

    def begin(self, frame):
        """Called before items are drawn (e.g. redirect rendering to an offscreen target)."""

    def end(self, frame):
        """Called after items are drawn (e.g. composite the offscreen target to the screen)."""


# --------------------------------------------------------------------------- chains

class SignalChain(SignalStage):
    NAME = "signal_chain"

    def __init__(self, *stages, enabled=True):
        super().__init__(enabled=enabled)
        self.stages = list(stages)

    def reset(self, value=0.0):
        for s in self.stages:
            s.reset(value)

    def step(self, value, frame):
        for s in self.stages:
            if s.enabled:
                value = s.step(value, frame)
        return value

    def to_spec(self):
        return {"chain": [s.to_spec() for s in self.stages], "enabled": self.enabled}


class ItemChain(ItemEffect):
    NAME = "item_chain"

    def __init__(self, *effects, enabled=True):
        super().__init__(enabled=enabled)
        self.effects = list(effects)

    def prepare(self, frame):
        self.frame = frame
        self._live = [e for e in self.effects if e.enabled]
        for e in self._live:
            e.prepare(frame)

    def apply(self, item):
        for e in self._live:
            item = e.apply(item)
            if not item.visible:
                break
        return item

    def expand_range(self, v0, v1, frame):
        for e in self.effects:
            if e.enabled:
                v0, v1 = e.expand_range(v0, v1, frame)
        return v0, v1

    def to_spec(self):
        return {"chain": [e.to_spec() for e in self.effects], "enabled": self.enabled}


class PostChain(PostEffect):
    """Nested post effects: begin in order, end in reverse (like nested render targets)."""
    NAME = "post_chain"

    def __init__(self, *effects, enabled=True):
        super().__init__(enabled=enabled)
        self.effects = list(effects)

    def begin(self, frame):
        for e in self.effects:
            if e.enabled:
                e.begin(frame)

    def end(self, frame):
        for e in reversed(self.effects):
            if e.enabled:
                e.end(frame)

    def to_spec(self):
        return {"chain": [e.to_spec() for e in self.effects], "enabled": self.enabled}


_CHAIN_FOR = {"signal": SignalChain, "item": ItemChain, "post": PostChain}


def chain(*modules):
    """Compose modules of one kind; nested chains are flattened only if you pass their members."""
    kinds = {m.KIND for m in modules}
    if len(kinds) != 1 or next(iter(kinds)) not in _CHAIN_FOR:
        raise TypeError(f"chain() needs modules of one chainable kind, got {sorted(kinds)}")
    return _CHAIN_FOR[kinds.pop()](*modules)


# --------------------------------------------------------------------------- registry

REGISTRY = {}


def register(cls):
    """Class decorator: make a module buildable by name (its NAME, normally the folder name)."""
    REGISTRY[cls.NAME] = cls
    return cls


def discover(root=None):
    """Import every module package next to gfx_core so they register themselves."""
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for info in pkgutil.iter_modules([root]):
        if info.ispkg and info.name not in ("gfx_core",) and not info.name.startswith(("_", ".")):
            importlib.import_module(info.name)
    return REGISTRY


def build(spec):
    """Build a module or chain from a dict/list spec:
        {"module": "fx_ripple", "amp": 80}
        {"chain": [{"module": "fx_orbit_field"}, {"chain": [...]}]}
        [ ...same as {"chain": [...]} ]
    """
    if isinstance(spec, list):
        spec = {"chain": spec}
    spec = dict(spec)
    enabled = spec.pop("enabled", True)
    if "chain" in spec:
        members = [build(s) for s in spec["chain"]]
        c = chain(*members)
        c.enabled = enabled
        return c
    name = spec.pop("module")
    if name not in REGISTRY:
        discover()
    if name not in REGISTRY:
        raise KeyError(f"unknown module {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](enabled=enabled, **spec)


def describe(module_cls):
    """Human-readable parameter table for a module class."""
    lines = [f"{module_cls.NAME} ({module_cls.KIND})"]
    for k, p in module_cls.PARAMS.items():
        rng = f" [{p.lo}..{p.hi}]" if p.lo is not None else (f" {p.choices}" if p.choices else "")
        lines.append(f"  {k} = {p.default!r}{rng}  {p.doc}")
    return "\n".join(lines)
