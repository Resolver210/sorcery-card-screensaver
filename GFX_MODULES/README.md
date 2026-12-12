# GFX_MODULES

Reusable motion and visual-effect modules, first extracted from the Sorcery card screensaver.
Each folder is one importable package. Its docstring (`help(module)`) lists the module's formulas and parameters.

```python
import sys; sys.path.insert(0, "path/to/GFX_MODULES")
```

## Module kinds

| Kind | Interface | Chain with |
|---|---|---|
| `signal` | `step(value, frame) -> value`: per-frame scalar (velocity or position) | `a \| b`, `chain(...)` -> `SignalChain` |
| `item` | `prepare(frame)`, `apply(item) -> item`, `run(items, frame)` | `a \| b`, `chain(...)` -> `ItemChain` |
| `post` | `begin(frame)` / `end(frame)` around drawing | `chain(...)` -> `PostChain` (begin runs in order, end in reverse) |
| `layout` / `order` / `render` / `image` / `infra` | helper classes, called directly | — |

A chain is itself a module of the same kind. That means chains nest, can be chained onto other modules, can be switched off with `.enabled`, and serialise:

* `to_spec()` turns a module or chain into JSON.
* `build(spec)` turns that JSON back into the module or chain.

**Rest contract:** an `Item` with `activity == 0` passes through every item effect unchanged, and effect strength scales with `activity`. Clear stops use this to show cards undistorted while the reels are stopped.

## Folders

| Folder | Kind | What it does |
|---|---|---|
| `gfx_core` | core | `Item`, `Frame`, `Param`, base classes, chains, registry, `build()` |
| `curves` | math | smoothstep / smootherstep / sine / linear, cosine and triangle waves, lerp, angle wrapping |
| `time_easing` | signal | exponential approach `v += (target - v)(1 - e^(-dt/τ))` |
| `time_breathing` | signal | `v(1 + a·sin(2πt/T))` |
| `time_integrate` | signal | velocity -> position `p += v·dt·scale` |
| `time_bounce` | signal | fold the position into a back-and-forth (cosine or triangle) |
| `time_pause_glide` | signal | stop on each step, then glide to the next |
| `time_clear_stops` | signal | slot reels that always stop on whole rows, with a per-reel `activity` |
| `space_parallax` | layout | per-column speed spread, alternating directions, phase offset |
| `layout_scrolling_grid` | layout | endless grid; produces the `Item`s for each column's scroll position |
| `order_sequence` | order | path / name / shuffled order, snake rows, looping |
| `space_drum` | item | items wrapped around a rotating cylinder |
| `space_perspective_tilt` | item | tilted plane with a vanishing point |
| `space_sway` | item | horizontal travelling sine wave |
| `space_edge_fade` | item | smoothstep fade at the top and bottom edges |
| `fx_polar_tunnel` | item | conformal log-polar tunnel |
| `fx_vortex` | item | Gaussian swirl |
| `fx_ripple` | item | damped radial wave that also pulses item size |
| `fx_roaming_lens` | item | Gaussian magnifier moving on a Lissajous path |
| `fx_orbit_field` | item | items orbit their home position, phase set by row/column |
| `fx_flip_wave` | item | 3D-style flips in a travelling wave, mirrored and shaded on the back face |
| `fx_chromatic_wave` | item | three-phase RGB hue wave plus brightness pulse |
| `fx_feedback_echo` | post | video feedback trails (pure math plus a pygame SDL2 backend) |
| `fx_holo_card` | render | one card as a tilting holographic foil trading card: perspective strips, sliding foil (rainbow/cosmos/prism + 11 Foilco holographic stock patterns, 9 base colours), glare, twinkling glitter, flip to the next card; also loads custom patterns (`custom_<name>`, from `fx_holo_card/patterns/*.npz`) |
| `tool_holo_editor` | tool | windowed editor for holo foil patterns: start from a built-in pattern (seed, feature scale), paint the foil maps (hue, brightness, saturation, glint, glint timing, shift direction) with set / add / smooth / noise / restore brushes, apply non-destructive adjustments, see a live tilting-card preview, undo/redo, save as `custom_<name>`. Run `python GFX_MODULES/tool_holo_editor` |
| `render_sdl2_items` | render | draw `Item`s with pygame._sdl2 textures; `mip_level()` |
| `render_mip_pyramid` | image | Lanczos fit and mip chain (picklable, safe for worker processes) |
| `infra_decode_pool` | infra | pipe-based process pool drained from the render loop (avoids GIL starvation) |
| `infra_hw_budgets` | infra | worker count, RAM/VRAM budgets, DPI awareness |

## Examples

```python
from gfx_core import Frame, build, chain
from fx_orbit_field import OrbitField
from fx_ripple import Ripple
from fx_vortex import Vortex
from fx_chromatic_wave import ChromaticWave

warp   = OrbitField(radius=30) | Ripple(amp=80)       # chain
colour = chain(ChromaticWave(strength=0.4))           # another chain
fx     = warp | Vortex(strength=0.3) | colour         # chain of chains
items  = fx.run(items, Frame(t, dt, 1920, 1080))

spec = fx.to_spec()                                   # -> JSON-safe dict
same = build(spec)                                    # rebuild later / in another program
```

Velocity -> position pipeline:

```python
from time_easing import Easing
from time_breathing import Breathing
from time_integrate import Integrate
from time_pause_glide import PauseGlide

scroll = Easing(tau=0.5) | Breathing(amp=0.3) | Integrate(scale=1 / row_h) | PauseGlide(hold=0.6)
p_rows = scroll.step(target_px_per_s, frame)
```

`examples/demo_chain.py` is a complete windowed program (pygame) that uses the grid, clear stops and a nested effect chain.

## Tests

`python tests/test_modules.py` checks:

* every item effect is neutral when `activity == 0`;
* chains, nested chains and JSON round-trips give the same result as applying modules one by one;
* clear stops always land on whole rows;
* the effect chain matches the screensaver's original `FrameFX` exactly on 500 random items;
* the mip pyramid and decode pool work on real card images.
