# Holo card showcase: report (2026-12-09)

## What it does
The new preset `holo_card.json` turns the card screensaver into a showcase of a single card. The card looks like a holographic trading card:

- The card tilts slowly in 3D with real perspective, a slight roll and a drop shadow, over a soft colour-cycling glow.
- A rainbow foil covers **the art only**. Sorcery art is full-bleed, so this means the whole card except the text panels. The foil is fixed to the card, and its colours and glints change as the card tilts. Glitter twinkles inside the same area.
- A moving glare spot covers the whole card, because it represents gloss on the card's surface.
- Every 20 seconds the card turns edge-on and the next card turns in. The order is shuffled.

## How to run
```
python card_screensaver.py --preset holo_card.json
```
You can also reach it with `[` / `]` while the screensaver runs. Other keys:

| Key | Action |
|---|---|
| Left / Right | previous / next card (new) |
| Space | pause the tilt |
| Tab | settings panel, section "Showcase: single holo card" |
| Ctrl+S | save your tweaks as a new preset |

## Settings (panel section "Showcase: single holo card")
| Setting | Default | Notes |
|---|---|---|
| Card height (x screen) | 0.88 | |
| Max tilt (deg) / Tilt speed (Hz) | 18 / 0.08 | |
| Foil pattern | rainbow | `rainbow` (diagonal bands with fine foil lines), `cosmos` (nebula blobs), `prism` (diamond facets). Modelled on the foilco.com holographic hot-foil range: `diagonal_pillar` (Aslant), `mini_pillar` (Beam), `pillar` (Bifrost), `sparkle` (Celebration), `stars` (Cosmic), `security` (Genuine Original), `cracked_ice` (Iceberg), `glitter` (Party), `confetti` (Pop), `liquid` (Prism), `micro_glitter` (Shimmer) |
| Foil colour | silver | the stock's base colour: `silver`, `gold`, `copper`, `red`, `pink`, `blue`, `green`, `black`, `clear` |
| Foil on art only (not text boxes) | on | on = foil everywhere except the title bar and rules box (the art runs behind and around them); off = foil over the whole card |
| Foil strength / Colour shift | 0.6 / 0.5 | The foil is fixed to the card, like real embossed stock. Tilting moves its colours through the pattern (shift = spectrum turns per max tilt) and makes facets, shards and grains glint. The key is still `holo_slide`, so existing presets load. |
| Glare / Glitter | 0.55 / 0.6 | |
| Shadow / Back glow | 0.6 / 0.25 | |
| Seconds per card (0=keep) | 20 | 0 keeps one card forever |
| Flip time (s) | 1.2 | |

When the showcase is on, the grid and all of its motion and effect modules are skipped.

## Files
| File | Change |
|---|---|
| `GFX_MODULES/fx_holo_card/__init__.py` | **New** module, built like the other GFX modules. Formulas are in its docstring. It contains the pure maths (`HoloMath`: tilt, perspective strips, lighting; `Showcase`: hold and flip timing), the foil, glitter, glare and art-mask layer generators (numpy), and the `SDL2HoloCard` renderer. |
| `card_screensaver.py` | New settings section, settings mapping for the module, a showcase branch in the main loop, Left/Right keys, and `text_panels()` with the `PANELS_PORTRAIT` / `PANELS_LANDSCAPE` layouts. The shared frame finish (on-screen message, panel, present) moved into `finish_frame()`. |
| `holo_card.json` | **New** preset |
| `GFX_MODULES/README.md` | Adds `fx_holo_card` to the module table |

## How it works
- **Perspective:** this pygame version (2.6.1) cannot draw perspective-distorted shapes, and it snaps every rectangle to whole pixels. The card is drawn instead as vertical strips, each projected with its own depth. Smooth edges come from these steps:
  - **Strip count:** n = ⌈Δh⌉, where Δh is the card's height change across its width. This keeps each step at most ½ px.
  - **Strip bounds:** bounds are whole source columns, shared by neighbouring strips, so there are no seams.
  - **Gutter:** a 2-texel transparent border, so the silhouette is an alpha ramp that bilinear filtering antialiases.
  - **Premultiplied alpha:** composed through SDL's `SDL_ComposeCustomBlendMode` via ctypes, so edges have no dark fringe.
  - **Supersampling:** the card is drawn at 2× and shrunk exactly 2:1, which is an exact 2×2 box filter. It can be toggled with "Supersample edges (2x)".
- **Foil:** each frame, the foil, glitter and glare are drawn onto a card-sized offscreen copy of the card. The card's own transparency is kept, so the rounded corners stay clean.
  - A multiply pass tints the art and an add pass makes it glow. Both are masked to the art.
- **Art mask:** Sorcery art is full-bleed. It runs behind the title bar and around and below the rules box, out to the card edge. So the mask is the whole card minus the text panels, drawn as rounded rectangles with soft edges:
  - portrait cards: the title bar (0.062, 0.024)–(0.938, 0.098) and the type line + rules box (0.062, 0.713)–(0.938, 0.958);
  - Sites: the bottom title/rules box (0.078, 0.816)–(0.926, 0.977).

  The panels are mapped through the same rotate-and-fit step the image decoder applies, so rotated Sites line up correctly. An earlier version used a single rectangle (0.096–0.714). That left no foil above the title bar, beside the rules box, or below it around the artist credit.

## Verification
- The real screensaver ran 1,600 frames with the preset in a hidden window. One card was shown, the Right key flipped to the next card, and `card_screensaver.json` was left unchanged.
- I checked the art-box mask with the foil at full strength on a portrait card and on a rotated Site. The title bar and text box stay clean on both.
- The effect costs about 1 ms per frame. `GFX_MODULES/tests/test_modules.py` reports no failures, with 26 modules registered.

## Limits and options
- The glare deliberately covers the whole card. Limiting it to the art is a one-line change.
- The text panels are rounded rectangles measured on Alpha and Gothic cards: the portrait title bar and rules box, and the Site's bottom box. For another game, edit `PANELS_PORTRAIT` / `PANELS_LANDSCAPE`.
- Landscape Sites are shown rotated upright, because Rotate landscape is on in the preset. With it off, they appear at about half the height.
