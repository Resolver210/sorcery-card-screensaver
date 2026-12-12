# Card Screensaver

A fullscreen, GPU-accelerated screensaver for a folder of trading-card images. It has two modes:

- **Scrolling grid:** every card in the folder, laid out in an endless grid that scrolls forever. You can stack motion and visual effects on it: easing, breathing, bounce, slot-machine stops, parallax, drum, perspective tilt, sway, edge fade, polar tunnel, orbit, ripple, roaming lens, vortex, flip wave, chromatic wave and feedback echo.
- **Holo showcase:** one card at a time as a tilting holographic foil card, with perspective, rainbow foil over the art, glare and glitter. Every few seconds it flips to the next card. See [docs/HOLO_SHOWCASE_REPORT.md](docs/HOLO_SHOWCASE_REPORT.md).

Every effect can be tuned live from an on-screen settings panel, and your settings can be saved as presets.

## In action

| Holo showcase | Slot reels | Effects grid |
|:---:|:---:|:---:|
| [<img src="docs/media/holo_showcase.gif" alt="A single card tilting in 3D with rainbow holographic foil, then flipping to the next card" width="260">](docs/media/holo_showcase.mp4) | [<img src="docs/media/slot_reels.gif" alt="Columns of cards spinning like slot-machine reels and stopping on whole rows" width="260">](docs/media/slot_reels.mp4) | [<img src="docs/media/effects_grid.gif" alt="A scrolling card grid with parallax columns, a ripple wave and a colour wave" width="260">](docs/media/effects_grid.mp4) |
| `--preset holo_card.json` | `--preset slots.json` | parallax + ripple + chromatic wave |

Click a clip to open the full-quality MP4. The clips were recorded at 1280×720, so the presets are zoomed out to fit more cards.

## Requirements

- Windows 10/11. The screensaver uses the Direct3D 11 SDL renderer and Win32 calls for DPI awareness and memory budgets.
- Python 3.10+
- `pip install -r requirements.txt` (pygame 2.6.1+, numpy, Pillow)

## Card images

`cards/` holds all 1,169 *Sorcery: Contested Realm* card images (PNG, ~1.4 GB), so the screensaver runs as soon as you clone the repo. To use other cards, add PNGs to `cards/` (subfolders are fine, because the folder is scanned recursively) or pass any folder on the command line. Landscape cards are shown in portrait cells, and `R` rotates them upright.

The text-panel masks used by the holo foil (`PANELS_PORTRAIT` / `PANELS_LANDSCAPE` in `card_screensaver.py`) were measured on *Sorcery: Contested Realm* cards. For other card layouts, edit those values.

## Usage

```
python card_screensaver.py                          # cards under this folder (e.g. cards/)
python card_screensaver.py D:\path\to\cards         # any folder of PNGs
python card_screensaver.py --preset holo_card.json  # holo showcase
python card_screensaver.py --preset slots.json      # slot-machine reels
```

| Key | Action |
|---|---|
| Tab / F1 | show / hide the settings panel |
| Left / Right | previous / next card (holo showcase) |
| Ctrl+S | save the current settings as a new preset in `presets/` |
| [ / ] | previous / next preset |
| Down / Up | faster / slower (negative = reverse) |
| 1-9, 0 | speed presets (0 = stop) |
| Space | pause / resume |
| + / - / Z | zoom in / out / reset to 1:1 |
| R | rotate landscape cards to fit portrait cells |
| F | toggle fullscreen |
| Esc / Q | quit |

In the panel, drag a slider or use the mouse wheel to adjust it (Shift+wheel = ×10). Right-click resets a value to its default, and clicking a value lets you type a number. Click a section title to expand or collapse it, and use its checkbox to switch that module on or off.

Settings are saved automatically to `card_screensaver.json` next to the script. This file is not tracked by git. Any `*.json` next to the script or in `presets/` counts as a preset.

## Holo foil pattern editor

```
python GFX_MODULES/tool_holo_editor
```

This opens a windowed editor for painting custom foil patterns. Saved patterns go to `GFX_MODULES/fx_holo_card/patterns/<name>.npz`, and the screensaver lists them as `custom_<name>`.

## Project layout

```
card_screensaver.py      the screensaver: card discovery, texture cache, settings panel, presets
holo_card.json, slots.json, 1.json, presets/   ready-made presets
GFX_MODULES/             reusable motion / effect / render modules (see GFX_MODULES/README.md)
  tests/test_modules.py  self-check: python GFX_MODULES/tests/test_modules.py
  tool_holo_editor/      foil pattern editor
cards/                   all Sorcery card images, in one folder
docs/                    design notes
```

## Tests

```
python GFX_MODULES/tests/test_modules.py
```

The image-pipeline checks use the PNGs in `cards/`. You can point them at another folder with the `GFX_CARDS_DIR` environment variable.

## License

The code is released under the [MIT License](LICENSE).

The card images in `cards/` are **not** covered by the MIT License. *Sorcery: Contested Realm* and its card artwork belong to Erik's Curiosa Limited and the individual artists. They are included under the publisher's allowance for community fan projects. This is an unofficial fan project and is not affiliated with or endorsed by Erik's Curiosa.
