"""Standalone demo: coloured cells on a scrolling grid, clear-stop reels and a nested effect chain.
No images needed. Keys: 1-7 toggle effects, Space pause, Esc quit.
    python examples/demo_chain.py [--frames N]   (N > 0 = run N frames headless-ish then exit)
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame  # noqa: E402
from pygame._sdl2.video import Renderer, Window  # noqa: E402

from gfx_core import Frame, chain  # noqa: E402
from layout_scrolling_grid import ScrollingGrid  # noqa: E402
from space_parallax import Parallax  # noqa: E402
from time_clear_stops import ClearStops  # noqa: E402
from time_easing import Easing  # noqa: E402
from fx_orbit_field import OrbitField  # noqa: E402
from fx_ripple import Ripple  # noqa: E402
from fx_vortex import Vortex  # noqa: E402
from fx_roaming_lens import RoamingLens  # noqa: E402
from fx_flip_wave import FlipWave  # noqa: E402
from fx_chromatic_wave import ChromaticWave  # noqa: E402
from space_edge_fade import EdgeFade  # noqa: E402


def main():
    frames = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 0
    pygame.init()
    W, H = 1600, 900
    win = Window("GFX_MODULES demo", size=(W, H))
    ren = Renderer(win, vsync=True)

    grid = ScrollingGrid(cell_w=200, cell_h=280, gap=24, fit_full=True, center_rows=True)
    parallax = Parallax(spread=0.0, phase=0.0)
    speed = Easing(tau=0.4)
    stops = ClearStops(rows=1, hold=0.3, min_hold=1.0, stagger=0.25)

    motion = chain(OrbitField(radius=25), Ripple(amp=50))            # chain
    distort = chain(Vortex(strength=0.3), RoamingLens(mag=0.6, radius=300))
    look = chain(FlipWave(max_turn=60), ChromaticWave(strength=0.5), EdgeFade(top=0.05, bottom=0.05))
    fx = chain(motion, distort, look)                                # chain of chains
    toggles = [*motion.effects, *distort.effects, *look.effects[:2]]

    t0 = last = time.perf_counter()
    paused, n = False, 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                paused = not paused
            if e.type == pygame.KEYDOWN and pygame.K_1 <= e.key <= pygame.K_7:
                m = toggles[e.key - pygame.K_1]
                m.enabled = not m.enabled
        now = time.perf_counter()
        frame = Frame(t=now - t0, dt=now - last, width=W, height=H)
        last = now
        v = speed.step(0.0 if paused else 0.8, frame)        # rows per second
        stops.step(v, frame)
        g = grid.geometry(frame)
        cols = g["cols"]
        sp, off = parallax.speeds(cols), parallax.offsets(cols)
        reels = [stops.reel(c, cols, sp[c], off[c]) for c in range(cols)]
        frame.extra["activity"] = max(a for _, a in reels)
        items = grid.items(frame, [p for p, _ in reels], [a for _, a in reels], effects=fx)
        items = fx.run(items, frame)

        ren.draw_color = (12, 12, 16, 255)
        ren.clear()
        for it in items:
            r, c = it.data
            hue = ((r * 7 + c * 3) % 12) / 12
            col = pygame.Color(0)
            col.hsva = (hue * 360, 55, 85, 100)
            ren.draw_color = (round(col.r * it.r * it.alpha), round(col.g * it.g * it.alpha),
                              round(col.b * it.b * it.alpha), 255)
            ren.fill_rect(pygame.Rect(*it.rect()))
        ren.present()
        n += 1
        if frames and n >= frames:
            print(f"demo ok: {n} frames, {n / (time.perf_counter() - t0):.0f} fps, last frame {len(items)} items")
            pygame.quit()
            return


if __name__ == "__main__":
    main()
