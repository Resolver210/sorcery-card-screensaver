"""Self-check for GFX_MODULES. Run:  python tests/test_modules.py

1. every package registers; every ItemEffect is neutral at activity 0
2. chains == sequential application; nesting, `|`, to_spec -> JSON -> build round-trip
3. signal stages: easing/breathing/integrate/bounce/pause-glide, clear stops land on whole rows
4. numeric equivalence with the original card screensaver (if found next door)
5. image + process pool helpers on real card images (if found)
"""
import copy
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gfx_core import Frame, Item, ItemEffect, SignalStage, build, chain, discover  # noqa: E402

# Card images for step 5: the repo's cards/ folder. Override with the GFX_CARDS_DIR env var.
CARDS_DIR = os.environ.get("GFX_CARDS_DIR", os.path.join(os.path.dirname(ROOT), "cards"))
# Reference for step 4: a copy of the screensaver from before it imported GFX_MODULES
# (it still contains the original FrameFX). Override with the GFX_REFERENCE env var.
SCREENSAVER = os.environ.get("GFX_REFERENCE", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                           "reference_card_screensaver.py"))
FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def snapshot(it):
    return (round(it.x, 6), round(it.y, 6), round(it.w, 6), round(it.h, 6), round(it.angle, 6),
            it.mirror, round(it.r, 6), round(it.g, 6), round(it.b, 6), round(it.alpha, 6), it.visible)


def random_items(n, W, H, rng, activity=None):
    return [Item(x=rng.uniform(0, W), y=rng.uniform(-H / 2, 1.5 * H), w=rng.uniform(80, 700),
                 h=rng.uniform(110, 1000), row=rng.randint(-50, 50), col=rng.randint(0, 9),
                 activity=rng.random() if activity is None else activity) for _ in range(n)]


def main():
    rng = random.Random(7)
    W, H = 3440, 1440
    frame = Frame(t=12.34, dt=1 / 180, width=W, height=H,
                  extra={"grid_w": 3200.0, "x_left": 120.0, "row_h": 400.0, "activity": 1.0})

    print("1. registry + neutrality at rest")
    reg = discover(ROOT)
    check(len(reg) >= 24, f"{len(reg)} modules registered: {', '.join(sorted(reg))}")
    effects = [cls() for cls in reg.values() if issubclass(cls, ItemEffect) and cls.NAME != "item_chain"]
    for e in effects:
        e.prepare(frame)
        base = [Item(x=W / 2 + 300, y=H / 2, w=300, h=420, activity=0.0)]
        out = e.apply(copy.deepcopy(base[0]))
        check(snapshot(out) == snapshot(base[0]), f"{e.NAME}: unchanged at activity 0")

    print("2. chains")
    from fx_orbit_field import OrbitField
    from fx_ripple import Ripple
    from fx_vortex import Vortex
    from fx_chromatic_wave import ChromaticWave
    a, b, c, d = OrbitField(radius=50), Ripple(amp=90), Vortex(strength=0.7), ChromaticWave()
    items = random_items(200, W, H, rng)
    seq = copy.deepcopy(items)
    for e in (a, b, c, d):
        e.prepare(frame)
        seq = [e.apply(i) for i in seq]
    chained = (a | b | c | d).run(copy.deepcopy(items), frame)
    check([snapshot(i) for i in chained] == [snapshot(i) for i in seq if i.visible],
          "a | b | c | d == sequential application")
    nested = chain(chain(a, b), chain(c, chain(d)))
    check([snapshot(i) for i in nested.run(copy.deepcopy(items), frame)] == [snapshot(i) for i in chained],
          "nested chains == flat chain")
    spec = json.loads(json.dumps(nested.to_spec()))
    rebuilt = build(spec)
    check([snapshot(i) for i in rebuilt.run(copy.deepcopy(items), frame)] == [snapshot(i) for i in chained],
          "to_spec -> JSON -> build reproduces the chain")
    b.enabled = False
    check(len((a | b).run(copy.deepcopy(items), frame)) == len(items), "disabled module is skipped")
    b.enabled = True
    try:
        Ripple(nope=1)
        check(False, "unknown parameter rejected")
    except KeyError:
        check(True, "unknown parameter rejected")
    check(Ripple(amp=99999).amp == 400, "parameters are clamped to their range")

    print("3. signal stages")
    from time_easing import Easing
    from time_breathing import Breathing
    from time_integrate import Integrate
    from time_bounce import Bounce
    from time_pause_glide import PauseGlide
    from time_clear_stops import ClearStops
    sig = Easing(tau=0.3) | Breathing(amp=0.5, period=4) | Integrate(scale=1 / 400) | Bounce(range=3) | PauseGlide(hold=0.5)
    check(isinstance(sig, SignalStage), "signal chain is a SignalStage (chainable again)")
    vals, f = [], Frame(t=0, dt=1 / 60, width=W, height=H)
    for i in range(60 * 20):
        f.t = i / 60
        vals.append(sig.step(600.0, f))
    check(all(math.isfinite(v) for v in vals), "signal chain output finite")
    check(min(vals) >= -1e-9 and max(vals) <= 3 + 1e-9, f"bounce keeps p in [0, L]: {min(vals):.3f}..{max(vals):.3f}")
    stops = ClearStops(rows=2, hold=0.2, min_hold=1.0, stagger=0.3)
    stops.reset(0.0)
    aligned, rests = True, 0
    for i in range(60 * 30):
        f.t = i / 60
        stops.step(3.0, f)
        for col in range(4):
            pos, act = stops.reel(col, 4, speed=1 + 0.2 * col, offset=0.65 * col)
            if act == 0:
                rests += 1
                aligned &= abs(pos - round(pos)) < 1e-9
    check(aligned and rests > 0, f"clear stops: every resting reel on a whole row ({rests} samples)")

    print("4. equivalence with the card screensaver's FrameFX")
    if os.path.isfile(SCREENSAVER):
        import importlib.util
        spec_ = importlib.util.spec_from_file_location("card_screensaver_ref", SCREENSAVER)
        ss = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(ss)
    if os.path.isfile(SCREENSAVER) and hasattr(ss, "FrameFX"):
        cfg = ss.default_settings()
        for k in ("polar_on", "orbit_on", "ripple_on", "lens_on", "vortex_on", "flip_on", "color_on"):
            cfg[k] = True
        cfg.update(color_pulse=0.4, orbit_wobble=12, flip_max=120)
        ref = ss.FrameFX(cfg, frame.t, W, H, frame.extra["grid_w"], frame.extra["x_left"])
        from fx_polar_tunnel import PolarTunnel
        from fx_roaming_lens import RoamingLens
        from fx_flip_wave import FlipWave
        lib = chain(
            PolarTunnel(turns=cfg["polar_turns"], radius=cfg["polar_radius"], spin=cfg["polar_spin"],
                        inward=cfg["polar_inward"], cx=cfg["polar_cx"], cy=cfg["polar_cy"]),
            OrbitField(radius=cfg["orbit_r"], freq=cfg["orbit_freq"], kr=cfg["orbit_kr"], kc=cfg["orbit_kc"],
                       ratio=cfg["orbit_ratio"], wobble=cfg["orbit_wobble"]),
            Ripple(amp=cfg["ripple_amp"], wavelength=cfg["ripple_len"], speed=cfg["ripple_speed"],
                   decay=cfg["ripple_decay"], scale=cfg["ripple_scale"]),
            RoamingLens(mag=cfg["lens_mag"], radius=cfg["lens_radius"], path_w=cfg["lens_path_w"],
                        path_h=cfg["lens_path_h"], a=cfg["lens_a"], b=cfg["lens_b"], speed=cfg["lens_speed"]),
            Vortex(strength=cfg["vortex_strength"], radius=cfg["vortex_radius"], osc=cfg["vortex_osc"]),
            FlipWave(freq=cfg["flip_freq"], lx=cfg["flip_lx"], ly=cfg["flip_ly"], max_turn=cfg["flip_max"],
                     shade=cfg["flip_shade"]),
            ChromaticWave(strength=cfg["color_strength"], wavelength=cfg["color_len"], direction=cfg["color_dir"],
                          speed=cfg["color_speed"], pulse=cfg["color_pulse"], pulse_freq=cfg["color_pulse_freq"]),
        )
        lib.prepare(frame)
        worst, n = 0.0, 0
        for it in random_items(500, W, H, rng):
            X, Y, Wd, Hd, ang, mir, tint = ref.card(it.x, it.y, it.w, it.h, it.activity, it.row, it.col)
            out = lib.apply(copy.deepcopy(it))
            if not out.visible:
                continue
            n += 1
            worst = max(worst, abs(out.x - X), abs(out.y - Y), abs(out.w - Wd), abs(out.h - Hd),
                        abs(out.angle - ang), max(abs(p - q) for p, q in zip(out.tint255(), tint)))
            if out.mirror != mir:
                worst = float("inf")
        check(worst < 1e-6, f"7-effect chain matches FrameFX on {n} random items (max abs diff {worst:.2e})")
    else:
        print("  skip (no reference screensaver with FrameFX found)")

    print("5. image helpers")
    pngs = []
    for d_, _, files in os.walk(CARDS_DIR):
        pngs += [os.path.join(d_, x) for x in files if x.lower().endswith(".png")]
        if len(pngs) > 6:
            break
    if pngs:
        from render_mip_pyramid import build_pyramid
        pyr = build_pyramid(pngs[0], (744, 1039), True, 4)
        check([s for s, _ in pyr] == [(744, 1039), (372, 519), (186, 259), (93, 129)]
              and all(len(b_) == s[0] * s[1] * 4 for s, b_ in pyr), "mip pyramid sizes and byte lengths")
        from infra_decode_pool import DecodePool
        import time
        pool = DecodePool(build_pyramid, workers=2)
        for i, p in enumerate(pngs[:4]):
            pool.submit(i, p, (744, 1039), True, 2)
        got, t0 = [], time.perf_counter()
        while len(got) < 4 and time.perf_counter() - t0 < 30:
            got += pool.drain(time.perf_counter() + 0.05)
        pool.close()
        check(len(got) == 4 and all(e is None for _, _, e in got), f"decode pool returned {len(got)}/4 jobs")
    else:
        print("  skip (no card images found)")

    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
