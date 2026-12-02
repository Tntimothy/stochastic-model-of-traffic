"""ROUTE RACE and WHAT-IF MODE in 3D: main.py's routes driven live inside Blender, with the same overlay as the 2D views.

Opened by live_3d.py:  blender outputs/blender/routes_3d.blend --python blender_routes_live.py -- --mode race|whatif
The cars are planned with trips.py (main.py's sample_phase_pairs and calculate_signal_wait) while you watch;
What-If reruns main.py's simulate_route for 10,000 trips on R.
"""
import sys
from pathlib import Path

import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't put the script's folder on the path
from blender_routes import KM, build_live, car_x, lane_y, lanes_for  # noqa: E402
from blender_ui import (BG, BODY, DISPLAY, GREEN, INK, MEDIUM, MUTED, SAGE_CHIP, SURFACE, TEXT, TRACK, WAITING,  # noqa: E402
                        callout, chip, draw_hint, polyline, rounded, scale, start_live, tabular, text, width)
from main import ROUTES_FILE, read_routes, road_time_seconds  # noqa: E402
from trips import RED_CHOICES, SHOWN_CHOICES, Race, WhatIf, car_state, clock, is_red, last_light, load_pairs, mmss, model_summary  # noqa: E402

MODE = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "race"
ROUTES, PAIRS, MODEL = read_routes(ROUTES_FILE), load_pairs()[0], model_summary()
NAMES = list(ROUTES)
RNG = np.random.default_rng()
WHAT = WhatIf(ROUTES, PAIRS) if MODE == "whatif" else None
SETTINGS = (("lights", "Stoplights"), ("red", "Red-light length"), ("route", "Route"), ("shown", "Runs shown"))
KEYS = {"race": "Space  pause     Up/Down  speed     R  new run     F  +100 trips     Middle-drag  orbit     Esc  back",
        "whatif": "1-4  change a setting     R  rerun     Space  pause     Up/Down  speed     Middle-drag  orbit     Esc  back"}
STATE = {"speed": 30.0, "paused": False, "pixels": None}


def new_race() -> Race:
    if WHAT is None:
        return Race(ROUTES, PAIRS, RNG, 1)
    route, lights, red, shown = WHAT.history[-1]["settings"]
    return Race({route: ROUTES[route]}, PAIRS, RNG, shown, red, lights)


def rebuild() -> None:
    global RACE, SCENE
    RACE = new_race()
    SCENE = build_live({NAMES.index(name): ([light["x"] for light in runs[0]["lights"]], len(runs)) for name, runs in RACE.runs.items()})
    STATE["lamps"] = {}


def free_flow(name: str) -> float:
    return sum(road_time_seconds(s["distance_km"], s["average_speed_kmh"]) for s in ROUTES[name])


def tick(dt: float) -> None:
    """Advance the trips and move the cars and lamps to match."""
    if not STATE["paused"]:
        before = RACE.runs
        RACE.advance(min(dt, 0.1), STATE["speed"])
        if RACE.runs is not before:
            STATE["lamps"] = {}  # new runs: every lamp gets set again
    pixels = "1" if STATE["paused"] else "2"  # the integrated GPU can't fill a full-res EEVEE viewport at 30 fps
    if STATE["pixels"] != pixels:
        bpy.context.scene.render.preview_pixel_size = STATE["pixels"] = pixels
    for name, runs in RACE.runs.items():
        entry = SCENE[NAMES.index(name)]
        for r, run in enumerate(runs):
            km, stopped, _ = car_state(run, RACE.t)
            car = entry["cars"][r]
            car.location.x = car_x(km)
            if car.color[3] != float(stopped):
                car.color[3] = float(stopped)  # brake lights
            for k, light in enumerate(run["lights"]):
                red = is_red(light, RACE.t)
                if STATE["lamps"].get((name, r, k)) != red:
                    STATE["lamps"][(name, r, k)] = red
                    red_lamp, green_lamp = entry["lamps"][r][k]
                    red_lamp.color[3], green_lamp.color[3] = float(red), float(not red)


def on_key(event) -> bool:
    key = event.type
    if key == "SPACE":
        STATE["paused"] = not STATE["paused"]
    elif key == "UP_ARROW":
        STATE["speed"] = min(STATE["speed"] * 2, 480)
    elif key == "DOWN_ARROW":
        STATE["speed"] = max(STATE["speed"] / 2, 1)
    elif key == "R" and WHAT is None:
        RACE.new_runs()
        STATE["lamps"] = {}
    elif key == "F" and WHAT is None:
        RACE.fast_forward()
    elif key in ("R", "RET") and WHAT:
        WHAT.rerun()
        rebuild()
        focus()
    elif key in ("ONE", "TWO", "THREE", "FOUR") and WHAT:
        WHAT.cycle(SETTINGS[("ONE", "TWO", "THREE", "FOUR").index(key)][0])
    else:
        return False
    return True


def focus() -> None:
    """What-If: point the view at the chosen route."""
    route = NAMES.index(WHAT.history[-1]["route"])
    for area in bpy.context.window.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_location = (sum(s["distance_km"] for s in ROUTES[NAMES[route]]) * KM / 2 - 28, lane_y(route, 1) - 14, 0)


def to_2d(point):
    return view3d_utils.location_3d_to_region_2d(bpy.context.region, bpy.context.region_data, point)


def pill(x, y, label, value, dot, s):
    lw = width(MEDIUM, label, 13 * s)
    w = 40 * s + lw + width(BODY, value, 13 * s)
    x0 = x - w / 2
    rounded(x0, y - 12 * s, w, 26 * s, 13 * s, SURFACE)
    rounded(x0 + 10 * s, y - 3.5 * s, 8 * s, 8 * s, 4 * s, dot)
    text(MEDIUM, x0 + 24 * s, y - 4 * s, label, 13 * s, TEXT)
    text(BODY, x0 + 30 * s + lw, y - 4 * s, value, 13 * s, MUTED)


def draw_scene_labels(s) -> None:
    """A pill above every car (stoplight delay so far, then its ETA) and the cycle callout over lane 1's latest light."""
    for name, runs in RACE.runs.items():
        route = NAMES.index(name)
        lanes = lanes_for(len(runs))
        light = last_light(runs[0], RACE.t)
        if light:
            pos = to_2d((light["x"] * KM, lane_y(route, lanes[0]), 6.4))
            if pos:
                callout(pos.x - 160 * s, pos.y + 60 * s + (len(runs) - 1) * 30 * s, 320 * s, light, s)
        for r, run in enumerate(runs):
            km, stopped, delay = car_state(run, RACE.t)
            pos = to_2d((car_x(km), lane_y(route, lanes[r]), 4.5))
            if pos:
                pos.y += 24 * s  # clear of the car
                arrived = RACE.t >= run["total"]
                label = (name.split()[0] if len(runs) == 1 else f"Run {r + 1}")
                pill(pos.x, pos.y + (len(runs) - 1 - r) * 30 * s, label, clock(run["total"]) if arrived else f"+{delay:.0f} s",
                     GREEN if arrived else WAITING if stopped else TEXT, s)


def header(region, title, sub, s) -> None:
    """Top-left: clock (or title), Live/Paused chip, two lines of context."""
    pad, pw, ph = 16 * s, 400 * s, 112 * s
    px, top = 18 * s, region.height - 18 * s
    rounded(px, top - ph, pw, ph, 18 * s, BG)
    x, y = px + pad, top - pad - 30 * s
    if WHAT is None:
        tabular(DISPLAY, x, y, clock(RACE.t), 34 * s, TEXT)
    else:
        text(DISPLAY, x, y, title, 30 * s, TEXT)
    playing = not STATE["paused"]
    label = f"Live · {STATE['speed']:g}x" if playing else "Paused"
    cw = width(DISPLAY, label, 12 * s) + 20 * s
    rounded(px + pw - pad - cw, y + 4 * s, cw, 24 * s, 6 * s, SAGE_CHIP if playing else TRACK)
    text(DISPLAY, px + pw - pad - cw + 10 * s, y + 11 * s, label, 12 * s, INK if playing else MUTED)
    for line in sub:
        y -= 24 * s
        text(BODY, x, y, line, 13 * s, MUTED)


def route_card(name, x, y, w, s) -> None:
    """Bottom card per route: the trip so far on the left, running result vs main.py's 10,000 on the right."""
    run = RACE.runs[name][0]
    h = 172 * s
    rounded(x, y, w, h, 18 * s, BG)
    cx, top = x + 18 * s, y + h - 34 * s
    lights = len(run["lights"])
    text(MEDIUM, cx, top, name, 17 * s, TEXT)
    text(BODY, cx + width(MEDIUM, name, 17 * s) + 10 * s, top, f"{run['distance']:g} km · {lights} light{'' if lights == 1 else 's'}", 13 * s, MUTED)
    _, _, delay = car_state(run, RACE.t)
    arrived = RACE.t >= run["total"]
    cells = [("Free-flow", mmss(free_flow(name))), ("Stoplight delay", f"+{delay:.0f} s"),
             ("Trip time", mmss(run["total"] if arrived else RACE.t)), ("Arrival", clock(run["total"]) if arrived else "on the way")]
    col_w = (w * 0.5 - 18 * s) / 2
    for i, (label, value) in enumerate(cells):
        lx, ly = cx + (i % 2) * col_w, top - 50 * s - (i // 2) * 58 * s
        text(BODY, lx, ly + 22 * s, label + ("" if arrived or i in (0, 3) else " · so far"), 12 * s, MUTED)
        text(DISPLAY, lx, ly, value, 20 * s, TEXT)

    tx = x + w * 0.5 + 10 * s
    rounded(tx - 14 * s, y + 14 * s, 1 * s, h - 28 * s, 0, TRACK)
    n, avg, p90 = RACE.stats(name)
    cols = (tx, tx + (w * 0.5 - 30 * s) * 0.4, tx + (w * 0.5 - 30 * s) * 0.71)
    ry = top - 22 * s
    for col, label in zip(cols[1:], ("Average", "P90 (bad day)")):
        text(BODY, col, ry, label, 12 * s, MUTED)
    model = MODEL[name]
    for label, a, p in ((f"Your {n:,} trip{'' if n == 1 else 's'}", avg if n else None, p90 if n else None),
                        ("main.py, 10,000", model["mean_minutes"] * 60, model["p90_minutes"] * 60)):
        ry -= 42 * s
        text(MEDIUM, cols[0], ry + 8 * s, label, 13 * s, TEXT)
        for col, value in zip(cols[1:], (a, p)):
            if value is None:
                text(MEDIUM, col, ry + 8 * s, "–", 15 * s, MUTED)
                continue
            text(DISPLAY, col, ry + 8 * s, f"{value / 60:.2f} min", 15 * s, TEXT)
            text(BODY, col, ry - 10 * s, f"ETA {clock(value)}", 11 * s, MUTED)


def draw_race(region, s) -> None:
    header(region, "", ["Route race · both cars leave at 08:00", "P90 = a bad day: 90% of trips are faster"], s)
    w = (region.width - 3 * 18 * s) / 2
    for i, name in enumerate(NAMES):
        route_card(name, 18 * s + i * (w + 18 * s), 60 * s, w, s)


def draw_whatif(region, s) -> None:
    header(region, "What-if", ["Change a setting, press R: main.py", "reruns 10,000 trips with it"], s)
    # Settings, under the header.
    pad, pw = 16 * s, 400 * s
    options = {"lights": WHAT.light_choices(), "red": RED_CHOICES, "route": NAMES, "shown": SHOWN_CHOICES}
    ph = 4 * 64 * s + 70 * s
    px, top = 18 * s, region.height - 18 * s - 112 * s - 10 * s
    rounded(px, top - ph, pw, ph, 18 * s, BG)
    x, y = px + pad, top - 8 * s
    for n, (setting, name) in enumerate(SETTINGS, start=1):
        y -= 26 * s
        text(MEDIUM, x, y, f"{n}   {name}", 14 * s, TEXT)
        cx = x
        for value in options[setting]:
            label = f"{value:g}x" if setting == "red" else str(value)
            cx += chip(cx, y - 36 * s, label, getattr(WHAT, setting) == value, s) + 6 * s
        y -= 38 * s
    pending = WHAT.pending()
    y -= 50 * s
    rounded(x, y, pw - 2 * pad, 40 * s, 12 * s, TEXT if pending else TRACK)
    label = "R   Rerun 10,000 trips" if pending else "Change a setting, then R"
    text(MEDIUM, x + (pw - 2 * pad - width(MEDIUM, label, 14 * s)) / 2, y + 14 * s, label, 14 * s, INK if pending else MUTED)

    # Results and the chart, bottom-right.
    last, base = WHAT.history[-1], WHAT.history[0]
    cw, ch = 760 * s, 214 * s
    bx, by = region.width - 18 * s - cw, 60 * s
    rounded(bx, by, cw, ch, 18 * s, BG)
    tile_w = 210 * s
    for i, (name, key, eta) in enumerate((("Average", "mean_minutes", "mean_eta"), ("P90 (bad day)", "p90_minutes", "p90_eta"))):
        ty = by + ch - 16 * s - (i + 1) * 90 * s - i * 6 * s
        rounded(bx + 16 * s, ty, tile_w, 90 * s, 14 * s, SURFACE)
        text(BODY, bx + 30 * s, ty + 66 * s, name, 12 * s, MUTED)
        text(DISPLAY, bx + 30 * s, ty + 36 * s, f"{last[key]:.2f} min", 22 * s, TEXT)
        text(BODY, bx + 30 * s, ty + 13 * s, f"ETA {last[eta]} · {last[key] - base[key]:+.2f} vs #1", 11 * s, MUTED)

    gx = bx + 16 * s + tile_w + 20 * s
    text(MEDIUM, gx, by + ch - 32 * s, "How they moved", 14 * s, TEXT)
    for i, (name, color) in enumerate((("Average", TEXT), ("P90", WAITING))):
        lx = bx + cw - 190 * s + i * 100 * s
        rounded(lx, by + ch - 27 * s, 18 * s, 4 * s, 2 * s, color)
        text(BODY, lx + 24 * s, by + ch - 32 * s, name, 12 * s, MUTED)
    points = WHAT.history[-6:]
    values = [p[k] for p in points for k in ("mean_minutes", "p90_minutes")]
    lo, hi = min(values) - 0.2, max(values) + 0.2
    left, right, bottom, ctop = gx + 20 * s, bx + cw - 70 * s, by + 58 * s, by + ch - 56 * s
    step = (right - left) / max(len(points) - 1, 1)
    xs = [left + i * step if len(points) > 1 else (left + right) / 2 for i in range(len(points))]
    for key, color in (("mean_minutes", TEXT), ("p90_minutes", WAITING)):
        pts = [(px_, bottom + (p[key] - lo) / (hi - lo) * (ctop - bottom)) for px_, p in zip(xs, points)]
        if len(pts) > 1:
            polyline(pts, color, 3 * s)
        for px_, py_ in pts:
            rounded(px_ - 5 * s, py_ - 5 * s, 10 * s, 10 * s, 5 * s, color)
        text(MEDIUM, pts[-1][0] + 12 * s, pts[-1][1] - 5 * s, f"{points[-1][key]:.2f}", 13 * s, color)
    for i, (px_, p) in enumerate(zip(xs, points)):
        route, lights, red, _ = p["settings"]
        for j, line in enumerate((f"{lights} lights · {red:g}x", f"#{len(WHAT.history) - len(points) + i + 1} {route.split()[0]}")):
            text(BODY, px_ - width(BODY, line, 11 * s) / 2, by + 34 * s - j * 17 * s, line, 11 * s, TEXT if i == len(points) - 1 and not j else MUTED)


def draw():
    region, s = bpy.context.region, scale()
    gpu.state.blend_set("ALPHA")
    draw_scene_labels(s)
    (draw_race if WHAT is None else draw_whatif)(region, s)
    draw_hint(region, s, KEYS[MODE])
    gpu.state.blend_set("NONE")


rebuild()
if WHAT is None:
    start_live(1, draw, location=(80, 8, 0), distance=130, tilt=52, turn=0, tick=tick, on_key=on_key)
else:
    start_live(1, draw, location=(32, 23, 0), distance=135, tilt=52, turn=0, tick=tick, on_key=on_key)
