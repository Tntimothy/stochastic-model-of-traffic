"""STOPLIGHT LAB in 3D: the Zurich intersection replay with a data overlay.

Opened by live_3d.py:  blender outputs/blender/intersection_3d.blend --python blender_live.py
Left: West (1), the sg1 light the model's cycles come from, the cycle the last car landed in, and the check
against the model. Right: the Zurich data and why long cycles get picked more.
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't put the script's folder on the path
from blender_ui import (BG, BODY, DISPLAY, GREEN, INK, MEDIUM, MUTED, RED, SAGE_CHIP, SURFACE, TEXT, TRACK, WAITING,  # noqa: E402
                        callout, cycle_bar, draw_hint, rounded, scale, start_live, tabular, text, width)

DATA = json.loads((Path(bpy.data.filepath).parent / "animation.json").read_text(encoding="utf-8"))
FPS, SPEED, FRAMES = DATA["fps"], DATA["speed"], DATA["frames"]
START = datetime.fromisoformat(DATA["clock_start"])
LIGHT_NAMES, ZURICH = DATA["light_names"], DATA["zurich"]
CARS = [bpy.data.objects.get(f"Car {n}") for n in range(len(DATA["cars"]))]  # blender_scene.py names them in this order
WEST = sorted((c for c in DATA["cars"] if c["cycle"] and c["approach"] == "west"), key=lambda c: c["arrive"])
ROAD_NAMES = DATA["road_names"]
PICKED = {"car": None}  # index of the clicked car


def precompute():
    """Per-frame signal state, seconds left in the phase, cars on the road and the running West (1) average wait."""
    signals = {}
    for name, changes in DATA["signals"].items():
        state, left = np.zeros(FRAMES, int), np.full(FRAMES, -1.0)
        for i, (frame, value) in enumerate(changes):
            end = changes[i + 1][0] if i + 1 < len(changes) else FRAMES
            state[frame:end] = value
            if i + 1 < len(changes):
                idx = np.arange(frame, min(end, FRAMES))  # the last change can lie past the clip
                left[idx] = (end - idx) / FPS * SPEED
        signals[name] = (state, left)
    through, waited, on_road = np.zeros(FRAMES), np.zeros(FRAMES), np.zeros(FRAMES, int)
    for car in DATA["cars"]:
        on_road[car["keys"][0][0]:car["keys"][-1][0] + 1] += 1
        if car["approach"] == "west" and car["cross"] is not None:
            through[car["cross"]] += 1
            waited[car["cross"]] += car["wait"]
    return signals, np.cumsum(through), np.cumsum(waited), on_road


SIGNALS, THROUGH, WAITED, ON_ROAD = precompute()
HEADS = {}  # signal name -> 3D point above its signal head
for name in DATA["signals"]:
    obj = bpy.data.objects.get(f"{name} housing")
    if obj:
        xs, ys = [v.co.x for v in obj.data.vertices], [v.co.y for v in obj.data.vertices]
        HEADS[name] = (sum(xs) / len(xs), sum(ys) / len(ys), 8.8 if name == "sg5" else 6.4)  # sg4 and sg5 share a corner


def pill(x, y, label, value, dot, s):
    lw = width(MEDIUM, label, 13 * s)
    w = 40 * s + lw + width(BODY, value, 13 * s)
    x0 = x - w / 2
    rounded(x0, y - 12 * s, w, 26 * s, 13 * s, SURFACE)
    rounded(x0 + 10 * s, y - 3.5 * s, 8 * s, 8 * s, 4 * s, dot)
    text(MEDIUM, x0 + 24 * s, y - 4 * s, label, 13 * s, TEXT)
    text(BODY, x0 + 30 * s + lw, y - 4 * s, value, 13 * s, MUTED)


def draw_scene_labels(region, f, s) -> None:
    rv3d = bpy.context.region_data
    for name, point in HEADS.items():  # every light: name and seconds left
        pos = view3d_utils.location_3d_to_region_2d(region, rv3d, point)
        if pos:
            state, left = SIGNALS[name]
            pill(pos.x, pos.y, LIGHT_NAMES[name], f"{left[f]:.0f} s" if left[f] >= 0 else "", GREEN if state[f] else RED, s)
    # West (1) cars waiting for or passing the light: their wait, staggered so a queue's tags don't overlap.
    tags = []
    for n, car in enumerate(DATA["cars"]):
        if car["approach"] == "west" and car["cycle"] and car["arrive"] <= f and (car["cross"] is None or f < car["cross"]) and CARS[n] and n != PICKED["car"]:
            pos = view3d_utils.location_3d_to_region_2d(region, rv3d, CARS[n].location)  # under the car: the light labels sit above
            if pos:
                tags.append((pos, car["cycle"]["wait"]))
    for i, (pos, wait) in enumerate(sorted(tags, key=lambda tag: tag[0].x)):
        label = f"{wait:.0f} s" if round(wait) > 0 else "no wait"
        w = width(MEDIUM, label, 12 * s) + 16 * s
        y = pos.y - 20 * s - (i % 2) * 24 * s
        rounded(pos.x - w / 2, y - 9 * s, w, 22 * s, 11 * s, WAITING if round(wait) > 0 else SAGE_CHIP)
        text(MEDIUM, pos.x - w / 2 + 8 * s, y - 3 * s, label, 12 * s, INK)
    picked = visible(PICKED["car"], f)  # the clicked car gets an off-white marker
    if picked is not None and CARS[picked]:
        pos = view3d_utils.location_3d_to_region_2d(region, rv3d, CARS[picked].location + Vector((0, 0, 2.5)))
        if pos:
            w = width(MEDIUM, "Clicked", 12 * s) + 16 * s
            rounded(pos.x - w / 2, pos.y - 9 * s, w, 22 * s, 11 * s, TEXT)
            text(MEDIUM, pos.x - w / 2 + 8 * s, pos.y - 3 * s, "Clicked", 12 * s, INK)


def draw_left(region, f, s) -> None:
    """One card: clock, West (1) now, the last car's cycle and wait, and seen vs model."""
    pad, pw, ph = 14 * s, 320 * s, 334 * s
    px, top = 16 * s, region.height - 16 * s
    rounded(px, top - ph, pw, ph, 16 * s, BG)
    x, y = px + pad, top - pad - 24 * s
    tabular(DISPLAY, x, y, f"{START + timedelta(seconds=f / FPS * SPEED):%H:%M:%S}", 26 * s, TEXT)
    playing = bpy.context.screen.is_animation_playing
    chip = f"{SPEED:g}x" if playing else "Paused"
    cw = width(DISPLAY, chip, 11 * s) + 16 * s
    rounded(px + pw - pad - cw, y + 2 * s, cw, 20 * s, 6 * s, SAGE_CHIP if playing else TRACK)
    text(DISPLAY, px + pw - pad - cw + 8 * s, y + 8 * s, chip, 11 * s, INK if playing else MUTED)
    y -= 20 * s
    text(BODY, x, y, f"Zurich, {START:%a} {START.day} {START:%b %Y} · real signal log", 11 * s, MUTED)

    state, left = SIGNALS["sg1"]
    green = bool(state[f])
    y -= 30 * s
    rounded(x, y + 2 * s, 9 * s, 9 * s, 4.5 * s, GREEN if green else RED)
    status = f"{'Green' if green else 'Red'} · {left[f]:.0f} s left" if left[f] >= 0 else ("Green" if green else "Red")
    text(MEDIUM, x + 16 * s, y, f"West (1)   {status}", 14 * s, TEXT)

    picked = visible(PICKED["car"], f)
    seen = [c for c in WEST if c["arrive"] <= f]
    if picked is not None:
        car = DATA["cars"][picked]
        future = car["arrive"] is None or f < car["arrive"]
        heading = f"Clicked car, at {ROAD_NAMES[car['approach']]}" + (" · what it will get" if future else "")
        light = car["cycle"]
    else:
        heading, future = "Last car to reach West (1) · click any car", False
        light = seen[-1]["cycle"] if seen else None
    y -= 26 * s
    text(BODY, x, y, heading, 11 * s, MUTED)
    y -= 10 * s
    if light:
        callout(x, y - 140 * s, pw - 2 * pad, light, s, SURFACE, future)
    else:
        rounded(x, y - 140 * s, pw - 2 * pad, 140 * s, 14 * s, SURFACE)
        text(BODY, x + 14 * s, y - 30 * s, "It doesn't reach its light in this clip." if picked is not None else "Waiting for the first car...", 12 * s, MUTED)

    n = THROUGH[f]
    half = (pw - 2 * pad) / 2
    for i, (label, value) in enumerate(((f"Avg wait seen ({n:.0f} cars)", f"{WAITED[f] / n:.1f} s" if n else "–"),
                                        ("Model predicts", f"{DATA['model_wait_sg1']:.1f} s"))):
        cx = x + i * half
        text(BODY, cx, top - ph + 46 * s, label, 11 * s, MUTED)
        text(DISPLAY, cx, top - ph + 18 * s, value, 18 * s, TEXT)


def draw_right(region, f, s) -> None:
    """One card: the Zurich data behind every cycle, and why long cycles get picked more."""
    pad, pw, ph = 14 * s, 300 * s, 176 * s
    px, top = region.width - 16 * s - pw, region.height - 16 * s
    rounded(px, top - ph, pw, ph, 16 * s, BG)
    x, y = px + pad, top - pad - 16 * s
    text(MEDIUM, x, y, f"Zurich data: {ZURICH['count']:,} real cycles", 14 * s, TEXT)
    y -= 20 * s
    text(BODY, x, y, f"Red {ZURICH['mean_red']:.1f} s · green {ZURICH['mean_green']:.1f} s · {ZURICH['red_share']:.0%} red", 12 * s, MUTED)
    y -= 18 * s
    text(BODY, x, y, f"Expected wait per light: about {ZURICH['expected_wait']:.0f} s", 12 * s, MUTED)

    y -= 34 * s
    text(MEDIUM, x, y, "Long cycles get picked more", 13 * s, TEXT)
    (sr, sg), (lr, lg) = ZURICH["short"], ZURICH["long"]
    total, bw = sr + sg + lr + lg, pw - 2 * pad
    k = bw / total
    y -= 24 * s
    cycle_bar(x, y, (sr + sg) * k - 3 * s, 9 * s, sr, sg, None, s)
    cycle_bar(x + (sr + sg) * k + 3 * s, y, (lr + lg) * k - 3 * s, 9 * s, lr, lg, None, s)
    y -= 22 * s
    for cx, length, right in ((x, sr + sg, False), (x + bw, lr + lg, True)):
        label = f"{length:.0f} s cycle · {length / total:.0%}"
        text(BODY, cx - (width(BODY, label, 12 * s) if right else 0), y, label, 12 * s, MUTED)
    y -= 18 * s
    text(BODY, x, y, "chance = cycle length / total length", 11 * s, MUTED)


def visible(n, f):
    """The car index if that car is on the map at frame f, else None."""
    if n is None:
        return None
    keys = DATA["cars"][n]["keys"]
    return n if keys[0][0] <= f <= keys[-1][0] else None


def on_key(event) -> bool:
    """Left click: pick the car nearest the mouse (within 40 px); a click on empty space clears it."""
    if event.type != "LEFTMOUSE":
        return False
    area = next(a for a in bpy.context.window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    mouse = (event.mouse_x - region.x, event.mouse_y - region.y)
    f = min(max(bpy.context.scene.frame_current - 1, 0), FRAMES - 1)
    best, best_d = None, 40.0
    for n, obj in enumerate(CARS):
        if obj and visible(n, f) is not None:
            pos = view3d_utils.location_3d_to_region_2d(region, area.spaces.active.region_3d, obj.location + Vector((0, 0, 0.8)))
            if pos and (d := ((pos.x - mouse[0]) ** 2 + (pos.y - mouse[1]) ** 2) ** 0.5) < best_d:
                best, best_d = n, d
    PICKED["car"] = best
    return best is not None


def draw():
    region, s = bpy.context.region, scale()
    f = min(max(bpy.context.scene.frame_current - 1, 0), FRAMES - 1)
    gpu.state.blend_set("ALPHA")
    draw_scene_labels(region, f, s)
    draw_left(region, f, s)
    draw_right(region, f, s)
    draw_hint(region, s, "Click a car   its cycle      Space  pause      Scroll  zoom      Middle-drag  orbit      Esc  back")
    gpu.state.blend_set("NONE")


start_live(FRAMES, draw, location=(0, 0, 0), distance=58, tilt=55, turn=35, on_key=on_key)
