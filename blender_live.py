"""Live, explorable 3D view of the intersection with a data overlay.

Opened by live_3d.py:  blender outputs/blender/intersection_3d.blend --python blender_live.py
"""
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import blf
import bpy
import gpu
import numpy as np
from mathutils import Euler
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader

DATA = json.loads((Path(bpy.data.filepath).parent / "animation.json").read_text(encoding="utf-8"))
FPS, SPEED, FRAMES = DATA["fps"], DATA["speed"], DATA["frames"]
START = datetime.fromisoformat(DATA["clock_start"])
ROWS = [("west", "From west", "sg1", "sg1"), ("east", "From east", "sg4", "sg4/sg5"),
        ("north", "From north", "sg2", "sg2"), ("south", "From south", "sg6", "sg6")]


def hex_color(h: str, alpha: float = 1.0) -> tuple:
    return (*(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)), alpha)


PANEL, TEXT, MUTED = (0.004, 0.004, 0.005, 0.92), hex_color("#ECEBE8"), hex_color("#8A8A8A")  # near-black after the viewport's colour transform
RED, GREEN = hex_color("#E06A5A"), hex_color("#8FBF88")
SHADER = gpu.shader.from_builtin("UNIFORM_COLOR")


def precompute():
    """Per-frame signal state, seconds to the next change, queue lengths and running average waits."""
    signals = {}
    for name, changes in DATA["signals"].items():
        state, next_change = np.zeros(FRAMES, int), np.full(FRAMES, -1.0)
        for i, (frame, value) in enumerate(changes):
            end = changes[i + 1][0] if i + 1 < len(changes) else FRAMES
            state[frame:end] = value
            if i + 1 < len(changes):
                next_change[frame:end] = (end - np.arange(frame, end)) / FPS * SPEED
        signals[name] = (state, next_change)
    queue = {a: np.zeros(FRAMES, int) for a, *_ in ROWS}
    through, waited = {a: np.zeros(FRAMES) for a, *_ in ROWS}, {a: np.zeros(FRAMES) for a, *_ in ROWS}
    on_road = np.zeros(FRAMES, int)
    for car in DATA["cars"]:
        for frame, *_, stopped in car["keys"]:
            queue[car["approach"]][frame] += stopped
            on_road[frame] += 1
        if car["cross"] is not None:
            through[car["approach"]][car["cross"]] += 1
            waited[car["approach"]][car["cross"]] += car["wait"]
    for a in through:
        through[a], waited[a] = np.cumsum(through[a]), np.cumsum(waited[a])
    return signals, queue, through, waited, on_road


SIGNALS, QUEUE, THROUGH, WAITED, ON_ROAD = precompute()
HEADS = {}  # signal name -> 3D point above its signal head
for name in DATA["signals"]:
    obj = bpy.data.objects.get(f"{name} housing")
    if obj:
        xs, ys = [v.co.x for v in obj.data.vertices], [v.co.y for v in obj.data.vertices]
        HEADS[name] = (sum(xs) / len(xs), sum(ys) / len(ys), 7.4 if name == "sg5" else 6.3)  # sg4 and sg5 share a corner


def rect(x, y, w, h, color):
    batch = batch_for_shader(SHADER, "TRIS", {"pos": [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]}, indices=[(0, 1, 2), (0, 2, 3)])
    SHADER.uniform_float("color", color)
    batch.draw(SHADER)


def dot(cx, cy, r, color):
    pts = [(cx, cy)] + [(cx + r * math.cos(2 * math.pi * i / 16), cy + r * math.sin(2 * math.pi * i / 16)) for i in range(17)]
    batch = batch_for_shader(SHADER, "TRIS", {"pos": pts}, indices=[(0, i, i + 1) for i in range(1, 17)])
    SHADER.uniform_float("color", color)
    batch.draw(SHADER)


def text(x, y, s, size, color):
    blf.size(0, size)
    blf.color(0, *color)
    blf.position(0, x, y, 0)
    blf.draw(0, s)


def light_line(name: str, f: int) -> tuple[bool, str]:
    state, next_change = SIGNALS[name]
    green = bool(state[f])
    wait = next_change[f]
    return green, ("green" if green else "red") + (f" · {'red' if green else 'green'} in {wait:.0f} s" if wait >= 0 else "")


def draw():
    region, s = bpy.context.region, bpy.context.preferences.system.ui_scale
    f = min(max(bpy.context.scene.frame_current - 1, 0), FRAMES - 1)
    gpu.state.blend_set("ALPHA")

    # Floating labels above each signal head.
    for name, point in HEADS.items():
        pos = view3d_utils.location_3d_to_region_2d(region, bpy.context.region_data, point)
        if pos is None:
            continue
        green, line = light_line(name, f)
        label = f"{name}  {line}"
        blf.size(0, 12 * s)
        w = blf.dimensions(0, label)[0]
        rect(pos.x - w / 2 - 18 * s, pos.y - 6 * s, w + 28 * s, 22 * s, PANEL)
        dot(pos.x - w / 2 - 7 * s, pos.y + 5 * s, 4 * s, GREEN if green else RED)
        text(pos.x - w / 2, pos.y, label, 12 * s, TEXT)

    # Data panel, top-left.
    pad, width, row_h = 16 * s, 340 * s, 70 * s
    height = 112 * s + row_h * len(ROWS) + 92 * s
    x, top = 16 * s, region.height - 16 * s
    rect(x, top - height, width, height, PANEL)
    tx, y = x + pad, top - pad - 30 * s
    clock = START + timedelta(seconds=f / FPS * SPEED)
    text(tx, y, f"{clock:%H:%M:%S}", 30 * s, TEXT)
    playing = bpy.context.screen.is_animation_playing
    text(tx + 150 * s, y + 8 * s, f"{SPEED:g}x speed" if playing else "paused", 13 * s, MUTED)
    y -= 24 * s
    text(tx, y, f"Zurich · {START:%a %d %b %Y} · real ETH signal log", 12 * s, MUTED)
    y -= 20 * s
    text(tx, y, f"{ON_ROAD[f]} simulated cars on the roads", 12 * s, MUTED)
    y -= 34 * s
    for approach, label, signal, signal_label in ROWS:
        green, line = light_line(signal, f)
        dot(tx + 5 * s, y + 6 * s, 5 * s, GREEN if green else RED)
        text(tx + 18 * s, y, f"{label} · {signal_label}", 14 * s, TEXT)
        text(tx + 18 * s, y - 20 * s, line, 12 * s, MUTED)
        n = THROUGH[approach][f]
        avg = f"avg wait {WAITED[approach][f] / n:.1f} s ({n:.0f} car{'' if n == 1 else 's'})" if n else "no cars through yet"
        text(tx + 18 * s, y - 38 * s, f"queue {QUEUE[approach][f]} · {avg}", 12 * s, MUTED)
        y -= row_h
    text(tx, y, f"ETA model's expected wait at sg1: {DATA['model_wait_sg1']:.1f} s", 12 * s, MUTED)
    y -= 26 * s
    for hint in ("Space play/pause · scroll zoom · middle-drag orbit", "Shift+` fly (WASD, E/Q up/down, click to stop)"):
        text(tx, y, hint, 11 * s, MUTED)
        y -= 18 * s
    gpu.state.blend_set("NONE")


def setup_view():
    """Full-screen 3D viewport, rendered shading, clean overlays, a good starting angle, then play."""
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screen_full_area(use_hide_panels=True)
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    space = area.spaces.active
    space.shading.type = "RENDERED"
    overlay = space.overlay
    for flag in ("show_floor", "show_axis_x", "show_axis_y", "show_cursor", "show_object_origins", "show_text",
                 "show_stats", "show_extras", "show_outline_selected", "show_relationship_lines"):
        setattr(overlay, flag, False)
    view = space.region_3d
    view.view_perspective = "PERSP"
    view.view_location = (0, 0, 0)
    view.view_distance = 58
    view.view_rotation = Euler((math.radians(55), 0, math.radians(35))).to_quaternion()
    space.lens = 30
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.animation_play()
    return None  # run once


scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, FRAMES
scene.frame_set(1)
scene.sync_mode = "FRAME_DROP"  # keep real time on slow GPUs
scene.eevee.taa_samples = 4
for name in ("Camera", "Camera pivot"):
    if name in bpy.data.objects:
        bpy.data.objects[name].hide_set(True)
for obj in bpy.context.selected_objects:
    obj.select_set(False)
bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")
bpy.app.timers.register(setup_view, first_interval=0.5)
