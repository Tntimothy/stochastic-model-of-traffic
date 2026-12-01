"""Live, explorable 3D view of the intersection with a data overlay.

Opened by live_3d.py:  blender outputs/blender/intersection_3d.blend --python blender_live.py
"""
import json
import math
from functools import lru_cache
from datetime import datetime, timedelta
from pathlib import Path

import blf
import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Euler

DATA = json.loads((Path(bpy.data.filepath).parent / "animation.json").read_text(encoding="utf-8"))
FPS, SPEED, FRAMES = DATA["fps"], DATA["speed"], DATA["frames"]
START = datetime.fromisoformat(DATA["clock_start"])
ROWS = [("west", "sg1"), ("east", "sg4"), ("north", "sg2"), ("south", "sg6")]  # approach, the light its card follows
LIGHT_NAMES, ROAD_NAMES = DATA["light_names"], DATA["road_names"]


def hex_color(h: str, alpha: float = 1.0) -> tuple:
    """Hex -> overlay colour. The viewport shows overlay value v as about v ** 0.68 (measured from screenshots)."""
    return (*((int(h[i:i + 2], 16) / 255) ** 1.47 for i in (1, 3, 5)), alpha)


# Pastel Blocks tokens (DESIGN.md, dark mode).
BG, SURFACE, TRACK = hex_color("#0D0D0F"), hex_color("#17171A"), hex_color("#222226")
TEXT, MUTED = hex_color("#ECEBE8"), hex_color("#8A8A8A")
RED, GREEN, SAGE_CHIP, INK = hex_color("#E06A5A"), hex_color("#8FBF88"), hex_color("#C3DDBF"), hex_color("#1A1A1A")
FILL = gpu.shader.from_builtin("UNIFORM_COLOR")


def load_font(name: str) -> int:
    font = blf.load(str(Path(__file__).resolve().parent / "assets" / "fonts" / name))
    return font if font != -1 else 0  # fall back to Blender's UI font


DISPLAY, BODY, MEDIUM = load_font("Rubik-Medium.ttf"), load_font("MPLUSRounded1c-Regular.ttf"), load_font("MPLUSRounded1c-Medium.ttf")


def precompute():
    """Per-frame signal state, seconds left in the phase, phase length, queues and running average waits."""
    signals = {}
    for name, changes in DATA["signals"].items():
        state, left, total = np.zeros(FRAMES, int), np.full(FRAMES, -1.0), np.full(FRAMES, -1.0)
        for i, (frame, value) in enumerate(changes):
            end = changes[i + 1][0] if i + 1 < len(changes) else FRAMES
            state[frame:end] = value
            if i + 1 < len(changes):
                idx = np.arange(frame, min(end, FRAMES))  # the last change can lie past the clip
                left[idx] = (end - idx) / FPS * SPEED
                total[idx] = (end - frame) / FPS * SPEED
        signals[name] = (state, left, total)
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
        HEADS[name] = (sum(xs) / len(xs), sum(ys) / len(ys), 8.8 if name == "sg5" else 6.4)  # sg4 and sg5 share a corner


def rounded(x, y, w, h, r, color):
    """Filled rounded rectangle."""
    FILL.uniform_float("color", color)
    rounded_batch(round(x), round(y), round(w), round(h), round(r)).draw(FILL)


@lru_cache(maxsize=512)  # the panel and rows are static; only moving labels and bars rebuild
def rounded_batch(x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    pts = []
    for cx, cy, a0 in ((x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180), (x + w - r, y + r, 270)):
        pts += [(cx + r * math.cos(math.radians(a0 + i * 11.25)), cy + r * math.sin(math.radians(a0 + i * 11.25))) for i in range(9)]
    n = len(pts)
    return batch_for_shader(FILL, "TRIS", {"pos": [(x + w / 2, y + h / 2)] + pts}, indices=[(0, i + 1, (i + 1) % n + 1) for i in range(n)])


def text(font, x, y, s, size, color):
    blf.size(font, size)
    blf.color(font, *color)
    blf.position(font, x, y, 0)
    blf.draw(font, s)


def width(font, s, size) -> float:
    blf.size(font, size)
    return blf.dimensions(font, s)[0]


def tabular(font, x, y, s, size, color):
    """Digits on a fixed grid so a ticking clock doesn't wobble."""
    cell = width(font, "0", size)
    for ch in s:
        w = width(font, ch, size)
        step = cell if ch.isdigit() else w
        text(font, x + (step - w) / 2, y, ch, size, color)
        x += step


@lru_cache(maxsize=64)  # the guide text never changes; don't re-measure it every frame
def wrap(font, s, size, max_w) -> tuple[str, ...]:
    lines, line = [], ""
    for word in s.split():
        trial = f"{line} {word}".strip()
        if line and width(font, trial, size) > max_w:
            lines.append(line)
            line = word
        else:
            line = trial
    return tuple(lines + [line])


def draw_guide(region, s):
    """'What you're seeing' card, top-right: three numbered points."""
    title, question, steps = DATA["guide"]
    pad, gw = 16 * s, 372 * s
    body_w = gw - 2 * pad - 32 * s
    wrapped = [wrap(BODY, body, 12 * s, body_w) for _, body in steps]
    gh = 66 * s + sum(26 * s + 17 * s * len(lines) + 10 * s for lines in wrapped) + 4 * s
    gx, top = region.width - 18 * s - gw, region.height - 18 * s
    rounded(gx, top - gh, gw, gh, 18 * s, BG)
    x, y = gx + pad, top - pad - 18 * s
    text(DISPLAY, x, y, title, 18 * s, TEXT)
    y -= 22 * s
    text(BODY, x, y, question, 13 * s, MUTED)
    y -= 34 * s
    for n, ((step, _), lines) in enumerate(zip(steps, wrapped), start=1):
        rounded(x, y - 6 * s, 22 * s, 22 * s, 11 * s, TRACK)
        text(MEDIUM, x + 11 * s - width(MEDIUM, str(n), 12 * s) / 2, y, str(n), 12 * s, TEXT)
        text(MEDIUM, x + 32 * s, y, step, 14 * s, TEXT)
        y -= 19 * s
        for line in lines:
            text(BODY, x + 32 * s, y, line, 12 * s, MUTED)
            y -= 17 * s
        y -= 18 * s


def phase(name: str, f: int) -> tuple[bool, float, float]:
    """(green?, seconds left in this phase, fraction of the phase left); -1 when the log has no next change."""
    state, left, total = SIGNALS[name]
    return bool(state[f]), left[f], (left[f] / total[f] if total[f] > 0 else -1)


def draw():
    region, s = bpy.context.region, bpy.context.preferences.system.ui_scale
    f = min(max(bpy.context.scene.frame_current - 1, 0), FRAMES - 1)
    gpu.state.blend_set("ALPHA")

    # Pill labels above each signal head: dot, name, seconds left.
    for name, point in HEADS.items():
        pos = view3d_utils.location_3d_to_region_2d(region, bpy.context.region_data, point)
        if pos is None:
            continue
        green, left, _ = phase(name, f)
        secs = f"{left:.0f} s" if left >= 0 else ""
        label = LIGHT_NAMES[name]
        name_w = width(MEDIUM, label, 13 * s)
        w = 40 * s + name_w + width(BODY, secs, 13 * s)
        x0 = pos.x - w / 2
        rounded(x0, pos.y - 12 * s, w, 26 * s, 13 * s, SURFACE)
        rounded(x0 + 10 * s, pos.y - 3.5 * s, 8 * s, 8 * s, 4 * s, GREEN if green else RED)
        text(MEDIUM, x0 + 24 * s, pos.y - 4 * s, label, 13 * s, TEXT)
        text(BODY, x0 + 30 * s + name_w, pos.y - 4 * s, secs, 13 * s, MUTED)

    # Panel, top-left.
    pad, pw, row_h, gap = 16 * s, 352 * s, 92 * s, 6 * s
    ph = 110 * s + len(ROWS) * (row_h + gap) + 92 * s
    px, top = 18 * s, region.height - 18 * s
    rounded(px, top - ph, pw, ph, 18 * s, BG)
    x, y = px + pad, top - pad - 30 * s
    tabular(DISPLAY, x, y, f"{START + timedelta(seconds=f / FPS * SPEED):%H:%M:%S}", 34 * s, TEXT)
    playing = bpy.context.screen.is_animation_playing
    chip = f"Live · {SPEED:g}x" if playing else "Paused"
    cw = width(DISPLAY, chip, 12 * s) + 20 * s
    rounded(px + pw - pad - cw, y + 4 * s, cw, 24 * s, 6 * s, SAGE_CHIP if playing else TRACK)
    text(DISPLAY, px + pw - pad - cw + 10 * s, y + 11 * s, chip, 12 * s, INK if playing else MUTED)
    y -= 26 * s
    text(BODY, x, y, f"Zurich · {START:%a} {START.day} {START:%b %Y}", 13 * s, MUTED)
    y -= 19 * s
    text(BODY, x, y, f"Real signal log · {ON_ROAD[f]} simulated cars", 13 * s, MUTED)
    y -= 22 * s

    for approach, signal in ROWS:
        y -= row_h
        rounded(x - 4 * s, y, pw - 2 * pad + 8 * s, row_h, 14 * s, SURFACE)
        green, left, frac = phase(signal, f)
        rx, ry = x + 10 * s, y + row_h - 26 * s
        rounded(rx, ry + 2 * s, 9 * s, 9 * s, 4.5 * s, GREEN if green else RED)
        text(MEDIUM, rx + 17 * s, ry, ROAD_NAMES[approach], 15 * s, TEXT)
        state = "Green" if green else "Red"
        text(DISPLAY, rx, ry - 26 * s, f"{state} for {left:.0f} s" if left >= 0 else state, 17 * s, TEXT)
        bar_w = pw - 2 * pad - 20 * s
        rounded(rx, ry - 38 * s, bar_w, 4 * s, 2 * s, TRACK)
        if frac > 0:
            rounded(rx, ry - 38 * s, max(bar_w * frac, 4 * s), 4 * s, 2 * s, GREEN if green else RED)
        n = THROUGH[approach][f]
        avg = f"avg wait {WAITED[approach][f] / n:.1f} s over {n:.0f} car{'' if n == 1 else 's'}" if n else "no cars through yet"
        text(BODY, rx, ry - 58 * s, f"{QUEUE[approach][f]} waiting · {avg}", 12 * s, MUTED)
        y -= gap

    # Result card: the one comparison that matters.
    y -= 6 * s + 74 * s
    rounded(x - 4 * s, y, pw - 2 * pad + 8 * s, 74 * s, 14 * s, SURFACE)
    n = THROUGH["west"][f]
    seen = f"{WAITED['west'][f] / n:.1f} s" if n else "–"
    half = (pw - 2 * pad) / 2
    for i, (label, value) in enumerate(((f"Seen at {LIGHT_NAMES['sg1']}", seen), ("Model predicts", f"{DATA['model_wait_sg1']:.1f} s"))):
        cx = x + 10 * s + i * half
        text(BODY, cx, y + 50 * s, label, 12 * s, MUTED)
        text(DISPLAY, cx, y + 18 * s, value, 24 * s, TEXT)

    draw_guide(region, s)

    # Controls hint, bottom centre.
    hint = "Space  pause      Scroll  zoom      Middle-drag  orbit      Shift + `  fly"
    hw = width(BODY, hint, 12 * s) + 32 * s
    rounded(region.width / 2 - hw / 2, 16 * s, hw, 30 * s, 15 * s, BG)
    text(BODY, region.width / 2 - hw / 2 + 16 * s, 26 * s, hint, 12 * s, MUTED)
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


def pixel_size(value: str):
    # The integrated GPU can't fill a full-res EEVEE viewport at 30 fps: half-res while playing, sharp when paused.
    def handler(scene, *_):
        scene.render.preview_pixel_size = value
    return handler


scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, FRAMES
scene.frame_set(1)
scene.sync_mode = "FRAME_DROP"  # keep real time on slow GPUs
eevee = scene.eevee  # cheaper viewport lighting: no ray tracing, one shadow ray, half-res shadow maps
eevee.use_raytracing = eevee.use_fast_gi = eevee.use_shadow_jitter_viewport = False
eevee.shadow_ray_count, eevee.shadow_step_count, eevee.shadow_resolution_scale = 1, 1, 0.5
for name in ("Camera", "Camera pivot"):
    if name in bpy.data.objects:
        bpy.data.objects[name].hide_set(True)
for obj in bpy.context.selected_objects:
    obj.select_set(False)
bpy.app.handlers.animation_playback_pre.append(pixel_size("2"))
bpy.app.handlers.animation_playback_post.append(pixel_size("1"))
bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")
bpy.app.timers.register(setup_view, first_interval=0.5)
