"""Overlay drawing and viewport setup shared by the live 3D views (blender_live.py, blender_routes_live.py). Runs inside Blender."""
import math
import os
import time
from functools import lru_cache
from pathlib import Path

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Euler


def hex_color(h: str, alpha: float = 1.0) -> tuple:
    """Hex -> overlay colour. The viewport shows overlay value v as about v ** 0.68 (measured from screenshots)."""
    return (*((int(h[i:i + 2], 16) / 255) ** 1.47 for i in (1, 3, 5)), alpha)


# Pastel Blocks tokens (DESIGN.md, dark mode).
BG, SURFACE, TRACK = hex_color("#0D0D0F"), hex_color("#17171A"), hex_color("#222226")
TEXT, MUTED = hex_color("#ECEBE8"), hex_color("#8A8A8A")
RED, GREEN, SAGE_CHIP, INK = hex_color("#E06A5A"), hex_color("#8FBF88"), hex_color("#C3DDBF"), hex_color("#1A1A1A")
WAITING = hex_color("#EEDC9A")
FILL = gpu.shader.from_builtin("UNIFORM_COLOR")
LINE = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
PROJECTOR = 1.0  # raise for a bigger overlay


def scale() -> float:
    return bpy.context.preferences.system.ui_scale * PROJECTOR


def load_font(name: str) -> int:
    font = blf.load(str(Path(__file__).resolve().parent / "assets" / "fonts" / name))
    return font if font != -1 else 0  # fall back to Blender's UI font


DISPLAY, BODY, MEDIUM = load_font("Rubik-Medium.ttf"), load_font("MPLUSRounded1c-Regular.ttf"), load_font("MPLUSRounded1c-Medium.ttf")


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


def polyline(points, color, w):
    """Thick line through 2D points (the What-If chart)."""
    LINE.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    LINE.uniform_float("lineWidth", w)
    LINE.uniform_float("color", color)
    batch_for_shader(LINE, "LINE_STRIP", {"pos": [(x, y, 0) for x, y in points]}).draw(LINE)


def cycle_bar(x, y, w, h, red, green, offset, s):
    """One cycle, red then green; with an arrival second U, a marker at U and a butter bracket for the wait R - U."""
    px = w / (red + green)
    rounded(x, y, red * px + h, h, h / 2, RED)
    rounded(x + red * px, y, green * px, h, h / 2, GREEN)
    rounded(x + red * px, y, min(h, green * px), h, 0, GREEN)  # square join between the two parts
    if offset is not None:
        if offset < red:
            rounded(x + offset * px, y - 9 * s, (red - offset) * px, 4 * s, 2 * s, WAITING)
        rounded(x + offset * px - 2 * s, y - 5 * s, 4 * s, h + 10 * s, 2 * s, TEXT)


def callout(x, y, w, light, s, fill=BG, future=False):
    """'Red 36s | Green 14s | Cycle 50s', the second the car arrives, its wait, and what the yellow means.
    (x, y) is the bottom-left corner; future=True words it as a prediction. Returns the height."""
    h = 140 * s
    rounded(x, y, w, h, 14 * s, fill)
    top = y + h
    text(MEDIUM, x + 14 * s, top - 30 * s, f"Red {light['red']:.0f}s | Green {light['green']:.0f}s | Cycle {light['red'] + light['green']:.0f}s", 15 * s, TEXT)
    text(BODY, x + 14 * s, top - 52 * s, f"{'Will arrive' if future else 'Arrived'} at second {light['offset']:.0f} of the cycle", 12 * s, MUTED)
    cycle_bar(x + 14 * s, top - 76 * s, w - 28 * s, 10 * s, light["red"], light["green"], light["offset"], s)
    waited = round(light["wait"]) > 0
    explain = (f"Yellow = red left when it {'gets' if future else 'got'} there" if waited
               else f"{'Lands' if future else 'Landed'} on green: drives straight through")
    text(BODY, x + 14 * s, y + 38 * s, explain, 12 * s, WAITING if waited else GREEN)
    rounded(x + 14 * s, y + 15 * s, 9 * s, 9 * s, 4.5 * s, WAITING if waited else GREEN)
    verb = "Will wait" if future else "Wait"
    text(MEDIUM, x + 30 * s, y + 14 * s, f"{verb}: {light['wait']:.0f}s" if waited else "Green: no wait", 15 * s, TEXT)
    return h


def chip(x, y, label, on, s):
    """Option chip, off-white when selected. Returns its width."""
    w = width(MEDIUM, label, 13 * s) + 22 * s
    rounded(x, y, w, 28 * s, 9 * s, TEXT if on else TRACK)
    text(MEDIUM, x + 11 * s, y + 9 * s, label, 13 * s, INK if on else MUTED)
    return w


def draw_hint(region, s, hint="Space  pause      Scroll  zoom      Middle-drag  orbit      Esc  back"):
    """Controls hint, bottom centre."""
    hw = width(BODY, hint, 12 * s) + 32 * s
    rounded(region.width / 2 - hw / 2, 16 * s, hw, 30 * s, 15 * s, BG)
    text(BODY, region.width / 2 - hw / 2 + 16 * s, 26 * s, hint, 12 * s, MUTED)


class LiveView(bpy.types.Operator):
    """Runs alongside the viewport: Esc closes Blender (back to the menu), `tick(dt)` every 1/30 s and
    `on_key(event)` for a view's own keys and clicks; everything else (orbit, zoom, Space play) passes through."""
    bl_idname = "traffic.live_view"
    bl_label = "Traffic live view"
    tick = on_key = None

    def invoke(self, context, event):
        wm = context.window_manager
        self.timer = wm.event_timer_add(1 / 30, window=context.window)
        self.last = time.perf_counter()
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC" and event.value == "PRESS":
            os._exit(0)  # nothing to save: skip Blender's "save changes?" prompt
        if event.type == "TIMER" and LiveView.tick:
            now = time.perf_counter()
            LiveView.tick(now - self.last)
            self.last = now
            for area in context.window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
        elif event.value == "PRESS" and LiveView.on_key and LiveView.on_key(event):
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}


def start_live(frames, draw, location, distance, tilt, turn, lens=30, tick=None, on_key=None):
    """Hide the render camera, attach the overlay, go full-screen at a starting angle. A baked clip (tick=None)
    loops and plays; a live view is driven by `tick` instead."""
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, frames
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
    LiveView.tick, LiveView.on_key = tick, on_key
    bpy.utils.register_class(LiveView)

    def setup_view():
        """Full-screen 3D viewport, rendered shading, clean overlays, the starting angle, then play."""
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
        view.view_location = location
        view.view_distance = distance
        view.view_rotation = Euler((math.radians(tilt), 0, math.radians(turn))).to_quaternion()
        space.lens = lens
        space.clip_start = 0.5  # the default 1 cm near clip can't resolve the 1 cm road-over-ground gap at 100+ m (z-fighting)
        with bpy.context.temp_override(window=window, area=area, region=region):
            bpy.ops.traffic.live_view("INVOKE_DEFAULT")
            if tick is None:
                bpy.ops.screen.animation_play()
        return None  # run once

    bpy.app.timers.register(setup_view, first_interval=0.5)


def pixel_size(value: str):
    # The integrated GPU can't fill a full-res EEVEE viewport at 30 fps: half-res while playing, sharp when paused.
    def handler(scene, *_):
        scene.render.preview_pixel_size = value
    return handler
