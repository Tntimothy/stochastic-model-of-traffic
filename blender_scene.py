"""Build and optionally render a 3D Blender scene of the Zurich intersection.

Runs inside Blender, on the frames written by export_3d.py:
  blender --background --python blender_scene.py -- [--render] [--still FRAME]

Saves outputs/blender/intersection_3d.blend; --render also writes outputs/blender/intersection_3d.mp4.
"""
import argparse
import json
import math
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import bpy
import numpy as np

OUT = Path(__file__).resolve().parent / "outputs" / "blender"
HALF_ROAD, CROSSWALK, K_LONG = 4.5, 4.0, 0.4  # metres; K_LONG scales the 2D map's metres along the roads
SIDEWALK = 5.0
STOP_LINE = HALF_ROAD + CROSSWALK
CAR_COLORS = [(0.7, 0.7, 0.68), (0.25, 0.26, 0.28), (0.01, 0.01, 0.012), (0.05, 0.05, 0.055),  # linear RGB
              (0.4, 0.01, 0.01), (0.02, 0.05, 0.22), (0.02, 0.07, 0.04), (0.5, 0.2, 0.02)]
FACADES = [(0.5, 0.38, 0.26), (0.36, 0.34, 0.32), (0.6, 0.55, 0.45), (0.38, 0.2, 0.14), (0.22, 0.24, 0.28), (0.55, 0.45, 0.3)]


def args_after_dashes() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="blender_scene.py")
    parser.add_argument("--data", default=str(OUT / "animation.json"))
    parser.add_argument("--render", action="store_true", help="render every frame and encode the MP4")
    parser.add_argument("--still", type=int, help="render just this frame to outputs/blender/still.png")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def material(name, color, rough=0.6, metallic=0.0, emission=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    if emission:
        bsdf.inputs[emission_input(bsdf)].default_value = (*emission, 1)
        bsdf.inputs["Emission Strength"].default_value = 0.0
    return mat


def emission_input(bsdf) -> str:
    return "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"  # renamed in Blender 4.0


def cuboids(name, boxes, mat, collection):
    """One mesh object made of axis-aligned boxes (x0, y0, z0, x1, y1, z1)."""
    verts, faces = [], []
    for x0, y0, z0, x1, y1, z1 in boxes:
        i = len(verts)
        verts += [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        faces += [(i, i + 3, i + 2, i + 1), (i + 4, i + 5, i + 6, i + 7), (i, i + 1, i + 5, i + 4),
                  (i + 1, i + 2, i + 6, i + 5), (i + 2, i + 3, i + 7, i + 6), (i + 3, i, i + 4, i + 7)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def make_mapper(layout):
    """2D map pixels (1 px = 1 m, y down) -> Blender metres. Lanes shrink to 3.5-4.5 m; roads keep 40% of their length."""
    lane, road = layout["lane"], layout["road"]

    def axis(u):
        a = abs(u)
        m = np.interp(a, [0, lane, road], [0, HALF_ROAD / 2, STOP_LINE]) if a <= road else STOP_LINE + (a - road) * K_LONG
        return math.copysign(float(m), u)

    return lambda x, y: (axis(x - layout["cx"]), -axis(y - layout["cy"]))


def build_static(col, ew, ns):
    rng = random.Random(4)
    asphalt = material("Asphalt", (0.045, 0.045, 0.05), rough=0.85)
    paint = material("Road paint", (0.85, 0.85, 0.82), rough=0.5)
    concrete = material("Sidewalk", (0.42, 0.41, 0.39), rough=0.9)
    grass = material("Ground", (0.09, 0.12, 0.07), rough=1.0)

    cuboids("Ground", [(-600, -600, -0.05, 600, 600, -0.01)], grass, col)
    cuboids("Roads", [(-ew, -HALF_ROAD, -0.01, ew, HALF_ROAD, 0.0), (-HALF_ROAD, -ns, -0.01, HALF_ROAD, ns, 0.0)], asphalt, col)

    walks, marks = [], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            walks += [(sx * HALF_ROAD, sy * HALF_ROAD, 0, sx * ew, sy * (HALF_ROAD + SIDEWALK), 0.15),
                      (sx * HALF_ROAD, sy * HALF_ROAD, 0, sx * (HALF_ROAD + SIDEWALK), sy * ns, 0.15)]
    cuboids("Sidewalks", [(min(a, d), min(b, e), c, max(a, d), max(b, e), f) for a, b, c, d, e, f in walks], concrete, col)

    for s in (-1, 1):
        for start in np.arange(STOP_LINE + 2, ew, 9):  # dashed centre lines
            marks.append((s * start, -0.08, 0.0, s * (start + 3), 0.08, 0.012))
        for start in np.arange(STOP_LINE + 2, ns, 9):
            marks.append((-0.08, s * start, 0.0, 0.08, s * (start + 3), 0.012))
        for k in np.arange(-HALF_ROAD + 0.25, HALF_ROAD - 0.25, 1.0):  # zebra crossings on all four arms
            marks.append((s * (HALF_ROAD + 0.5), k, 0.0, s * (STOP_LINE - 0.5), k + 0.5, 0.012))
            marks.append((k, s * (HALF_ROAD + 0.5), 0.0, k + 0.5, s * (STOP_LINE - 0.5), 0.012))
    marks += [(-STOP_LINE - 0.4, -HALF_ROAD, 0, -STOP_LINE, 0, 0.012), (STOP_LINE, 0, 0, STOP_LINE + 0.4, HALF_ROAD, 0.012),  # stop lines
              (-HALF_ROAD, STOP_LINE, 0, 0, STOP_LINE + 0.4, 0.012), (0, -STOP_LINE - 0.4, 0, HALF_ROAD, -STOP_LINE, 0.012)]
    cuboids("Markings", [(min(a, d), min(b, e), c, max(a, d), max(b, e), f) for a, b, c, d, e, f in marks], paint, col)

    # City blocks: rows of buildings along both roads in each quadrant.
    front = HALF_ROAD + SIDEWALK + 1
    facades = [material(f"Facade {i}", c, rough=0.8) for i, c in enumerate(FACADES)]
    for qx in (-1, 1):
        for qy in (-1, 1):
            for along_x, limit in ((True, ew - 10), (False, ns - 10)):
                pos = front if along_x else front + 24
                if (qx, qy) == (1, -1):
                    pos = max(pos, 60)  # keep the camera's corner open (a small park) so it can see the junction
                while pos < limit:
                    width, depth = rng.uniform(10, 22), rng.uniform(12, 20)
                    height = min(rng.uniform(7, 12) + 0.15 * pos, 34)  # low near the junction so the camera sees in
                    x0, x1 = (pos, pos + width) if along_x else (front, front + depth)
                    y0, y1 = (front, front + depth) if along_x else (pos, pos + width)
                    box = (qx * x0, qy * y0, 0, qx * x1, qy * y1, height)
                    cuboids("Building", [(min(box[0], box[3]), min(box[1], box[4]), 0, max(box[0], box[3]), max(box[1], box[4]), height)],
                            rng.choice(facades), col)
                    pos += width + rng.uniform(1, 4)

    # Street trees along the sidewalks, away from the junction.
    bark, leaves = material("Bark", (0.12, 0.08, 0.05)), material("Leaves", (0.06, 0.16, 0.05), rough=0.9)
    trunks = []
    canopy_mesh = None
    for s in (-1, 1):
        for side in (-1, 1):
            for d in np.arange(22, min(ew, 120), 16):
                trunks.append((s * d, side * (HALF_ROAD + SIDEWALK - 1.2)))
            for d in np.arange(22, min(ns, 100), 16):
                trunks.append((side * (HALF_ROAD + SIDEWALK - 1.2), s * d))
    cuboids("Trunks", [(x - 0.15, y - 0.15, 0.15, x + 0.15, y + 0.15, 3.2) for x, y in trunks], bark, col)
    for x, y in trunks:
        if canopy_mesh is None:
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.9, location=(x, y, 4.2))
            canopy = bpy.context.active_object
            canopy.data.materials.append(leaves)
            canopy_mesh = canopy.data
        else:
            obj = bpy.data.objects.new("Canopy", canopy_mesh)
            obj.location = (x, y, 4.2)
            col.objects.link(obj)


def build_lights(col, signals, frames):
    """Pole + housing per approach; red/green lamps follow the real signal log."""
    dark = material("Signal housing", (0.02, 0.02, 0.02), rough=0.4)
    amber_off = material("Amber off", (0.08, 0.05, 0.0), rough=0.3)
    # signal -> pole position and the direction its lamps face (towards approaching cars)
    heads = {"sg1": ((-STOP_LINE - 0.6, -HALF_ROAD - 0.8), (-1, 0)), "sg4": ((STOP_LINE + 0.6, HALF_ROAD + 0.8), (1, 0)),
             "sg5": ((STOP_LINE + 0.6, HALF_ROAD + 1.6), (1, 0)), "sg2": ((-HALF_ROAD - 0.8, STOP_LINE + 0.6), (0, 1)),
             "sg6": ((HALF_ROAD + 0.8, -STOP_LINE - 0.6), (0, -1))}
    for name, ((x, y), (fx, fy)) in heads.items():
        cuboids(f"{name} pole", [(x - 0.1, y - 0.1, 0.15, x + 0.1, y + 0.1, 4.0)], dark, col)
        cuboids(f"{name} housing", [(x - 0.3, y - 0.3, 3.9, x + 0.3, y + 0.3, 5.5)], dark, col)
        lamps = {}
        for color, z, glow in (("red", 5.15, (1.0, 0.05, 0.02)), ("amber", 4.7, None), ("green", 4.25, (0.1, 1.0, 0.25))):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(x + fx * 0.3, y + fy * 0.3, z), segments=16, ring_count=8)
            lamp = bpy.context.active_object
            lamp.name = f"{name} {color}"
            lamp.data.materials.append(material(f"{name} {color}", (0.05, 0.05, 0.05), rough=0.2, emission=glow) if glow else amber_off)
            if glow:
                lamps[color] = lamp.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"]
        for i, (frame, state) in enumerate(signals[name]):
            for color, on in (("green", state == 1), ("red", state == 0)):
                socket = lamps[color]
                if i:  # hold the previous state until the frame before the change
                    socket.default_value = 25.0 if not on else 0.0
                    socket.keyframe_insert("default_value", frame=frame)
                socket.default_value = 25.0 if on else 0.0
                socket.keyframe_insert("default_value", frame=frame + 1)


def make_car_template(col):
    paint = bpy.data.materials.new("Car paint")
    paint.use_nodes = True
    nodes, links = paint.node_tree.nodes, paint.node_tree.links
    bsdf = nodes["Principled BSDF"]
    info = nodes.new("ShaderNodeObjectInfo")
    links.new(info.outputs["Color"], bsdf.inputs["Base Color"])  # each car's colour comes from its object colour
    bsdf.inputs["Roughness"].default_value = 0.35
    glass = material("Car glass", (0.02, 0.03, 0.04), rough=0.05)
    tire = material("Tire", (0.015, 0.015, 0.015), rough=0.9)
    head = material("Headlight", (0.9, 0.9, 0.8), emission=(1, 0.95, 0.8))
    head.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 2.0
    tail = bpy.data.materials.new("Brake light")  # glows brighter while the car is stopped (object colour alpha)
    tail.use_nodes = True
    tn = tail.node_tree.nodes
    tb = tn["Principled BSDF"]
    tb.inputs["Base Color"].default_value = (0.3, 0.0, 0.0, 1)
    tb.inputs[emission_input(tb)].default_value = (1, 0.02, 0.01, 1)
    tinfo, scale = tn.new("ShaderNodeObjectInfo"), tn.new("ShaderNodeMath")
    scale.operation, scale.inputs[1].default_value = "MULTIPLY_ADD", 12.0
    scale.inputs[2].default_value = 0.5
    tail.node_tree.links.new(tinfo.outputs["Alpha"], scale.inputs[0])
    tail.node_tree.links.new(scale.outputs[0], tb.inputs["Emission Strength"])

    parts = [cuboids("body", [(-2.2, -0.88, 0.3, 2.2, 0.88, 0.9)], paint, col),
             cuboids("cabin", [(-1.35, -0.8, 0.9, 0.95, 0.8, 1.42)], glass, col),
             cuboids("roof", [(-1.3, -0.78, 1.42, 0.9, 0.78, 1.48)], paint, col),
             cuboids("headlights", [(2.2, -0.75, 0.62, 2.23, -0.45, 0.76), (2.2, 0.45, 0.62, 2.23, 0.75, 0.76)], head, col),
             cuboids("taillights", [(-2.23, -0.8, 0.62, -2.2, -0.5, 0.76), (-2.23, 0.5, 0.62, -2.2, 0.8, 0.76)], tail, col)]
    for wx in (-1.4, 1.4):
        for wy in (-0.82, 0.82):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.33, depth=0.26, location=(wx, wy, 0.33), rotation=(math.pi / 2, 0, 0), vertices=20)
            wheel = bpy.context.active_object
            wheel.data.materials.append(tire)
            parts.append(wheel)
    bpy.ops.object.select_all(action="DESELECT")
    for part in parts:
        part.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    car = bpy.context.active_object
    car.name = "Car template"
    bevel = car.modifiers.new("Bevel", "BEVEL")
    bevel.width, bevel.segments, bevel.limit_method = 0.06, 2, "ANGLE"
    bpy.ops.object.modifier_apply(modifier=bevel.name)  # bake it once instead of on every car
    car.hide_render = car.hide_viewport = True
    return car


def animate_cars(col, template, cars, to3d):
    rng = random.Random(11)
    for n, track in enumerate(cars):
        keys = track["keys"]
        car = template.copy()  # shares the mesh
        car.name = f"Car {n}"
        col.objects.link(car)
        car.color = (*rng.choice(CAR_COLORS), 0.0)
        pts = [to3d(x, y) for _, x, y, _, _, _ in keys]
        heading = np.unwrap([math.atan2(-dy, dx) for _, _, _, dx, dy, _ in keys])
        if len(heading) > 6:  # ease the 90-degree snaps at corners
            heading = np.convolve(np.pad(heading, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        first, last = keys[0][0] + 1, keys[-1][0] + 1
        # Scale to zero while off the map: animated visibility would rebuild the scene graph on every change.
        car.hide_render = car.hide_viewport = False
        car.scale = (1, 1, 1)
        car.keyframe_insert("scale", frame=first)
        car.keyframe_insert("scale", frame=last)
        car.scale = (0, 0, 0)
        if first > 1:
            car.keyframe_insert("scale", frame=first - 1)
        car.keyframe_insert("scale", frame=last + 1)
        previous_stop = None
        for (frame, *_, stopped), (x, y), angle in zip(keys, pts, heading):
            car.location = (x, y, 0.0)
            car.rotation_euler = (0, 0, float(angle))
            car.keyframe_insert("location", frame=frame + 1)
            car.keyframe_insert("rotation_euler", index=2, frame=frame + 1)
            if stopped != previous_stop:
                if previous_stop is not None:
                    car.keyframe_insert("color", index=3, frame=frame)  # hold the old brake state until now
                car.color[3] = float(stopped)
                car.keyframe_insert("color", index=3, frame=frame + 1)
                previous_stop = stopped


def setup_camera_and_world(frames, width, height):
    scene = bpy.context.scene
    pivot = bpy.data.objects.new("Camera pivot", None)
    scene.collection.objects.link(pivot)
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    cam.data.lens = 28
    cam.location = (30, -42, 36)
    cam.parent = pivot
    track = cam.constraints.new("TRACK_TO")
    track.target = pivot
    scene.camera = cam
    pivot.rotation_euler = (0, 0, 0)
    pivot.keyframe_insert("rotation_euler", index=2, frame=1)
    pivot.rotation_euler = (0, 0, math.radians(28))
    pivot.keyframe_insert("rotation_euler", index=2, frame=frames)

    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy = 3.0
    sun.data.angle = math.radians(1.5)
    sun.rotation_euler = (math.radians(48), 0, math.radians(-35))

    world = bpy.data.worlds.new("Sky")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.5, 0.62, 0.8, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    scene.world = world

    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):  # name differs between Blender versions
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    scene.eevee.taa_render_samples = 16
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.image_settings.file_format = "PNG"


def encode(frames_dir: Path, data: dict, out: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print(f"ffmpeg not found; frames are in {frames_dir}")
        return
    start = datetime.fromisoformat(data["clock_start"])
    s = f"(t*{data['speed']}+{start.hour * 3600 + start.minute * 60 + start.second})"
    part = lambda expr: "%{eif\\:" + expr + "\\:d\\:2}"
    clock = part(f"floor({s}/3600)") + "\\:" + part(f"mod(floor({s}/60)\\,60)") + "\\:" + part(f"mod(floor({s})\\,60)")
    font = Path("C:/Windows/Fonts/segoeuib.ttf")
    font_opt = f"fontfile='{font.as_posix().replace(':', chr(92) + ':')}':" if font.exists() else ""
    caption = f"Zurich intersection, {start:%d %b %Y} - real ETH signal timings, simulated cars, {data['speed']:g}x speed"
    vf = (f"drawtext={font_opt}text='{clock}':x=36:y=30:fontsize=46:fontcolor=white:shadowcolor=black@0.6:shadowx=2:shadowy=2,"
          f"drawtext={font_opt}text='{caption}':x=36:y=h-52:fontsize=22:fontcolor=white:shadowcolor=black@0.6:shadowx=1:shadowy=1")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(data["fps"]), "-start_number", "1",
                    "-i", str(frames_dir / "frame_%04d.png"), "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)],
                   check=True)
    print(f"Video: {out}")


def main() -> None:
    args = args_after_dashes()
    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    layout, frames = data["layout"], data["frames"]
    to3d = make_mapper(layout)
    ew = abs(to3d(layout["map_w"], layout["cy"])[0])
    ns = abs(to3d(layout["cx"], layout["top"])[1])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = data["fps"]
    col = bpy.context.scene.collection
    build_static(col, ew, ns)
    build_lights(col, data["signals"], frames)
    animate_cars(col, make_car_template(col), data["cars"], to3d)
    setup_camera_and_world(frames, args.width, args.height)

    OUT.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "intersection_3d.blend"))
    scene = bpy.context.scene
    if args.still:
        scene.frame_set(args.still)
        scene.render.filepath = str(OUT / "still.png")
        bpy.ops.render.render(write_still=True)
    if args.render:
        frames_dir = OUT / "frames"
        shutil.rmtree(frames_dir, ignore_errors=True)
        scene.render.filepath = str(frames_dir / "frame_")
        bpy.ops.render.render(animation=True)
        encode(frames_dir, data, OUT / "intersection_3d.mp4")


if __name__ == "__main__":
    main()
