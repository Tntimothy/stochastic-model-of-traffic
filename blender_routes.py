"""Build the 3D scene for ROUTE RACE and WHAT-IF MODE: main.py's two roads, side by side.

Runs inside Blender:  blender --background --python blender_routes.py
Saves outputs/blender/routes_3d.blend with the static scene (roads, trees, a car and a lamp to copy).
The live view (blender_routes_live.py) adds the cars and the light gantries with build_live, and moves them.
Roads are drawn KM metres per km so both fit on screen; times are unscaled.
"""
import random
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't put the script's folder on the path
from blender_scene import OUT, cuboids, make_car_template, material, setup_camera_and_world  # noqa: E402
from main import ROUTES_FILE, read_routes  # noqa: E402

KM = 20.0  # metres of road per km of route
LANE = 5.0  # lane width, m
LANES = 3  # lanes per road: Route Race uses the middle one, What-If up to all three
ROUTE_GAP = 22.0  # grass between the two roads, m
STOP = 1.5  # stop line sits this far before the light, m
CAR_SCALE = 1.3  # cars drawn larger than life so they read at this distance
CAR_HALF = 2.2 * CAR_SCALE  # half the car template's length, m
RUN_COLORS = [(0.8, 0.8, 0.78), (0.6, 0.04, 0.03), (0.05, 0.22, 0.75)]  # bright: dark paint vanishes on asphalt
RED_GLOW, GREEN_GLOW = (1.0, 0.05, 0.02), (0.1, 1.0, 0.25)


def lane_y(route: int, lane: int) -> float:
    """Centre of a lane. Route 0 (Local streets) is the far road, lane 0 its far lane."""
    return (1 - route) * (LANES * LANE + ROUTE_GAP) + (LANES - 1 - lane) * LANE - (LANES - 1) * LANE / 2


def lanes_for(runs: int) -> list[int]:
    return [1] if runs == 1 else list(range(runs))


def car_x(km: float) -> float:
    """Car centre for a front bumper at `km`: it stops just behind the light's stop line."""
    return km * KM - STOP - CAR_HALF


def road_edges(route: int) -> tuple[float, float]:
    return lane_y(route, LANES - 1) - LANE / 2, lane_y(route, 0) + LANE / 2


def build_roads(col, kms: list[float]) -> None:
    asphalt = material("Asphalt", (0.045, 0.045, 0.05), rough=0.85)
    paint = material("Road paint", (0.85, 0.85, 0.82), rough=0.5)
    concrete = material("Sidewalk", (0.42, 0.41, 0.39), rough=0.9)
    grass = material("Ground", (0.09, 0.12, 0.07), rough=1.0)
    cuboids("Ground", [(-200, -300, -0.05, max(kms) * KM + 200, 300, -0.01)], grass, col)
    roads, walks, marks = [], [], []
    for i, km in enumerate(kms):
        end = km * KM
        lo, hi = road_edges(i)
        roads.append((-20, lo, -0.01, end + 20, hi, 0.0))
        walks += [(-20, lo - 3, 0, end + 20, lo, 0.15), (-20, hi, 0, end + 20, hi + 3, 0.15)]
        for lane in range(1, LANES):  # dashed lane dividers
            y = hi - lane * LANE
            marks += [(x, y - 0.08, 0, x + 3, y + 0.08, 0.012) for x in range(-18, int(end) + 18, 9)]
        marks += [(-0.6, lo, 0, 0, hi, 0.012), (end - 0.6, lo, 0, end, hi, 0.012)]  # start and finish lines
    cuboids("Roads", roads, asphalt, col)
    cuboids("Sidewalks", walks, concrete, col)
    cuboids("Markings", marks, paint, col)

    # Street trees beside both roads.
    leaves, bark = material("Leaves", (0.06, 0.16, 0.05), rough=0.9), material("Bark", (0.12, 0.08, 0.05))
    rng, spots = random.Random(5), []
    for i, km in enumerate(kms):
        lo, hi = road_edges(i)
        for y in (lo - 5.5, hi + 5.5):
            spots += [(x + rng.uniform(-2, 2), y) for x in range(-10, int(km * KM) + 12, 14)]
    cuboids("Trunks", [(x - 0.15, y - 0.15, 0, x + 0.15, y + 0.15, 3.2) for x, y in spots], bark, col)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.9)
    canopy = bpy.context.active_object
    canopy.data.materials.append(leaves)
    canopy.location = (*spots[0], 4.2)
    for x, y in spots[1:]:
        obj = bpy.data.objects.new("Canopy", canopy.data)
        obj.location = (x, y, 4.2)
        col.objects.link(obj)


def make_lamp_template(col):
    """A signal lamp whose glow is its object colour: RGB the light's colour, alpha on/off. One material for every lamp."""
    mat = bpy.data.materials.new("Lamp")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.05, 0.05, 0.05, 1)
    bsdf.inputs["Roughness"].default_value = 0.2
    info, strength = nodes.new("ShaderNodeObjectInfo"), nodes.new("ShaderNodeMath")
    strength.operation, strength.inputs[1].default_value = "MULTIPLY", 25.0
    links.new(info.outputs["Color"], bsdf.inputs["Emission Color"])
    links.new(info.outputs["Alpha"], strength.inputs[0])
    links.new(strength.outputs[0], bsdf.inputs["Emission Strength"])
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.45, segments=16, ring_count=8)
    lamp = bpy.context.active_object
    lamp.name = "Lamp template"
    lamp.data.materials.append(mat)
    lamp.hide_render = lamp.hide_viewport = True
    return lamp


def build_live(route_lanes: dict[int, tuple[list[float], int]]) -> dict:
    """Cars and light gantries for the current runs, in a fresh 'Live' collection.
    route_lanes: route index -> (km of each light, runs shown). Returns {route: {"cars": [...], "lamps": [[(red, green) per light] per run]}}."""
    old = bpy.data.collections.get("Live")
    if old:
        for obj in list(old.objects):
            bpy.data.objects.remove(obj)
        bpy.data.collections.remove(old)
    col = bpy.data.collections.new("Live")
    bpy.context.scene.collection.children.link(col)
    car_template, lamp_template = bpy.data.objects["Car template"], bpy.data.objects["Lamp template"]
    dark = bpy.data.materials.get("Signal housing") or material("Signal housing", (0.02, 0.02, 0.02), rough=0.4)
    paint = bpy.data.materials["Road paint"]
    out = {}
    for route, (lights, runs) in route_lanes.items():
        lo, hi = road_edges(route)
        lanes = lanes_for(runs)
        entry = out[route] = {"cars": [], "lamps": [[] for _ in lanes]}
        for k, km in enumerate(lights):
            x = km * KM
            cuboids("Gantry", [(x - 0.15, lo - 1.2, 0, x + 0.15, lo - 0.9, 6.2), (x - 0.15, hi + 0.9, 0, x + 0.15, hi + 1.2, 6.2),
                               (x - 0.15, lo - 1.2, 5.9, x + 0.15, hi + 1.2, 6.2)], dark, col)
            cuboids("Stop line", [(x - STOP - 0.4, lo, 0, x - STOP, hi, 0.012)], paint, col)
            for r, lane in enumerate(lanes):
                y = lane_y(route, lane)
                cuboids("Head", [(x - 0.2, y - 0.6, 3.6, x + 0.4, y + 0.6, 5.9)], dark, col)
                pair = []
                for z, glow in ((5.25, RED_GLOW), (4.25, GREEN_GLOW)):
                    lamp = bpy.data.objects.new("Lamp", lamp_template.data)
                    lamp.location, lamp.color = (x - 0.2, y, z), (*glow, 0.0)
                    col.objects.link(lamp)
                    pair.append(lamp)
                entry["lamps"][r].append(tuple(pair))
        for r, lane in enumerate(lanes):
            car = car_template.copy()  # shares the mesh
            car.hide_render = car.hide_viewport = False
            car.scale = (CAR_SCALE,) * 3
            car.color = (*RUN_COLORS[r], 0.0)
            car.location = (car_x(0), lane_y(route, lane), 0)
            col.objects.link(car)
            entry["cars"].append(car)
    return out


def main() -> None:
    kms = [sum(s["distance_km"] for s in segs) for segs in read_routes(ROUTES_FILE).values()]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection
    build_roads(col, kms)
    make_car_template(col)
    make_lamp_template(col)
    setup_camera_and_world(1, 1280, 720)  # sun, sky and engine; the live view hides its camera
    OUT.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "routes_3d.blend"))


if __name__ == "__main__":
    main()
