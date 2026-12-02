"""One command for the live 3D views: simulate, build the Blender scene if needed, open it.

  python live_3d.py            # STOPLIGHT LAB: the Zurich intersection replay (needs the raw CSVs once)
  python live_3d.py race       # ROUTE RACE: main.py's two routes, live trip time and ETA
  python live_3d.py whatif     # WHAT-IF MODE: change lights / red length / route and rerun
  python live_3d.py lab --rebuild  # re-run the simulation and rebuild the scene

demo.py opens these from its menu. Esc in Blender closes the view.
"""
import argparse
import shutil
import subprocess
import sys
from glob import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "blender"
# view -> (export script and its data file, or None; scene builder; .blend; live overlay)
LAB = (("export_3d.py", "animation.json"), "blender_scene.py", "intersection_3d.blend", "blender_live.py")
ROUTES = (None, "blender_routes.py", "routes_3d.blend", "blender_routes_live.py")
VIEWS = {"lab": LAB, "race": ROUTES, "whatif": ROUTES}


def find_blender() -> str:
    found = shutil.which("blender") or (sorted(glob("C:/Program Files/Blender Foundation/Blender */blender.exe")) or [None])[-1]
    if not found:
        raise RuntimeError("Blender not found. Install it (winget install BlenderFoundation.Blender) or put blender on PATH.")
    return found


def launch(view: str, rebuild: bool = False) -> subprocess.Popen:
    """Build what's missing or stale, then open the live view. Returns the Blender process."""
    export, builder, blend_name, live = VIEWS[view]
    blender, blend = find_blender(), OUT / blend_name
    sources = [ROOT / builder, ROOT / "data" / "route_segments.csv"]
    if export:
        data = OUT / export[1]
        if rebuild or not data.exists():
            subprocess.run([sys.executable, str(ROOT / export[0])], check=True)
        sources = [data]
    if rebuild or not blend.exists() or blend.stat().st_mtime < max(p.stat().st_mtime for p in sources):
        print("Building the 3D scene...")
        subprocess.run([blender, "--background", "--python", str(ROOT / builder)], check=True, stdout=subprocess.DEVNULL)
    return subprocess.Popen([blender, str(blend), "--python", str(ROOT / live), "--", "--mode", view])


def main() -> None:
    parser = argparse.ArgumentParser(description="Open a live 3D view in Blender")
    parser.add_argument("view", nargs="?", default="lab", choices=VIEWS)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    try:
        launch(args.view, args.rebuild)
    except RuntimeError as error:
        sys.exit(str(error))
    print("Blender is opening the live view.")


if __name__ == "__main__":
    main()
