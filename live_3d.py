"""One command for the live 3D view: simulate, build the Blender scene if needed, open it.

  python live_3d.py            # reuse the last export/scene when present
  python live_3d.py --rebuild  # re-run the simulation and rebuild the scene
"""
import argparse
import shutil
import subprocess
import sys
from glob import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "blender"


def find_blender() -> str:
    found = shutil.which("blender") or (sorted(glob("C:/Program Files/Blender Foundation/Blender */blender.exe")) or [None])[-1]
    if not found:
        sys.exit("Blender not found. Install it (winget install BlenderFoundation.Blender) or put blender on PATH.")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the live 3D intersection in Blender")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    blender, data, blend = find_blender(), OUT / "animation.json", OUT / "intersection_3d.blend"
    if args.rebuild or not data.exists():
        subprocess.run([sys.executable, str(ROOT / "export_3d.py")], check=True)
    if args.rebuild or not blend.exists() or blend.stat().st_mtime < data.stat().st_mtime:
        print("Building the 3D scene (about a minute)...")
        subprocess.run([blender, "--background", "--python", str(ROOT / "blender_scene.py")], check=True, stdout=subprocess.DEVNULL)
    subprocess.Popen([blender, str(blend), "--python", str(ROOT / "blender_live.py")])
    print("Blender is opening the live view.")


if __name__ == "__main__":
    main()
