"""Export the intersection simulation frame by frame for the Blender scene (blender_scene.py).

Same simulation as intersection.py: real ETH signal states, cars at detector-counted rates. Every car
also carries the cycle it landed in, and the clip carries the Zurich data facts for the Stoplight Lab cards.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from intersection import (APPROACHES, BOTTOM, CX, CY, LANE, LIGHT_NAMES, MAP_W, ROAD, ROAD_NAMES, STOP, TOP,
                          WINDOW_SECONDS, arrival_rates, cycle_at, load_window, point_at, spawn, step)
from main import OUTPUTS, expected_mean_signal_wait, extract_pairs
from trips import load_pairs, zurich_stats

SIGNALS = ("sg1", "sg2", "sg4", "sg5", "sg6")
MAX_STEP = 0.1  # simulated seconds per physics step


def simulate(columns: dict, rates: dict, rng: np.random.Generator, warmup: float, frames: int, sim_per_frame: float) -> dict:
    cars = {a: [] for a in APPROACHES}
    waits = {a: [] for a in APPROACHES}
    t = 0.0
    while t < warmup:  # start the video with traffic already on the roads
        spawn(cars, rates, rng, MAX_STEP)
        step(cars, columns, t, MAX_STEP, waits)
        t += MAX_STEP

    tracks: dict[int, dict] = {}  # id(car) -> {"car": car, "keys": [...]}; holding the car keeps its id unique
    signals = {name: [] for name in SIGNALS}
    sg1_cycle = []
    substeps = int(np.ceil(sim_per_frame / MAX_STEP))
    for frame in range(frames):
        second = int(t) % WINDOW_SECONDS
        now = cycle_at(columns["sg1"], t % WINDOW_SECONDS)
        sg1_cycle.append([now["red"], now["green"], round(now["offset"], 2)] if now else None)
        for name in SIGNALS:
            state = int(columns[name][second])
            if not signals[name] or signals[name][-1][1] != state:
                signals[name].append([frame, state])
        for approach, queue in cars.items():
            for car in queue:
                x, y, dx, dy = point_at(car["path"], car["s"])
                track = tracks.setdefault(id(car), {"car": car, "approach": approach, "keys": [], "cross": None, "wait": None, "arrive": None, "cycle": None})
                track["keys"].append([frame, round(x, 3), round(y, 3), dx, dy, int(car["stopped"])])
                if track["cross"] is None and car["s"] >= STOP[approach]:
                    track["cross"], track["wait"] = frame, round(car["waited"], 2)
        for _ in range(substeps):
            dt = sim_per_frame / substeps
            spawn(cars, rates, rng, dt)
            step(cars, columns, t, dt, waits)
            t += dt
        for track in tracks.values():  # cars that reached their light this frame: the cycle they landed in
            if track["arrive"] is None and track["car"]["cycle"]:
                track["arrive"], track["cycle"] = frame + 1, track["car"]["cycle"]
    # One change past the last frame, so the live view can count down to it near the end of the loop.
    second = int(t) % WINDOW_SECONDS
    for name in SIGNALS:
        ahead = columns[name][second:]
        changed = np.flatnonzero(ahead != ahead[0])
        if len(changed):
            signals[name].append([frames + int(round((second + changed[0] - t) / sim_per_frame)), int(ahead[changed[0]])])
    return {"signals": signals, "sg1_cycle": sg1_cycle,
            "cars": [{k: track[k] for k in ("approach", "cross", "wait", "arrive", "cycle", "keys")} for track in tracks.values()]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the intersection simulation for Blender")
    parser.add_argument("--date", type=date.fromisoformat, default=date(2019, 1, 8))
    parser.add_argument("--start", default="07:00", help="start of the replayed morning, HH:MM")
    parser.add_argument("--seconds", type=float, default=150, help="animation length (loops in the live view)")
    parser.add_argument("--speed", type=float, default=2, help="simulated seconds per animation second")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup", type=float, default=120, help="simulated seconds before the video starts")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=str(OUTPUTS / "blender" / "animation.json"))
    args = parser.parse_args()
    if not 0 < args.warmup + args.seconds * args.speed < WINDOW_SECONDS:
        parser.error("warmup + seconds * speed must fit in the 3-hour window.")

    print("Loading signal log...")
    columns = load_window(args.date, args.start)
    t0 = datetime.combine(args.date, datetime.strptime(args.start, "%H:%M").time())
    frames = int(args.seconds * args.fps)
    data = simulate(columns, arrival_rates(columns), np.random.default_rng(args.seed), args.warmup, frames, args.speed / args.fps)
    data |= {"fps": args.fps, "frames": frames, "speed": args.speed, "seed": args.seed,"clock_start": (t0 + timedelta(seconds=args.warmup)).isoformat(),
             "model_wait_sg1": expected_mean_signal_wait(np.asarray(extract_pairs([(t0 + timedelta(seconds=i), int(v)) for i, v in enumerate(columns["sg1"])]))),
             "light_names": LIGHT_NAMES, "road_names": ROAD_NAMES, "zurich": zurich_stats(*load_pairs()),
             "layout": {"cx": CX, "cy": CY, "lane": LANE, "road": ROAD, "map_w": MAP_W, "top": TOP, "bottom": BOTTOM}}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data), encoding="utf-8")
    print(f"{len(data['cars'])} cars, {frames} frames -> {out}")


if __name__ == "__main__":
    main()
