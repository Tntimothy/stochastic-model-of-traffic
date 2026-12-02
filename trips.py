"""Trip-level helpers shared by the 2D and 3D views, built on main.py's model functions.

Pure numpy (no pygame, no matplotlib) so Blender can import it too.
"""
from __future__ import annotations

import csv
from datetime import date, timedelta

import numpy as np

from main import (COVERAGE_FILE, DEPARTURE, PAIRS_FILE, PEAK_END, PEAK_START, RUNS, SEED, SIGNAL, TABLES, calculate_signal_wait,
                  expected_mean_signal_wait, intersection_waits, load_phase_data, road_time_seconds, sample_phase_pairs, simulate_route,
                  summarize_route)

LIGHT_CHOICES = (0, 2, 4, 6, 8)
RED_CHOICES = (0.75, 1.0, 1.25, 1.5)
SHOWN_CHOICES = (1, 2, 3)
HOLD = 3.0  # real seconds to show the finished trips before the next ones start


def load_pairs() -> tuple[np.ndarray, list[dict]]:
    """main.py's sg1 pairs and coverage. Reads the copy main.py saves on every raw run (data/sg1_phase_pairs.csv)
    instead of re-parsing the 515 MB raw logs (~35 s) for the same numbers; falls back to load_phase_data."""
    if not (PAIRS_FILE.exists() and COVERAGE_FILE.exists()):
        return load_phase_data()[:2]
    with COVERAGE_FILE.open(newline="", encoding="utf-8") as file:
        coverage = list(csv.DictReader(file))
    return np.loadtxt(PAIRS_FILE, delimiter=",", skiprows=1, ndmin=2), coverage


def light_positions(segments: list[dict], signal_count: int | None = None) -> list[float]:
    """Km of every light. The model only uses the count, so lights are spread evenly within each segment,
    or evenly over the whole route when signal_count overrides it."""
    if signal_count is not None:
        total = sum(s["distance_km"] for s in segments)
        return [round(total * (i + 1) / signal_count, 9) for i in range(signal_count)]
    xs, start = [], 0.0
    for s in segments:
        n = s["signals_after_segment"]
        xs += [round(start + s["distance_km"] * (i + 1) / n, 9) for i in range(n)]
        start += s["distance_km"]
    return xs


def plan_run(segments: list[dict], rng: np.random.Generator, pairs: np.ndarray, red_factor: float = 1.0, signal_count: int | None = None) -> dict:
    """Lay one run out in time as legs (t0, t1, x0, x1); a leg with x0 == x1 is a wait at a red light.
    Each light keeps the cycle it drew (sample_phase_pairs) and the wait it gave (calculate_signal_wait)."""
    at = light_positions(segments, signal_count)
    t = x = start = 0.0
    legs, lights = [], []
    for s in segments:
        end = round(start + s["distance_km"], 9)
        for mark in sorted({p for p in at if x < p <= end} | {end}):
            dt = road_time_seconds(mark - x, s["average_speed_kmh"])
            legs.append((t, t + dt, x, mark))
            t, x = t + dt, mark
            if mark in at:
                red, green = (float(v[0]) for v in sample_phase_pairs(1, rng, pairs, red_factor))
                offset = float(rng.random()) * (red + green)
                wait = float(calculate_signal_wait(red, offset))
                lights.append({"x": x, "red": red, "green": green, "cycle": red + green, "offset": offset, "arrive": t, "wait": wait})
                if wait > 0:
                    legs.append((t, t + wait, x, x))
                    t += wait
        start = end
    return {"legs": legs, "lights": lights, "total": t, "distance": x}


def car_state(run: dict, t: float) -> tuple[float, bool, float]:
    """Position in km, whether the car is stopped at a red light, and signal delay so far in seconds."""
    delay = sum(min(max(t - t0, 0.0), t1 - t0) for t0, t1, x0, x1 in run["legs"] if x0 == x1)
    for t0, t1, x0, x1 in run["legs"]:
        if t < t1:
            return x0 + (x1 - x0) * max(t - t0, 0.0) / (t1 - t0), x0 == x1 and t >= t0, delay
    return run["distance"], False, delay


def is_red(light: dict, t: float) -> bool:
    return (light["offset"] + t - light["arrive"]) % light["cycle"] < light["red"]


def last_light(run: dict, t: float) -> dict | None:
    """The light the car reached most recently, for the 'cycle it drew' callout."""
    return next((light for light in reversed(run["lights"]) if light["arrive"] <= t), None)


def clock(seconds: float) -> str:
    return f"{DEPARTURE + timedelta(seconds=seconds):%H:%M:%S}"


def mmss(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def model_summary(path=TABLES / "route_summary.csv") -> dict[str, dict]:
    """main.py's 10,000-run result per route, as written to outputs/tables/route_summary.csv."""
    with open(path, newline="", encoding="utf-8") as file:
        return {row["route"]: {k: v if k.endswith("eta") or k == "route" else float(v) for k, v in row.items()} for row in csv.DictReader(file)}


def zurich_stats(pairs: np.ndarray, coverage: list[dict]) -> dict:
    """The facts behind the signal input, for the Zurich data panel and the 'long cycles' visual."""
    red, green = pairs[:, 0], pairs[:, 1]
    cycles = red + green
    first, last = (date.fromisoformat(str(f(r[k] for r in coverage))) for f, k in ((min, "first_date"), (max, "last_date")))
    return {
        "count": len(pairs),
        "where": f"signal {SIGNAL}, {PEAK_START}-{PEAK_END} AM, {first:%b}-{last:%b %Y}",
        "mean_red": float(red.mean()), "mean_green": float(green.mean()), "red_share": float(red.sum() / cycles.sum()),
        "expected_wait": expected_mean_signal_wait(pairs),
        "simulated_wait": float(intersection_waits(150_000, np.random.default_rng(11), pairs).mean()),  # main.py's verification check
        "short": pairs[cycles.argmin()].tolist(), "long": pairs[cycles.argmax()].tolist(),
    }


class Race:
    """Cars driving main.py's routes: `lanes` planned runs per route, a new set when they've all arrived,
    and every finished trip kept for the running average and P90."""

    def __init__(self, routes: dict, pairs: np.ndarray, rng: np.random.Generator, lanes: int = 1, red_factor: float = 1.0, signal_count: int | None = None):
        self.routes, self.pairs, self.rng, self.lanes = routes, pairs, rng, lanes
        self.red_factor, self.signal_count = red_factor, signal_count
        self.done = {name: [] for name in routes}
        self.new_runs()

    def new_runs(self) -> None:
        self.runs = {name: [plan_run(segs, self.rng, self.pairs, self.red_factor, self.signal_count) for _ in range(self.lanes)]
                     for name, segs in self.routes.items()}
        self.t, self.held, self.counted = 0.0, 0.0, set()

    def end(self) -> float:
        return max(run["total"] for runs in self.runs.values() for run in runs)

    def advance(self, real_dt: float, speed: float) -> None:
        if self.t < self.end():
            self.t = min(self.t + real_dt * speed, self.end())
        else:
            self.held += real_dt
            if self.held >= HOLD:
                self.new_runs()
                return
        for name, runs in self.runs.items():
            for i, run in enumerate(runs):
                if self.t >= run["total"] and (name, i) not in self.counted:
                    self.counted.add((name, i))
                    self.done[name].append(run["total"])

    def fast_forward(self, n: int = 100) -> None:
        """Add n more trips per route straight from main.py's simulate_route."""
        for name, segs in self.routes.items():
            self.done[name] += simulate_route(segs, n, self.rng, self.pairs, self.red_factor, self.signal_count)["total"].tolist()

    def stats(self, name: str) -> tuple[int, float, float]:
        """(trips so far, average, P90) in seconds."""
        done = self.done[name]
        return (len(done), float(np.mean(done)), float(np.percentile(done, 90))) if done else (0, 0.0, 0.0)


class WhatIf:
    """WHAT-IF settings for one route; each rerun is main.py's own 10,000-trip simulation with the same seed, so only the setting changes."""

    def __init__(self, routes: dict, pairs: np.ndarray):
        self.routes, self.pairs = routes, pairs
        self.route = next(iter(routes))
        self.lights, self.red, self.shown = self.default_lights(), 1.0, 3
        self.history: list[dict] = []
        self.rerun()

    def default_lights(self) -> int:
        return sum(s["signals_after_segment"] for s in self.routes[self.route])

    def light_choices(self) -> list[int]:
        return sorted({*LIGHT_CHOICES, self.default_lights()})  # Highway's 1 light stays reachable

    def settings(self) -> tuple:
        return self.route, self.lights, self.red, self.shown

    def choose(self, setting: str, value) -> None:
        setattr(self, setting, value)
        if setting == "route":
            self.lights = self.default_lights()

    def cycle(self, setting: str) -> None:
        options = {"lights": self.light_choices(), "red": RED_CHOICES, "route": list(self.routes), "shown": SHOWN_CHOICES}[setting]
        self.choose(setting, options[(options.index(getattr(self, setting)) + 1) % len(options)])

    def pending(self) -> bool:
        return self.settings() != self.history[-1]["settings"]

    def rerun(self) -> None:
        index = list(self.routes).index(self.route)
        result = simulate_route(self.routes[self.route], RUNS, np.random.default_rng(SEED + index), self.pairs, self.red, self.lights)
        self.history.append({"settings": self.settings(), **summarize_route(self.route, result)})
