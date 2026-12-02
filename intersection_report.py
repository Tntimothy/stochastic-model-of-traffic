"""Intersection results and verification for the paper.

Runs the Stoplight lab simulation (intersection.py) without a window over the whole 3-hour replay
with a fixed seed, watches every step, and writes outputs/tables/intersection_summary.csv and
outputs/tables/intersection_verification.csv. Needs the raw ETH CSVs in data/raw/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date, datetime, timedelta

import numpy as np

import export_3d
from export_3d import MAX_STEP as DT, SIGNALS
from intersection import APPROACHES, CAR_LEN, GAP, STOP, WINDOW_SECONDS, arrival_rates, load_window, spawn, step
from main import (OUTPUTS, RAW, SEED, TABLES, discover_raw_files, expected_mean_signal_wait, extract_pairs, period_from_name,
                  write_csv)


def simulate(columns: dict[str, np.ndarray], seed: int, seconds: float = WINDOW_SECONDS, dt: float = DT) -> dict:
    """The Stoplight lab loop (spawn, then step) with no drawing, plus what the checks need from every step."""
    rates = arrival_rates(columns)
    rng = np.random.default_rng(seed)
    cars = {a: [] for a in APPROACHES}
    waits = {a: [] for a in APPROACHES}
    generated = dict.fromkeys(APPROACHES, 0)
    open_seconds = dict.fromkeys(APPROACHES, 0.0)  # time the entry had room for a new car (spawn's spacing rule)
    stopped_steps: dict[int, int] = {}  # id(car) -> steps it barely moved before its line, counted here from its motion
    red_crossings, min_gap, worst_wait_error = 0, math.inf, 0.0
    for k in range(int(round(seconds / dt))):
        t = k * dt
        before = {a: len(q) for a, q in cars.items()}
        for a, q in cars.items():
            open_seconds[a] += dt if not q or q[-1]["s"] > CAR_LEN + GAP else 0.0
        spawn(cars, rates, rng, dt)
        for a, q in cars.items():
            generated[a] += len(q) - before[a]
        moving = [(a, car, car["s"]) for a, q in cars.items() for car in q]  # step() drops cars that leave the map
        step(cars, columns, t, dt, waits)
        second = int(t) % WINDOW_SECONDS
        for a, car, s0 in moving:
            if s0 >= STOP[a]:
                continue
            if car["s"] - s0 < car["v"] * dt / 2:
                stopped_steps[id(car)] = stopped_steps.get(id(car), 0) + 1
            if car["s"] >= STOP[a]:  # crossed its stop line this step
                red_crossings += not columns[car["signal"]][second]
                worst_wait_error = max(worst_wait_error, abs(car["waited"] - stopped_steps.pop(id(car), 0) * dt))
        for q in cars.values():
            for leader, follower in zip(q, q[1:]):
                min_gap = min(min_gap, leader["s"] - follower["s"])
    return {"rates": rates, "generated": generated, "open_seconds": open_seconds, "waits": waits, "seconds": seconds,
            "red_crossings": red_crossings, "min_gap": min_gap, "worst_wait_error": worst_wait_error}


def summary_rows(run: dict) -> list[dict]:
    return [{"approach": a.title(),
             "signal_groups": " / ".join(sorted({s.upper() for s, _ in spec["moves"]})),
             "detector": spec["detector"] or "none (East rate)",
             "arrival_rate_per_hour": round(run["rates"][a] * 3600, 1),
             "vehicles_generated": run["generated"][a],
             "vehicles_crossed": len(run["waits"][a]),
             "avg_stopped_seconds": round(float(np.mean(run["waits"][a])), 2) if run["waits"][a] else 0.0}
            for a, spec in APPROACHES.items()]


def replay_mismatches(columns: dict[str, np.ndarray], day: date, start: str) -> tuple[int, int]:
    """Re-read the raw log row by row, by column name, and compare each signal state with the replay at that second."""
    t0 = datetime.combine(day, datetime.strptime(start, "%H:%M").time())
    path = next(p for p in discover_raw_files(RAW) if period_from_name(p)[0] <= day <= period_from_name(p)[1])
    checked = wrong = 0
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            row = {k.strip().lower(): v for k, v in row.items()}
            if row["time"][:10] < str(day):
                continue
            offset = (datetime.fromisoformat(row["time"]) - t0).total_seconds()
            if offset >= WINDOW_SECONDS:
                break
            if offset < 0:
                continue
            for name in SIGNALS:
                if row[name]:
                    checked += 1
                    wrong += int(float(row[name])) != columns[name][int(offset)]
    return checked, wrong


def export_matches(columns: dict[str, np.ndarray], day: date, start: str) -> tuple[bool, str]:
    """Rebuild outputs/blender/animation.json with the settings it was exported with and compare it with the file Blender plays."""
    path = OUTPUTS / "blender" / "animation.json"
    if not path.exists():
        return False, f"{path.relative_to(OUTPUTS.parent).as_posix()} not found; run python export_3d.py first."
    saved = json.loads(path.read_text(encoding="utf-8"))
    t0 = datetime.combine(day, datetime.strptime(start, "%H:%M").time())
    warmup = (datetime.fromisoformat(saved["clock_start"]) - t0).total_seconds()
    seed = saved.get("seed", 7)  # clips exported before the seed was saved used export_3d.py's default, 7
    fresh = export_3d.simulate(columns, arrival_rates(columns), np.random.default_rng(seed), warmup, saved["frames"], saved["speed"] / saved["fps"])
    fresh = json.loads(json.dumps(fresh))
    same = fresh["cars"] == saved["cars"] and fresh["signals"] == saved["signals"]
    return same, f"{len(saved['cars'])} exported cars and {saved['frames']} frames {'match' if same else 'do NOT match'} a fresh run with seed {seed}."


def verify(columns: dict[str, np.ndarray], run: dict, repeat: dict, day: date, start: str) -> list[dict]:
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"test": name, "result": "PASS" if passed else "FAIL", "detail": detail})

    checked, wrong = replay_mismatches(columns, day, start)
    add("Recorded signal states replayed at the correct times", checked > 0 and wrong == 0,
        f"{checked:,} logged signal states re-read from the raw file; {wrong} differ from the replay at that second.")
    # Arrivals can only enter while the entry is clear, so the expected count is rate x clear time (about 3 standard deviations allowed).
    expected = {a: run["rates"][a] * run["open_seconds"][a] for a in APPROACHES}
    worst = max(abs(run["generated"][a] - expected[a]) / math.sqrt(max(expected[a], 1)) for a in APPROACHES)
    add("Vehicle arrivals generated at the detector rates", worst < 3,
        "Generated vs detector rate x time the entry was clear: "
        + ", ".join(f"{a.title()} {run['generated'][a]} vs {expected[a]:.0f} (blocked {1 - run['open_seconds'][a] / run['seconds']:.0%})" for a in APPROACHES)
        + f"; largest gap {worst:.1f} standard deviations. Arrivals while a queue reaches the edge of the modelled road are not generated.")
    add("Vehicles stop during red signals", run["red_crossings"] == 0, f"{run['red_crossings']} stop-line crossings happened on red.")
    add("Vehicle spacing behind preceding vehicles", run["min_gap"] >= CAR_LEN + GAP / 3 - 1e-9,
        f"Smallest centre-to-centre gap {run['min_gap']:.2f} m; required at least {CAR_LEN + GAP / 3:.0f} m.")
    add("Correct accumulation of stopped time", run["worst_wait_error"] < 1e-6,
        f"Each vehicle's stopped time equals its stopped steps x {DT} s (largest difference {run['worst_wait_error']:.1e} s).")
    same = summary_rows(run) == summary_rows(repeat) and run["waits"] == repeat["waits"]
    add("Reproducibility with the same random seed", same, "Two runs with the same seed give identical vehicles and stopped times.")
    add("Simulation output matches the Blender export", *export_matches(columns, day, start))
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Intersection results and verification tables")
    parser.add_argument("--date", type=date.fromisoformat, default=date(2019, 1, 8))
    parser.add_argument("--start", default="07:00")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print("Loading signal log...")
    columns = load_window(args.date, args.start)
    print("Simulating 3 hours (twice, for the seed check)...")
    run, repeat = simulate(columns, args.seed), simulate(columns, args.seed)
    rows = summary_rows(run)
    checks = verify(columns, run, repeat, args.date, args.start)
    write_csv(TABLES / "intersection_summary.csv", rows)
    write_csv(TABLES / "intersection_verification.csv", checks)

    t0 = datetime.combine(args.date, datetime.strptime(args.start, "%H:%M").time())
    sg1 = [(t0 + timedelta(seconds=i), int(v)) for i, v in enumerate(columns["sg1"])]
    print(f"\n{args.date} from {args.start}, seed {args.seed}")
    for row in rows:
        print(f"  {row['approach']:<6} {row['vehicles_crossed']:>5} crossed, avg stopped {row['avg_stopped_seconds']:6.2f} s")
    print(f"  West average stopped time {rows[0]['avg_stopped_seconds']:.2f} s vs expected SG1 wait "
          f"{expected_mean_signal_wait(np.asarray(extract_pairs(sg1))):.2f} s")
    for check in checks:
        print(f"  {check['result']}  {check['test']}: {check['detail']}")
    if any(check["result"] == "FAIL" for check in checks):
        raise SystemExit("One or more intersection checks failed. See outputs/tables/intersection_verification.csv.")


if __name__ == "__main__":
    main()
