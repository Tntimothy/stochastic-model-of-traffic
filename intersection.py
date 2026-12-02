"""STOPLIGHT LAB: top-down replay of the real ETH Zurich intersection with simulated cars.

Traffic lights replay the dataset second by second. Layout and signal mapping follow
Genser et al. (2023), Fig. 3 and Table 1. Cars arrive at random at the rate the approach's
loop detector counted in the same window, stop on red, queue, and all leave together on
green: like main.py, there is no queue-clearance delay. Every car at West (1), signal sg1, shows the cycle
it landed in, the second it arrived and its wait W = max(R - U, 0), next to the Zurich data behind the model.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta

import numpy as np
import pygame

from main import RAW, calculate_signal_wait, discover_raw_files, expected_mean_signal_wait, extract_pairs, period_from_name
from trips import load_pairs, zurich_stats
from ui2d import (BG, FAINT, GREEN, MUTED, RED, SURFACE, TEXT, WAITING, H, W, card, cycle_bar, cycle_callout, dot, hint, load_fonts,
                  open_window, text, toggle_fullscreen)

WINDOW_SECONDS = 3 * 3600
MAP_W, TOP, BOTTOM = 960, 96, H - 60
CX, CY = MAP_W // 2, (TOP + BOTTOM) // 2
LANE, ROAD = 15, 30  # lane-centre offset and road half-width, px (1 px = 1 m)
CAR_LEN, CAR_W, GAP = 14, 8, 18
KEYS = "Click a car: red or green? · Space pause · Up/Down speed · F11 full screen · Esc back · number under a West car: its wait"

# Approach -> speed limit, loop detector that counts its arrivals, and (signal, exit) movements (Table 1, Table 2).
APPROACHES = {
    "west": {"kmh": 50, "detector": None, "moves": [("sg1", "east")]},
    "east": {"kmh": 50, "detector": "d5", "moves": [("sg4", "west"), ("sg5", "north")]},
    "north": {"kmh": 30, "detector": "d4", "moves": [("sg2", "west")]},
    "south": {"kmh": 30, "detector": "d6", "moves": [("sg6", "north"), ("sg6", "west"), ("sg6", "east")]},
}
# Readable names for the paper's signal numbers (Genser et al. 2023, Fig. 3).
LIGHT_NAMES = {"sg1": "West (1)", "sg2": "North (2)", "sg4": "East (4)", "sg5": "East turn (5)", "sg6": "South (6)"}
ROAD_NAMES = {"west": "West (1)", "east": "East (4, 5)", "north": "North (2)", "south": "South (6)"}
ENTRY = {"west": (0, CY + LANE), "east": (MAP_W, CY - LANE), "north": (CX - LANE, TOP), "south": (CX + LANE, BOTTOM)}
STOP = {"west": CX - ROAD, "east": MAP_W - CX - ROAD, "north": CY - ROAD - TOP, "south": BOTTOM - CY - ROAD}  # entry -> stop line, px
PATHS = {
    ("west", "east"): [ENTRY["west"], (MAP_W, CY + LANE)],
    ("east", "west"): [ENTRY["east"], (0, CY - LANE)],
    ("east", "north"): [ENTRY["east"], (CX + LANE, CY - LANE), (CX + LANE, TOP)],
    ("north", "west"): [ENTRY["north"], (CX - LANE, CY - LANE), (0, CY - LANE)],
    ("south", "north"): [ENTRY["south"], (CX + LANE, TOP)],
    ("south", "west"): [ENTRY["south"], (CX + LANE, CY - LANE), (0, CY - LANE)],
    ("south", "east"): [ENTRY["south"], (CX + LANE, CY + LANE), (MAP_W, CY + LANE)],
}


def load_window(day: date, start: str) -> dict[str, np.ndarray]:
    """Every sg/d column for 3 hours from `start` on `day`, one value per second (gaps forward-filled)."""
    path = next((p for p in discover_raw_files(RAW) if period_from_name(p)[0] <= day <= period_from_name(p)[1]), None)
    if path is None:
        raise ValueError(f"{day} is outside the dataset (2019-01-01 to 2019-02-28).")
    t0 = datetime.combine(day, datetime.strptime(start, "%H:%M").time())
    day_str, first, last = str(day), str(t0), str(t0 + timedelta(seconds=WINDOW_SECONDS - 1))
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = [name.strip().lower() for name in next(reader)]
        data = np.full((WINDOW_SECONDS, len(header) - 1), np.nan)
        for row in reader:
            if row[0][:10] < day_str or row[0] < first:  # string compare: timestamps are ISO formatted
                continue
            if row[0] > last:
                break
            data[int((datetime.fromisoformat(row[0]) - t0).total_seconds())] = [float(v or "nan") for v in row[1:]]
    if np.isnan(data).all():
        raise ValueError(f"No data for {day} {start} in {path.name}.")
    for i in range(1, WINDOW_SECONDS):  # forward-fill seconds the log skipped
        data[i] = np.where(np.isnan(data[i]), data[i - 1], data[i])
    return {name: np.nan_to_num(data[:, i]).astype(int) for i, name in enumerate(header[1:])}


def point_at(path: list[tuple[float, float]], s: float) -> tuple[float, float, float, float]:
    """Point at distance s along a polyline, plus the unit direction (dx, dy) of that stretch."""
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        length = abs(x1 - x0) + abs(y1 - y0)  # segments are axis-aligned
        if s <= length:
            f = s / length
            return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, (x1 - x0) / length, (y1 - y0) / length
        s -= length
    (x0, y0), (x1, y1) = path[-2:]
    length = abs(x1 - x0) + abs(y1 - y0)
    return x1, y1, (x1 - x0) / length, (y1 - y0) / length


def path_length(path: list[tuple[float, float]]) -> float:
    return sum(abs(x1 - x0) + abs(y1 - y0) for (x0, y0), (x1, y1) in zip(path, path[1:]))


def cycle_at(states: np.ndarray, t: float) -> dict | None:
    """The red-then-green cycle a car reaching the light at second t lands in, read off the log: red R, green G,
    arrival second U into the cycle, and the model's wait W = max(R - U, 0). None at the window's edges."""
    starts = np.flatnonzero(np.diff(states)) + 1  # seconds where the light changes
    i = int(np.searchsorted(starts, int(t), side="right"))
    k = i - 1 if states[int(t)] == 0 else i - 2  # the change that started this cycle's red
    if k < 0 or k + 2 >= len(starts):
        return None
    red, green, offset = float(starts[k + 1] - starts[k]), float(starts[k + 2] - starts[k + 1]), t - float(starts[k])
    return {"red": red, "green": green, "offset": offset, "wait": float(calculate_signal_wait(red, offset))}


def step(cars: dict[str, list[dict]], signals: dict[str, np.ndarray], t: float, dt: float, waits: dict[str, list[float]], arrivals: list | None = None) -> None:
    """Advance every car dt seconds: stop at a red stop line or behind the car ahead, otherwise drive at the limit.
    A car that stops or reaches the line gets the cycle it landed in; West (1) cars are added to `arrivals`."""
    second = int(t) % WINDOW_SECONDS
    for approach, queue in cars.items():
        leader = None
        for car in queue:  # front car first
            limit = car["s"] + car["v"] * dt
            before_line = car["s"] < STOP[approach]
            if before_line and not signals[car["signal"]][second]:
                limit = min(limit, STOP[approach] - CAR_LEN / 2 - 2)  # s is the car centre
            if leader is not None:
                limit = min(limit, leader["s"] - CAR_LEN - GAP / 3)
            moved = max(limit, car["s"]) - car["s"]
            car["stopped"] = before_line and moved < car["v"] * dt / 2
            if car["stopped"]:
                car["waited"] += dt
            car["s"] += moved
            if car["cycle"] is None and before_line and (car["stopped"] or car["s"] >= STOP[approach]):
                car["cycle"] = cycle_at(signals[car["signal"]], t % WINDOW_SECONDS) or {}
                if approach == "west" and car["cycle"] and arrivals is not None:
                    arrivals.append(car)
            if before_line and car["s"] >= STOP[approach]:
                waits[approach].append(car["waited"])
            leader = car
        queue[:] = [car for car in queue if car["s"] < car["length"]]


def arrival_rates(columns: dict[str, np.ndarray]) -> dict[str, float]:
    """Cars per second per approach: rising edges of its loop detector over the window."""
    rates = {a: np.sum((columns[s["detector"]][1:] == 1) & (columns[s["detector"]][:-1] == 0)) / WINDOW_SECONDS
             for a, s in APPROACHES.items() if s["detector"]}
    rates["west"] = rates["east"]  # sg1 has no detector (paper, Table 2)
    return rates


def spawn(cars: dict, rates: dict, rng: np.random.Generator, dt: float) -> None:
    for approach, spec in APPROACHES.items():
        queue = cars[approach]
        if rng.random() < rates[approach] * dt and (not queue or queue[-1]["s"] > CAR_LEN + GAP):
            signal, exit_ = spec["moves"][rng.integers(len(spec["moves"]))]
            path = PATHS[(approach, exit_)]
            queue.append({"path": path, "length": path_length(path), "s": 0.0, "v": spec["kmh"] / 3.6, "signal": signal, "waited": 0.0, "stopped": False, "cycle": None})


PANEL_X = MAP_W + 30


def predict_cycle(car: dict, approach: str, signals: dict, t: float) -> dict | None:
    """Before a car reaches its light: the cycle it will land in, if nothing ahead slows it down."""
    eta = t + max(STOP[approach] - CAR_LEN / 2 - 2 - car["s"], 0) / car["v"]
    return cycle_at(signals[car["signal"]], eta % WINDOW_SECONDS)


def draw_focus(screen, fonts, signals, t, second, waits, model_wait, last, picked, x, y, w) -> None:
    """West (1) now, the cycle the last car (or the clicked car) landed in, and the check against the model."""
    card(screen, (x, y, w, 370))
    green = bool(signals["sg1"][second])
    now = cycle_at(signals["sg1"], t % WINDOW_SECONDS)
    left = f" · {now['red'] + (now['green'] if green else 0) - now['offset']:.0f} s left" if now else ""
    dot(screen, GREEN if green else RED, (x + 28, y + 30), 8)
    text(screen, f"West (1)   {'Green' if green else 'Red'}{left}", fonts["medium"], TEXT, (x + 44, y + 16))
    if picked:
        approach, car = picked
        future = not car["cycle"]
        cycle = predict_cycle(car, approach, signals, t) if future else car["cycle"]
        text(screen, f"Clicked car, at {ROAD_NAMES[approach]}{' · prediction' if future else ''}", fonts["small"], MUTED, (x + 20, y + 52))
        if cycle:
            cycle_callout(screen, fonts, cycle, x + 20, y + 80, w - 40, future)
        else:
            text(screen, "Its cycle runs past the end of the log.", fonts["small"], MUTED, (x + 20, y + 90))
    elif last:
        text(screen, "Last car to reach West (1) · click any car to check it", fonts["small"], MUTED, (x + 20, y + 52))
        cycle_callout(screen, fonts, last["cycle"], x + 20, y + 80, w - 40)
    else:
        text(screen, "Waiting for the first car... or click any car", fonts["small"], MUTED, (x + 20, y + 52))
    seen = f"{np.mean(waits['west']):.1f} s" if waits["west"] else "–"
    for i, (label, value) in enumerate(((f"Avg wait seen ({len(waits['west'])} cars)", seen), ("Model predicts", f"{model_wait:.1f} s"))):
        text(screen, label, fonts["small"], MUTED, (x + 20 + i * w / 2, y + 256))
        text(screen, value, fonts["display"], TEXT, (x + 20 + i * w / 2, y + 286))


def draw_zurich(screen, fonts, stats: dict, x, y, w) -> None:
    """The Zurich data behind every cycle, and why long cycles get picked more."""
    card(screen, (x, y, w, 236))
    text(screen, f"Zurich data: {stats['count']:,} real cycles", fonts["medium"], TEXT, (x + 20, y + 16))
    text(screen, f"Red {stats['mean_red']:.1f} s · green {stats['mean_green']:.1f} s · {stats['red_share']:.0%} red", fonts["small"], MUTED, (x + 20, y + 50))
    text(screen, f"Expected wait per light: about {stats['expected_wait']:.0f} s", fonts["small"], MUTED, (x + 20, y + 76))
    text(screen, "Long cycles get picked more", fonts["medium"], TEXT, (x + 20, y + 118))
    (sr, sg), (lr, lg) = stats["short"], stats["long"]
    total, bw = sr + sg + lr + lg, w - 40
    k = bw / total
    cycle_bar(screen, (x + 20, y + 156, (sr + sg) * k - 3, 12), sr, sg)
    cycle_bar(screen, (x + 20 + (sr + sg) * k + 3, y + 156, (lr + lg) * k - 3, 12), lr, lg)
    text(screen, f"{sr + sg:.0f} s cycle · {(sr + sg) / total:.0%}", fonts["small"], MUTED, (x + 20, y + 178))
    text(screen, f"{lr + lg:.0f} s cycle · {(lr + lg) / total:.0%}", fonts["small"], MUTED, (x + w - 20, y + 178), "topright")
    text(screen, "chance = cycle length / total length", fonts["small"], MUTED, (x + 20, y + 204))


def draw(screen, fonts, cars, signals, t, t0, speed, paused, waits, model_wait, arrivals, stats, picked=None) -> None:
    second = int(t) % WINDOW_SECONDS
    screen.fill(BG)
    c = text(screen, f"{t0 + timedelta(seconds=t):%H:%M:%S}", fonts["display"], TEXT, (40, 20))
    text(screen, f"Stoplight lab · Zurich, {t0:%a %d %b %Y} · real signal log · {'paused' if paused else f'{speed:g}x'}", fonts["body"], MUTED, (c.right + 24, 34))

    # Roads, centre lines, stop lines.
    pygame.draw.rect(screen, SURFACE, (0, CY - ROAD, MAP_W, 2 * ROAD))
    pygame.draw.rect(screen, SURFACE, (CX - ROAD, TOP, 2 * ROAD, BOTTOM - TOP))
    for x in range(0, MAP_W, 24):
        if not CX - ROAD - 12 < x < CX + ROAD:
            pygame.draw.line(screen, FAINT, (x, CY), (x + 12, CY))
    for y in range(TOP, BOTTOM, 24):
        if not CY - ROAD - 12 < y < CY + ROAD:
            pygame.draw.line(screen, FAINT, (CX, y), (CX, y + 12))
    pygame.draw.line(screen, FAINT, (CX - ROAD, CY), (CX - ROAD, CY + ROAD), 3)
    pygame.draw.line(screen, FAINT, (CX + ROAD, CY - ROAD), (CX + ROAD, CY), 3)
    pygame.draw.line(screen, FAINT, (CX - ROAD, CY - ROAD), (CX, CY - ROAD), 3)
    pygame.draw.line(screen, FAINT, (CX, CY + ROAD), (CX + ROAD, CY + ROAD), 3)

    # Signal heads beside each stop line; West (1) is the one in focus.
    heads = {"sg1": (CX - ROAD - 12, CY + ROAD + 12), "sg4": (CX + ROAD + 12, CY - ROAD - 12), "sg5": (CX + ROAD + 40, CY - ROAD - 12),
             "sg2": (CX - ROAD - 12, CY - ROAD - 12), "sg6": (CX + ROAD + 12, CY + ROAD + 12)}
    for name, (px, py) in heads.items():
        if name == "sg1":
            pygame.draw.circle(screen, TEXT, (px, py), 12, 2)
        dot(screen, GREEN if signals[name][second] else RED, (px, py), 8)
        label = LIGHT_NAMES[name]
        if name == "sg1":  # left of its dot: the West cars' wait tags run under the road
            text(screen, label, fonts["small"], TEXT, (px - 20, py), "midright")
        elif name == "sg5":  # shares a corner with sg4: put its label beside the dot
            text(screen, label, fonts["small"], MUTED, (px + 14, py), "midleft")
        elif name == "sg4":
            text(screen, label, fonts["small"], MUTED, (px - 12, py - 14), "bottomleft")
        else:
            below = py > CY
            text(screen, label, fonts["small"], MUTED, (px, py + (16 if below else -16)), "midtop" if below else "midbottom")

    # Cars. West (1) cars carry their wait in two staggered rows under the road, so queued tags don't overlap.
    last = arrivals[-1] if arrivals else None
    for approach, queue in cars.items():
        for i, car in enumerate(queue):
            x, y, _, dy = point_at(car["path"], car["s"])
            w, h = (CAR_LEN, CAR_W) if dy == 0 else (CAR_W, CAR_LEN)
            pygame.draw.rect(screen, WAITING if car["stopped"] else TEXT, (x - w / 2, y - h / 2, w, h), border_radius=3)
            if car is (picked[1] if picked else last):
                pygame.draw.rect(screen, TEXT, (x - w / 2 - 5, y - h / 2 - 5, w + 10, h + 10), 3 if picked else 2, border_radius=6)
            if approach == "west" and car["cycle"] and car["s"] < STOP["west"]:
                wait = car["cycle"]["wait"]
                text(screen, f"{wait:.0f}s", fonts["small"], WAITING if round(wait) > 0 else GREEN, (x, CY + ROAD + 28 + (i % 2) * 22), "midtop")

    pw = W - 40 - PANEL_X
    draw_focus(screen, fonts, signals, t, second, waits, model_wait, last, picked, PANEL_X, 110, pw)
    draw_zurich(screen, fonts, stats, PANEL_X, 500, pw)
    hint(screen, fonts, KEYS)


def pick(cars: dict, pos) -> tuple[str, dict] | None:
    """The car under a click (within 20 px), as (approach, car)."""
    hits = [(abs(point_at(car["path"], car["s"])[0] - pos[0]) + abs(point_at(car["path"], car["s"])[1] - pos[1]), approach, car)
            for approach, queue in cars.items() for car in queue]
    best = min(hits, default=None, key=lambda hit: hit[0])
    return (best[1], best[2]) if best and best[0] < 20 else None


def run(screen, fonts, columns: dict, t0: datetime, stats: dict, speed: float = 4, seed: int | None = None) -> None:
    """Stoplight Lab until Esc. Closing the window quits."""
    rates = arrival_rates(columns)
    sg1 = [(t0 + timedelta(seconds=i), int(v)) for i, v in enumerate(columns["sg1"])]
    model_wait = expected_mean_signal_wait(np.asarray(extract_pairs(sg1)))
    rng, tick = np.random.default_rng(seed), pygame.time.Clock()
    cars, waits, arrivals = {a: [] for a in APPROACHES}, {a: [] for a in APPROACHES}, []
    t, paused, picked = 0.0, False, None
    while True:
        frame_seconds = tick.tick(60) / 1000
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise SystemExit
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                picked = pick(cars, event.pos)
            if toggle_fullscreen(event) or event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return
            if event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_UP:
                speed = min(speed * 2, 64)
            elif event.key == pygame.K_DOWN:
                speed = max(speed / 2, 0.5)
        if not paused:
            # Small sub-steps keep stopping exact at high speed.
            for _ in range(int(np.ceil(speed))):
                dt = frame_seconds * speed / np.ceil(speed)
                spawn(cars, rates, rng, dt)
                step(cars, columns, t, dt, waits, arrivals)
                t = (t + dt) % WINDOW_SECONDS
            del arrivals[:-1]
        if picked and picked[1] not in cars[picked[0]]:  # it drove off the map
            picked = None
        draw(screen, fonts, cars, columns, t, t0, speed, paused, waits, model_wait, arrivals, stats, picked)
        pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stoplight lab: replay the ETH Zurich intersection with simulated cars")
    parser.add_argument("--date", type=date.fromisoformat, default=date(2019, 1, 8), help="2019-01-01 to 2019-02-28")
    parser.add_argument("--start", default="07:00", help="window start, HH:MM (3-hour window)")
    parser.add_argument("--speed", type=float, default=4, help="simulated seconds per real second")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    print("Loading signal log...")
    columns = load_window(args.date, args.start)
    t0 = datetime.combine(args.date, datetime.strptime(args.start, "%H:%M").time())
    screen = open_window("Stoplight lab")
    try:
        run(screen, load_fonts(), columns, t0, zurich_stats(*load_pairs()), args.speed, args.seed)
    except SystemExit:
        pass
    pygame.quit()


if __name__ == "__main__":
    main()
