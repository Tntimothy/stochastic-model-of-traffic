"""Top-down replay of the real ETH Zurich intersection with simulated cars.

Traffic lights replay the dataset second by second. Layout and signal mapping follow
Genser et al. (2023), Fig. 3 and Table 1. Cars arrive at random at the rate the approach's
loop detector counted in the same window, stop on red, queue, and all leave together on
green: like main.py, there is no queue-clearance delay.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta

import numpy as np
import pygame

from main import RAW, discover_raw_files, expected_mean_signal_wait, extract_pairs, period_from_name
from visualize import BG, GREEN, MUTED, RED, SURFACE, TEXT, WAITING, H, W, load_fonts

WINDOW_SECONDS = 3 * 3600
MAP_W, TOP, BOTTOM = 900, 90, H - 50
CX, CY = MAP_W // 2, (TOP + BOTTOM) // 2
LANE, ROAD = 15, 30  # lane-centre offset and road half-width, px (1 px = 1 m)
CAR_LEN, CAR_W, GAP = 14, 8, 18
FAINT = "#55555A"
BG_CARD = "#141417"  # guide card: a step above the background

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
# On-screen guide shared by the 2D and 3D views.
GUIDE_TITLE, GUIDE_QUESTION = "What you're seeing", "How much time do red lights add to a trip?"
GUIDE = [
    ("The lights are real", "Replayed from the Zurich log, 8 Jan 2019, 7 AM."),
    ("Cars only wait on red", "Green: drive through. Red: wait. So waits vary."),
    ("Check the average", "West (1)'s average should match the model."),
]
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


def step(cars: dict[str, list[dict]], signals: dict[str, np.ndarray], t: float, dt: float, waits: dict[str, list[float]]) -> None:
    """Advance every car dt seconds: stop at a red stop line or behind the car ahead, otherwise drive at the limit."""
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
            queue.append({"path": path, "length": path_length(path), "s": 0.0, "v": spec["kmh"] / 3.6, "signal": signal, "waited": 0.0, "stopped": False})


def wrap(s: str, font, max_w: int) -> list[str]:
    lines, line = [], ""
    for word in s.split():
        trial = f"{line} {word}".strip()
        if line and font.size(trial)[0] > max_w:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line]


def draw(screen, fonts, cars, signals, t, t0, speed, paused, rates, waits, model_wait) -> None:
    body, small = fonts["body"], fonts["small"]

    def text(s, font, color, pos):
        screen.blit(font.render(s, True, color), pos)

    second = int(t) % WINDOW_SECONDS
    screen.fill(BG)
    text(f"{t0 + timedelta(seconds=t):%H:%M:%S}", fonts["display"], TEXT, (24, 18))
    text(f"Zurich intersection replay · {t0:%a %d %b %Y} · {'paused' if paused else f'{speed:g}x speed'}", body, MUTED, (190, 30))
    text("Lights: real ETH signal log, second by second · Cars: simulated at detector-counted rates", small, MUTED, (24, 64))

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

    # Signal heads beside each stop line.
    heads = {"sg1": (CX - ROAD - 10, CY + ROAD + 10), "sg4": (CX + ROAD + 10, CY - ROAD - 10), "sg5": (CX + ROAD + 38, CY - ROAD - 10),
             "sg2": (CX - ROAD - 10, CY - ROAD - 10), "sg6": (CX + ROAD + 10, CY + ROAD + 10)}
    for name, (px, py) in heads.items():
        pygame.draw.circle(screen, GREEN if signals[name][second] else RED, (px, py), 6)
        label = LIGHT_NAMES[name]
        lw = small.size(label)[0]
        if name == "sg5":  # shares a corner with sg4: put its label beside the dot
            text(label, small, MUTED, (px + 10, py - 8))
        else:
            text(label, small, MUTED, (px - lw / 2 - (lw / 2 - 8 if name == "sg4" else 0), py + (8 if py > CY else -24)))

    for queue in cars.values():
        for car in queue:
            x, y, _, dy = point_at(car["path"], car["s"])
            w, h = (CAR_LEN, CAR_W) if dy == 0 else (CAR_W, CAR_LEN)
            pygame.draw.rect(screen, WAITING if car["stopped"] else TEXT, (x - w / 2, y - h / 2, w, h), border_radius=3)

    # Side panel: one row per approach.
    y = 104
    text("Approaches", fonts["title"], TEXT, (MAP_W + 30, y))
    y += 40
    for approach, spec in APPROACHES.items():
        pygame.draw.rect(screen, SURFACE, (MAP_W + 24, y, W - MAP_W - 48, 96), border_radius=14)
        green = signals[spec["moves"][0][0]][second]
        pygame.draw.circle(screen, GREEN if green else RED, (MAP_W + 44, y + 22), 5)
        text(ROAD_NAMES[approach], body, TEXT, (MAP_W + 58, y + 11))
        source = f"{spec['detector']} detector" if spec["detector"] else "no detector, = east"
        text(f"{rates[approach] * 3600:.0f} cars/h ({source}) · {spec['kmh']} km/h", small, MUTED, (MAP_W + 40, y + 40))
        done = waits[approach]
        avg = f"avg wait {np.mean(done):.1f} s over {len(done)} car{'' if len(done) == 1 else 's'}" if done else "no cars through yet"
        text(avg, small, MUTED, (MAP_W + 40, y + 62))
        y += 106
    # Result card: the one comparison that matters.
    pygame.draw.rect(screen, SURFACE, (MAP_W + 24, y, W - MAP_W - 48, 80), border_radius=14)
    seen = f"{np.mean(waits['west']):.1f} s" if waits["west"] else "–"
    for i, (label, value) in enumerate((("Seen at West (1)", seen), ("Model predicts", f"{model_wait:.1f} s"))):
        text(label, small, MUTED, (MAP_W + 44 + i * 165, y + 14))
        text(value, fonts["big"], TEXT, (MAP_W + 44 + i * 165, y + 36))

    # Guide card in the empty bottom-left corner of the map.
    gx, gy, gw = 24, CY + ROAD + 22, CX - ROAD - 66  # stops short of the "West (1)" label
    lines = [(GUIDE_QUESTION, small, MUTED, 0, 28)]  # (text, font, colour, indent, line height)
    for n, (step, body_text) in enumerate(GUIDE, start=1):
        lines.append((f"{n}.  {step}", fonts["medium"], TEXT, 0, 21))
        lines += [(line, small, MUTED, 20, 17) for line in wrap(body_text, small, gw - 56)]
        lines[-1] = (*lines[-1][:4], 27)
    pygame.draw.rect(screen, BG_CARD, (gx, gy, gw, 44 + sum(line[4] for line in lines)), border_radius=18)
    text(GUIDE_TITLE, fonts["title"], TEXT, (gx + 18, gy + 14))
    ly = gy + 44
    for line, font, color, indent, h in lines:
        text(line, font, color, (gx + 18 + indent, ly))
        ly += h

    text("Space pause · Up/Down speed · Esc quit", small, MUTED, (24, H - 34))
    text("Off-white driving · yellow stopped at red", small, MUTED, (MAP_W - 280, H - 34))


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay the ETH Zurich intersection with simulated cars")
    parser.add_argument("--date", type=date.fromisoformat, default=date(2019, 1, 8), help="2019-01-01 to 2019-02-28")
    parser.add_argument("--start", default="07:00", help="window start, HH:MM (3-hour window)")
    parser.add_argument("--speed", type=float, default=4, help="simulated seconds per real second")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    print("Loading signal log...")
    columns = load_window(args.date, args.start)
    t0 = datetime.combine(args.date, datetime.strptime(args.start, "%H:%M").time())
    rates = arrival_rates(columns)
    sg1 = [(t0 + timedelta(seconds=i), int(v)) for i, v in enumerate(columns["sg1"])]
    model_wait = expected_mean_signal_wait(np.asarray(extract_pairs(sg1)))

    rng = np.random.default_rng(args.seed)
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("ETH Zurich intersection replay")
    fonts, clock = load_fonts(), pygame.time.Clock()
    cars = {a: [] for a in APPROACHES}
    waits = {a: [] for a in APPROACHES}
    t, speed, paused = 0.0, args.speed, False
    while True:
        frame_seconds = clock.tick(60) / 1000
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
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
                step(cars, columns, t, dt, waits)
                t = (t + dt) % WINDOW_SECONDS
        draw(screen, fonts, cars, columns, t, t0, speed, paused, rates, waits, model_wait)
        pygame.display.flip()


if __name__ == "__main__":
    main()
