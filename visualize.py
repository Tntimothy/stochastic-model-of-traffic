"""Live pygame view of the stochastic traffic model.

Each lane is one Monte Carlo run of main.py's model: the car drives every segment
at its average speed and waits max(R - U, 0) seconds at each traffic light.
"""
from __future__ import annotations

import argparse
import csv
from datetime import timedelta

import numpy as np
import pygame

from main import DEPARTURE, ROOT, ROUTES_FILE, TABLES, calculate_signal_wait, load_phase_data, read_routes, road_time_seconds, sample_phase_pairs

W, H = 1280, 720
LEFT, RIGHT = 190, 190  # room for lane labels and the ETA column
BG, SURFACE, TEXT, MUTED = "#0D0D0F", "#17171A", "#ECEBE8", "#8A8A8A"
RED, GREEN, WAITING = "#E06A5A", "#8FBF88", "#EEDC9A"


def phase_pairs(rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Raw ETH cycles when downloaded; otherwise a Gamma fit to the saved phase statistics."""
    try:
        return load_phase_data()[0], "ETH Zurich raw signal data (sg1, 07:00-10:00)"
    except FileNotFoundError:
        with (TABLES / "phase_input_statistics.csv").open(newline="", encoding="utf-8") as file:
            stats = {row["phase"]: row for row in csv.DictReader(file)}

        def gamma(phase: str) -> np.ndarray:
            mean, var = float(stats[phase]["mean_seconds"]), float(stats[phase]["variance_seconds_squared"])
            return rng.gamma(mean ** 2 / var, var / mean, 5000)

        return np.column_stack([gamma("red"), gamma("green")]), "ETH phase statistics, Gamma approximation (raw CSVs not in data/raw/)"


def plan_run(segments: list[dict], rng: np.random.Generator, pairs: np.ndarray) -> dict:
    """Lay one run out in time as legs (t0, t1, x0, x1); a leg with x0 == x1 is a wait at a red light."""
    t = x = 0.0
    legs, lights = [], []
    for s in segments:
        n = s["signals_after_segment"]
        # The model only needs the light count, so lights are spread evenly over the segment.
        for piece in [s["distance_km"] / n] * n if n else [s["distance_km"]]:
            dt = road_time_seconds(piece, s["average_speed_kmh"])
            legs.append((t, t + dt, x, x + piece))
            t, x = t + dt, x + piece
            if n:
                red, green = (float(v[0]) for v in sample_phase_pairs(1, rng, pairs))
                offset = float(rng.random()) * (red + green)
                lights.append({"x": x, "red": red, "cycle": red + green, "offset": offset, "arrive": t})
                wait = calculate_signal_wait(red, offset)
                if wait > 0:
                    legs.append((t, t + wait, x, x))
                    t += wait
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


def draw(screen, fonts: dict, routes: dict, runs: dict, t: float, speed: float, paused: bool, source: str) -> None:
    display, body, small = fonts["display"], fonts["body"], fonts["small"]

    def text(s: str, font, color: str, pos: tuple[float, float]) -> None:
        screen.blit(font.render(s, True, color), pos)

    screen.fill(BG)
    finished = all(t >= run["total"] for lanes in runs.values() for run in lanes)
    status = "all cars arrived" if finished else "paused" if paused else f"{speed:g}x speed"
    text(f"{DEPARTURE + timedelta(seconds=t):%H:%M:%S}", display, TEXT, (24, 18))
    text(f"departed {DEPARTURE:%H:%M} · {status}", body, MUTED, (190, 30))
    text(f"Signal timing: {source}", small, MUTED, (24, 64))

    km_px = (W - LEFT - RIGHT) / max(sum(s["distance_km"] for s in segs) for segs in routes.values())
    y = 104
    for name, segments in routes.items():
        lanes = runs[name]
        free_flow = sum(road_time_seconds(s["distance_km"], s["average_speed_kmh"]) for s in segments)
        text(name, fonts["title"], TEXT, (24, y))
        text(f"{lanes[0]['distance']:g} km · {len(lanes[0]['lights'])} light{'' if len(lanes[0]['lights']) == 1 else 's'} · free-flow {free_flow / 60:.1f} min", body, MUTED, (190, y + 4))
        y += 40
        for i, run in enumerate(lanes, start=1):
            length = run["distance"] * km_px
            pygame.draw.rect(screen, SURFACE, (LEFT - 40, y, length + 46, 40), border_radius=14)
            text(f"Run {i}", body, MUTED, (40, y + 10))
            for light in run["lights"]:
                pygame.draw.rect(screen, RED if is_red(light, t) else GREEN, (LEFT + light["x"] * km_px, y + 4, 5, 32), border_radius=2)
            x, waiting, delay = car_state(run, t)
            arrived = t >= run["total"]
            car_color = GREEN if arrived else WAITING if waiting else TEXT
            pygame.draw.rect(screen, car_color, (LEFT + x * km_px - 36, y + 10, 34, 20), border_radius=6)
            if arrived:
                text(f"{DEPARTURE + timedelta(seconds=run['total']):%H:%M:%S}", body, TEXT, (W - RIGHT + 20, y + 10))
            text(f"+{delay:.0f}s wait", small, MUTED, (W - RIGHT + 96, y + 13))
            y += 54
        y += 28

    text("Space pause · Up/Down speed · R new runs · Esc quit", small, MUTED, (24, H - 34))
    text("Off-white driving · yellow stopped at red · green arrived (ETA)", small, MUTED, (W - 430, H - 34))


def load_fonts() -> dict:
    # Bundled Rubik / M PLUS Rounded 1c (assets/fonts), the same as the 3D view.
    fonts = ROOT / "assets" / "fonts"
    display, body, medium = fonts / "Rubik-Medium.ttf", fonts / "MPLUSRounded1c-Regular.ttf", fonts / "MPLUSRounded1c-Medium.ttf"
    return {
        "display": pygame.font.Font(display, 34),
        "title": pygame.font.Font(display, 20),
        "big": pygame.font.Font(display, 24),
        "body": pygame.font.Font(body, 16),
        "medium": pygame.font.Font(medium, 14),
        "small": pygame.font.Font(body, 13),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live view of the stochastic traffic-light model")
    parser.add_argument("--runs-per-route", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--speed", type=float, default=30, help="simulated seconds per real second")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    routes = read_routes(ROUTES_FILE)
    pairs, source = phase_pairs(rng)

    def new_runs() -> dict:
        return {name: [plan_run(segs, rng, pairs) for _ in range(args.runs_per_route)] for name, segs in routes.items()}

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Stochastic traffic simulation")
    fonts, clock = load_fonts(), pygame.time.Clock()
    runs, t, speed, paused = new_runs(), 0.0, args.speed, False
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
                    speed = min(speed * 2, 480)
                elif event.key == pygame.K_DOWN:
                    speed = max(speed / 2, 1)
                elif event.key == pygame.K_r:
                    runs, t = new_runs(), 0.0
        end = max(run["total"] for lanes in runs.values() for run in lanes)
        if not paused:
            t = min(t + frame_seconds * speed, end)
        draw(screen, fonts, routes, runs, t, speed, paused, source)
        pygame.display.flip()


if __name__ == "__main__":
    main()
