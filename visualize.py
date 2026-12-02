"""ROUTE RACE: main.py's two routes driven live (pygame).

One car per route (or more with --runs-per-route): it drives every segment at its average speed and, at
each light, waits max(R - U, 0) for the cycle it drew. Finished trips build a running average and P90
next to main.py's own 10,000-run result.
"""
from __future__ import annotations

import argparse

import numpy as np
import pygame

from main import ROUTES_FILE, read_routes, road_time_seconds
from trips import Race, load_pairs, car_state, clock, is_red, last_light, mmss, model_summary
from ui2d import (CALLOUT_H, BG, GREEN, MUTED, RED, SAGE, SURFACE, TEXT, TRACK, W, WAITING, INK, card, cycle_callout, hint, load_fonts, open_window,
                  text, toggle_fullscreen)

ROAD_X, LANE_H, LANE_GAP, CALLOUT_SPACE = 100, 44, 12, CALLOUT_H + 12
KEYS = "Space pause · Up/Down speed · R new run · F add 100 runs · F11 full screen · Esc back"


def draw_lanes(screen, fonts, race: Race, name: str, y: float, km_px: float, x0: float = ROAD_X) -> float:
    """The route's lanes from (x0, y), with the 'cycle it drew' callout above lane 1's latest light. Returns the y below."""
    runs = race.runs[name]
    light = last_light(runs[0], race.t)
    if light:
        lx = x0 + light["x"] * km_px
        cycle_callout(screen, fonts, light, min(max(lx - 180, x0 - 16), W - 400), y)
        pygame.draw.line(screen, TRACK, (lx, y + CALLOUT_H), (lx, y + CALLOUT_SPACE), 3)
    elif runs[0]["lights"]:
        text(screen, "The cycle each light draws shows up here", fonts["small"], MUTED, (x0, y + CALLOUT_H - 40))
    y += CALLOUT_SPACE
    for i, run in enumerate(runs, start=1):
        card(screen, (x0 - 56, y, run["distance"] * km_px + 72, LANE_H), SURFACE, 14)
        for light in run["lights"]:
            pygame.draw.rect(screen, RED if is_red(light, race.t) else GREEN, (x0 + light["x"] * km_px - 3, y + 4, 6, LANE_H - 8), border_radius=3)
        x, waiting, _ = car_state(run, race.t)
        arrived = race.t >= run["total"]
        pygame.draw.rect(screen, GREEN if arrived else WAITING if waiting else TEXT, (x0 + x * km_px - 44, y + 10, 40, LANE_H - 20), border_radius=7)
        if len(runs) > 1:
            text(screen, f"Run {i}", fonts["small"], MUTED, (x0 + run["distance"] * km_px + 28, y + 9))
        y += LANE_H + LANE_GAP
    return y


def stat(screen, fonts, rect, label: str, value: str, note: str = "") -> None:
    x, y, w, h = card(screen, rect)
    text(screen, f"{label} · {note}" if note else label, fonts["small"], MUTED, (x + 18, y + 16))
    text(screen, value, fonts["big"], TEXT, (x + 18, y + 44))


def draw_route(screen, fonts, race: Race, name: str, segments: list, model: dict, y: float, km_px: float) -> float:
    run = race.runs[name][0]
    free = sum(road_time_seconds(s["distance_km"], s["average_speed_kmh"]) for s in segments)
    km, lights = run["distance"], len(run["lights"])
    head = text(screen, name, fonts["title"], TEXT, (40, y))
    text(screen, f"{km:g} km at {segments[0]['average_speed_kmh']:g} km/h · {lights} light{'' if lights == 1 else 's'}", fonts["body"], MUTED, (head.right + 16, y + 4))
    y = draw_lanes(screen, fonts, race, name, y + 44, km_px)

    _, _, delay = car_state(run, race.t)
    arrived = race.t >= run["total"]
    tw, th = 200, 88
    stat(screen, fonts, (40, y, tw, th), "Free-flow (all green)", mmss(free))
    stat(screen, fonts, (40 + (tw + 12), y, tw, th), "Stoplight delay", f"+{delay:.0f} s", "so far" if not arrived else "")
    stat(screen, fonts, (40 + 2 * (tw + 12), y, tw, th), "Trip time", mmss(run["total"] if arrived else race.t), "" if arrived else "so far")
    stat(screen, fonts, (40 + 3 * (tw + 12), y, tw, th), "Arrival (left 8:00)", clock(run["total"]) if arrived else "on the way")

    # Running result vs main.py's 10,000 trips.
    cx = 40 + 4 * (tw + 12)
    card(screen, (cx, y, W - 40 - cx, th))
    n, avg, p90 = race.stats(name)
    cols = (cx + 18, cx + 192, cx + 426)
    for col, label in zip(cols, ("", "Average", "P90 (bad day)")):
        text(screen, label, fonts["small"], MUTED, (col, y + 8))
    rows = [(f"Your {n:,} trip{'' if n == 1 else 's'}", avg, p90) if n else ("Your trips", None, None),
            ("main.py, 10,000", model["mean_minutes"] * 60, model["p90_minutes"] * 60)]
    for r, (label, a, p) in enumerate(rows):
        ry = y + 32 + r * 26
        text(screen, label, fonts["medium" if r else "body"], TEXT, (cols[0], ry))
        for col, value in zip(cols[1:], (a, p)):
            if value is None:
                text(screen, "–", fonts["medium"], MUTED, (col, ry))
                continue
            v = text(screen, f"{value / 60:.2f} min", fonts["medium"], TEXT, (col, ry))
            text(screen, clock(value), fonts["small"], MUTED, (v.right + 8, ry + 3))
    return y + th


def draw(screen, fonts, race: Race, routes: dict, model: dict, speed: float, paused: bool) -> None:
    screen.fill(BG)
    c = text(screen, clock(race.t), fonts["display"], TEXT, (40, 20))
    text(screen, "Route race · both cars leave at 08:00 · lights use the real Zurich cycles", fonts["body"], MUTED, (c.right + 24, 24))
    text(screen, "P90 = a bad day: 90% of trips are faster than this", fonts["small"], MUTED, (c.right + 24, 52))
    label = "Paused" if paused else f"Live · {speed:g}x"
    chip_w = fonts["medium"].size(label)[0] + 32
    card(screen, (W - 40 - chip_w, 26, chip_w, 40), TRACK if paused else SAGE, 12)
    text(screen, label, fonts["medium"], MUTED if paused else INK, (W - 40 - chip_w / 2, 46), "center")

    km_px = (W - ROAD_X - 100) / max(sum(s["distance_km"] for s in segs) for segs in routes.values())
    y = 92
    for name, segments in routes.items():
        y = draw_route(screen, fonts, race, name, segments, model[name], y, km_px) + 16
    hint(screen, fonts, KEYS)


def run(screen, fonts, routes: dict, pairs: np.ndarray, runs_per_route: int = 1, speed: float = 30, seed: int | None = None) -> None:
    """Route Race until Esc. Closing the window quits."""
    race, model, paused = Race(routes, pairs, np.random.default_rng(seed), runs_per_route), model_summary(), False
    tick = pygame.time.Clock()
    while True:
        dt = tick.tick(60) / 1000
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise SystemExit
            if toggle_fullscreen(event) or event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return
            if event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_UP:
                speed = min(speed * 2, 480)
            elif event.key == pygame.K_DOWN:
                speed = max(speed / 2, 1)
            elif event.key == pygame.K_r:
                race.new_runs()
            elif event.key == pygame.K_f:
                race.fast_forward()
        if not paused:
            race.advance(dt, speed)
        draw(screen, fonts, race, routes, model, speed, paused)
        pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Route race: main.py's routes driven live")
    parser.add_argument("--runs-per-route", type=int, default=1, choices=range(1, 4))
    parser.add_argument("--speed", type=float, default=30, help="simulated seconds per real second")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    routes, pairs = read_routes(ROUTES_FILE), load_pairs()[0]
    screen = open_window("Route race")
    try:
        run(screen, load_fonts(), routes, pairs, args.runs_per_route, args.speed, args.seed)
    except SystemExit:
        pass
    pygame.quit()


if __name__ == "__main__":
    main()
