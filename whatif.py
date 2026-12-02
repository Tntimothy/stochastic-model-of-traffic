"""WHAT-IF MODE: change the number of lights, the red length, the route or the runs shown, rerun main.py's
10,000-trip simulation, and watch the average and P90 move (pygame)."""
from __future__ import annotations

import argparse

import numpy as np
import pygame

from main import ROUTES_FILE, read_routes
from trips import RED_CHOICES, SHOWN_CHOICES, Race, WhatIf, load_pairs
from ui2d import (BG, INK, MUTED, TEXT, TRACK, W, WAITING, card, chip, dot, hint, load_fonts, open_window, text,
                  toggle_fullscreen)
from visualize import draw_lanes

KEYS = "1-4 change a setting (or click) · R or Enter rerun · Space pause · Up/Down speed · F11 full screen · Esc back"
PANEL_W = 520
SETTINGS = (("lights", "Stoplights"), ("red", "Red-light length"), ("route", "Route"), ("shown", "Runs shown"))


def options(w: WhatIf, setting: str) -> list:
    return {"lights": w.light_choices(), "red": list(RED_CHOICES), "route": list(w.routes), "shown": list(SHOWN_CHOICES)}[setting]


def label(setting: str, value) -> str:
    return f"{value:g}x" if setting == "red" else str(value)


def short(settings: tuple) -> tuple[str, str]:
    route, lights, red, _ = settings
    return f"{lights} light{'' if lights == 1 else 's'} · {red:g}x", route


def draw_chart(screen, fonts, history: list[dict], rect) -> None:
    """Average and P90 after each rerun (last 6)."""
    x, y, w, h = card(screen, rect)
    text(screen, "How they moved", fonts["title"], TEXT, (x + 22, y + 16))
    for i, (name, color) in enumerate((("Average", TEXT), ("P90 (bad day)", WAITING))):
        lx = x + w - 380 + i * 160
        pygame.draw.line(screen, color, (lx, y + 33), (lx + 24, y + 33), 4)
        text(screen, name, fonts["small"], MUTED, (lx + 32, y + 21))
    points = history[-6:]
    values = [p[k] for p in points for k in ("mean_minutes", "p90_minutes")]
    lo, hi = min(values) - 0.2, max(values) + 0.2
    left, right, top, bottom = x + 110, x + w - 130, y + 76, y + h - 64
    for v in np.linspace(lo, hi, 4):
        vy = bottom - (v - lo) / (hi - lo) * (bottom - top)
        pygame.draw.line(screen, TRACK, (left, vy), (right, vy), 1)
        text(screen, f"{v:.1f}", fonts["small"], MUTED, (left - 12, vy), "midright")
    step = (right - left) / max(len(points) - 1, 1)
    for key, color in (("mean_minutes", TEXT), ("p90_minutes", WAITING)):
        pts = [(left + i * step if len(points) > 1 else (left + right) / 2, bottom - (p[key] - lo) / (hi - lo) * (bottom - top)) for i, p in enumerate(points)]
        if len(pts) > 1:
            pygame.draw.lines(screen, color, False, pts, 4)
        for px, py in pts:
            dot(screen, color, (px, py), 7)
        text(screen, f"{points[-1][key]:.2f}", fonts["medium"], color, (pts[-1][0] + 12, pts[-1][1]), "midleft")
    for i, p in enumerate(points):
        px = left + i * step if len(points) > 1 else (left + right) / 2
        top_line, route = short(p["settings"])
        text(screen, top_line, fonts["small"], TEXT if i == len(points) - 1 else MUTED, (px, bottom + 22), "center")
        text(screen, f"#{len(history) - len(points) + i + 1} · {route}", fonts["small"], MUTED, (px, bottom + 44), "center")


def draw(screen, fonts, w: WhatIf, race: Race, speed: float, paused: bool, chips: dict) -> None:
    screen.fill(BG)
    text(screen, "What-if", fonts["display"], TEXT, (40, 20))
    text(screen, "Change a setting, press R: main.py reruns 10,000 trips with it", fonts["body"], MUTED, (220, 34))
    chips.clear()

    # Settings panel, left.
    x, y = 40, 100
    card(screen, (x, y, PANEL_W, 520))
    for n, (setting, name) in enumerate(SETTINGS, start=1):
        sy = y + 24 + (n - 1) * 104
        text(screen, f"{n}", fonts["medium"], MUTED, (x + 24, sy))
        text(screen, name, fonts["medium"], TEXT, (x + 52, sy))
        cx = x + 24
        for value in options(w, setting):
            rect = chip(screen, fonts["small"], label(setting, value), (cx, sy + 38), getattr(w, setting) == value)
            chips[rect.topleft] = (rect, setting, value)
            cx = rect.right + 8
    by = y + 448
    pending = w.pending()
    card(screen, (x + 24, by, PANEL_W - 48, 52), TEXT if pending else TRACK, 14)
    text(screen, "Rerun 10,000 trips  (R)", fonts["medium"], INK if pending else MUTED, (x + PANEL_W / 2, by + 26), "center")

    # Result tiles under the settings.
    last, base = w.history[-1], w.history[0]
    ty = 664
    for i, (name, key, eta) in enumerate((("Average", "mean_minutes", "mean_eta"), ("P90 (bad day)", "p90_minutes", "p90_eta"))):
        tx = x + i * (PANEL_W // 2 + 6)
        card(screen, (tx, ty, PANEL_W // 2 - 6, 150))
        text(screen, name, fonts["small"], MUTED, (tx + 20, ty + 16))
        text(screen, f"{last[key]:.2f} min", fonts["display"], TEXT, (tx + 20, ty + 44))
        diff = last[key] - base[key]
        text(screen, f"ETA {last[eta]} · {diff:+.2f} vs #1", fonts["small"], MUTED, (tx + 20, ty + 108))
    if pending:
        dot(screen, WAITING, (x + 8, ty - 16), 6)
        text(screen, "Settings changed: press R to see the new numbers", fonts["small"], MUTED, (x + 22, ty - 28))

    # Cars on the chosen route, right; then the chart.
    rx = x + PANEL_W + 30
    route = race.runs[next(iter(race.runs))]
    head = text(screen, w.history[-1]["route"], fonts["title"], TEXT, (rx, 100))
    lights, red = last["settings"][1:3]
    text(screen, f"{route[0]['distance']:g} km · {lights} light{'' if lights == 1 else 's'} · red x{red:g} · {'paused' if paused else f'{speed:g}x'}",
         fonts["body"], MUTED, (head.right + 16, 104))
    km_px = (W - rx - 180) / route[0]["distance"]
    draw_lanes(screen, fonts, race, next(iter(race.runs)), 144, km_px, rx + 56)
    draw_chart(screen, fonts, w.history, (rx, 506, W - 40 - rx, 290))
    hint(screen, fonts, KEYS)


def run(screen, fonts, routes: dict, pairs: np.ndarray, speed: float = 30, seed: int | None = None) -> None:
    w, rng, paused, chips = WhatIf(routes, pairs), np.random.default_rng(seed), False, {}

    def new_race() -> Race:
        route, lights, red, shown = w.history[-1]["settings"]
        return Race({route: routes[route]}, pairs, rng, shown, red, lights)

    race, tick = new_race(), pygame.time.Clock()
    while True:
        dt = tick.tick(60) / 1000
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise SystemExit
            if toggle_fullscreen(event):
                continue
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                hit = next(((s, v) for rect, s, v in chips.values() if rect.collidepoint(event.pos)), None)
                if hit:
                    w.choose(*hit)
                elif pygame.Rect(64, 548, PANEL_W - 48, 52).collidepoint(event.pos):
                    w.rerun()
                    race = new_race()
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return
            if event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                w.cycle(SETTINGS[event.key - pygame.K_1][0])
            elif event.key in (pygame.K_r, pygame.K_RETURN):
                w.rerun()
                race = new_race()
            elif event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_UP:
                speed = min(speed * 2, 480)
            elif event.key == pygame.K_DOWN:
                speed = max(speed / 2, 1)
        if not paused:
            race.advance(dt, speed)
        draw(screen, fonts, w, race, speed, paused, chips)
        pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="What-if mode: change a setting and rerun main.py's simulation")
    parser.add_argument("--speed", type=float, default=30)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    routes, pairs = read_routes(ROUTES_FILE), load_pairs()[0]
    screen = open_window("What-if mode")
    try:
        run(screen, load_fonts(), routes, pairs, args.speed, args.seed)
    except SystemExit:
        pass
    pygame.quit()


if __name__ == "__main__":
    main()
