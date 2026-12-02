"""One launcher for the presentation: a main menu with the three modes, in 2D (pygame) or 3D (Blender).

  python demo.py

1 STOPLIGHT LAB   one real stoplight: the cycle each car lands in, its wait, the Zurich data
2 ROUTE RACE      Local streets vs Highway: trip time, ETA, running average and P90 vs main.py
3 WHAT-IF MODE    change lights / red length / route, rerun 10,000 trips, see the effect
Esc in a mode comes back here; Esc here quits. In 3D, Esc in Blender closes it and comes back.
"""
from __future__ import annotations

import subprocess
from datetime import date, datetime

import pygame

import intersection
import live_3d
import visualize
import whatif
from main import RAW, ROUTES_FILE, read_routes
from trips import load_pairs, zurich_stats
from ui2d import BG, INK, MUTED, SURFACE, TEXT, TRACK, W, card, chip, hint, load_fonts, open_window, text, toggle_fullscreen

MODES = [
    ("Stoplight lab", "Focus on one stoplight", ["The real Zurich intersection", "Each car: its cycle, arrival, wait", "Why long cycles get picked more"]),
    ("Route race", "Focus on the trip", ["Local streets vs Highway", "Trip time, delay and ETA, live", "Running average vs 10,000 runs"]),
    ("What-if", "Change a setting, see the effect", ["Stoplights, red length, route", "Rerun main.py's 10,000 trips", "Chart of how the numbers moved"]),
]
LAB_DAY, LAB_START = date(2019, 1, 8), "07:00"


def draw_menu(screen, fonts, three_d: bool, hover: int | None, buttons: list, toggle: list, note: str) -> None:
    screen.fill(BG)
    text(screen, "Stochastic traffic model", fonts["hero"], TEXT, (W / 2, 150), "center")
    text(screen, "How much time do red lights add to a trip?", fonts["body"], MUTED, (W / 2, 214), "center")
    toggle.clear()
    tx = W / 2 - 90
    for i, label in enumerate(("2D", "3D")):
        rect = chip(screen, fonts["medium"], f"  {label}  ", (tx, 262), three_d == bool(i))
        toggle.append(rect)
        tx = rect.right + 10
    buttons.clear()
    bw, bh, gap = 460, 380, 30
    x0 = (W - 3 * bw - 2 * gap) / 2
    for i, (name, tagline, lines) in enumerate(MODES):
        rect = card(screen, (x0 + i * (bw + gap), 340, bw, bh), TRACK if hover == i else SURFACE, 24)
        buttons.append(rect)
        card(screen, (rect.x + 30, rect.y + 30, 56, 56), TEXT, 16)
        text(screen, str(i + 1), fonts["title"], INK, (rect.x + 58, rect.y + 58), "center")
        text(screen, name, fonts["display"], TEXT, (rect.x + 30, rect.y + 110))
        text(screen, tagline, fonts["body"], MUTED, (rect.x + 30, rect.y + 170))
        for j, line in enumerate(lines):
            text(screen, line, fonts["body"], TEXT, (rect.x + 30, rect.y + 236 + j * 38))
    if note:
        text(screen, note, fonts["body"], TEXT, (W / 2, 770), "center")
    hint(screen, fonts, "1-3 open a mode · D switch 2D / 3D · F11 full screen · Esc quit")


def main() -> None:
    screen = open_window("Stochastic traffic model")
    fonts = load_fonts()
    draw_menu(screen, fonts, False, None, [], [], "Loading the model...")
    pygame.display.flip()
    routes, (pairs, coverage) = read_routes(ROUTES_FILE), load_pairs()
    stats, lab = zurich_stats(pairs, coverage), None
    three_d, note, buttons, toggle, tick = False, "", [], [], pygame.time.Clock()

    def open_mode(i: int) -> str:
        nonlocal lab
        if three_d:
            draw_menu(screen, fonts, three_d, None, buttons, toggle, "Opening Blender... the 3D view runs in its own window. Esc there comes back here.")
            pygame.display.flip()
            try:
                process = live_3d.launch(["lab", "race", "whatif"][i])
            except (RuntimeError, subprocess.CalledProcessError) as error:
                return f"Couldn't open the 3D view: {error}"
            while process.poll() is None:  # keep this window responsive while Blender is open
                pygame.event.pump()
                tick.tick(10)
            pygame.event.clear()
            return ""
        if i == 0:
            if not any(RAW.glob("intersection_data_set_*.csv")):
                return "Stoplight lab needs the four raw Zurich CSVs in data/raw/ (see README)."
            if lab is None:
                draw_menu(screen, fonts, three_d, None, buttons, toggle, "Loading the Zurich signal log...")
                pygame.display.flip()
                lab = intersection.load_window(LAB_DAY, LAB_START)
            intersection.run(screen, fonts, lab, datetime.combine(LAB_DAY, datetime.strptime(LAB_START, "%H:%M").time()), stats)
        elif i == 1:
            visualize.run(screen, fonts, routes, pairs)
        else:
            whatif.run(screen, fonts, routes, pairs)
        pygame.display.set_caption("Stochastic traffic model")
        return ""

    try:
        while True:
            tick.tick(60)
            hover = next((i for i, rect in enumerate(buttons) if rect.collidepoint(pygame.mouse.get_pos())), None)
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    raise SystemExit
                if toggle_fullscreen(event):
                    continue
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    note = open_mode(event.key - pygame.K_1)
                elif event.type == pygame.KEYDOWN and event.key in (pygame.K_d, pygame.K_TAB):
                    three_d = not three_d
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if hover is not None:
                        note = open_mode(hover)
                    for i, rect in enumerate(toggle):
                        if rect.collidepoint(event.pos):
                            three_d = bool(i)
            draw_menu(screen, fonts, three_d, hover, buttons, toggle, note)
            pygame.display.flip()
    except SystemExit:
        pygame.quit()


if __name__ == "__main__":
    main()
