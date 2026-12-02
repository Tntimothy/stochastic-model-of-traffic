"""Pygame drawing shared by the 2D views. Pastel Blocks, dark; sized for a projector (no text under 17 px)."""
from __future__ import annotations

import pygame

from main import ROOT

W, H = 1600, 900
BG, SURFACE, TRACK, TEXT, MUTED, FAINT = "#0D0D0F", "#17171A", "#222226", "#ECEBE8", "#8A8A8A", "#55555A"
RED, GREEN, WAITING, SAGE, INK = "#E06A5A", "#8FBF88", "#EEDC9A", "#C3DDBF", "#1A1A1A"


def open_window(caption: str):
    """The window every 2D view draws into: 1600x900, scaled to fit, F11 for full screen."""
    pygame.init()
    screen = pygame.display.get_surface() or pygame.display.set_mode((W, H), pygame.SCALED)
    pygame.display.set_caption(caption)
    return screen


def load_fonts() -> dict:
    # Bundled Rubik / M PLUS Rounded 1c (assets/fonts), the same as the 3D views.
    fonts = ROOT / "assets" / "fonts"
    display, body, medium = fonts / "Rubik-Medium.ttf", fonts / "MPLUSRounded1c-Regular.ttf", fonts / "MPLUSRounded1c-Medium.ttf"
    return {
        "hero": pygame.font.Font(display, 64),
        "display": pygame.font.Font(display, 44),
        "title": pygame.font.Font(display, 28),
        "big": pygame.font.Font(display, 30),
        "body": pygame.font.Font(body, 21),
        "medium": pygame.font.Font(medium, 21),
        "small": pygame.font.Font(body, 18),
    }


def text(screen, s: str, font, color: str, pos, anchor: str = "topleft") -> pygame.Rect:
    surf = font.render(s, True, color)
    rect = surf.get_rect(**{anchor: pos})
    screen.blit(surf, rect)
    return rect


def card(screen, rect, color: str = SURFACE, radius: int = 18) -> pygame.Rect:
    rect = pygame.Rect(rect)
    pygame.draw.rect(screen, color, rect, border_radius=radius)
    return rect


def dot(screen, color: str, center, r: int = 7) -> None:
    pygame.draw.circle(screen, color, center, r)


def chip(screen, font, label: str, pos, on: bool) -> pygame.Rect:
    """Option chip: off-white when selected, gray otherwise."""
    surf = font.render(label, True, INK if on else MUTED)
    rect = pygame.Rect(pos, (surf.get_width() + 28, 40))
    pygame.draw.rect(screen, TEXT if on else TRACK, rect, border_radius=12)
    screen.blit(surf, surf.get_rect(center=rect.center))
    return rect


def cycle_bar(screen, rect, red: float, green: float, offset: float | None = None) -> None:
    """One signal cycle as a bar, red then green. With an arrival offset U: a marker at U and, if U lands
    in the red, a butter bracket for the wait R - U."""
    x, y, w, h = rect
    px = w / (red + green)
    pygame.draw.rect(screen, RED, (x, y, red * px, h), border_top_left_radius=6, border_bottom_left_radius=6)
    pygame.draw.rect(screen, GREEN, (x + red * px, y, green * px, h), border_top_right_radius=6, border_bottom_right_radius=6)
    if offset is not None:
        mx = x + offset * px
        if offset < red:
            pygame.draw.rect(screen, WAITING, (mx, y + h + 5, (red - offset) * px, 5), border_radius=2)
        pygame.draw.rect(screen, TEXT, (mx - 2, y - 6, 4, h + 12), border_radius=2)


CALLOUT_H = 164


def cycle_callout(screen, fonts, light: dict, x: float, y: float, width: int = 360, future: bool = False) -> pygame.Rect:
    """'Red 36s | Green 14s | Cycle 50s', where the car arrives in it, and the wait, with a line saying what the
    yellow means. future=True words it as a prediction for a car still on its way."""
    rect = card(screen, (x, y, width, CALLOUT_H), TRACK, 16)
    text(screen, f"Red {light['red']:.0f}s | Green {light['green']:.0f}s | Cycle {light['red'] + light['green']:.0f}s", fonts["medium"], TEXT, (x + 16, y + 10))
    text(screen, f"{'Will arrive' if future else 'Arrived'} at second {light['offset']:.0f} of the cycle", fonts["small"], MUTED, (x + 16, y + 40))
    cycle_bar(screen, (x + 16, y + 74, width - 32, 14), light["red"], light["green"], light["offset"])
    waited = round(light["wait"]) > 0
    if waited:
        explain = f"Yellow = red left when it {'gets' if future else 'got'} there"
    else:
        explain = f"{'Lands' if future else 'Landed'} on green: drives straight through"
    text(screen, explain, fonts["small"], WAITING if waited else GREEN, (x + 16, y + 100))
    dot(screen, WAITING if waited else GREEN, (x + 22, y + 141), 6)
    verb = "Will wait" if future else "Wait"
    text(screen, f"{verb}: {light['wait']:.0f}s" if waited else "Green: no wait", fonts["medium"], TEXT, (x + 36, y + 128))
    return rect


def hint(screen, fonts, keys: str) -> None:
    text(screen, keys, fonts["small"], MUTED, (40, H - 40))


def toggle_fullscreen(event) -> bool:
    if event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
        pygame.display.toggle_fullscreen()
        return True
    return False
