"""RammpUI's look: colour tokens and the roles they play, text sizes, the font, contrast, and text
rendered once per (string, size). docs/STYLE_GUIDE.md has the rules these values serve.

Colours are RGB. Each token says where it comes from: "sampled" means sampled from the live
RammpUI on 2026-12-08 (the fridge shelf view's feed was styled from it); a file path means RammpUI's
source (ramms-ui, `Source/RammsUI/...`). Draw with the ROLE_* names (what a colour is for) rather
than the tokens or raw values, so every engine's frame looks like part of the same UI. Drawing code
converts to BGR itself when the frame is BGR (`Canvas.c`).

Text is drawn with PIL in Lexend SemiBold (bundled, SIL OFL 1.1: fonts/OFL-Lexend.txt) by
default: RammpUI's HUD uses Lexend, so the feed reads as part of it. Quicksand Bold, the fridge
shelf view's original font, is bundled too (fonts/OFL.txt) and chosen with
`set_font("quicksand")` or RAMMS_UI_FONT=quicksand. Missing files
fall back to DejaVu Sans Bold, then PIL's bitmap font. Each (string, size) is rasterised once and
cached as a uint8 coverage mask, so a frame that repeats its texts costs no font work.
"""

from __future__ import annotations

import os
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

RGB = tuple[int, int, int]

# ---------------------------------------------------------------- colour tokens (RGB)
# The fridge shelf view's feed: the main palette.

BAND: RGB = (0x49, 0x54, 0x6E)  # sampled: panel slate; the title and info bands, message pills
LETTERBOX: RGB = (0x2E, 0x34, 0x45)  # sampled: around the image where it does not fill its area
ITEM_BLUE: RGB = (0x4B, 0x6A, 0xB3)  # sampled; = RAMMS_Button, RammsSettingsTheme.h Accent()
ACCENT_YELLOW: RGB = (0xF4, 0xB2, 0x31)  # sampled: the selected box, a countdown's fill
DARK_TEXT: RGB = (0x30, 0x37, 0x48)  # sampled: text on yellow
WHITE: RGB = (255, 255, 255)  # sampled; = RammsSettingsTheme.h TextPrimary()
SCAN_GOLD: RGB = (0xFF, 0xC2, 0x3D)  # the fridge feed's scanning line core (golden, glowing)

# RammpUI's HUD (Source/RammsUI/Private/UI/RammsSettingsTheme.h: RammpUI runs with no
# URammsUIStyle theme, and that header takes its values from the HUD's own assets).

ACCENT_HOVER: RGB = (0x60, 0x80, 0xCC)  # RammsSettingsTheme.h AccentHover(): the lighter blue
ACCENT_PRESSED: RGB = (0x3E, 0x59, 0x98)  # RammsSettingsTheme.h AccentPressed()
TEXT_SECONDARY: RGB = (0xB7, 0xC0, 0xD6)  # RammsSettingsTheme.h TextSecondary()
TEXT_MUTED: RGB = (0x8C, 0x96, 0xB0)  # RammsSettingsTheme.h TextMuted(); not for text in a feed
SUCCESS: RGB = (0x4C, 0xC2, 0x78)  # RammsSettingsTheme.h StatusActive(): working, done
WARNING: RGB = (0xE8, 0xB2, 0x40)  # RammsSettingsTheme.h StatusIdle(): waiting, stale
ERROR: RGB = (0xEB, 0x57, 0x57)  # RammsSettingsTheme.h StatusError(): failed (a dot, never a fill)
OFF: RGB = (0x76, 0x80, 0x9A)  # RammsSettingsTheme.h StatusOff(): not running
DANGER: RGB = (0xC8, 0x3C, 0x3C)  # RammsSettingsTheme.h Danger(): a red fill under white text
PANEL_NAVY: RGB = (0x2E, 0x39, 0x59)  # RammsSettingsTheme.h CardTint() (linear) as sRGB

# Aliases: RammpUI's names for the status colours.
ACTIVE, IDLE = SUCCESS, WARNING

# ---------------------------------------------------------------- roles: what a colour is for

ROLE_SURFACE = BAND  # the title and info bands, message pills
ROLE_BACKDROP = LETTERBOX  # behind the image, a bar's track
ROLE_TEXT = WHITE  # text on the surface, the backdrop, an item or DANGER
ROLE_TEXT_SECONDARY = TEXT_SECONDARY  # quieter text, on the backdrop only (4.15:1 on BAND)
ROLE_TEXT_ON_ACCENT = DARK_TEXT  # text on yellow (and on SUCCESS / WARNING)
ROLE_ITEM = ITEM_BLUE  # something the user could choose: unselected boxes and their pills
ROLE_SELECTED = ACCENT_YELLOW  # THE one thing the user's input acts on now
ROLE_EXIT = ACCENT_YELLOW  # a hold-to-exit countdown's fill: the user's input, while held
ROLE_PROGRESS = ACCENT_HOVER  # a progress bar's fill (the system working, not the user)
ROLE_PROGRESS_TRACK = LETTERBOX  # its track; the fill is 3.2:1 on it
ROLE_SCAN = SCAN_GOLD  # the scanning line, only while nothing is selectable
ROLE_DANGER = DANGER  # a red fill that needs white text on it

# Text and background pairs the style guide recommends, each >= 4.5:1 (WCAG AA, normal text).
TEXT_PAIRS: tuple[tuple[str, str], ...] = (
    ("WHITE", "BAND"),
    ("WHITE", "LETTERBOX"),
    ("WHITE", "PANEL_NAVY"),
    ("WHITE", "ITEM_BLUE"),
    ("WHITE", "ACCENT_PRESSED"),
    ("WHITE", "DANGER"),
    ("DARK_TEXT", "ACCENT_YELLOW"),
    ("DARK_TEXT", "SUCCESS"),
    ("DARK_TEXT", "WARNING"),
    ("TEXT_SECONDARY", "LETTERBOX"),
    ("TEXT_SECONDARY", "PANEL_NAVY"),
)
# Pairs that look tempting and are under 4.5:1: never text on these.
NOT_TEXT_PAIRS: tuple[tuple[str, str], ...] = (
    ("WHITE", "ACCENT_YELLOW"),
    ("WHITE", "ERROR"),
    ("WHITE", "ACCENT_HOVER"),
    ("WHITE", "OFF"),
    ("WHITE", "SUCCESS"),
    ("TEXT_SECONDARY", "BAND"),
    ("TEXT_MUTED", "BAND"),
    ("TEXT_MUTED", "LETTERBOX"),
)
# Marks (not text) and what they sit on; WCAG 1.4.11 asks 3:1 for a mark that carries meaning.
MARK_PAIRS: tuple[tuple[str, str], ...] = (
    ("ACCENT_YELLOW", "BAND"),
    ("ACCENT_YELLOW", "LETTERBOX"),
    ("ACCENT_HOVER", "LETTERBOX"),
    ("ITEM_BLUE", "LETTERBOX"),
    ("SUCCESS", "BAND"),
    ("WARNING", "BAND"),
    ("ERROR", "BAND"),
    ("OFF", "BAND"),
)

NOMINAL_H = 720.0  # every size in this package is in px of a 720 px tall frame, then scaled

# ---------------------------------------------------------------- text sizes (px at 720)
# The sizes canvas.py and render.py draw at.

TEXT_TITLE = 40  # the title band
TEXT_COUNTDOWN = 36  # a countdown's words
TEXT_HINT = 34  # the info band's hints (shrunk to fit, never below TEXT_MIN by choice)
TEXT_MESSAGE = 32  # the message pill
TEXT_LABEL_SELECTED = 32  # the selected box's pill
TEXT_LABEL = 28  # a box's pill
TEXT_MIN = 28  # the smallest text the driver must read (docs/STYLE_GUIDE.md, "Text")
BAND_H = 78  # the title and info bands' height

# ---------------------------------------------------------------- contrast


def luminance(rgb) -> float:
    """WCAG 2 relative luminance of an sRGB colour (0..255 per channel)."""

    def lin(v):
        c = v / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(v) for v in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b) -> float:
    """WCAG 2 contrast ratio of two colours (1..21); order does not matter."""
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def token(name: str) -> RGB:
    """A colour token by name ("BAND", "ROLE_ITEM", ...)."""
    value = globals().get(name)
    if not (isinstance(value, tuple) and len(value) == 3):
        raise KeyError(f"no colour token {name!r}")
    return value


def hex_of(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb[:3])


# ---------------------------------------------------------------- fonts and text

FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONT_FILES = {
    "lexend": FONT_DIR / "Lexend-SemiBold.ttf",  # RammpUI's font (RammsSettingsTheme.h Lexend())
    "quicksand": FONT_DIR / "Quicksand-Bold.ttf",  # the fridge shelf view's first font
}
DEFAULT_FONT = "lexend"  # the owner's choice (2026-12-08): one font with RammpUI's HUD
FONT_ENV = "RAMMS_UI_FONT"  # read at import; set_font() sets it so worker processes follow
FALLBACK_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
FONTS = (FONT_FILES[DEFAULT_FONT], FALLBACK_FONT)  # the default chain (kept for old callers)


def _choice_from_env() -> str:
    name = os.environ.get(FONT_ENV, DEFAULT_FONT).strip().lower() or DEFAULT_FONT
    if name not in FONT_FILES:
        warnings.warn(f"{FONT_ENV}={name!r} is not one of {sorted(FONT_FILES)}", stacklevel=2)
        return DEFAULT_FONT
    return name


_choice = _choice_from_env()


def set_font(name: str) -> None:
    """Draw text in `name` ("lexend", the default, or "quicksand") from now on. Also sets
    RAMMS_UI_FONT, so a ProcessRenderer started after this call draws in it too; one already
    running keeps its font. Clears the text cache."""
    global _choice
    key = name.strip().lower()
    if key not in FONT_FILES:
        raise ValueError(f"unknown font {name!r}: one of {sorted(FONT_FILES)}")
    os.environ[FONT_ENV] = key
    if key != _choice:
        _choice = key
        font.cache_clear()
        text_alpha.cache_clear()


def font_choice() -> str:
    """The chosen font's key ("lexend" or "quicksand")."""
    return _choice


def _chain() -> tuple[Path, ...]:
    return (FONT_FILES[_choice], FALLBACK_FONT)


@lru_cache(maxsize=32)
def font(px: int):
    """The UI font at `px` pixels (a PIL font)."""
    from PIL import ImageFont

    for path in _chain():
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), px)
            except OSError:
                continue
    return ImageFont.load_default()


def font_name() -> str:
    """The font text is drawn in (for a log line)."""
    return next((p.name for p in _chain() if p.is_file()), "PIL's default bitmap font")


@lru_cache(maxsize=1024)
def text_alpha(text: str, px: int) -> np.ndarray:
    """The text's coverage (uint8, h x w, read-only): one line, as tall as the font's ascent +
    descent so texts of one size line up. Cached per (text, px)."""
    from PIL import Image, ImageDraw

    f = font(px)
    x0, _, x1, _ = f.getbbox(text)
    try:
        ascent, descent = f.getmetrics()
    except AttributeError:  # the bitmap fallback
        ascent, descent = px, 0
    img = Image.new("L", (max(1, x1 - x0), max(1, ascent + descent)), 0)
    ImageDraw.Draw(img).text((-x0, 0), text, font=f, fill=255)
    out = np.asarray(img, dtype=np.uint8)
    out.setflags(write=False)
    return out
