"""Drawing primitives on one frame, in RammpUI's style. A layer gets a Canvas and the frame's
Layout and draws with these (or with cv2 / numpy on `canvas.img` directly).

Every size argument is in px of a 720 px tall frame (style.NOMINAL_H); `canvas.px(v)` scales it to
this frame. Colours are RGB tokens from style; `canvas.c(rgb)` converts to the frame's channel
order. Shapes are cv2 (anti-aliased), text is PIL rendered once per (string, size) and alpha
blended. Arrows in hint text ("<", ">", "^", "v" as separate words) are drawn as triangles: the
font has none.
"""

from __future__ import annotations

import cv2
import numpy as np

from .style import (
    BAND,
    DARK_TEXT,
    ITEM_BLUE,
    LETTERBOX,
    NOMINAL_H,
    ROLE_EXIT,
    ROLE_SCAN,
    ROLE_SELECTED,
    WHITE,
    text_alpha,
)

ARROWS = ("<", ">", "^", "v")  # hint words drawn as triangles

_SPRITES: dict = {}  # (h, w, bgr) -> (the scan line's glow, rows above its core)


class Canvas:
    """One frame (`img`, H x W x 3 uint8, drawn in place) and its channel order."""

    def __init__(self, img: np.ndarray, bgr: bool):
        self.img = img
        self.h, self.w = img.shape[:2]
        self.s = self.h / NOMINAL_H
        self.bgr = bgr

    def c(self, rgb) -> tuple:
        """An RGB colour in the frame's channel order."""
        return tuple(int(v) for v in (rgb[::-1] if self.bgr else rgb))

    def px(self, v) -> int:
        """`v` px at 720 px tall, in this frame's px (at least 1)."""
        return max(1, int(round(v * self.s)))

    # ---------------------------------------------------------------- shapes

    def fill(self, x0, y0, x1, y1, rgb) -> None:
        """An opaque rectangle [x0, x1) x [y0, y1), clipped to the frame."""
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), self.w), min(int(y1), self.h)
        if x1 > x0 and y1 > y0:  # cv2: ~10x faster than numpy broadcasting a colour tuple
            cv2.rectangle(self.img, (x0, y0), (x1 - 1, y1 - 1), self.c(rgb), -1)

    def shade(self, x0, y0, x1, y1, rgb, alpha: float) -> None:
        """A translucent rectangle: `rgb` blended over [x0, x1) x [y0, y1) with opacity `alpha`
        (dimming, a bar's track)."""
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), self.w), min(int(y1), self.h)
        if x1 > x0 and y1 > y0:
            roi = self.img[y0:y1, x0:x1]
            solid = np.empty_like(roi)
            solid[:] = self.c(rgb)
            cv2.addWeighted(solid, float(alpha), roi, 1.0 - float(alpha), 0.0, dst=roi)

    def tint(self, mask: np.ndarray, x: int, y: int, rgb, alpha: float) -> None:
        """`rgb` blended with opacity `alpha` over the pixels where `mask` (bool or uint8 coverage,
        h x w) is set, its top-left at frame (x, y); clipped to the frame. For a source-sized mask,
        layout.resample(mask, cv2.INTER_NEAREST) placed at layout.shown[:2]."""
        h, w = mask.shape[:2]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, self.w), min(y + h, self.h)
        if x1 <= x0 or y1 <= y0:
            return
        m = mask[y0 - y : y1 - y, x0 - x : x1 - x]
        a = m.astype(np.float32) * (1.0 / 255.0) if m.dtype == np.uint8 else m.astype(np.float32)
        a = a[..., None] * float(alpha)
        roi = self.img[y0:y1, x0:x1]
        roi[:] = (roi * (1.0 - a) + np.array(self.c(rgb), np.float32) * a).astype(np.uint8)

    def band(self, y0, y1, rgb=BAND) -> None:
        """A full-width band [y0, y1)."""
        self.fill(0, y0, self.w, y1, rgb)

    def round_rect(self, x0, y0, x1, y1, r, rgb, thickness=-1) -> None:
        """A rectangle with rounded corners (radius r), filled (thickness -1) or outlined."""
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        r = int(max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2)))
        c = self.c(rgb)
        if thickness < 0:
            cv2.rectangle(self.img, (x0 + r, y0), (x1 - r, y1), c, -1)
            cv2.rectangle(self.img, (x0, y0 + r), (x1, y1 - r), c, -1)
            for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
                cv2.circle(self.img, (cx, cy), r, c, -1, cv2.LINE_AA)
            return
        t = int(thickness)
        cv2.line(self.img, (x0 + r, y0), (x1 - r, y0), c, t, cv2.LINE_AA)
        cv2.line(self.img, (x0 + r, y1), (x1 - r, y1), c, t, cv2.LINE_AA)
        cv2.line(self.img, (x0, y0 + r), (x0, y1 - r), c, t, cv2.LINE_AA)
        cv2.line(self.img, (x1, y0 + r), (x1, y1 - r), c, t, cv2.LINE_AA)
        for (cx, cy), a0 in (
            ((x0 + r, y0 + r), 180),
            ((x1 - r, y0 + r), 270),
            ((x1 - r, y1 - r), 0),
            ((x0 + r, y1 - r), 90),
        ):
            cv2.ellipse(self.img, (cx, cy), (r, r), 0, a0, a0 + 90, c, t, cv2.LINE_AA)

    def poly(self, points, rgb) -> None:
        """A filled convex polygon (anti-aliased), points in frame px."""
        cv2.fillConvexPoly(self.img, np.array(points, np.int32), self.c(rgb), cv2.LINE_AA)

    def arrow(self, token: str, x, y_mid, size: int, rgb) -> None:
        """One of ARROWS as a triangle `size` px wide, its left at x, centred on y_mid."""
        x, y_mid, a = int(x), int(y_mid), int(size)
        top, bot, mid_x = y_mid - a // 2, y_mid + a // 2, x + a // 2
        pts = {
            "<": [(x, y_mid), (x + a, top), (x + a, bot)],
            ">": [(x + a, y_mid), (x, top), (x, bot)],
            "^": [(mid_x, top), (x, bot), (x + a, bot)],
            "v": [(mid_x, bot), (x, top), (x + a, top)],
        }[token]
        self.poly(pts, rgb)

    # ---------------------------------------------------------------- text

    def blit(self, alpha, x, y, rgb, split=None, rgb2=None) -> None:
        """Text coverage `alpha` (style.text_alpha) at (x, y) top-left in colour rgb (left of
        column `split`: rgb2 when given), clipped to the frame."""
        h, w = alpha.shape
        x, y = int(round(x)), int(round(y))
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, self.w), min(y + h, self.h)
        if x1 <= x0 or y1 <= y0:
            return
        a = alpha[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32)[..., None] * (1 / 255.0)
        roi = self.img[y0:y1, x0:x1]
        col = np.empty((1, x1 - x0, 3), np.float32)
        col[:] = self.c(rgb)
        if split is not None and rgb2 is not None:
            k = int(min(max(split - x0, 0), x1 - x0))
            col[:, :k] = self.c(rgb2)
        roi[:] = (roi * (1.0 - a) + col * a).astype(np.uint8)

    def text_size(self, text: str, px: int) -> tuple[int, int]:
        """(width, height) of `text` at `px` frame px."""
        a = text_alpha(text, int(px))
        return a.shape[1], a.shape[0]

    def text(self, text: str, x, y, px: int, rgb=WHITE) -> tuple[int, int]:
        """`text` at `px` frame px, its top-left at (x, y); returns its (width, height)."""
        a = text_alpha(text, int(px))
        self.blit(a, x, y, rgb)
        return a.shape[1], a.shape[0]

    def text_line(self, text, x, band_h, px, rgb, y0=0) -> None:
        """`text` left at x, centred vertically in the band from y0, band_h tall."""
        a = text_alpha(text, int(px))
        self.blit(a, x, y0 + (band_h - a.shape[0]) / 2.0, rgb)

    def fit_px(self, text: str, px: int, max_w) -> int:
        """`px` shrunk (by 10% steps) until `text` fits in `max_w` px."""
        while px > 8 and self.text_size(text, px)[0] > max_w:
            px = int(px * 0.9)
        return px

    def centred(self, text, y0, y1, px=40, rgb=WHITE) -> None:
        """`text` centred in the full-width band [y0, y1), shrunk to fit its width. `px`: at 720."""
        px = self.fit_px(text, self.px(px), self.w - 2 * self.px(24))
        w, h = self.text_size(text, px)
        self.blit(text_alpha(text, px), (self.w - w) / 2.0, y0 + (y1 - y0 - h) / 2.0, rgb)

    def pill(self, text, x, y, px, fill=ITEM_BLUE, ink=WHITE, pad=(14, 5)):
        """A rounded pill with `text` (px: frame px) and its top-left at (x, y); pad: (x, y) at
        720. Returns the pill's (x0, y0, x1, y1)."""
        tw, th = self.text_size(text, px)
        padx, pady = self.px(pad[0]), self.px(pad[1])
        pw, ph = tw + 2 * padx, th + 2 * pady
        self.round_rect(x, y, x + pw, y + ph, ph // 2, fill)
        self.blit(text_alpha(text, px), x + padx, y + pady, ink)
        return x, y, x + pw, y + ph

    # ---------------------------------------------------------------- hint text (words + arrows)

    def word_width(self, token, px) -> int:
        return int(px * 0.62) if token in ARROWS else self.text_size(token, px)[0]

    def hint_width(self, text, px) -> int:
        """The width of a hint ("< > item"): words and arrows, `px` frame px."""
        tokens = text.split()
        gap = int(px * 0.3)
        return sum(self.word_width(t, px) for t in tokens) + gap * (len(tokens) - 1)

    def hint(self, text, x, y0, y1, px, rgb=WHITE, split=None, rgb2=None):
        """A hint at x, centred in rows [y0, y1); words left of column `split` in rgb2. Returns
        the x after it."""
        gap = int(px * 0.3)
        y_mid = (y0 + y1) // 2
        for t in text.split():
            tw = self.word_width(t, px)
            if t in ARROWS:
                a = int(px * 0.62)
                use = (
                    rgb2 if (split is not None and rgb2 is not None and x + a / 2 < split) else rgb
                )
                self.arrow(t, int(x), y_mid, a, use)
            else:
                alpha = text_alpha(t, px)
                self.blit(alpha, x, y_mid - alpha.shape[0] / 2.0, rgb, split, rgb2)
            x += tw + gap
        return x

    def hints(self, hints, y0, y1, px=34) -> None:
        """The hints across the band [y0, y1), every one whole: shrunk until they fit, the space
        shared out evenly. `px`: at 720."""
        if not hints:
            return
        px = self.px(px)
        margin = self.px(16)
        while px > 8:
            widths = [self.hint_width(t, px) for t in hints]
            if sum(widths) + margin * (len(hints) + 1) <= self.w:
                break
            px = int(px * 0.92)
        widths = [self.hint_width(t, px) for t in hints]
        space = max(self.w - sum(widths), 0) / (len(hints) + 1)
        x = space
        for text, w in zip(hints, widths, strict=True):
            self.hint(text, x, y0, y1, px)
            x += w + space

    def countdown(self, text, fraction, y0, y1, px=36) -> None:
        """A hold-to-confirm countdown in the band [y0, y1): it fills yellow from the left by
        `fraction`; `text` (hint words, arrows allowed) in the middle, dark where on yellow."""
        f = min(max(float(fraction), 0.0), 1.0)
        split = int(round(self.w * f))
        if split > 0:
            self.fill(0, y0, split, y1, ROLE_EXIT)
        px = self.px(px)
        w = self.hint_width(text, px)
        self.hint(text, (self.w - w) / 2.0, y0, y1, px, WHITE, split, DARK_TEXT)

    # ---------------------------------------------------------------- the image area

    def image(self, src: np.ndarray, layout) -> None:
        """The area letterboxed and the source region drawn into `layout.shown`."""
        self.fill(*layout.area, LETTERBOX)
        x0, y0, x1, y1 = layout.shown
        self.img[y0:y1, x0:x1] = layout.resample(src)

    def scan_line(self, phase: float, layout) -> None:
        """The golden scanning line at `phase` in [0, 1) down the shown image, its light added
        (saturating) onto only the rows it covers."""
        x0, y0, x1, y1 = layout.shown
        h, w = y1 - y0, x1 - x0
        sprite, trail = _scan_sprite(h, w, self.bgr)
        top = int(round((phase % 1.0) * (h - 1))) - trail
        a, b = max(top, 0), min(top + sprite.shape[0], h)
        if b > a:
            roi = self.img[y0 + a : y0 + b, x0:x1]
            self.img[y0 + a : y0 + b, x0:x1] = cv2.add(roi, sprite[a - top : b - top])

    def box(self, xyxy, label, selected, layout) -> None:
        """A rounded box (frame px) and its label pill (above the box, or inside its top when
        there is no room), both kept inside the shown image. Selected: yellow, dark text,
        thicker; else blue, white text. Skipped when wholly off the shown image."""
        ax0, ay0, ax1, ay1 = layout.shown
        x0, x1 = sorted((xyxy[0], xyxy[2]))
        y0, y1 = sorted((xyxy[1], xyxy[3]))
        if x1 < ax0 or y1 < ay0 or x0 > ax1 - 1 or y0 > ay1 - 1:
            return
        t = self.px(6 if selected else 4)
        e = t // 2 + 1  # the outline's half width: it stays inside the image too
        x0, x1 = (min(max(v, ax0 + e), ax1 - 1 - e) for v in (x0, x1))
        y0, y1 = (min(max(v, ay0 + e), ay1 - 1 - e) for v in (y0, y1))
        colour = ROLE_SELECTED if selected else ITEM_BLUE
        ink = DARK_TEXT if selected else WHITE
        self.round_rect(x0, y0, x1, y1, self.px(10), colour, t)
        if not label:
            return
        px = self.px(32 if selected else 28)
        tw, th = self.text_size(label, px)
        padx, pady = self.px(14), self.px(5)
        pw, ph = tw + 2 * padx, th + 2 * pady
        tx = min(max(x0 - t / 2, ax0), max(ax1 - pw, ax0))
        ty = y0 - t / 2 - ph - self.px(4)  # above the box ...
        if ty < ay0:
            ty = y0 + t  # ... or just inside its top
        ty = min(ty, max(ay1 - ph, ay0))
        self.pill(label, tx, ty, px, colour, ink)

    def message_pill(self, text, layout) -> None:
        """A slate pill with `text`, centred at the top of the shown image."""
        x0, y0, x1, _ = layout.shown
        px = self.fit_px(text, self.px(32), (x1 - x0) - 2 * self.px(40))
        tw, _ = self.text_size(text, px)
        pw = tw + 2 * self.px(22)
        self.pill(text, (x0 + x1 - pw) / 2.0, y0 + self.px(16), px, BAND, WHITE, pad=(22, 10))


def _scan_sprite(h: int, w: int, bgr: bool):
    """The scanning line's light, made once per area size: a golden core with a soft bloom below
    it and a longer fading trail above it (it sweeps down), as uint8 light to add on."""
    key = (h, w, bgr)
    if key not in _SPRITES:
        s = h / 480.0
        trail, below, core = max(4, int(90 * s)), max(2, int(16 * s)), max(1, int(1.5 * s))
        dy = np.arange(-trail, below + 1, dtype=np.float32)
        a = np.where(
            dy < 0,
            0.10 * np.exp(dy / (trail / 2.5)) + 0.45 * np.exp(dy / (5.0 * s + 1.0)),
            0.55 * np.exp(-dy / (4.0 * s + 1.0)),
        )
        a[np.abs(dy) <= core] = 1.0
        rgb = np.array(ROLE_SCAN[::-1] if bgr else ROLE_SCAN, np.float32)
        col = np.clip(a[:, None] * rgb[None, :], 0, 255).astype(np.uint8)
        sprite = np.ascontiguousarray(np.broadcast_to(col[:, None, :], (len(a), w, 3)))
        _SPRITES[key] = (sprite, trail)
    return _SPRITES[key]
