"""Progress: how far an action has got, on RammpUI's side panel and on the overlay feed.

Panel side (the native bar RammpUI draws from `panel_json["progress"]`):

    panel_progress(fraction, scale=FRACTION, phase=, message=, pausable=)  the panel's dict
    Steps(names, expected_s)       a multi-step action: "2 of 4: Detecting", its overall fraction
    StageTimer(steps)              stage start times -> an estimated fraction that never goes back

Feed side (layers, drawn by render(); picklable frozen dataclasses, pure in their fields):

    ProgressBar(fraction, text)    a determinate bar: in the info band, or slim at the image's foot
    Shimmer(phase, text)           an indeterminate bar: a highlight sweeping along the track
    WaitPill(text, elapsed_s)      "Waiting for SAM 3 · 4 s" with a spinner, so a wait never looks
                                   frozen
    Checklist(steps, current)      done / current / to do, on a card at the image's top-left

Estimating (pure):

    eased(elapsed_s, expected_s)   one stage's fraction from its elapsed and expected time: about
                                   proportional until the expected time, then slower and slower,
                                   never reaching 1 (only the stage really ending does that)
    estimate(stage, elapsed_s, expected_s)   the same over a sequence of stages
    elapsed_label(s)               "4 s", "1 min 05 s"

Scale: everything here takes and returns FRACTIONS (0 to 1). Only panel_progress() converts, to
the scale named by its required `scale` argument: FRACTION (0-1, the bridge schema's and
UProgressBar's) or PERCENT (0-100, what the orchestrator's fridge_ui_demo mock sends to a widget
bound to a 0-100 field). Nothing between the engine and the widget rescales.

The scan line (Overlay.scanning) stays the "the camera is looking" indicator; nothing here
duplicates it.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from . import style
from .render import Z_BANDS, Z_LAYER

# ---------------------------------------------------------------- the panel's progress dict

FRACTION = "fraction"  # pct in 0.0-1.0: rammp-UI-bridge USER_INPUT_JSON_SCHEMA.md 6.4
PERCENT = "percent"  # pct in 0-100: the fridge_ui_demo mock's widget
SCALES = {FRACTION: 1.0, PERCENT: 100.0}


def check_fraction(fraction, name: str = "fraction") -> float:
    """`fraction` as a float in [0, 1] (rounding noise of 1e-9 clamped), else ValueError (or
    TypeError for a bool or a non-number). A value in (1, 100] is named as a likely percentage."""
    if isinstance(fraction, bool) or not isinstance(
        fraction, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a number, got {type(fraction).__name__}")
    f = float(fraction)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {f}")
    if f < -1e-9 or f > 1.0 + 1e-9:
        hint = (
            "; it looks like a percentage: pass a 0-1 fraction and let `scale` convert"
            if 1.0 < f <= 100.0
            else ""
        )
        raise ValueError(f"{name} must be a fraction in [0, 1], got {f}{hint}")
    return min(max(f, 0.0), 1.0)


def panel_progress(
    fraction, *, scale: str, phase: str = "", message: str = "", pausable: bool = False
) -> dict:
    """The `progress` object of a panel (RunUI.send(..., progress=...)): {"phase", "pct",
    "message", "pausable"}, with pct = `fraction` (0 to 1, validated) on `scale`: FRACTION (0-1,
    the schema) or PERCENT (0-100). `scale` is required because nothing downstream checks it: a
    fraction sent to a 0-100 widget shows an empty bar, a percentage sent to a 0-1 one a full bar.
    pct is rounded to 0.1 % so a resend that changes nothing visible is the same payload (RammpUI
    only re-sets what changed). `pausable`: whether the panel offers Pause; False unless the
    engine really honours a pause there."""
    if scale not in SCALES:
        raise ValueError(f"scale must be {FRACTION!r} (0-1) or {PERCENT!r} (0-100), got {scale!r}")
    f = check_fraction(fraction)
    k = SCALES[scale]
    return {
        "phase": str(phase),
        "pct": round(f * k, 3 if k == 1.0 else 1),
        "message": str(message),
        "pausable": bool(pausable),
    }


# ---------------------------------------------------------------- estimating from expected times

KNEE = 0.8  # a stage shows this much of itself at its expected duration
CAP = 0.95  # and never more than this until it really ends


def eased(elapsed_s: float, expected_s: float, *, knee: float = KNEE, cap: float = CAP) -> float:
    """One stage's estimated fraction after `elapsed_s` of an expected `expected_s`: linear to
    `knee` at the expected time, then a hyperbolic tail that keeps moving (slower and slower) and
    never reaches `cap`, so an overrun stage creeps instead of sitting at 100 %. Continuous with a
    continuous slope at the knee; strictly increasing; always < cap < 1."""
    if not expected_s > 0:
        raise ValueError(f"expected_s must be > 0, got {expected_s}")
    if not 0.0 < knee < cap < 1.0:
        raise ValueError(f"need 0 < knee < cap < 1, got knee {knee}, cap {cap}")
    x = max(float(elapsed_s), 0.0) / float(expected_s)
    if x <= 1.0:
        return knee * x
    k = knee / (cap - knee)  # the tail's slope at x = 1 equals the line's
    return knee + (cap - knee) * (1.0 - 1.0 / (1.0 + k * (x - 1.0)))


def _durations(expected_s: Sequence[float]) -> tuple[float, ...]:
    w = tuple(float(v) for v in expected_s)
    if not w or any(not (v > 0 and math.isfinite(v)) for v in w):
        raise ValueError(f"expected durations must be finite and > 0, got {expected_s}")
    return w


def estimate(
    stage: int,
    elapsed_s: float,
    expected_s: Sequence[float],
    *,
    knee: float = KNEE,
    cap: float = CAP,
) -> float:
    """The whole action's estimated fraction while stage `stage` (0-based) has run `elapsed_s`,
    stages weighted by their expected durations. Never decreases as (stage, elapsed_s) advance: a
    stage never reaches its own end (eased < 1), so the next stage's start is always ahead. Only
    stage == len(expected_s) (all done) gives 1.0."""
    w = _durations(expected_s)
    if stage >= len(w):
        return 1.0
    if stage < 0:
        return 0.0
    before = sum(w[:stage])
    return (before + w[stage] * eased(elapsed_s, w[stage], knee=knee, cap=cap)) / sum(w)


def elapsed_label(seconds: float) -> str:
    """Whole seconds as "4 s", "59 s", "1 min 05 s"."""
    s = int(max(float(seconds), 0.0))
    return f"{s} s" if s < 60 else f"{s // 60} min {s % 60:02d} s"


# ---------------------------------------------------------------- steps


@dataclass(frozen=True)
class Steps:
    """The steps of a multi-step action, and optionally how long each is expected to take (s; also
    their weights in the overall fraction; equal weights when None)."""

    names: tuple[str, ...]
    expected_s: tuple[float, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "names", tuple(str(n) for n in self.names))
        if not self.names:
            raise ValueError("Steps needs at least one step")
        if self.expected_s is not None:
            w = _durations(self.expected_s)
            if len(w) != len(self.names):
                raise ValueError(f"{len(self.names)} steps but {len(w)} expected durations")
            object.__setattr__(self, "expected_s", w)

    def __len__(self) -> int:
        return len(self.names)

    def _weights(self) -> tuple[float, ...]:
        return self.expected_s or (1.0,) * len(self.names)

    def label(self, i: int, sep: str = ": ") -> str:
        """ "2 of 4: Detecting" for step i (0-based); "Done" once i == len(steps)."""
        if i >= len(self.names):
            return "Done"
        return f"{i + 1} of {len(self.names)}{sep}{self.names[i]}"

    def fraction(self, i: int, within: float = 0.0) -> float:
        """The whole action's fraction with steps before i done and `within` (0 to 1) of step i:
        for a step whose own progress is really known (n of m items, a trajectory's time)."""
        if i >= len(self.names):
            return 1.0
        w = self._weights()
        return (sum(w[: max(i, 0)]) + w[max(i, 0)] * check_fraction(within, "within")) / sum(w)

    def estimate(self, i: int, elapsed_s: float) -> float:
        """The whole action's fraction estimated from step i's elapsed time (needs expected_s)."""
        if self.expected_s is None:
            raise ValueError("Steps.estimate needs expected_s")
        return estimate(i, elapsed_s, self.expected_s)

    def panel(
        self,
        i: int,
        *,
        scale: str,
        within: float = 0.0,
        message: str | None = None,
        pausable: bool = False,
    ) -> dict:
        """The panel's progress for step i: pct at fraction(i, within), phase the step's name,
        message the step's label ("2 of 4: Detecting") unless given."""
        phase = self.names[i] if i < len(self.names) else "done"
        return panel_progress(
            self.fraction(i, within),
            scale=scale,
            phase=phase,
            message=self.label(i) if message is None else message,
            pausable=pausable,
        )


class StageTimer:
    """Engine-side: when each step began, and the estimated fraction from that. Thread-safe: the
    engine's loop calls begin() / next() / finish(), the feed's overlay function reads fraction()
    and elapsed(). fraction() never goes backwards, even if a step is begun again (a retry), and is
    1.0 only after finish()."""

    def __init__(self, steps: Steps, clock=time.monotonic):
        if steps.expected_s is None:
            raise ValueError("StageTimer needs Steps with expected_s")
        self.steps = steps
        self._clock = clock
        self._lock = threading.Lock()
        t = clock()
        self._stage, self._since, self._start, self._shown = 0, t, t, 0.0

    @property
    def stage(self) -> int:
        """The current step (0-based); len(steps) once finished."""
        return self._stage

    @property
    def done(self) -> bool:
        return self._stage >= len(self.steps)

    def begin(self, i: int, now: float | None = None) -> None:
        """Step i starts now."""
        with self._lock:
            self._stage, self._since = int(i), self._clock() if now is None else now

    def next(self, now: float | None = None) -> int:
        """The next step starts now; returns it."""
        self.begin(self._stage + 1, now)
        return self._stage

    def finish(self, now: float | None = None) -> None:
        """Every step has really ended: fraction() is 1.0 from now on."""
        self.begin(len(self.steps), now)

    def elapsed(self, now: float | None = None) -> float:
        """Seconds since the current step began."""
        return max(0.0, (self._clock() if now is None else now) - self._since)

    def total(self, now: float | None = None) -> float:
        """Seconds since the timer was made."""
        return max(0.0, (self._clock() if now is None else now) - self._start)

    def fraction(self, now: float | None = None) -> float:
        """The whole action's estimated fraction, held so it never decreases."""
        now = self._clock() if now is None else now
        with self._lock:
            f = estimate(self._stage, max(0.0, now - self._since), self.steps.expected_s)
            self._shown = max(self._shown, f)
            return self._shown


# ---------------------------------------------------------------- drawing helpers

BAND, IMAGE = "band", "image"  # where a bar goes: the info band, or slim at the image area's foot
BOTTOM, TOP = "bottom", "top"  # where a WaitPill goes in the image area
# Colours (docs/STYLE_GUIDE.md): the system working is ROLE_PROGRESS (blue), never yellow (the
# user's selection). Quieter text is ROLE_TEXT_SECONDARY, so it sits on the backdrop only.
FILL, TRACK = style.ROLE_PROGRESS, style.ROLE_PROGRESS_TRACK


def _round_mask(w: int, h: int, r: int) -> np.ndarray:
    """A w x h uint8 coverage mask of a filled rounded rectangle, radius r (anti-aliased)."""
    m = np.zeros((max(h, 1), max(w, 1)), np.uint8)
    r = int(max(0, min(r, (w - 1) // 2, (h - 1) // 2)))
    if r == 0:
        m[:] = 255
        return m
    cv2.rectangle(m, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return m


def _track(canvas, layout, place: str):
    """(x0, y0, x1, y1, radius, place) of the bar's track: in the info band (its lower part;
    falls back to IMAGE when there is no info band) or slim along the image area's foot."""
    if place not in (BAND, IMAGE):
        raise ValueError(f"place must be {BAND!r} or {IMAGE!r}, got {place!r}")
    if place == BAND and layout.info_h:
        h = canvas.px(12)
        pad = canvas.px(28)
        y1 = layout.height - canvas.px(15)
        return pad, y1 - h, canvas.w - pad, y1, h // 2, BAND
    ax0, _, ax1, ay1 = layout.area
    h = canvas.px(8)
    return ax0, ay1 - h, ax1, ay1, 0, IMAGE


def _text_row(canvas, layout, place, text, detail, y_bar) -> None:
    """The bar's text, 28 px or more at 720: in the band, a row above the track (detail
    right-aligned); on the image, a slate pill above the slim bar at the left (detail
    appended). White on slate: the guide allows no quieter text on the band."""
    if place == BAND:
        y0 = layout.height - layout.info_h
        row_h = y_bar - canvas.px(4) - y0
        pad = canvas.px(28)
        dw = 0
        if detail:
            dpx = canvas.px(style.TEXT_MIN)
            dw = canvas.text_size(detail, dpx)[0]
            canvas.text_line(detail, canvas.w - pad - dw, row_h, dpx, style.ROLE_TEXT, y0=y0)
        if text:
            room = canvas.w - 2 * pad - (dw + canvas.px(16) if dw else 0)
            px = canvas.fit_px(text, canvas.px(30), room)
            canvas.text_line(text, pad, row_h, px, style.ROLE_TEXT, y0=y0)
        return
    label = " · ".join(t for t in (text, detail) if t)
    if not label:
        return
    ax0, _, ax1, _ = layout.area
    px = canvas.fit_px(label, canvas.px(style.TEXT_MIN), (ax1 - ax0) - canvas.px(60))
    ph = canvas.text_size(label, px)[1] + 2 * canvas.px(6)
    canvas.pill(label, ax0 + canvas.px(14), y_bar - canvas.px(10) - ph, px, style.BAND, pad=(14, 6))


def _bar_layer(canvas, layout, place, text, detail, coverage) -> None:
    """Draw a bar: its track, `coverage(mask) -> mask` of the fill, its text."""
    x0, y0, x1, y1, r, where = _track(canvas, layout, place)
    if where == BAND:
        canvas.band(layout.height - layout.info_h, layout.height)  # over the band's own text
    mask = _round_mask(x1 - x0, y1 - y0, r)
    if where == BAND:
        canvas.tint(mask, x0, y0, TRACK, 1.0)
    else:  # slate, so the track shows over the letterbox as well as over the image
        canvas.tint(mask, x0, y0, style.ROLE_SURFACE, 0.85)
    canvas.tint(coverage(mask), x0, y0, FILL, 1.0)
    _text_row(canvas, layout, where, text, detail, y0)


def _spinner(canvas, cx, cy, r, turns: float, thickness: int, track=TRACK) -> None:
    """A ring (`track`) with a 100-degree ROLE_PROGRESS arc at `turns` (1.0 = one full turn)
    round it. On the backdrop, pass track=ROLE_SURFACE so the ring shows."""
    c, rr = (int(round(cx)), int(round(cy))), int(round(r))
    cv2.circle(canvas.img, c, rr, canvas.c(track), thickness, cv2.LINE_AA)
    a = (turns % 1.0) * 360.0 - 90.0
    cv2.ellipse(canvas.img, c, (rr, rr), 0, a, a + 100, canvas.c(FILL), thickness, cv2.LINE_AA)


# ---------------------------------------------------------------- layers


@dataclass(frozen=True)
class ProgressBar:
    """A determinate bar. place BAND: the info band repainted with the bar along its foot and
    `text` ("3 of 4 · Detecting") above it, `detail` right-aligned (leave the Overlay's hints and
    countdown empty: this replaces them); place IMAGE: a slim bar along the image area's foot,
    the text in a pill above it. `fraction` is clamped to [0, 1]; set it from real progress or an
    estimate, never to 1 before the work is done."""

    fraction: float
    text: str = ""
    detail: str = ""
    place: str = BAND
    z: float = Z_BANDS + 1

    def draw(self, canvas, layout) -> None:
        f = min(max(float(self.fraction), 0.0), 1.0)

        def fill(mask):
            w = mask.shape[1]
            edge = f * w
            cols = np.clip(edge - np.arange(w, dtype=np.float32), 0.0, 1.0)  # soft last column
            return (mask * cols[None, :]).astype(np.uint8)

        _bar_layer(canvas, layout, self.place, self.text, self.detail, fill)


@dataclass(frozen=True)
class Shimmer:
    """An indeterminate bar for a wait with no known length: a soft highlight a third of the
    track wide sweeping left to right, at `phase` in [0, 1) (one sweep per period; set it from the
    clock where the Overlay is built). Same places and text as ProgressBar."""

    phase: float
    text: str = ""
    detail: str = ""
    place: str = BAND
    z: float = Z_BANDS + 1

    def draw(self, canvas, layout) -> None:
        p = float(self.phase) % 1.0

        def fill(mask):
            w = mask.shape[1]
            sw = max(0.35 * w, 1.0)
            c = -sw / 2.0 + (w + sw) * p
            d = (np.arange(w, dtype=np.float32) - c) / sw
            win = np.where(np.abs(d) < 0.5, np.cos(np.pi * d) ** 2, 0.0).astype(np.float32)
            return (mask * win[None, :]).astype(np.uint8)

        _bar_layer(canvas, layout, self.place, self.text, self.detail, fill)


@dataclass(frozen=True)
class WaitPill:
    """A slate pill with a spinner: "Waiting for SAM 3 · 4 s", centred at the image area's
    bottom (or TOP, where it covers Overlay.message's pill). The seconds appear once elapsed_s
    reaches show_after_s; the spinner turns once a second from elapsed_s. Use it beside the BAND
    bar (the IMAGE bar's pill sits at the same height)."""

    text: str
    elapsed_s: float = 0.0
    show_after_s: float = 1.0
    at: str = BOTTOM
    z: float = Z_LAYER

    def draw(self, canvas, layout) -> None:
        e = max(float(self.elapsed_s), 0.0)
        label = self.text if e < self.show_after_s else f"{self.text} · {elapsed_label(e)}"
        ax0, ay0, ax1, ay1 = layout.area
        pad, gap = canvas.px(16), canvas.px(10)
        px = canvas.px(28)
        d = int(px * 0.8)  # the spinner's diameter
        px = canvas.fit_px(label, px, (ax1 - ax0) - 2 * canvas.px(24) - 2 * pad - d - gap)
        tw, th = canvas.text_size(label, px)
        pw, ph = 2 * pad + d + gap + tw, th + 2 * canvas.px(9)
        x = (ax0 + ax1 - pw) / 2.0
        y = ay0 + canvas.px(16) if self.at == TOP else ay1 - canvas.px(22) - ph
        canvas.round_rect(x, y, x + pw, y + ph, ph // 2, style.BAND)
        _spinner(canvas, x + pad + d / 2.0, y + ph / 2.0, d / 2.0, e, canvas.px(3))
        canvas.text(label, x + pad + d + gap, y + (ph - th) / 2.0, px, style.WHITE)


@dataclass(frozen=True)
class Checklist:
    """The steps of a multi-step action on a card (the backdrop colour) at the image area's
    top-left: done (a tick on a ROLE_PROGRESS disc, quieter text), current (a turning spinner in
    ROLE_PROGRESS, white text; a red cross when `failed`), to do (a hollow ring, quieter text).
    No yellow: the system working is not the user's selection. The icons, not the colours, say
    which is which. Text 28 px. `current` is the 0-based running step, len(steps) when all are
    done. `spin_s`: seconds, turns the spinner once a second (the current step's elapsed time)."""

    steps: tuple[str, ...]
    current: int
    spin_s: float = 0.0
    failed: bool = False
    z: float = Z_LAYER

    def draw(self, canvas, layout) -> None:
        if not self.steps:
            return
        ax0, ay0, _, _ = layout.area
        px, row, d = canvas.px(style.TEXT_MIN), canvas.px(42), canvas.px(26)
        pad, gap = canvas.px(16), canvas.px(12)
        tw = max(canvas.text_size(s, px)[0] for s in self.steps)
        w, h = pad + d + gap + tw + pad, 2 * canvas.px(10) + row * len(self.steps)
        x, y = ax0 + canvas.px(16), ay0 + canvas.px(16)
        canvas.tint(_round_mask(w, h, canvas.px(14)), x, y, style.ROLE_BACKDROP, 0.94)
        edge = canvas.px(2)  # a slate edge, so the card shows on the letterbox too
        canvas.round_rect(x, y, x + w - 1, y + h - 1, canvas.px(14), style.ROLE_SURFACE, edge)
        t = canvas.px(3)
        for i, name in enumerate(self.steps):
            cy = y + canvas.px(10) + row * i + row / 2.0
            cx = x + pad + d / 2.0
            c, r = (int(round(cx)), int(round(cy))), d // 2
            if i < self.current:
                cv2.circle(canvas.img, c, r, canvas.c(FILL), -1, cv2.LINE_AA)
                k = d / 24.0
                pts = np.array(
                    [
                        (cx - 6 * k, cy + 0.5 * k),
                        (cx - 1.5 * k, cy + 5 * k),
                        (cx + 6 * k, cy - 4 * k),
                    ]
                )
                cv2.polylines(
                    canvas.img,
                    [np.round(pts).astype(np.int32)],
                    False,
                    canvas.c(style.ROLE_TEXT),
                    t,
                    cv2.LINE_AA,
                )
                ink = style.ROLE_TEXT_SECONDARY
            elif i == self.current and self.failed:
                cv2.circle(canvas.img, c, r, canvas.c(style.ERROR), -1, cv2.LINE_AA)
                k = int(round(d * 0.2))
                for s in (1, -1):
                    p0, p1 = (c[0] - k, c[1] - s * k), (c[0] + k, c[1] + s * k)
                    cv2.line(canvas.img, p0, p1, canvas.c(style.WHITE), t, cv2.LINE_AA)
                ink = style.ROLE_TEXT
            elif i == self.current:
                _spinner(canvas, cx, cy, r - t / 2.0, self.spin_s, t, style.ROLE_SURFACE)
                ink = style.ROLE_TEXT
            else:
                ring = canvas.c(style.ROLE_TEXT_SECONDARY)
                cv2.circle(canvas.img, c, r - t // 2, ring, max(1, t - 1), cv2.LINE_AA)
                ink = style.ROLE_TEXT_SECONDARY
            th = canvas.text_size(name, px)[1]
            canvas.text(name, x + pad + d + gap, cy - th / 2.0, px, ink)
