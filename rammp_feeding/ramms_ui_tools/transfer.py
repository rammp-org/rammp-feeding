"""Bringing food or a drink to the user's mouth (examples 07 feeding and 08 drinking): one cue for
"the arm is coming toward you", the face camera's state as a word, and the stick's stop.

    Approach(stage, position, text, item)   the info band: what the arm is doing (an icon: moving
                                            toward you, moving away, or still) in words, and a
                                            track from the bowl or table to a person glyph with
                                            the fork or cup on it at `position`. The same in both
                                            engines, so "coming to you" always looks the same.
    FaceStatus(state)                       a pill at the top of the image: a status dot and
                                            "No face", "Face seen" or "Mouth open". Nothing is
                                            drawn on the face itself.
    OpenMouth(params)                       rammp_feeding.face.Face.wait_open's test, pure: the
                                            lip gap over the mouth width above 0.20 for 0.30 s,
                                            frames with no face skipped up to 0.30 s. So the
                                            pill says what the engine will act on.
    compose(guide, overlay, band)           guides.Guide.apply, with `band` in the info band (the
                                            guide's own prompt dropped) and the hold countdown in
                                            the dial's word ("Hold < to stop").
    stop_phase(text)                        a guides.Phase for the arm moving near the user: every
                                            direction held stops it (the dial says "stop").

Stages, in order (the engines' own step names in brackets):

    CARRY     the arm brings it from the bowl or table to the look pose in front of the user
              (feeding `swing`, drinking `swing`)
    WAIT      it waits there, still, for an open mouth (`present` / `look`)
    APPROACH  a straight move toward the mouth, stopping short (8 cm feeding, 10 cm drinking)
    AT_MOUTH  it holds still for the bite or the sip (`bite` / `sip`)
    LEAVING   back to the look pose, then the bowl or the hold pose (`retract` / `back`)
    STOPPED   Stop (panel or stick) while near the user: the arm holds where it is

Colours (docs/STYLE_GUIDE.md): the track's fill is ROLE_PROGRESS (the system working), never
yellow; the person glyph, icons and text are white on the band. Yellow appears only while the
user holds the stick to stop (the guide's countdown). Layers are frozen module-level dataclasses,
pure in their fields, so they draw the same in a worker process. No ROS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .gestures import ARROW, DIRECTIONS, LEFT, RIGHT
from .guides import BLOCKED, FillBand, MessageBand, Phase, PressBand
from .render import Z_BANDS, Z_MESSAGE, Overlay
from .style import (
    BAND,
    DARK_TEXT,
    OFF,
    ROLE_EXIT,
    ROLE_PROGRESS,
    ROLE_PROGRESS_TRACK,
    SUCCESS,
    TEXT_HINT,
    TEXT_MESSAGE,
    TEXT_MIN,
    WHITE,
)

# ---------------------------------------------------------------- stages and the track

CARRY, WAIT, APPROACH, AT_MOUTH, LEAVING, STOPPED = (
    "carry",
    "wait",
    "approach",
    "at_mouth",
    "leaving",
    "stopped",
)
STAGES = (CARRY, WAIT, APPROACH, AT_MOUTH, LEAVING, STOPPED)
MOVING = (CARRY, APPROACH, LEAVING)  # the arm is moving: the icon is an arrow, not a pause

# The band's words for each stage: what the arm is doing, 1 to 3 words. The title band says what
# the user can do ("Open when ready", "Take a sip"); these say what the arm does.
STAGE_TEXT = {
    CARRY: "Coming over",
    WAIT: "Waiting for you",
    APPROACH: "Coming to you",
    AT_MOUTH: "Holding still",
    LEAVING: "Moving away",
    STOPPED: "Stopped",
}

LOOK_AT = 0.6  # where on the track the look pose is: the carry fills up to here, the approach on


def track_position(stage: str, within: float = 0.0) -> float:
    """Where the item is on the track (0 the bowl or table, 1 the stop in front of the mouth),
    `within` (0..1) of the way through `stage`. The carry covers [0, LOOK_AT], the approach
    [LOOK_AT, 1]; leaving goes back from 1 to 0. WAIT is at LOOK_AT and AT_MOUTH at 1; STOPPED
    has no position of its own (keep the one it stopped at)."""
    f = min(max(float(within), 0.0), 1.0)
    if stage == CARRY:
        return LOOK_AT * f
    if stage == WAIT:
        return LOOK_AT
    if stage == APPROACH:
        return LOOK_AT + (1.0 - LOOK_AT) * f
    if stage == AT_MOUTH:
        return 1.0
    if stage == LEAVING:
        return 1.0 - f
    raise ValueError(f"stage {stage!r} has no position of its own; use one of {MOVING + (WAIT,)}")


def closeness(distance_m: float, start_m: float, stop_m: float) -> float:
    """How far through the approach the arm is (0..1) from its distance to the mouth: `start_m`
    at the look pose, `stop_m` where it stops (feeding delivery.stop_m 0.08, drinking 0.10).
    Clamped; a start no further than the stop counts as there."""
    span = float(start_m) - float(stop_m)
    if span <= 0.0:
        return 1.0
    return min(max((float(start_m) - float(distance_m)) / span, 0.0), 1.0)


# ---------------------------------------------------------------- the face camera's state

NO_FACE, FACE_SEEN, MOUTH_OPEN = "no_face", "face_seen", "mouth_open"
FACE_TEXT = {NO_FACE: "No face", FACE_SEEN: "Face seen", MOUTH_OPEN: "Mouth open"}


@dataclass(frozen=True)
class OpenMouthParams:
    """rammp-feeding config/rammp.yaml `delivery`: open_mouth_ratio, open_mouth_hold_s,
    open_mouth_gap_s. Use the engine's values, so the pill and the engine agree."""

    ratio: float = 0.20  # inner-lip gap / mouth width (|L13-L14| / |L61-L291|); closed <= 0.02
    hold_s: float = 0.30  # open this long: go
    gap_s: float = 0.30  # frames with no face inside the hold are skipped up to this long


class OpenMouth:
    """The face camera's state for the UI, by the engine's own test (face.Face.wait_open): feed
    it each frame's open ratio (None: no face found in that frame) and its time. `state` is
    NO_FACE, FACE_SEEN or MOUTH_OPEN; `go` turns True once the mouth has been open hold_s (the
    engine starts the approach then). Not thread-safe: one thread updates it."""

    def __init__(self, params: OpenMouthParams | None = None):
        self.params = params or OpenMouthParams()
        self.reset()

    def reset(self) -> None:
        self.state = NO_FACE
        self.go = False
        self._since = None  # when the mouth was first seen open, this run of frames
        self._seen = -math.inf  # the last time a face was found

    def update(self, ratio: float | None, t: float) -> str:
        p = self.params
        found = ratio is not None
        if found:
            self._seen = t
        if found and ratio > p.ratio:
            if self._since is None:
                self._since = t
            if t - self._since >= p.hold_s:
                self.go = True
            self.state = MOUTH_OPEN
        elif found:
            self._since = None
            self.state = FACE_SEEN
        else:  # no face in this frame: a far face is not found in every frame
            if t - self._seen > p.gap_s:
                self._since = None
                self.state = NO_FACE
        return self.state


# ---------------------------------------------------------------- the stick

STOP = "stop"
STOP_TEXT = "The arm is moving"  # the guide's band, when no Approach or bar replaces it


def stop_phase(text: str = STOP_TEXT) -> Phase:
    """The stick while the arm moves, or waits near the user: every direction held stops the arm
    (the dial says "stop"), nothing steps. Keep one instance for the whole transfer (a new Phase
    disarms the stick, so a held stick would have to be let go at every stage)."""
    return replace(Phase.hold_still(text, exits=DIRECTIONS), exit_label=STOP)


def row_steps(k: int, n: int, label: str = "piece") -> dict:
    """{direction: label} for stepping through n items left to right from item k: LEFT when there
    is one to the left, RIGHT when one to the right. Up and down are never steps, so they always
    exit (R4)."""
    out = {}
    if k > 0:
        out[LEFT] = label
    if k < n - 1:
        out[RIGHT] = label
    return out


def left_to_right(boxes) -> list[int]:
    """Indices of `boxes` ((x0, y0, x1, y1), any order) by their centre's x, then y: the order the
    stick steps through."""
    keyed = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, i) for i, b in enumerate(boxes)]
    return [i for _, _, i in sorted(keyed)]


# ---------------------------------------------------------------- composing with the guide


def compose(guide, overlay: Overlay | None = None, band=None) -> Overlay:
    """guide.apply(overlay), then the info band: `band` (an Approach, a progress bar) in place of
    the guide's prompt, unless the base is in an alert (e-stop, base error: the guide's red band
    stays). While the user holds the stick, the guide's countdown shows instead, in the dial's
    word for that direction: "Hold < to stop" in stop_phase(), "Hold < to exit" elsewhere."""
    ov = guide.apply(overlay)
    layers = list(ov.layers)
    if guide.countdown is not None:
        d, f = guide.countdown
        word = {m[0]: m[1] for m in guide.meanings}.get(d) or "exit"
        text = f"Hold {ARROW[d]} to {word}"
        layers = [
            FillBand(text, f, d, ROLE_EXIT, WHITE, DARK_TEXT) if isinstance(x, FillBand) else x
            for x in layers
        ]
        return replace(ov, layers=tuple(layers))
    if band is None or (guide.kind == BLOCKED and guide.alert):
        return ov
    layers = [x for x in layers if not isinstance(x, (FillBand, PressBand, MessageBand))]
    return replace(ov, hints=(), countdown=None, layers=(*layers, band))


# ---------------------------------------------------------------- layers

Z_APPROACH = Z_BANDS + 1.5  # over the guide's band (Z_BANDS + 1), under its chip (+ 2)
FORK, CUP = "fork", "cup"


def _chevrons(canvas, x, ym, size, toward_right: bool, ink) -> None:
    """Two chevrons `size` px wide pointing right (toward the user) or left (away)."""
    s = size / 2.0
    t = max(2, int(round(size * 0.14)))
    sgn = 1 if toward_right else -1
    for off in (-0.45, 0.25):
        cx = x + s + sgn * off * s
        pts = [
            (cx - sgn * 0.35 * s, ym - 0.7 * s),
            (cx + sgn * 0.35 * s, ym),
            (cx - sgn * 0.35 * s, ym + 0.7 * s),
        ]
        cv2.polylines(
            canvas.img,
            [np.round(np.array(pts)).astype(np.int32)],
            False,
            canvas.c(ink),
            t,
            cv2.LINE_AA,
        )


def _pause(canvas, x, ym, size, ink) -> None:
    s = size / 2.0
    w = max(2, int(round(size * 0.2)))
    for dx in (-0.3, 0.3):
        cx = x + s + dx * s
        canvas.fill(cx - w / 2.0, ym - 0.62 * s, cx + w / 2.0, ym + 0.62 * s, ink)


def _person(canvas, cx, ym, size, ink) -> None:
    """A head and shoulders, `size` px tall, outlined: the user, at the track's end."""
    s = size / 2.0
    t = max(2, int(round(size * 0.1)))
    img, c, aa = canvas.img, canvas.c(ink), cv2.LINE_AA
    head = (int(round(cx)), int(round(ym - 0.38 * s)))
    cv2.circle(img, head, max(2, int(round(0.42 * s))), c, t, aa)
    axes = (max(2, int(round(0.85 * s))), max(2, int(round(0.62 * s))))
    cv2.ellipse(img, (int(round(cx)), int(round(ym + 0.98 * s))), axes, 0, 180, 360, c, t, aa)


def _item(canvas, cx, ym, size, kind, ink, disc) -> None:
    """The fork or the cup, on a disc: the marker on the track."""
    r = int(round(size / 2.0))
    img, aa = canvas.img, cv2.LINE_AA
    cv2.circle(img, (int(round(cx)), int(round(ym))), r, canvas.c(disc), -1, aa)
    cv2.circle(img, (int(round(cx)), int(round(ym))), r, canvas.c(ink), max(2, canvas.px(3)), aa)
    s = r * 0.55
    c = canvas.c(ink)
    t = max(1, canvas.px(3))
    if kind == CUP:  # a cup, upright: it stays level
        pts = np.array(
            [
                (cx - s, ym - s * 0.8),
                (cx + s * 0.6, ym - s * 0.8),
                (cx + s * 0.4, ym + s),
                (cx - s * 0.8, ym + s),
            ]
        )
        cv2.fillConvexPoly(img, np.round(pts).astype(np.int32), c, aa)
        cv2.ellipse(
            img,
            (int(round(cx + s * 0.62)), int(round(ym))),
            (int(s * 0.45), int(s * 0.5)),
            0,
            -90,
            90,
            c,
            t,
            aa,
        )
    else:  # a fork, tines up
        for dx in (-0.45, 0.0, 0.45):
            x = int(round(cx + dx * s))
            cv2.line(img, (x, int(round(ym - s))), (x, int(round(ym - s * 0.1))), c, t, aa)
        cv2.line(
            img,
            (int(round(cx - 0.45 * s)), int(round(ym - 0.1 * s))),
            (int(round(cx + 0.45 * s)), int(round(ym - 0.1 * s))),
            c,
            t,
            aa,
        )
        cv2.line(
            img,
            (int(round(cx)), int(round(ym - 0.1 * s))),
            (int(round(cx)), int(round(ym + s))),
            c,
            t,
            aa,
        )


@dataclass(frozen=True)
class Approach:
    """The info band while the arm brings food or a drink to the user: an icon (two chevrons
    toward the user while it comes, away while it leaves, a pause while it is still), `text`
    (default STAGE_TEXT[stage]) and a track from where the item came from to a person glyph, the
    item (`item`: FORK or CUP) on it at `position` (0..1, track_position()), the part behind it
    filled ROLE_PROGRESS. Text 34 px, shrunk to fit but never under 28 (the track gives way
    first, down to MIN_TRACK px)."""

    stage: str
    position: float = 0.0
    text: str = ""
    item: str = FORK
    z: float = Z_APPROACH

    MIN_TRACK = 150  # px at 720: the shortest track still drawn

    def words(self) -> str:
        return self.text or STAGE_TEXT[self.stage]

    def text_px(self, canvas) -> int:
        """The text's size in this frame's px (shrunk to leave the track MIN_TRACK)."""
        pad, icon, gap, glyph = self._sizes(canvas)
        room = canvas.w - 2 * pad - icon - 3 * gap - canvas.px(self.MIN_TRACK) - 2 * glyph
        px = canvas.px(TEXT_HINT)
        while px > canvas.px(TEXT_MIN) and canvas.text_size(self.words(), px)[0] > room:
            px -= 1
        return px

    @staticmethod
    def _sizes(canvas):  # margin, icon, gap, the marker's and the person's size
        return canvas.px(24), canvas.px(30), canvas.px(16), canvas.px(40)

    def draw(self, canvas, layout) -> None:
        if not layout.info_h:
            return
        if self.stage not in STAGES:
            raise ValueError(f"stage {self.stage!r}: use one of {STAGES}")
        y0, y1 = layout.height - layout.info_h, layout.height
        ym = (y0 + y1) / 2.0
        canvas.band(y0, y1, BAND)
        pad, icon, gap, glyph = self._sizes(canvas)
        x = pad
        if self.stage in MOVING:
            _chevrons(canvas, x, ym, icon, self.stage != LEAVING, WHITE)
        else:
            _pause(canvas, x, ym, icon, WHITE)
        x += icon + gap
        words = self.words()
        px = self.text_px(canvas)
        tw, th = canvas.text_size(words, px)
        canvas.text(words, x, ym - th / 2.0, px, WHITE)
        # the track: from after the text to the person glyph at the right
        person_x = canvas.w - pad - glyph / 2.0
        tx0 = x + tw + gap + glyph / 2.0
        tx1 = person_x - glyph / 2.0 - gap - glyph / 2.0
        if tx1 - tx0 < canvas.px(40):
            return  # no room: the words alone
        h = canvas.px(12)
        canvas.round_rect(
            tx0 - h / 2, ym - h / 2, tx1 + h / 2, ym + h / 2, h // 2, ROLE_PROGRESS_TRACK
        )
        f = min(max(float(self.position), 0.0), 1.0)
        xf = tx0 + (tx1 - tx0) * f
        if xf - tx0 >= 1:
            canvas.round_rect(
                tx0 - h / 2, ym - h / 2, xf + h / 2, ym + h / 2, h // 2, ROLE_PROGRESS
            )
        _person(canvas, person_x, ym, glyph, WHITE)
        _item(canvas, xf, ym, glyph, self.item, WHITE, BAND)


@dataclass(frozen=True)
class FaceStatus:
    """The face camera's state as a word: a slate pill at the top centre of the image with a
    status dot (SUCCESS when a face is seen, OFF when not) and "No face", "Face seen" or "Mouth
    open". Nothing is drawn on the face: the user sees the camera, not a mesh over themselves."""

    state: str
    text: str = ""
    z: float = Z_MESSAGE

    def words(self) -> str:
        return self.text or FACE_TEXT[self.state]

    def draw(self, canvas, layout) -> None:
        if self.state not in FACE_TEXT:
            raise ValueError(f"face state {self.state!r}: use one of {tuple(FACE_TEXT)}")
        x0, y0, x1, _ = layout.shown
        words = self.words()
        d, gap, padx, pady = canvas.px(16), canvas.px(12), canvas.px(22), canvas.px(10)
        px = canvas.fit_px(words, canvas.px(TEXT_MESSAGE), (x1 - x0) - 2 * canvas.px(40) - d - gap)
        tw, th = canvas.text_size(words, px)
        pw, ph = padx + d + gap + tw + padx, th + 2 * pady
        px0, py0 = (x0 + x1 - pw) / 2.0, y0 + canvas.px(16)
        canvas.round_rect(px0, py0, px0 + pw, py0 + ph, ph // 2, BAND)
        dot = SUCCESS if self.state != NO_FACE else OFF
        c = (int(round(px0 + padx + d / 2.0)), int(round(py0 + ph / 2.0)))
        cv2.circle(canvas.img, c, d // 2, canvas.c(dot), -1, cv2.LINE_AA)
        canvas.text(words, px0 + padx + d + gap, py0 + pady, px, WHITE)


__all__ = [
    "APPROACH",
    "AT_MOUTH",
    "Approach",
    "CARRY",
    "CUP",
    "FACE_SEEN",
    "FACE_TEXT",
    "FORK",
    "FaceStatus",
    "LEAVING",
    "LOOK_AT",
    "MOUTH_OPEN",
    "MOVING",
    "NO_FACE",
    "OpenMouth",
    "OpenMouthParams",
    "STAGES",
    "STAGE_TEXT",
    "STOP",
    "STOP_TEXT",
    "STOPPED",
    "WAIT",
    "Z_APPROACH",
    "closeness",
    "compose",
    "left_to_right",
    "row_steps",
    "stop_phase",
    "track_position",
]
