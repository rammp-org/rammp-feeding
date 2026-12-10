"""Control guides: what the joystick does now and what the engine is waiting for, drawn on the
overlay feed so the person in the chair always knows

    who has the stick     the chip in the title band: Driving (the chair) / Robot arm (the
                          engine's name) / Nobody (base idle, e-stop, no base status)
    what each direction   the stick dial in a corner of the image (the corner that hides the
    does                  fewest boxes): the live stick in a small gate, an arrow each way
                          (dimmed: nothing), and each meaning once beside it ("< > item",
                          "^ v exit")
    what the engine       the info band: "Flick the joystick to choose", "Hold still",
    waits for             "Press Grab on the panel" (an arrow toward the panel), "Let go of the
                          joystick to drive" (a meter filling while the stick is centred)
    how to get out        the "exit" directions on the dial, and while one is held, the hold-
                          to-exit countdown filling the band (yellow) in the direction pushed

The state model is pure: guide_for(base, phase, stick, t, ...) -> Guide. GuideModel wraps it with
the stick's gesture state (gestures.StickInput, gestures.Centred) so an engine passes its inputs
each loop and gets back the Guide to draw and the stick's events (step, exit, centred):

    model = GuideModel(engine="Fridge view")
    guide, event = model.update(base_state(mib.system_state), Phase.select({LEFT: "item",
                                RIGHT: "item"}), fresh_stick.get(now), now)
    feed.set_overlay(guide.apply(Overlay(boxes=...)))

Layers (OwnerChip, StickDial, the band layers) follow render's rules: frozen module-level
dataclasses, pure functions of their fields, so they draw the same in a worker process. Every
size is px at 720 and scales with the frame; text is never under style.TEXT_MIN. Colours follow
docs/STYLE_GUIDE.md: yellow only for a hold to exit (ROLE_EXIT), red only for a stop (ROLE_DANGER).
No ROS.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace

import cv2
import numpy as np

from .boxes import Boxes, Item
from .gestures import (
    ARROW,
    DIRECTIONS,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Centred,
    Event,
    GestureParams,
    Sample,
    StickInput,
    direction,
)
from .render import Z_BANDS, Z_LAYER, Z_MESSAGE, Overlay
from .style import (
    ACCENT_PRESSED,
    BAND,
    DARK_TEXT,
    ITEM_BLUE,
    LETTERBOX,
    ROLE_DANGER,
    ROLE_EXIT,
    TEXT_MIN,
    TEXT_MUTED,
    WHITE,
)

# ---------------------------------------------------------------- the base and who has the stick

# The base's states, MibStatus.system_state (rammp_base_interfaces) by number, as names.
SHARED, ENABLED, IDLE, ESTOP, ERROR_STATE = "shared", "enabled", "idle", "estop", "error"
NO_BASE = "none"  # no base in this setup (sim, a bench arm): the stick is the engine's
MIB_STATES = {
    0: "initializing",
    1: IDLE,
    2: ENABLED,
    3: ERROR_STATE,
    4: "autonomous",
    5: SHARED,
    6: ESTOP,
    7: "push_assist",
}

CHAIR, ARM, NOBODY = "chair", "arm", "nobody"  # who has the stick
OWNER_TEXT = {CHAIR: "Driving", ARM: "Robot arm", NOBODY: "Nobody"}
# NOBODY's reason per base state, and whether it is an alert (a red chip, ROLE_DANGER)
_NOBODY = {
    IDLE: ("base idle", False),
    "initializing": ("base starting", False),
    "autonomous": ("base driving itself", False),
    "push_assist": ("push assist", False),
    ESTOP: ("e-stop", True),
    ERROR_STATE: ("base error", True),
}


def base_state(system_state) -> str:
    """MibStatus.system_state (an int) as a state name; None (no status yet) -> "unknown"."""
    if system_state is None:
        return "unknown"
    return MIB_STATES.get(int(system_state), "unknown")


def owner_of(base: str | None, engine: str = "") -> tuple[str, str, bool]:
    """(who has the stick, the chip's detail, alert) for a base state name (base_state()), or
    NO_BASE, or None (no status)."""
    if base in (SHARED, NO_BASE):
        return ARM, engine, False
    if base == ENABLED:
        return CHAIR, "", False
    if base in _NOBODY:
        return (NOBODY, *_NOBODY[base])
    return NOBODY, "no base status", False


# ---------------------------------------------------------------- what the engine needs

DRIVE, SELECT, HOLD_STILL, PRESS, LET_GO = "drive", "select", "hold_still", "press", "let_go"
BLOCKED = "blocked"  # a Guide's kind when the engine wants the stick but does not have it
_TAKES_STICK = (SELECT, HOLD_STILL, PRESS)  # phases where the stick is the engine's

LET_GO_TEXT = "Let go of the joystick to drive"
SELECT_TEXT = "Flick the joystick to choose"
HOLD_STILL_TEXT = "Hold still"


@dataclass(frozen=True)
class Phase:
    """What the engine needs from the driver now. Build with the class methods. Frozen and
    hashable; GuideModel treats a different Phase as a new phase (the stick disarmed).

    steps: (direction, label) pairs: a flick that way steps ("item", "row").
    exits: directions where holding exits. R4 (never trapped): a phase that waits on the user
    (select, press) must have at least one; by default every direction that does not step.
    hold_still exits every way by default; give it none only while the engine is already on its
    way out (going home after an exit)."""

    kind: str
    steps: tuple[tuple[str, str], ...] = ()
    exits: tuple[str, ...] = ()
    text: str = ""  # the info band's prompt ("" for the kind's default)
    button: str = ""  # press: the panel button's label
    exit_label: str = "exit"  # the dial's label on exit directions

    def __post_init__(self):
        kinds = (DRIVE, SELECT, HOLD_STILL, PRESS, LET_GO)
        if self.kind not in kinds:
            raise ValueError(f"Phase kind {self.kind!r}: use one of {kinds}")
        step_dirs = [d for d, _ in self.steps]
        for d in (*step_dirs, *self.exits):
            if d not in DIRECTIONS:
                raise ValueError(f"unknown direction {d!r}; use {DIRECTIONS}")
        if len(set(step_dirs)) != len(step_dirs) or len(set(self.exits)) != len(self.exits):
            raise ValueError("a direction is listed twice")
        if set(step_dirs) & set(self.exits):
            raise ValueError(f"{sorted(set(step_dirs) & set(self.exits))} both step and exit")
        if self.kind in (DRIVE, LET_GO, HOLD_STILL) and self.steps:
            raise ValueError(f"a {self.kind} phase has no steps")
        if self.kind in (DRIVE, LET_GO) and self.exits:
            raise ValueError(f"a {self.kind} phase has no exits (the stick is not a selector)")
        if self.kind in (SELECT, PRESS) and not self.exits:
            raise ValueError(f"R4: a {self.kind} phase needs an exit by the stick alone")
        if self.kind == PRESS and not self.button:
            raise ValueError("a press phase names its panel button")

    @staticmethod
    def _exits(steps, exits):
        if exits is None:
            return tuple(d for d in DIRECTIONS if d not in steps)
        return tuple(exits)

    @classmethod
    def driving(cls, text: str = "") -> Phase:
        """The engine does not need the stick (it drives the chair when the base is ENABLED)."""
        return cls(DRIVE, text=text)

    @classmethod
    def select(cls, steps: Mapping[str, str], exits=None, text: str = SELECT_TEXT) -> Phase:
        """The stick is a selector: `steps` {direction: label}; holding an exit direction exits
        (default: every direction that does not step)."""
        return cls(SELECT, tuple(steps.items()), cls._exits(steps, exits), text)

    @classmethod
    def hold_still(cls, text: str = HOLD_STILL_TEXT, exits=DIRECTIONS) -> Phase:
        """The engine is moving or measuring: hands off; holding an exit direction still exits.
        exits=() only on the way out (the arm going home after an exit): the dial shows that
        nothing on the stick does anything then."""
        return cls(HOLD_STILL, (), tuple(exits), text)

    @classmethod
    def press(
        cls, button: str, steps: Mapping[str, str] | None = None, exits=None, text=""
    ) -> Phase:
        """The engine waits for a panel button ("Grab"). The stick may still step (`steps`, to
        change the choice); holding an exit direction exits (default: every direction that does
        not step)."""
        steps = steps or {}
        return cls(PRESS, tuple(steps.items()), cls._exits(steps, exits), text, button)

    @classmethod
    def let_go(cls, text: str = LET_GO_TEXT) -> Phase:
        """Before driving is handed back: the stick must be centred (R5)."""
        return cls(LET_GO, text=text)

    def step_label(self, d: str) -> str | None:
        return dict(self.steps).get(d)


# ---------------------------------------------------------------- the guide: what to show


@dataclass(frozen=True)
class Guide:
    """What the control guide shows now (guide_for's result). `apply(overlay)` draws it."""

    owner: str  # CHAIR / ARM / NOBODY
    detail: str = ""  # the engine's name, or why nobody has the stick
    alert: bool = False  # e-stop, base error: the chip is red (ROLE_DANGER)
    kind: str = DRIVE  # the phase shown: DRIVE, SELECT, HOLD_STILL, PRESS, LET_GO or BLOCKED
    listening: bool = False  # the engine acts on the stick now
    stick: Sample | None = None  # the live stick, None: no fresh sample
    meanings: tuple[tuple[str, str, str], ...] = ()  # (direction, label, "step"/"exit"/"none")
    active: str | None = None  # the direction the stick is pushed (past rearm)
    countdown: tuple[str, float] | None = None  # (direction, fraction) of a hold to exit
    centred: float = 0.0  # LET_GO: fraction of centred_s held
    text: str = ""  # the info band's prompt
    button: str = ""  # PRESS: the panel button
    beat: float = 0.0  # animation phase in [0, 1) (the prompt's arrow)
    fire: float = 0.5  # gesture thresholds, for the dial's rings
    centred_max: float = 0.05
    panel_side: str = RIGHT  # where the touchscreen's button panel is, from the feed
    dial_corner: str = RIGHT  # the dial's preferred corner: bottom left or bottom right

    @property
    def owner_text(self) -> str:
        return OWNER_TEXT[self.owner]

    def layers(self, title: str = "", avoid: tuple = (), top: bool = True) -> tuple:
        """The layers to draw: the chip (with `title` left of it), the dial, the band. `avoid`:
        boxes the dial should not hide ((x0, y0, x1, y1, weight), source px; avoid_boxes()),
        `top`: whether the dial may use a top corner (not when a message pill is there)."""
        out = [OwnerChip(self.owner, self.detail, self.alert, title)]
        if self.kind in (SELECT, HOLD_STILL, PRESS, LET_GO):
            out.append(
                StickDial(
                    self.meanings,
                    self.stick,
                    self.active,
                    None if self.countdown is None else self.countdown[1],
                    self.fire,
                    self.centred_max,
                    self.centred if self.kind == LET_GO else None,
                    self.dial_corner,
                    tuple(avoid),
                    top,
                )
            )
        band = self.band()
        if band is not None:
            out.append(band)
        return tuple(out)

    def band(self):
        """The info band's layer, or None when the guide leaves the band to the overlay."""
        if self.countdown is not None and self.kind in _TAKES_STICK:
            d, f = self.countdown
            return FillBand(f"Hold {ARROW[d]} to exit", f, d, ROLE_EXIT, WHITE, DARK_TEXT)
        if self.kind == LET_GO:
            return FillBand(self.text or LET_GO_TEXT, self.centred, RIGHT, ITEM_BLUE, WHITE, WHITE)
        if self.kind == PRESS:
            return PressBand(self.button, self.panel_side, self.beat, self.text)
        if self.kind == HOLD_STILL:
            return MessageBand(self.text or HOLD_STILL_TEXT, "hold")
        if self.kind == SELECT:
            return MessageBand(self.text or SELECT_TEXT)
        if self.kind == BLOCKED:
            return MessageBand(self.text, "alert" if self.alert else "")
        if self.text:
            return MessageBand(self.text)
        return None

    def apply(self, overlay: Overlay | None = None) -> Overlay:
        """`overlay` with the guide drawn on it: the title moves into the chip's layer (so a long
        title shrinks beside the chip), and when the guide takes the info band, the overlay's
        hints and countdown are dropped and its message becomes a pill on the image. The dial
        takes the corner that hides the fewest of the overlay's boxes (avoid_boxes), and the
        boxes' labels keep clear of it: Overlay.boxes become a boxes.Boxes layer (drawn the
        same) and every layer with a keep_out field (boxes.Boxes, taps.MaskLayer) gets the
        dial in it."""
        ov = overlay or Overlay()
        extra = ()
        if self.band() is not None:
            extra = (MessagePill(ov.message),) if ov.message and not ov.hints else ()
            ov = replace(ov, hints=(), countdown=None, message="" if extra else ov.message)
        pill = bool(extra) or bool(ov.message and ov.hints)  # a message pill atop the image
        layers = self.layers(ov.title, avoid_boxes(ov), top=not pill) + extra
        dial = next((x for x in layers if isinstance(x, StickDial)), None)
        own = ov.layers
        if dial is not None:
            own = tuple(
                replace(x, keep_out=(*x.keep_out, dial)) if _keeps_out(x) else x for x in own
            )
            if ov.boxes:
                items = tuple(Item(b.xyxy, b.label, b.selected) for b in ov.boxes)
                as_layer = Boxes(items, dim=False, offscreen=False, keep_out=(dial,))
                own, ov = (as_layer, *own), replace(ov, boxes=())
        return replace(ov, title="", layers=own + layers)


def _keeps_out(layer) -> bool:
    """Whether a layer is a dataclass with a keep_out field (rectangles its labels avoid)."""
    return is_dataclass(layer) and any(f.name == "keep_out" for f in fields(layer))


def avoid_boxes(overlay: Overlay) -> tuple:
    """The boxes in `overlay` the dial should not hide, as (x0, y0, x1, y1, weight) in source
    px: Overlay.boxes and the items of any layer that has them (boxes.Boxes); the selected one
    weighs SELECTED_WEIGHT."""
    found = list(overlay.boxes)
    for layer in overlay.layers:
        found.extend(getattr(layer, "items", ()) or ())
    out = []
    for b in found:
        xyxy = getattr(b, "xyxy", None)
        if xyxy is None or len(xyxy) != 4:
            continue
        w = SELECTED_WEIGHT if getattr(b, "selected", False) else 1.0
        out.append((*(float(v) for v in xyxy), w))
    return tuple(out)


def guide_for(
    base: str | None,
    phase: Phase,
    stick: Sample | None,
    t: float,
    *,
    engine: str = "",
    params: GestureParams | None = None,
    countdown: tuple[str, float] | None = None,
    centred: float = 0.0,
    panel_side: str = RIGHT,
    dial_corner: str = RIGHT,
) -> Guide:
    """The guide for the base's state (base_state(), NO_BASE or None), the engine's phase, the
    stick (None: no fresh sample) and the time (s; only animates). `countdown` and `centred` are
    the gesture state (StickInput.countdown(t), Centred.fraction(t)); GuideModel passes them.

    - The chip follows the base: SHARED (or NO_BASE) -> the arm, ENABLED -> driving, else nobody.
    - A phase that takes the stick shows only while the stick is the engine's; otherwise the
      guide is BLOCKED ("The joystick drives the chair", "Stopped: e-stop") and nothing on the
      dial (the engine must not act on the stick).
    - LET_GO shows while the base is anything but ENABLED (the release to IDLE comes before the
      ENABLE): once ENABLED, driving is back."""
    p = params or GestureParams()
    _check_sides(panel_side, dial_corner)
    owner, detail, alert = owner_of(base, engine)
    listening = owner == ARM and phase.kind in _TAKES_STICK
    kind, text = phase.kind, phase.text
    if phase.kind in _TAKES_STICK and not listening:
        kind = BLOCKED
        text = "The joystick drives the chair" if owner == CHAIR else f"Stopped: {detail}"
    elif phase.kind == LET_GO and owner == CHAIR:
        kind, text = DRIVE, ""
    meanings = ()
    if kind in _TAKES_STICK or kind == LET_GO:
        meanings = tuple(_meaning(phase, d) for d in DIRECTIONS)
    active = None if stick is None else direction(stick[0], stick[1], p.rearm)
    return Guide(
        owner=owner,
        detail=detail,
        alert=alert,
        kind=kind,
        listening=listening,
        stick=None if stick is None else (float(stick[0]), float(stick[1])),
        meanings=meanings,
        active=active,
        countdown=countdown if listening else None,
        centred=min(max(float(centred), 0.0), 1.0),
        text=text,
        button=phase.button,
        beat=float(t) % 1.0,
        fire=p.fire,
        centred_max=p.centred_max,
        panel_side=panel_side,
        dial_corner=dial_corner,
    )


def _check_sides(panel_side, dial_corner) -> None:
    if panel_side not in DIRECTIONS:
        raise ValueError(f"panel_side {panel_side!r}: use one of {DIRECTIONS}")
    if dial_corner not in (LEFT, RIGHT):
        raise ValueError(f"dial_corner {dial_corner!r}: use {LEFT!r} or {RIGHT!r}")


def _meaning(phase: Phase, d: str) -> tuple[str, str, str]:
    label = phase.step_label(d)
    if label is not None:
        return d, label, "step"
    if d in phase.exits:
        return d, phase.exit_label, "exit"
    return d, "", "none"


class GuideModel:
    """guide_for with the stick's gesture state: call update() every loop with the base's state,
    the engine's phase, the stick (gestures.FreshStick.get) and monotonic time; it returns the
    Guide to draw and the stick's event, if any:

        Event("step", d)   a flick toward a step direction (SELECT)
        Event("exit", d)   an exit direction held exit_hold_s (SELECT, HOLD_STILL, PRESS)
        Event("centred")   LET_GO: the stick centred centred_s, once per LET_GO phase. Hand
                           driving back now, still checking the stick is centred at the ENABLE.

    Events come only while the stick is the engine's (the base SHARED, or NO_BASE). A new phase
    (a Phase that differs) disarms the stick: one held through a move or a base change does not
    fire on arrival. Not thread-safe: call it from one thread (the engine's loop)."""

    def __init__(
        self,
        engine: str = "",
        params: GestureParams | None = None,
        *,
        panel_side: str = RIGHT,
        dial_corner: str = RIGHT,
    ):
        self.engine = engine
        self.params = params or GestureParams()
        self.panel_side, self.dial_corner = panel_side, dial_corner
        self.stick = StickInput(self.params)
        self.centred = Centred(self.params)
        self._phase = None
        self._listening = False
        self._centred_sent = False
        _check_sides(panel_side, dial_corner)

    def update(
        self, base: str | None, phase: Phase, stick: Sample | None, t: float
    ) -> tuple[Guide, Event | None]:
        listening = owner_of(base)[0] == ARM and phase.kind in _TAKES_STICK
        if phase != self._phase or listening != self._listening:
            self.stick.disarm()
            self.centred.reset()
            self._centred_sent = False
            self._phase, self._listening = phase, listening
        event = None
        if phase.kind == LET_GO:
            if self.centred.update(stick, t) and not self._centred_sent:
                self._centred_sent = True
                event = Event("centred")
        elif listening:
            steps = {d for d, _ in phase.steps}
            event = self.stick.update(stick, t, steps, phase.exits)
        guide = guide_for(
            base,
            phase,
            stick,
            t,
            engine=self.engine,
            params=self.params,
            countdown=self.stick.countdown(t) if listening else None,
            centred=self.centred.fraction(t) if phase.kind == LET_GO else 0.0,
            panel_side=self.panel_side,
            dial_corner=self.dial_corner,
        )
        return guide, event


# ---------------------------------------------------------------- layers

Z_GUIDE_BAND = Z_BANDS + 1  # in the bands, over their built-in text
Z_GUIDE_CHIP = Z_BANDS + 2
Z_DIAL = Z_LAYER + 1  # on the image, over the boxes, under the bands and the message pill
DIAL_TOLERANCE = 0.03  # the dial leaves its corner only for one hiding this much less (of its area)
SELECTED_WEIGHT = 3.0  # covering the selected box costs this much more than another box
# owner -> (fill, ink, outline or None); the word and the icon say who, not the colour
CHIP_STYLE = {
    CHAIR: (LETTERBOX, WHITE, WHITE),  # outlined: the chair drives
    ARM: (ITEM_BLUE, WHITE, None),  # filled blue: the engine has the stick
    NOBODY: (LETTERBOX, WHITE, TEXT_MUTED),  # dim outline: nobody
}
ALERT_STYLE = (ROLE_DANGER, WHITE, None)  # e-stop, base error: red fill, white text (5.0:1)


def _icon(canvas, kind: str, cx: float, cy: float, size: int, ink) -> None:
    """A small glyph, `size` px across, centred at (cx, cy): "chair" a steering wheel, "arm" a
    robot arm, "nobody" a barred circle, "hold" a pause sign, "alert" an exclamation mark."""
    img, c, s = canvas.img, canvas.c(ink), size / 2.0
    t = max(1, int(round(size * 0.13)))
    cx, cy = float(cx), float(cy)

    def P(dx, dy):
        return int(round(cx + dx * s)), int(round(cy + dy * s))

    aa = cv2.LINE_AA
    if kind == "chair":
        cv2.circle(img, P(0, 0), int(s * 0.86), c, t, aa)
        cv2.circle(img, P(0, 0), max(1, int(s * 0.22)), c, -1, aa)
        for dx, dy in ((-0.8, -0.1), (0.8, -0.1), (0, 0.8)):
            cv2.line(img, P(0, 0), P(dx, dy), c, t, aa)
    elif kind == "arm":
        cv2.line(img, P(-0.9, 0.85), P(-0.2, 0.85), c, t + 1, aa)  # the mount
        cv2.line(img, P(-0.55, 0.85), P(-0.45, -0.35), c, t + 1, aa)  # upper arm
        cv2.line(img, P(-0.45, -0.35), P(0.45, -0.05), c, t + 1, aa)  # forearm
        cv2.circle(img, P(-0.45, -0.35), max(1, int(s * 0.16)), c, -1, aa)
        cv2.line(img, P(0.45, -0.05), P(0.85, -0.45), c, t, aa)  # the fingers
        cv2.line(img, P(0.45, -0.05), P(0.85, 0.35), c, t, aa)
    elif kind == "nobody":
        cv2.circle(img, P(0, 0), int(s * 0.82), c, t, aa)
        cv2.line(img, P(-0.58, 0.58), P(0.58, -0.58), c, t, aa)
    elif kind == "hold":
        for dx in (-0.32, 0.32):
            x0, y0 = P(dx - 0.14, -0.7)
            x1, y1 = P(dx + 0.14, 0.7)
            cv2.rectangle(img, (x0, y0), (x1, y1), c, -1)
    elif kind == "alert":
        cv2.line(img, P(0, -0.75), P(0, 0.25), c, t + 1, aa)
        cv2.circle(img, P(0, 0.7), max(1, int(s * 0.14)), c, -1, aa)


@dataclass(frozen=True)
class OwnerChip:
    """Who has the stick: a chip at the right of the title band (an icon, the owner and the
    detail: "Robot arm · Fridge view", "Nobody · base idle"), and `title` at the left, shrunk to
    what is left. Robot arm is filled blue, Driving outlined white, Nobody outlined dim, an
    alert red (ROLE_DANGER); never yellow. Text 28 px; the detail is dropped before the title
    would go under 28 px. With no title band the chip sits at the top right of the image area."""

    owner: str  # CHAIR / ARM / NOBODY
    detail: str = ""  # the engine's name, "base idle", "e-stop", ...
    alert: bool = False  # red
    title: str = ""
    z: float = Z_GUIDE_CHIP

    def draw(self, canvas, layout) -> None:
        fill, ink, edge = ALERT_STYLE if self.alert else CHIP_STYLE[self.owner]
        in_band = layout.title_h > 0
        band_h = layout.title_h if in_band else canvas.px(78)
        top = 0 if in_band else layout.area[1] + canvas.px(8)
        ch = min(canvas.px(58), band_h - canvas.px(8))
        y0 = top + (band_h - ch) // 2
        main = OWNER_TEXT[self.owner]
        px, icon = canvas.px(TEXT_MIN), int(ch * 0.6)
        pad, gap = canvas.px(16), canvas.px(10)
        left, right = canvas.px(28), canvas.w - canvas.px(16)
        title = self.title if in_band else ""
        need = canvas.text_size(title, canvas.px(TEXT_MIN))[0] + canvas.px(20) if title else 0

        def words(detail):
            return f"{main} · {detail}" if detail else main

        def width(detail):
            return pad + icon + gap + canvas.text_size(words(detail), px)[0] + pad

        detail = self.detail if self.detail and width(self.detail) <= right - left - need else ""
        x0 = right - width(detail)
        canvas.round_rect(x0, y0, right, y0 + ch, ch // 2, fill)
        if edge is not None:
            canvas.round_rect(x0, y0, right, y0 + ch, ch // 2, edge, max(1, canvas.px(2)))
        glyph = "alert" if self.alert else self.owner  # CHAIR, ARM, NOBODY name their icons
        _icon(canvas, glyph, x0 + pad + icon / 2, y0 + ch / 2, icon, ink)
        text = words(detail)
        th = canvas.text_size(text, px)[1]
        canvas.text(text, x0 + pad + icon + gap, y0 + (ch - th) / 2, px, ink)
        if title:
            room = x0 - canvas.px(20) - left
            if room > canvas.px(24):
                tpx = canvas.fit_px(title, canvas.px(40), room)
                canvas.text_line(title, left, band_h, tpx, WHITE)


@dataclass(frozen=True)
class StickDial:
    """The stick and what each direction does, compact: a small gate (circle) with the live stick
    as a dot and an arrow each way (white: it does something; dim: nothing), and beside it a
    legend with one row per meaning, so identical words are merged ("exit" once, not four
    times). With one meaning the row is just the word (the gate's white arrows say which ways);
    with two or more, each row starts with its arrows ("< > item", "^ v exit"). The row of the
    direction pushed gets a pill: RammpUI's pressed blue for a step, yellow for an exit once its
    hold has started (`countdown` set; a stick still held from an earlier phase is disarmed and
    gets the blue). Words are 28 px; the card is about 200 x 104 px at 720.

    The card goes in the bottom corner `corner` unless another corner hides fewer of `avoid`'s
    boxes ((x0, y0, x1, y1, weight) source px, from Guide.apply): bottom `corner`, the other
    bottom corner, then the top corners (only when `top`). A corner is kept unless another
    covers clearly less (DIAL_TOLERANCE of the card's area), so the card doesn't hop on noise.

    countdown: the hold-to-exit fraction (a yellow ring fills round the gate). let_go: LET_GO's
    centred fraction (a blue ring; the centre target drawn), None otherwise."""

    meanings: tuple[tuple[str, str, str], ...]  # (direction, label, "step"/"exit"/"none")
    stick: tuple[float, float] | None = None
    active: str | None = None
    countdown: float | None = None
    fire: float = 0.5
    centred_max: float = 0.05
    let_go: float | None = None
    corner: str = RIGHT
    avoid: tuple = ()
    top: bool = True
    z: float = Z_DIAL

    def rows(self) -> tuple[tuple[tuple[str, ...], str, str], ...]:
        """The legend: (directions, word, role) per meaning, steps first, then "no signal" (no
        directions) when there is no fresh stick sample."""
        groups: dict[tuple[str, str], list[str]] = {}
        for d, label, role in self.meanings:
            if label and role != "none":
                groups.setdefault((label, role), []).append(d)
        order = sorted(groups.items(), key=lambda kv: kv[0][1] != "step")
        out = [(tuple(ds), label, role) for (label, role), ds in order]
        if self.stick is None:
            out.append(((), "no signal", "none"))
        return tuple(out)

    def _arrows_shown(self) -> bool:
        """The legend's rows start with their arrows only for two meanings or more; with one,
        the gate's white arrows say which ways."""
        return sum(1 for ds, _, _ in self.rows() if ds) > 1

    @staticmethod
    def _sizes(canvas):  # the gate's radius, the words' px, the arrows, gaps, the card's padding
        return canvas.px(22), canvas.px(TEXT_MIN), canvas.px(12), canvas.px(4), canvas.px(10)

    def _reach(self, canvas) -> int:
        """From the gate's centre to its arrows' outer tips."""
        R, _, a, gap, _ = self._sizes(canvas)
        return R + 2 * gap + a

    def _row_size(self, canvas, row, shown: bool) -> tuple[int, int]:
        """A legend row's (width, height): its arrows (when shown), its word, a pill's padding."""
        ds, label, _ = row
        n = len(ds) if shown else 0
        tw, th = canvas.text_size(label, canvas.px(TEXT_MIN))
        arrows = n * canvas.px(14) + max(n - 1, 0) * canvas.px(3) + (canvas.px(8) if n else 0)
        return 2 * canvas.px(6) + arrows + tw, th

    def size(self, canvas) -> tuple[int, int]:
        """The card's (width, height), frame px."""
        pad = self._sizes(canvas)[4]
        g = 2 * self._reach(canvas)
        shown = self._arrows_shown()
        rows = [self._row_size(canvas, r, shown) for r in self.rows()]
        if not rows:
            return g + 2 * pad, g + 2 * pad
        lw = max(w for w, _ in rows)
        lh = sum(h for _, h in rows) + (len(rows) - 1) * canvas.px(4)
        return pad + g + canvas.px(8) + lw + pad, 2 * pad + max(g, lh)

    def place(self, canvas, layout) -> tuple[int, int] | None:
        """The card's top-left (frame px), or None when the image area is too small for it."""
        W, H = self.size(canvas)
        ax0, ay0, ax1, ay1 = layout.area
        m = canvas.px(12)
        if ax1 - ax0 < W + 2 * m or ay1 - ay0 < H + 2 * m:
            return None
        near = ax1 - m - W if self.corner == RIGHT else ax0 + m
        far = ax0 + m if self.corner == RIGHT else ax1 - m - W
        spots = [(near, ay1 - m - H), (far, ay1 - m - H)]
        if self.top:
            spots += [(near, ay0 + m), (far, ay0 + m)]
        if not self.avoid:
            return spots[0]
        sx0, sy0, sx1, sy1 = layout.shown
        rects = []  # the boxes only: their labels keep clear of the card (Boxes.keep_out)
        for x0, y0, x1, y1, w in self.avoid:
            fx0, fy0, fx1, fy1 = layout.box_to_frame((x0, y0, x1, y1))
            fx0, fx1 = sorted((fx0, fx1))
            fy0, fy1 = sorted((fy0, fy1))
            r = (max(fx0, sx0), max(fy0, sy0), min(fx1, sx1), min(fy1, sy1))
            if r[2] > r[0] and r[3] > r[1]:
                rects.append((*r, w))

        def cost(spot):
            x, y = spot
            total = 0.0
            for x0, y0, x1, y1, w in rects:
                ox = min(x + W, x1) - max(x, x0)
                oy = min(y + H, y1) - max(y, y0)
                if ox > 0 and oy > 0:
                    total += w * ox * oy
            return total

        costs = [cost(p) for p in spots]
        best = min(costs) + DIAL_TOLERANCE * W * H
        return next(p for p, c in zip(spots, costs, strict=True) if c <= best)

    def rect(self, canvas, layout):
        """The card's (x0, y0, x1, y1), frame px, or None: what box labels keep clear of."""
        spot = self.place(canvas, layout)
        if spot is None:
            return None
        W, H = self.size(canvas)
        return (spot[0], spot[1], spot[0] + W, spot[1] + H)

    def _holding(self, role: str) -> bool:
        # yellow only once the hold has begun (a countdown runs); a stick still held from an
        # earlier phase (disarmed) gets the pressed blue, as a step does
        return role == "exit" and self.countdown is not None

    def draw(self, canvas, layout) -> None:
        spot = self.place(canvas, layout)
        if spot is None:
            return
        x0, y0 = spot
        W, H = self.size(canvas)
        R, _, arrow, gap, pad = self._sizes(canvas)
        roles = {d: role for d, _, role in self.meanings}
        canvas.round_rect(x0, y0, x0 + W, y0 + H, canvas.px(18), BAND)
        reach = self._reach(canvas)
        cx, cy = x0 + pad + reach, y0 + H // 2
        img, aa = canvas.img, cv2.LINE_AA
        cv2.circle(img, (cx, cy), R, canvas.c(LETTERBOX), -1, aa)
        cv2.circle(img, (cx, cy), R, canvas.c(TEXT_MUTED), max(1, canvas.px(2)), aa)
        if self.stick is not None:  # where a flick fires
            cv2.circle(img, (cx, cy), max(2, int(R * self.fire)), canvas.c(BAND), 1, aa)
        ring_r, ring_t = R + gap, canvas.px(4)
        if self.countdown is not None:
            _arc(canvas, cx, cy, ring_r, ring_t, self.countdown, ROLE_EXIT)
        if self.let_go is not None:
            _arc(canvas, cx, cy, ring_r, ring_t, self.let_go, ITEM_BLUE)
            r = max(canvas.px(6), int(R * self.centred_max))
            cv2.circle(img, (cx, cy), r, canvas.c(ITEM_BLUE), max(1, canvas.px(2)), aa)
        r = R + 2 * gap  # the arrows' near edge, past the countdown ring
        for d in DIRECTIONS:
            role = roles.get(d, "none")
            colour = TEXT_MUTED if role == "none" else WHITE
            if self.active == d and self._holding(role):
                colour = ROLE_EXIT
            ux, uy = {LEFT: (-1, 0), RIGHT: (1, 0), UP: (0, -1), DOWN: (0, 1)}[d]
            ax = cx + ux * (r + arrow / 2) - arrow / 2
            canvas.arrow(ARROW[d], ax, cy + uy * (r + arrow / 2), arrow, colour)
        self._legend(canvas, cx + reach + canvas.px(8), y0, H)
        self._dot(canvas, cx, cy, R)

    def _legend(self, canvas, x, y0, H) -> None:
        rows = self.rows()
        if not rows:
            return
        shown = self._arrows_shown()
        sizes = [self._row_size(canvas, row, shown) for row in rows]
        g, a, agap, p = canvas.px(4), canvas.px(14), canvas.px(3), canvas.px(6)
        y = y0 + (H - sum(h for _, h in sizes) - (len(rows) - 1) * g) / 2
        lpx = canvas.px(TEXT_MIN)
        for (ds, label, role), (w, h) in zip(rows, sizes, strict=True):
            ink = WHITE
            if self.active in ds:  # the direction pushed: its row gets a pill
                fill, ink = (
                    (ROLE_EXIT, DARK_TEXT) if self._holding(role) else (ACCENT_PRESSED, WHITE)
                )
                canvas.round_rect(x, y, x + w, y + h, h // 2, fill)
            tx = x + p
            if shown and ds:
                for d in ds:
                    canvas.arrow(ARROW[d], tx, y + h / 2, a, ink)
                    tx += a + agap
                tx += canvas.px(8) - agap
            canvas.text(label, tx, y, lpx, ink)
            y += h + g

    def _dot(self, canvas, cx, cy, R) -> None:
        if self.stick is None:  # no sample: no dot; the legend says "no signal"
            return
        x, y = (min(max(float(v), -1.0), 1.0) for v in self.stick)
        m = math.hypot(x, y)
        if m > 1.0:
            x, y = x / m, y / m
        colour = WHITE
        if self.let_go is not None and m <= self.centred_max:
            colour = ITEM_BLUE
        p = (int(round(cx + x * R)), int(round(cy - y * R)))
        cv2.circle(canvas.img, p, canvas.px(8), canvas.c(BAND), -1, cv2.LINE_AA)
        cv2.circle(canvas.img, p, canvas.px(6), canvas.c(colour), -1, cv2.LINE_AA)


def _arc(canvas, cx, cy, r, t, fraction, rgb) -> None:
    """A ring round (cx, cy) from 12 o'clock, clockwise, `fraction` of the way round."""
    f = min(max(float(fraction), 0.0), 1.0)
    if f <= 0.0:
        return
    cv2.ellipse(canvas.img, (cx, cy), (r, r), -90, 0, 360 * f, canvas.c(rgb), t, cv2.LINE_AA)


def _band_rows(layout) -> tuple[int, int] | None:
    if not layout.info_h:
        return None
    return layout.height - layout.info_h, layout.height


@dataclass(frozen=True)
class FillBand:
    """The info band filling by `fraction` toward `toward`: RIGHT from the left edge rightward,
    LEFT from the right edge leftward, UP and DOWN outward from the centre (a vertical fill in a
    band this flat splits the text and reads as a glitch; the arrow in the text and the dial
    say which way). `text` (hint words; "<", ">", "^", "v" drawn as arrows) in the middle,
    `ink_on` where it is on the fill. The hold-to-exit countdown (yellow, toward the direction
    held) and the let-go meter (blue)."""

    text: str
    fraction: float
    toward: str = RIGHT
    fill: tuple = ROLE_EXIT
    ink: tuple = WHITE
    ink_on: tuple = DARK_TEXT
    z: float = Z_GUIDE_BAND

    def draw(self, canvas, layout) -> None:
        rows = _band_rows(layout)
        if rows is None:
            return
        y0, y1 = rows
        px = canvas.px(36)
        px = _fit_hint(canvas, self.text, px, canvas.w - 2 * canvas.px(24))
        tx = (canvas.w - canvas.hint_width(self.text, px)) / 2.0
        f = min(max(float(self.fraction), 0.0), 1.0)
        band = canvas.img[y0:y1]
        if f > 0.0:
            canvas.band(y0, y1, self.fill)
            canvas.hint(self.text, tx, y0, y1, px, self.ink_on)
            filled = band.copy()
        canvas.band(y0, y1, BAND)
        canvas.hint(self.text, tx, y0, y1, px, self.ink)
        if f > 0.0:
            w = band.shape[1]
            n_w = int(round(w * f))
            a = (w - n_w) // 2  # up / down: outward from the centre
            sl = {
                RIGHT: np.s_[:, :n_w],
                LEFT: np.s_[:, w - n_w :],
                UP: np.s_[:, a : a + n_w],
                DOWN: np.s_[:, a : a + n_w],
            }[self.toward]
            band[sl] = filled[sl]


def _fit_hint(canvas, text, px, max_w) -> int:
    while px > 8 and canvas.hint_width(text, px) > max_w:
        px = int(px * 0.92)
    return px


@dataclass(frozen=True)
class PressBand:
    """Waiting for a panel button: "Press [Grab] on the panel" (the button drawn as RammpUI's
    blue button) and a white arrow toward the panel, nudging with `beat` (0..1)."""

    button: str
    side: str = RIGHT  # where the panel is from the feed: LEFT, RIGHT, UP, DOWN
    beat: float = 0.0
    text: str = ""  # "" -> "Press <button> on the panel"; else drawn as is (no button pill)
    z: float = Z_GUIDE_BAND

    def draw(self, canvas, layout) -> None:
        rows = _band_rows(layout)
        if rows is None:
            return
        y0, y1 = rows
        canvas.band(y0, y1, BAND)
        a = canvas.px(26)
        gap = canvas.px(14)
        avail = canvas.w - 2 * canvas.px(24) - a - gap - canvas.px(12)
        parts = [("Press", False), (self.button, True), ("on the panel", False)]
        if self.text:
            parts = [(self.text, False)]
        px = canvas.px(34)
        padx = canvas.px(16)

        def width(px):
            ws = [canvas.text_size(s, px)[0] + (2 * padx if pill else 0) for s, pill in parts]
            return sum(ws) + gap * (len(parts) - 1)

        while px > 8 and width(px) > avail:
            px = int(px * 0.92)
        total = width(px) + gap + a
        x = (canvas.w - total) / 2.0
        ym = (y0 + y1) / 2.0
        nudge = canvas.px(6) * math.sin(2 * math.pi * self.beat)
        if self.side == LEFT:
            canvas.arrow("<", x - nudge, ym, a, WHITE)
            x += a + gap
        for s, pill in parts:
            tw, th = canvas.text_size(s, px)
            if pill:
                ph = th + 2 * canvas.px(6)
                x1 = x + tw + 2 * padx
                canvas.round_rect(x, ym - ph / 2, x1, ym + ph / 2, ph // 2, ITEM_BLUE)
                canvas.text(s, x + padx, ym - th / 2, px, WHITE)
                x += tw + 2 * padx + gap
            else:
                canvas.text(s, x, ym - th / 2, px, WHITE)
                x += tw + gap
        if self.side != LEFT:
            tok = {RIGHT: ">", UP: "^", DOWN: "v"}[self.side]
            dx, dy = {RIGHT: (nudge, 0), UP: (0, -nudge), DOWN: (0, nudge)}[self.side]
            canvas.arrow(tok, x + dx, ym + dy, a, WHITE)


@dataclass(frozen=True)
class MessageBand:
    """The info band with one line, centred, shrunk to fit; `icon` ("hold", "alert" or "")
    before it, white. "alert" makes the band red (ROLE_DANGER: white text on it is 5.0:1)."""

    text: str
    icon: str = ""
    z: float = Z_GUIDE_BAND

    def draw(self, canvas, layout) -> None:
        rows = _band_rows(layout)
        if rows is None:
            return
        y0, y1 = rows
        canvas.band(y0, y1, ROLE_DANGER if self.icon == "alert" else BAND)
        if not self.text:
            return
        size = canvas.px(28) if self.icon else 0
        gap = canvas.px(14) if self.icon else 0
        px = canvas.fit_px(self.text, canvas.px(36), canvas.w - 2 * canvas.px(24) - size - gap)
        tw, th = canvas.text_size(self.text, px)
        x = (canvas.w - tw - size - gap) / 2.0
        ym = (y0 + y1) / 2.0
        if self.icon:
            _icon(canvas, self.icon, x + size / 2, ym, size, WHITE)
        canvas.text(self.text, x + size + gap, ym - th / 2, px, WHITE)


@dataclass(frozen=True)
class MessagePill:
    """The overlay's message as a pill at the top of the image (Guide.apply moves it here when
    the guide takes the info band, where render would otherwise put it)."""

    text: str
    z: float = Z_MESSAGE

    def draw(self, canvas, layout) -> None:
        if self.text:
            canvas.message_pill(self.text, layout)


__all__ = [
    "ARM",
    "BLOCKED",
    "CHAIR",
    "DRIVE",
    "ENABLED",
    "ESTOP",
    "ERROR_STATE",
    "FillBand",
    "Guide",
    "GuideModel",
    "HOLD_STILL",
    "IDLE",
    "LET_GO",
    "LET_GO_TEXT",
    "MIB_STATES",
    "MessageBand",
    "MessagePill",
    "NOBODY",
    "NO_BASE",
    "OwnerChip",
    "PRESS",
    "Phase",
    "PressBand",
    "SELECT",
    "SHARED",
    "StickDial",
    "avoid_boxes",
    "base_state",
    "guide_for",
    "owner_of",
]
