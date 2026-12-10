"""The HMI joystick as a coarse selector, with an exit by the stick alone and a safe hand-back.

Ported from fridge_peering_mode's gestures.py (rammp-kitchen-capability-engines, shelf view) and
made generic: any engine that takes the stick (the base in SHARED) can use it.

The HMI publishes x, y in [-1, 1] at ~30 Hz on /rammp/joystick/xy_twist (XYTwist, best effort;
x + right, y + up), from a circular gate (a full diagonal is ~0.71 on each axis) after its own
deadzone. The pilot may not be able to press the stick button or reach the touchscreen, so the
stick alone must select AND exit (R4: never trapped).

    flick    a step fires on the push, when the dominant axis crosses `fire`; the stick re-arms
             only once it is back under `rearm` on both axes. No auto-repeat while held.
    exit     a push toward a side that does not step starts a countdown instead; held that way
             `exit_hold_s`, it exits. Letting go, another direction or a dropped sample cancels
             it.
    centred  the stick within `centred_max` of centre for `centred_s`, continuously: required
             before driving is handed back (R5). The base controller (the MIB) does not check the
             stick when a node ENABLEs driving: a held stick would drive the chair at once.

Pure: samples and monotonic times in, events out. No ROS, no clock. `FreshStick` is the one
thread-safe piece: a ROS callback puts samples in, the engine's loop takes the latest out (or
None once it is stale).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Collection
from dataclasses import dataclass

LEFT, RIGHT, UP, DOWN = "left", "right", "up", "down"
DIRECTIONS = (LEFT, RIGHT, UP, DOWN)
ARROW = {LEFT: "<", RIGHT: ">", UP: "^", DOWN: "v"}  # a direction as a hint word (canvas.hint)

Sample = tuple[float, float]  # (x, y): x + right, y + up, each in [-1, 1]


@dataclass(frozen=True)
class GestureParams:
    """The stick's thresholds (fractions of full deflection) and times (s). Checked on creation:
    a bad set raises ValueError listing every problem."""

    fire: float = 0.5  # a step fires when the dominant axis's magnitude crosses this (on the push)
    rearm: float = 0.2  # re-armed once max(|x|, |y|) < rearm; no auto-repeat while held
    exit_hold_s: float = 1.5  # held toward a side that does not step this long: exit
    centred_max: float = 0.05  # radial |(x, y)| at or below this counts as centred
    centred_s: float = 0.5  # centred this long, continuously: centred (R5)

    def __post_init__(self):
        bad = self.problems()
        if bad:
            raise ValueError("GestureParams: " + "; ".join(bad))

    def problems(self) -> list[str]:
        """What is wrong with these values, one line each; empty when they are usable."""
        out = []
        vals = (self.fire, self.rearm, self.exit_hold_s, self.centred_max, self.centred_s)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
            return [f"every value must be a finite number, got {vals}"]
        if not 0.0 < self.rearm:
            out.append(f"rearm ({self.rearm}) must be above 0")
        if not self.rearm < self.fire:
            out.append(f"rearm ({self.rearm}) must be under fire ({self.fire})")
        if not self.fire <= 1.0:
            out.append(f"fire ({self.fire}) must be at most 1 (the stick's full deflection)")
        if not self.exit_hold_s > 0.0:
            out.append(f"exit_hold_s ({self.exit_hold_s}) must be above 0")
        if not 0.0 <= self.centred_max:
            out.append(f"centred_max ({self.centred_max}) must be at least 0")
        if not self.centred_max < self.rearm:
            out.append(f"centred_max ({self.centred_max}) must be under rearm ({self.rearm})")
        if not self.centred_s > 0.0:
            out.append(f"centred_s ({self.centred_s}) must be above 0")
        return out


def direction(x: float, y: float, threshold: float) -> str | None:
    """The dominant axis's direction (x>0 RIGHT, x<0 LEFT, y>0 UP, y<0 DOWN) if that axis's
    magnitude is >= threshold, else None. A tie |x| == |y| goes to the y axis."""
    if abs(y) >= abs(x):
        m, d = abs(y), (UP if y > 0 else DOWN)
    else:
        m, d = abs(x), (RIGHT if x > 0 else LEFT)
    if m == 0.0 or m < threshold:
        return None
    return d


@dataclass(frozen=True)
class Event:
    kind: str  # "step" (move the selection that way), "exit", or "centred" (GuideModel's let-go)
    direction: str | None = None  # LEFT / RIGHT / UP / DOWN (None for "centred")


def _test(which) -> Callable[[str], bool]:
    """A direction test from a callable, a collection of directions, or None (nothing)."""
    if which is None:
        return lambda d: False
    if callable(which):
        return which
    allowed = frozenset(which)
    unknown = allowed - set(DIRECTIONS)
    if unknown:
        raise ValueError(f"unknown directions {sorted(unknown)}; use {DIRECTIONS}")
    return allowed.__contains__


class StickInput:
    """Stick samples in, step / exit events out. One per run (or reset() between uses)."""

    def __init__(self, params: GestureParams | None = None):
        self.params = params or GestureParams()
        self._armed = True
        self._countdown = None  # (direction, start time) while an exit countdown runs

    @property
    def armed(self) -> bool:
        return self._armed

    def update(
        self,
        sample: Sample | None,
        t: float,
        can_step: Callable[[str], bool] | Collection[str] | None,
        can_exit: Callable[[str], bool] | Collection[str] | None = None,
    ) -> Event | None:
        """`sample`: (x, y), or None (no fresh sample: stale or missing joystick). `t`: monotonic
        seconds. `can_step`: whether there is a next item that way (a callable, or a collection
        of directions). `can_exit`: whether holding that way exits; default (None) every
        direction that does not step, so the user is never trapped (R4). A direction that does
        neither does nothing.

        - Armed and the dominant axis crosses `fire`: if it steps -> Event("step", d); elif it
          exits, start the exit countdown toward d (no event). Either way disarm.
        - While a countdown runs: it continues while direction(x, y, rearm) == its direction;
          reaching exit_hold_s since it started returns Event("exit", d) once (and the countdown
          ends). Any other sample (let go, another direction) cancels it.
        - Re-armed only by a sample with max(|x|, |y|) < rearm.
        - None: no event, cancels a running countdown, does NOT re-arm (a stick held through a
          dropout must not fire again)."""
        p = self.params
        if sample is None:
            self._countdown = None
            return None
        x, y = float(sample[0]), float(sample[1])
        if self._countdown is not None:
            d, t0 = self._countdown
            if direction(x, y, p.rearm) == d:
                if t - t0 >= p.exit_hold_s:
                    self._countdown = None
                    return Event("exit", d)
                return None
            self._countdown = None
        if max(abs(x), abs(y)) < p.rearm:
            self._armed = True
            return None
        if not self._armed:
            return None
        d = direction(x, y, p.fire)
        if d is None:
            return None
        self._armed = False
        if _test(can_step)(d):
            return Event("step", d)
        exits = _test(can_exit) if can_exit is not None else (lambda _d: True)
        if exits(d):
            self._countdown = (d, t)
        return None

    def countdown(self, t: float) -> tuple[str, float] | None:
        """(direction, fraction elapsed in [0, 1]) of the running exit countdown, else None."""
        if self._countdown is None:
            return None
        d, t0 = self._countdown
        return d, min(1.0, max(0.0, (t - t0) / self.params.exit_hold_s))

    def disarm(self) -> None:
        """Ignore the stick until it is back under `rearm` (after a move, so a stick held during
        it does not fire on arrival). Cancels a running countdown."""
        self._armed = False
        self._countdown = None

    def reset(self) -> None:
        """Armed, no countdown: as new."""
        self._armed = True
        self._countdown = None


class Centred:
    """True once the stick has been centred for centred_s, continuously (R5: before driving is
    handed back)."""

    def __init__(self, params: GestureParams | None = None):
        self.params = params or GestureParams()
        self._since = None  # when the current centred spell started

    def update(self, sample: Sample | None, t: float) -> bool:
        """`sample` (x, y) or None; None or off centre resets the timer."""
        if sample is None or math.hypot(sample[0], sample[1]) > self.params.centred_max:
            self._since = None
            return False
        if self._since is None:
            self._since = t
        return t - self._since >= self.params.centred_s

    def fraction(self, t: float) -> float:
        """0..1 of centred_s held so far (0 when not centred)."""
        if self._since is None:
            return 0.0
        return min(1.0, max(0.0, (t - self._since) / self.params.centred_s))

    def reset(self) -> None:
        self._since = None


class FreshStick:
    """The latest stick sample, None once it is older than `timeout_s`. put() from the ROS
    callback (never blocks for long), get() from the engine's loop or the feed's thread."""

    def __init__(self, timeout_s: float = 0.25):
        if not (isinstance(timeout_s, (int, float)) and timeout_s > 0):
            raise ValueError(f"timeout_s ({timeout_s}) must be above 0")
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._last = None  # (x, y, t)

    def put(self, x: float, y: float, t: float) -> None:
        with self._lock:
            self._last = (float(x), float(y), float(t))

    def get(self, t: float) -> Sample | None:
        with self._lock:
            last = self._last
        if last is None or t - last[2] > self.timeout_s:
            return None
        return last[0], last[1]
