"""The bite's piece choice: a short window, after perceive and before the fork moves, in which the user may pick another
piece on the wrist view (rammp_feeding/wrist_view.py) by the joystick or by a tap.

node.wrist_view.choose_s (default 3.0 s; 0: none, the engine's own choice goes at once, as before 0.8.72). The pieces
are drawn as blue outlines, the one the fork will go for in gold, a countdown bar at the picture's foot:

- stick left / right: the next piece left / right (in the picture); a tap on a piece: that one. Either restarts the
  countdown (the user is choosing).
- hold the stick forward (meal.stick.confirm_hold_s), a tap on the gold piece, or the panel's "This one": go now.
- nothing: the countdown runs out and the fork goes for the gold one (the engine's own, unless the user moved it).

The stick only while the base is SHARED and ours (stick.Hold, fridge peering's base hold): only inside meal_mode (the
engine's _in_meal), where the chair already stays put; the base let go to IDLE at the window's end (eating has begun:
the chair does not drive). Elsewhere (plain start_meal, its line-up's driving) taps and the panel only.

A chosen piece is perceive's own candidate for it (target["_candidates"][k], planned from the same look: no new SAM3
call); acquire refuses one it cannot reach as it would the first (pickup_retry). Never raises but Cancelled (Stop, a
cancel): the engine's choice is kept on any failure.
"""

from __future__ import annotations

import logging
import time

from rammp_feeding import stick

log = logging.getLogger("rammp_feeding")

GO_BUTTON = {"button_id": "piece_go", "label": "This one"}
STOP_BUTTON = {"button_id": "stop", "label": "Stop"}
TEXT = "Going for this piece."
STICK_TEXT = "Tap a piece, or the stick: < > another, hold ^ go."
TAP_TEXT = "Tap a piece to go for another."
POLL_S = 0.05


def choose_s() -> float:
    from rammp_feeding.config import cfg
    try:
        return max(0.0, float(cfg.get("node.wrist_view.choose_s", 3.0)))
    except (TypeError, ValueError):
        return 0.0


def order(cands) -> list[int]:
    """The candidates' indices left to right in the picture (their masks' centres; no mask: kept in rank order)."""
    import numpy as np

    def x(i):
        v = cands[i].get("_view")
        m = None if v is None else (v.masks[i] if i < len(v.masks) else None)
        if m is None or not np.any(m):
            return float("inf")
        return float(np.nonzero(m)[1].mean())
    return sorted(range(len(cands)), key=lambda i: (x(i), i))


class Window:
    """One bite's choice (see the module note). ui: capability_ui's RunUI (_wait, send); view: the WristView; P: the
    stick's settings (meal.stick); hold: a stick.Hold or None; clock / sleep: injectable for the tests."""

    def __init__(self, ui, view, target: dict, seconds: float, hold=None, P: dict | None = None, record_event=None,
                 clock=time.monotonic, sleep=time.sleep):
        self.ui, self.view, self.target, self.seconds = ui, view, target, float(seconds)
        self.hold, self.clock, self.sleep = hold, clock, sleep
        self.cands = list(target.get("_candidates") or [])
        self.keys = order(self.cands)
        first = getattr(target.get("_view"), "chosen", 0) or 0
        self.choice = stick.Choice(self.keys, selected=first, P=P, exits=False)
        self.event = record_event or (lambda *a, **k: None)
        self._tap = None
        self.taps = 0

    def _on_tap(self, event) -> None:
        stream = event.get("stream_id") or "engine/overlay"
        if stream != "engine/overlay":
            return
        k = self.view.piece_at(event.get("tap_point") or [0, 0], event.get("image_size") or [0, 0])
        self.taps += 1
        self._tap = ("tap", k)

    def _send(self, ours: bool) -> None:
        self.ui.send(TEXT + "\n" + (STICK_TEXT if ours else TAP_TEXT), [GO_BUTTON, STOP_BUTTON], title="Food")

    def _show(self, k: int) -> None:
        self.view.aim(self.cands[k])

    def run(self) -> dict:
        """-> the target the fork goes for (the engine's, or the one chosen). Cancelled (Stop) raises through."""
        first = self.choice.selected
        ours = self.hold is not None and self.hold.ours()
        self._send(ours)
        deadline = self.clock() + self.seconds
        why = "time"
        while True:
            got = self.ui._wait({GO_BUTTON["button_id"]}, 0.0, on_image_tap=self._on_tap)
            now = self.clock()
            if got == GO_BUTTON["button_id"]:
                why = "button"
                break
            o = self.hold is not None and self.hold.ours()
            if o != ours:
                ours = o
                self._send(ours)
                if ours:
                    self.choice.disarm()
            g = None
            if self._tap is not None:
                _, k = self._tap
                self._tap = None
                g = self.choice.tap(k)
                deadline = now + self.seconds                  # (a tap, even on nothing: the user is choosing)
            else:
                s = self.hold.sample(now) if ours else None
                g = self.choice.stick(s, now)
                if self.choice.moved(s):
                    deadline = now + self.seconds
            if g is not None:
                self.event("piece_choice", kind=g.kind, piece=g.key, by=g.by)
                if g.kind == stick.CONFIRM:
                    why = g.by
                    break
                if g.kind == stick.SELECT:
                    self._show(g.key)
            if now >= deadline:
                break
            self.view.choosing(1.0 - (deadline - now) / self.seconds if self.seconds > 0 else 1.0,
                               "Going in %.0f s" % max(1.0, deadline - now + 0.5))
            self.sleep(POLL_S)
        self.view.choosing(None)
        k = self.choice.selected
        if k is None or k == first:
            return self.target
        log.info("  piece choice: piece %d of %d chosen (by %s; the engine's was %d)", k + 1, len(self.cands), why,
                 first + 1)
        got = dict(self.cands[k])
        got["_candidates"] = self.cands
        return got


def run(engine, view, target: dict) -> dict:
    """The engine's hook (Feeding._piece_choice): the window where it applies, else target unchanged. Never raises but
    the action's Cancelled."""
    seconds = choose_s()
    run_ui = getattr(engine, "_run_ui", None)
    if seconds <= 0 or view is None or run_ui is None or not isinstance(target, dict):
        return target
    ui, ctx = run_ui
    cands = target.get("_candidates") or []
    if len(cands) < 2 or not (callable(getattr(ui, "_wait", None)) and callable(getattr(ui, "send", None))):
        return target
    if not callable(getattr(view, "piece_at", None)):
        return target
    from rammp_feeding import record
    hold = None
    if getattr(engine, "_in_meal", False) and getattr(engine, "_meal_stick", None) is not None:
        hold = stick.Hold(engine._meal_stick, lambda: bool(ctx.cancelled()))
        hold.start()
    try:                                                     # (capability_engine's Cancelled: a BaseException)
        return Window(ui, view, target, seconds, hold=hold, P=stick.S(), record_event=record.event).run()
    except Exception as e:  # noqa: BLE001        (the engine's own choice: the bite goes on)
        log.warning("  piece choice: skipped (%s: %s); the engine's piece", type(e).__name__, e)
        return target
    finally:
        try:
            view.choosing(None)
        except Exception:  # noqa: BLE001
            pass
        if hold is not None:
            got = hold.release("idle")
            log.info("  piece choice: the base after the window: %s", got)
