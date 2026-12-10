"""The question between bites as the piece's selection view (acquisition.sequence poke: Feeding._feed_loop's ask).

While the question is up the arm is still at food_detect_start, poke.Prepared has perceived the pieces and planned the
next poke on its thread, and the wrist view shows them: every piece outlined blue, the prepared target gold. Here:

- a tap on a piece: that piece becomes the target (Prepared.select_piece: planned and pre-checked exactly as Different
  piece plans the next one); a tap on the gold piece: the default feed button (Feed a bite / New bite); a tap on
  nothing: nothing.
- the joystick, only while the meal's base hold is ours and SHARED (engine._meal_hold, stick.Hold; plain start_meal has
  none: taps and buttons only): left / right steps the target through the pieces in picture order, held forward
  (meal.stick.confirm_hold_s) is the feed button, held back (exit_hold_s) is Done eating. A stick already held when
  the question opens never fires (stick.Choice starts disarmed). Its hints, or a hold's countdown, on the picture.
- the panel's buttons as ever; a new target's sentence ("Piece i of n outlined in gold. ...") on the panel, as after
  Different piece. A piece whose plan is refused: the previous target stays, and the panel says so.

Nothing here moves the arm. Without a pollable UI (RunUI._wait) or a prepared plan: the question exactly as before
(RunUI.ask). Stop and a cancel raise through (capability_engine's Cancelled) as from RunUI.ask.
"""

from __future__ import annotations

import logging
import time

from rammp_feeding import stick

log = logging.getLogger("rammp")

STOP_BUTTON = {"button_id": "stop", "label": "Stop"}
FEED_IDS = ("feed", "new")                                  # (engine.FEED_BUTTON, NEW_BUTTON)
FINISH_ID = "finish"                                        # (engine.FINISH_BUTTON)
STICK_TEXT = "Joystick: left or right for another piece, hold forward to feed, hold back for Done eating."
TAP_TEXT = "Tap a piece to choose it, tap it again to feed."
HINTS = ("< > piece", "hold ^ feed", "hold v done")
POLL_S = 0.05
NO_PIECE = "-"


def chosen_text(i: int, n: int, feed_label: str) -> str:
    return "Piece %d of %d outlined in gold. Tap %s to pick it up, or choose another." % (i, n, feed_label)


def refused_text(why: str, i: int, n: int) -> str:
    return "That piece can't be reached from here (%s). Still piece %d of %d." % (why, i, n)


class Question:
    """One ask of the question (see the module note). prep: the poke.Prepared or None; view: its wrist view (outlines,
    piece_at, foot) or None; hold: the meal's stick.Hold or None. clock / sleep: injectable for the tests."""

    def __init__(self, ui, prep=None, view=None, hold=None, P: dict | None = None, record_event=None,
                 clock=time.monotonic, sleep=time.sleep):
        self.ui, self.prep, self.view, self.hold = ui, prep, view, hold
        self.P = dict(stick.DEFAULTS, **(P or {}))
        self.event = record_event or (lambda *a, **k: None)
        self.clock, self.sleep = clock, sleep
        self._tap = None
        self._scan = None                                    # (the Prepared target the choice's keys come from)
        self.choice = stick.Choice([NO_PIECE], selected=NO_PIECE, P=self.P, exits=True)
        self.note = ""                                       # (the panel's sentence after a selection here)

    @staticmethod
    def usable(ui) -> bool:
        return callable(getattr(type(ui), "_wait", None)) and callable(getattr(ui, "send", None))   # (a class's
        # own: never a MagicMock's made-up attribute)

    # ---- the pieces as the prepared scan has them
    def _sync(self) -> None:
        """The choice's keys and selection from the prepared scan (a new scan: a new choice, disarmed)."""
        prep = self.prep
        tgt = getattr(prep, "target", None) if prep is not None else None
        if tgt is not self._scan:
            from rammp_feeding.piece_choice import order
            self._scan = tgt
            cands = (tgt.get("_candidates") or [tgt]) if isinstance(tgt, dict) else []
            keys = order(cands) if cands else [NO_PIECE]     # (no scan yet: the stick still feeds and ends)
            self.choice = stick.Choice(keys, selected=prep.cand_idx if cands else NO_PIECE, P=self.P, exits=True)
        elif tgt is not None and self.choice.selected != prep.cand_idx:
            self.choice.select(prep.cand_idx)               # (Different piece, or a re-plan: follow it)

    def _on_tap(self, event) -> None:
        if (event.get("stream_id") or "engine/overlay") != "engine/overlay" or self.view is None:
            return
        k = self.view.piece_at(event.get("tap_point") or [0, 0], event.get("image_size") or [0, 0])
        self.event("bite_tap", piece=k)
        if k is not None:
            self._tap = k

    # ---- the question
    def _send(self, text: str, buttons: list, ours: bool) -> None:
        extra = STICK_TEXT if ours else TAP_TEXT if self.prep is not None and self.view is not None else ""
        self.ui.send(text + ("\n" + extra if extra else ""),
                     [b for b in buttons if b["button_id"] != STOP_BUTTON["button_id"]] + [STOP_BUTTON])

    def _foot(self, ours: bool, now: float) -> None:
        if self.view is None or not callable(getattr(self.view, "foot", None)):
            return
        if not ours:
            self.view.foot()
            return
        c = self.choice.countdown(now)
        if c is not None:
            self.view.foot((), ("Hold ^ to feed" if c[0] == stick.CONFIRM else "Hold v for Done eating", c[1]))
        else:
            self.view.foot(HINTS if len(self.choice.keys) > 1 else HINTS[1:])

    def _select(self, k: int, feed_label: str) -> str:
        """The piece k (rank index) as the target -> the panel's sentence (chosen, or refused: the old one kept)."""
        prev = self.prep.cand_idx
        n = len(self._scan.get("_candidates") or [self._scan]) if isinstance(self._scan, dict) else 0
        try:
            i, n = self.prep.select_piece(k, target=self._scan)
        except Exception as e:  # noqa: BLE001        (MoveError and the like: refused, nothing changed)
            if stick.is_cancel(e):
                raise
            log.info("  [start_meal] piece %d not chosen: %s", k + 1, e)
            self.event("bite_select", piece=k, ok=False, why=str(e)[:200])
            self.choice.select(prev)
            return refused_text(str(e), prev + 1, n)
        self.event("bite_select", piece=k, ok=True)
        return chosen_text(i, n, feed_label)

    def ask(self, text: str, buttons: list, timeout_s: float) -> str | None:
        """The question until a button, a confirm (the feed button) or the stick's Done -> its button id, or None
        after timeout_s."""
        if not self.usable(self.ui):
            return self.ui.ask(text, buttons, timeout_s=timeout_s)
        ids = [b["button_id"] for b in buttons]
        wanted = set(ids) - {STOP_BUTTON["button_id"]}
        feed = next((b for b in buttons if b["button_id"] in FEED_IDS), None)
        feed_label = feed["label"] if feed else "Feed a bite"
        ours = self.hold is not None and self.hold.ours()
        self._sync()
        self._send(text, buttons, ours)
        deadline = self.clock() + float(timeout_s)
        refresh = self.clock() + 1.0
        try:
            while True:
                got = self.ui._wait(wanted, 0.0, on_image_tap=self._on_tap)   # (one poll: Stop raises as ever)
                if got in wanted:
                    return got
                now = self.clock()
                o = self.hold is not None and self.hold.ours()
                if o != ours:                                # (SHARED came, or went: the panel says what works)
                    ours = o
                    self._send(self.note or text, buttons, ours)
                    if ours:
                        self.choice.disarm()
                if self.prep is not None:
                    self._sync()
                g = None
                tap, self._tap = self._tap, None
                if tap is not None and self.prep is not None:
                    g = (stick.Got(stick.CONFIRM, tap, "tap") if tap == self.prep.cand_idx else
                         stick.Got(stick.SELECT, tap, "tap"))
                elif ours:
                    g = self.choice.stick(self.hold.sample(now), now)
                self._foot(ours, now)
                if g is not None:
                    self.event("bite_input", gesture=g.kind, piece=g.key, by=g.by)
                    if g.kind == stick.EXIT and FINISH_ID in wanted:
                        log.info("  [start_meal] the stick held back: %s", FINISH_ID)
                        return FINISH_ID
                    if g.kind == stick.CONFIRM and feed is not None:
                        log.info("  [start_meal] piece %s confirmed by %s: %s", g.key, g.by, feed["button_id"])
                        return feed["button_id"]
                    if g.kind == stick.SELECT and self.prep is not None and g.key not in (None, NO_PIECE):
                        self.note = self._select(int(g.key), feed_label)
                        self._send(self.note, buttons, ours)
                if now >= deadline:
                    return None
                if now >= refresh:
                    resend = getattr(self.ui, "_resend_if_dropped", None)
                    if callable(resend):
                        resend()
                    refresh = now + 1.0
                self.sleep(POLL_S)
        finally:
            if self.view is not None and callable(getattr(self.view, "foot", None)):
                try:
                    self.view.foot()
                except Exception:  # noqa: BLE001
                    pass


def ask(engine, ui, text: str, buttons: list, timeout_s: float) -> tuple[str | None, str]:
    """Feeding._feed_loop's ask -> (the button id or None, the panel's sentence after a selection here, "" none).
    The prepared poke and its view where there are; the meal's base hold inside meal_mode only."""
    prep = getattr(engine, "_prep", None)
    view = getattr(engine, "_prep_view", None) if prep is not None else None
    hold = getattr(engine, "_meal_hold", None) if getattr(engine, "_in_meal", False) else None
    from rammp_feeding import record
    q = Question(ui, prep=prep, view=view, hold=hold, P=stick.S(), record_event=record.event)
    got = q.ask(text, buttons, timeout_s)
    return got, q.note
