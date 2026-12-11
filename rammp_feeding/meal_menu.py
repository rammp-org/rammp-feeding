"""The meal menu's picture and its inputs (meal.py's Meal.choose): taps on the picture, the joystick, the panel.

  Picture   the look's picture drawn in RAMMS's look (meal_view): every food and drink outlined in sparkling blue,
            the fork's holder quietly (not a choice), the selection glowing gold, labels, the title ("Food - 1 of 3")
            and the stick's hints or a hold's countdown in the info band; item_at() the item under a tap, through the
            same geometry the frame was drawn with
  Menu      one menu's interaction: the panel sent, then polled (RunUI's own wait, one poll at a time: Stop cancels as
            ever) with the stick read between polls; the selection moves with a tap or a flick and the default
            button follows it (the panel sent again); a tap on the selected item, or the stick held forward, is its
            button (Eat for the food, that drink's for a drink); the stick held back is Done. The stick only while
            the base is SHARED and ours (stick.Hold: never before the meal's first leg with the food out of reach --
            the user may have to drive closer then); the camera tilts toward the selection (meal_tilt.Tilter, the
            default one as the menu opens) and is back at the look's joints before Eat, a drink or Look again (not
            before Done, a failure or a cancel: the tilt just stops there). The base's hold is the meal's (stick.Hold,
            on the engine): the menu reads it, never lets it go (stick.end_meal at the action's end)

Falls back to today's menu (RunUI.ask, a tap rings an item) wherever the UI has no RunUI wait to poll (the tests' fake
UI): Menu.usable().
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from rammp_feeding import meal_view, stick
from rammp_feeding.meal_view import ITEM, PLAIN, Outlines

log = logging.getLogger("rammp")

STOP_BUTTON = {"button_id": "stop", "label": "Stop"}
POLL_S = 0.05                                               # the UI's events and the stick read this often
RIPPLE_S = 0.5
STICK_TEXT = "Joystick: left/right to choose, hold forward to start, hold back for Done."
TAP_TEXT = "Tap food or a drink in the picture to select it, then tap again to start."
LET_GO_TEXT = stick.LET_GO_TEXT
STARTING_TEXT = "Starting..."
GO_ON = ("eat", "look")                                     # (and drink:<id>: the menu's results that move the arm on)


def button_for(item, ids) -> str | None:
    """The menu button an item's confirm presses: Eat for the food, that drink's for a drink (None: no such button)."""
    b = "eat" if item.role == "food" else "drink:%s" % item.instance_id if item.role == "drink" else None
    return b if b in ids else None


def labels(found: list) -> dict:
    """Each item's word in the picture: Food, Fork, Drink (one), Left drink / Right drink (two of one kind), else
    what SAM3 called it."""
    drinks = [i for i in found if i.role == "drink"]
    out = {}
    for i in found:
        if i.role == "food":
            out[i.instance_id] = "Food"
        elif i.role == "fork":
            out[i.instance_id] = "Fork"
        else:
            same = [j for j in drinks if j.label == i.label]
            if len(drinks) == 1:
                out[i.instance_id] = "Drink"
            elif len(same) == 2:
                out[i.instance_id] = ("Left %s", "Right %s")[same.index(i)] % i.label
            else:
                out[i.instance_id] = str(i.label).capitalize()
    return out


def in_picture_order(found: list) -> list:
    """The food and the drinks, left to right as the picture shows them (the stick's order)."""
    return sorted([i for i in found if i.role in ("food", "drink")], key=lambda i: 0.5 * (i.box[0] + i.box[2]))


class Picture:
    """The look's picture with the items on it (pure: no ROS)."""

    def __init__(self, rgb: np.ndarray, found: list, height: int = meal_view.SIZE):
        self.rgb, self.found, self.height = rgb, list(found), int(height)
        h, w = rgb.shape[:2]
        words = labels(self.found)
        self.keys = [i.instance_id for i in self.found]
        self.shapes = tuple(meal_view.shape_for(i.mask if i.mask is not None and i.mask.shape == (h, w) else None,
                                                i.box, words[i.instance_id]) for i in self.found)
        self.words = words
        self.crop = meal_view.crop_round([i.box for i in self.found], w, h)
        self.layout = meal_view.layout_of(rgb.shape, meal_view.Overlay(crop=self.crop), self.height)

    def overlay(self, selected=None, t: float = 0.0, stick: bool = False, buttons=(), countdown=None, ripple=None,
                sparkle: bool = True, starting: bool = False):
        """selected: an item's instance_id; buttons: the panel's (a food or drink without one is drawn plain, "too
        far" where it is the food); countdown: (stick.CONFIRM or EXIT, fraction); ripple: ((u, v) source px, phase,
        hit)."""
        ids = {b["button_id"] for b in buttons}
        kinds, words = [], []
        for i in self.found:
            ok = button_for(i, ids) is not None
            kinds.append(ITEM if ok else PLAIN)
            w = self.words[i.instance_id]
            words.append(w + " - too far" if i.role == "food" and not ok and buttons else w)
        k = self.keys.index(selected) if selected in self.keys and kinds[self.keys.index(selected)] == ITEM else None
        shapes = tuple(s if s.label == w else type(s)(s.contours, s.box, w) for s, w in zip(self.shapes, words))
        outl = Outlines(shapes=shapes, labels=tuple(words), kinds=tuple(kinds), selected=k, t=float(t),
                        sparkle=bool(sparkle))
        order = [i.instance_id for i in in_picture_order(self.found) if kinds[self.keys.index(i.instance_id)] == ITEM]
        title = "Meal"
        if k is not None:
            title = ("%s  %d of %d" % (words[k], order.index(selected) + 1, len(order)) if selected in order
                     else words[k])
        hints, message, cd = (), "", None
        if starting:                                         # (the choice taken: no hints, nothing more to do here)
            message = STARTING_TEXT
        elif countdown is not None:
            what = self.found[k].role if k is not None else ""
            cd = (("Hold ^ to eat" if what == "food" else "Hold ^ to drink") if countdown[0] == stick_confirm()
                  else "Hold v for Done", countdown[1])
        elif stick:
            hints = ("< > choose", "hold ^ go", "hold v done")
        else:
            message = "Tap to select, tap again to start"
        rip = meal_view.ripple_at(*ripple) if ripple is not None else None
        return meal_view.menu_overlay(outl, title, hints, message, cd, self.crop, rip)

    def draw(self, worker: bool = True, **kw) -> np.ndarray:
        ov = self.overlay(**kw)
        if worker:
            return meal_view.Renderer.get().render(self.rgb, ov, self.height)
        return meal_view.render(self.rgb, ov, bgr=False, aspect=1.0, height=self.height)

    def item_at(self, tap_point, image_size):
        """(the item under a tap on the frame, the tap in source px): the smallest mask holding it, else the nearest
        within a fingertip (taps.pick_mask), else the smallest box holding it; (None, xy) on nothing, (None, None)
        off the picture (a band, the letterbox)."""
        from rammp_feeding.ramms_ui_tools.taps import pick_mask, source_radius
        xy = self.layout.to_source(tap_point, image_size)
        if xy is None:
            return None, None
        h, w = self.rgb.shape[:2]
        with_mask = [(i, it) for i, it in enumerate(self.found) if it.mask is not None and it.mask.shape == (h, w)]
        if with_mask:
            masks = [type("M", (), dict(mask=it.mask, area=int(it.mask.sum())))() for _, it in with_mask]
            got = pick_mask(masks, xy, source_radius(self.layout))
            if got.index is not None:
                return with_mask[got.index][1], xy
        hit = [it for it in self.found if it.box[0] <= xy[0] <= it.box[2] and it.box[1] <= xy[1] <= it.box[3]]
        return (min(hit, key=lambda i: (i.box[2] - i.box[0]) * (i.box[3] - i.box[1])) if hit else None), xy


def stick_confirm() -> str:
    return stick.CONFIRM


class Menu:
    """One meal menu (see the module note). ui: the action's RunUI; ctx: its context; node_stick: stick.NodeStick or
    None; allow_stick: the stick may be taken (meal.stick.use, and not before the first leg with the food out of
    reach); tilter: meal_tilt.Tilter (started) or None; record_event(name, **kw): the run record's."""

    def __init__(self, ui, ctx, found: list, rgb: np.ndarray, hold=None, tilter=None, began: bool = False,
                 P: dict | None = None, record_event=None, clock=time.monotonic, sleep=time.sleep, worker: bool = True):
        self.ui, self.ctx, self.found = ui, ctx, list(found)
        self.pic = Picture(rgb, self.found)
        self.P = dict(stick.DEFAULTS, **(P or {}))
        self.began, self.tilter = bool(began), tilter
        self.clock, self.sleep = clock, sleep
        self.event = record_event or (lambda *a, **k: None)
        self.choice = stick.Choice([], P=self.P, exits=True)
        self.chosen = ""                                     # the item a tap or the stick chose (menu()'s chosen)
        self._lock = threading.Lock()
        self._state = dict(selected=None, buttons=(), countdown=None, ripple=None, stick=False, starting=False)
        self._tap = None
        self._t0 = clock()
        self.last_input = self._t0                           # (a tap, a step, a selection: the idle timer's start)
        self._last_draw = None
        self.worker = bool(worker)
        self.renderer = meal_view.Renderer.get() if worker else None
        self.hold = hold if hold is not None else stick.Hold(None, ctx.cancelled, now=clock)   # (last: nothing
        self.closed = False                                                                   # started above)

    @staticmethod
    def usable(ui) -> bool:
        """Whether this UI can be polled one event at a time (capability_ui's RunUI: _wait, send)."""
        return callable(getattr(type(ui), "_wait", None)) and callable(getattr(ui, "send", None))   # (a class's
        # own: never a MagicMock's made-up attribute)

    # ---- the picture (the view's thread: _Still's draw)
    def frame(self):
        """The frame now, or None where nothing changed and nothing moves (drawn in the engine's process: still)."""
        with self._lock:
            s = dict(self._state)
        t = self.clock() - self._t0
        animated = self.renderer is not None and self.renderer.in_worker
        ripple = None
        if s["ripple"] is not None:
            xy, t_tap, hit = s["ripple"]
            ph = (self.clock() - t_tap) / RIPPLE_S
            ripple = (xy, ph, hit) if 0.0 <= ph < 1.0 else None
        cd = s["countdown"] and round(s["countdown"][1], 1)
        key = (s["selected"], tuple(b["button_id"] for b in s["buttons"]), cd,
               ripple and round(ripple[1], 1), s["stick"], s["starting"])
        if not animated and key == self._last_draw:
            return None
        self._last_draw = key
        return self.pic.draw(worker=self.worker, selected=s["selected"], t=t, stick=s["stick"], buttons=s["buttons"],
                             countdown=None if s["starting"] else s["countdown"], ripple=ripple, sparkle=animated,
                             starting=s["starting"])

    def _show(self, **kw) -> None:
        with self._lock:
            self._state.update(kw)

    # ---- the inputs
    def _on_tap(self, event) -> None:
        """A tap on the overlay's picture (RunUI's on_image_tap, on the polling thread)."""
        stream = event.get("stream_id") or "engine/overlay"
        if stream != "engine/overlay":
            return
        it, xy = self.pic.item_at(event.get("tap_point") or [0, 0], event.get("image_size") or [0, 0])
        key = it.instance_id if it is not None else None
        if xy is not None:
            self._show(ripple=(xy, self.clock(), key in self.choice.keys))
        self.event("meal_tap", item=it.brief() if it is not None else None, xy=None if xy is None else
                   [round(float(v), 1) for v in xy])
        self._tap = key

    def _keys(self, buttons) -> list:
        ids = {b["button_id"] for b in buttons}
        return [i.instance_id for i in in_picture_order(self.found) if button_for(i, ids)]

    def ask(self, text: str, buttons: list, timeout_s: float, remake, selected: str = "") -> str | None:
        """The panel (text, buttons and Stop) until a button, a confirm or Done -> its button id, or None after
        timeout_s. remake(chosen) -> (text, buttons): the menu again with another item chosen. selected: the item
        the default button is for (menu.ringed)."""
        keys = self._keys(buttons)
        if keys != self.choice.keys:
            self.choice = stick.Choice(keys, selected=selected or None, P=self.P, exits=True)
        elif selected:
            self.choice.select(selected)
        said_stick = self.hold.ours()
        self._send(text, buttons, said_stick)
        self._show(selected=self.choice.selected, buttons=tuple(buttons), stick=said_stick)
        if self.tilter is not None and self.choice.selected:   # (the default, gold as it opens: looked at too)
            self.tilter.aim(self.choice.selected)
        wanted = {b["button_id"] for b in buttons}
        deadline = self.clock() + float(timeout_s)
        refresh = self.clock() + 1.0
        while True:
            got = self.ui._wait(wanted, 0.0, on_image_tap=self._on_tap)   # (one poll: Stop and a cancel as ever)
            if got in wanted:
                self.last_input = self.clock()
                return got
            now = self.clock()
            ours = self.hold.ours()
            if ours != said_stick:                              # (SHARED came, or went: the panel says what works)
                said_stick = ours
                self._send(text, buttons, ours)
                self._show(stick=ours)
                if ours:
                    self.choice.disarm()
            tap, self._tap = self._tap, None
            sample = self.hold.sample(now) if ours else None       # (never the stick unless the base is ours)
            if tap is not None or self.choice.moved(sample):
                self.last_input = now                          # (anything the user does: the idle timer again)
            g = self.choice.tap(tap) if tap is not None else self.choice.stick(sample, now)
            self._show(countdown=self.choice.countdown(now) if ours else None)
            if g is not None:
                self.event("meal_select", gesture=g.kind, item=g.key, by=g.by)
                if g.kind == stick.EXIT:
                    log.info("  [meal_mode] the stick held back: Done")
                    return "done_meal"
                it = next((i for i in self.found if i.instance_id == g.key), None)
                if g.kind == stick.CONFIRM and it is not None:
                    b = button_for(it, wanted)
                    if b is not None:
                        log.info("  [meal_mode] %s confirmed by %s: %s", g.key, g.by, b)
                        return b
                if g.kind == stick.SELECT and it is not None:
                    self.chosen = g.key
                    text, buttons = remake(g.key)
                    wanted = {b["button_id"] for b in buttons}
                    self._send(text, buttons, ours)
                    self._show(selected=g.key, buttons=tuple(buttons))
                    log.info("  [meal_mode] %s chosen by %s", g.key, g.by)
                    if self.tilter is not None:
                        self.tilter.aim(g.key)
            if now >= deadline:
                return None
            if now >= refresh:
                resend = getattr(self.ui, "_resend_if_dropped", None)
                if callable(resend):
                    resend()
                refresh = now + 1.0
            self.sleep(POLL_S)

    def _send(self, text: str, buttons: list, ours: bool) -> None:
        self.ui.send(text + "\n" + (STICK_TEXT if ours else TAP_TEXT), list(buttons) + [STOP_BUTTON], title="Meal")

    # ---- the end
    def close(self, result: str) -> str:
        """The menu's end. Eat, a drink or Look again: the picture says the choice was taken (the chosen one gold,
        "Starting..."), then the camera back at the look's joints. Done, a failure or a cancel: the tilt stopped where
        it is, no move (the action ends, or is failing). The base's hold is not touched (the meal's: stick.end_meal).
        -> what the camera did. Never raises; once."""
        if self.closed:
            return ""
        self.closed = True
        go_on = (result in GO_ON or str(result).startswith("drink:")) and not self.ctx.cancelled()
        if go_on:
            self._show(starting=True, countdown=None)
            try:
                self.ui.send(STARTING_TEXT, [STOP_BUTTON], title="Meal")
            except Exception:  # noqa: BLE001
                pass
        if self.tilter is None:
            return "no tilt"
        try:
            if go_on:
                return "centred" if self.tilter.centre() else "not centred"
            self.tilter.stop()
            return "stopped"
        except Exception as e:  # noqa: BLE001
            log.warning("  [meal_mode] the camera was not brought back to the look (%s: %s)", type(e).__name__, e)
            return "failed"
