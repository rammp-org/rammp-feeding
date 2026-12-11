"""meal_mode's selection UI offline (rammp_feeding/stick.py, meal_menu.py, meal_view.py, meal_tilt.py,
piece_choice.py): no ROS, no arm, no MIB.

  the choice     the stick steps left / right in picture order (never past an end), held forward confirms, held back
                 is Done; a stick already held when it opens never fires; a tap selects, a tap on the selected one
                 confirms; the bite's choice has no Done
  the base       Done (and Look again before the first leg) hands driving back, everything else leaves it IDLE; the
                 hand-back waits for a centred stick and gives up when none comes or on a cancel
  the picture    a tap on the rendered frame lands on the item drawn there (the same layout the frame was drawn with);
                 a tap on a band or the letterbox is nothing; the outlines are drawn and the selected one is gold
  the menu       taps and a fake stick through Menu.ask: select, confirm (Eat / the drink's button), Done; the stick
                 ignored while the base is not ours; the camera tilts toward each selection and is centred at close
  the tilt       fraction of the way, at most max_deg, about the camera's centre; refused with no IK or a joint
                 over max_joint_deg; no tilt when the arm is not at the look
  the bite       the piece window: the engine's piece when nothing happens, a tap or the stick picks another, a tap on
                 the gold one goes at once, any input restarts the countdown
(python3 tests/unit_meal_ui.py)"""

from __future__ import annotations

import math
import threading
import time
import unittest
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)
import numpy as np

from rammp_feeding import meal_menu, meal_tilt, piece_choice, record, stick
from rammp_feeding.meal_look import Item
from rammp_feeding.ramms_ui_tools import style

P = dict(stick.DEFAULTS)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def feed(choice, sample, t0, seconds, dt=0.05):
    """sample held from t0 for seconds -> [Got...], the time after."""
    out, t = [], t0
    while t < t0 + seconds:
        g = choice.stick(sample, t)
        if g is not None:
            out.append(g)
        t += dt
    return out, t


class TheChoice(unittest.TestCase):
    def test_steps_in_order_never_past_an_end(self):
        c = stick.Choice(["a", "b", "c"], selected="a", P=P)
        got, t = feed(c, (0.0, 0.0), 0.0, 1.0)                      # (centred: armed)
        self.assertEqual(got, [])
        for want in ("b", "c"):
            got, t = feed(c, (0.9, 0.0), t, 0.2)
            self.assertEqual([(g.kind, g.key) for g in got], [(stick.SELECT, want)])
            _, t = feed(c, (0.0, 0.0), t, 0.3)
        got, t = feed(c, (0.9, 0.0), t, 0.2)                        # (at the right end: nothing)
        self.assertEqual(got, [])
        _, t = feed(c, (0.0, 0.0), t, 0.3)
        got, t = feed(c, (-0.9, 0.0), t, 0.2)
        self.assertEqual([(g.kind, g.key) for g in got], [(stick.SELECT, "b")])

    def test_held_forward_confirms_held_back_is_done(self):
        c = stick.Choice(["a", "b"], selected="b", P=P)
        _, t = feed(c, (0.0, 0.0), 0.0, 1.0)
        got, t2 = feed(c, (0.0, 0.9), t, 0.6)                        # (shorter than confirm_hold_s: nothing yet)
        self.assertEqual(got, [])
        self.assertEqual(c.countdown(t2)[0], stick.CONFIRM)
        got, t = feed(c, (0.0, 0.9), t2, 0.5)
        self.assertEqual([(g.kind, g.key, g.by) for g in got], [(stick.CONFIRM, "b", "stick")])
        _, t = feed(c, (0.0, 0.0), t, 1.0)
        got, t = feed(c, (0.0, -0.9), t, 1.0)
        self.assertEqual(got, [])                                    # (1 s of 1.5 s)
        got, t = feed(c, (0.0, -0.9), t, 0.7)
        self.assertEqual([g.kind for g in got], [stick.EXIT])

    def test_a_stick_already_held_never_fires(self):
        c = stick.Choice(["a", "b"], selected="a", P=P)
        got, _ = feed(c, (0.0, 0.95), 0.0, 3.0)                      # (driving up to the table, still held)
        self.assertEqual(got, [])
        got, _ = feed(c, (0.95, 0.0), 3.0, 1.0)
        self.assertEqual(got, [])

    def test_taps(self):
        c = stick.Choice(["a", "b"], selected="a", P=P)
        self.assertEqual(c.tap("b"), stick.Got(stick.SELECT, "b", "tap"))
        self.assertEqual(c.tap("b"), stick.Got(stick.CONFIRM, "b", "tap"))
        self.assertIsNone(c.tap(None))
        self.assertIsNone(c.tap("zz"))

    def test_the_bites_choice_has_no_done(self):
        c = stick.Choice([0, 1], selected=0, P=P, exits=False)
        _, t = feed(c, (0.0, 0.0), 0.0, 1.0)
        got, _ = feed(c, (0.0, -0.9), t, 3.0)
        self.assertEqual(got, [])


class FakeBase:
    """BaseHold's surface: enter / check / exit / hand_back, recorded."""

    def __init__(self, enter_ok=True):
        self.calls, self.token, self.acquired, self.enter_ok, self.lost = [], None, False, enter_ok, ""

    def enter(self, cancelled, timeout_s):
        self.calls.append("enter")
        self.acquired = True
        if not self.enter_ok:
            self.token = None
            return False, "no SHARED"
        self.token, self.lost = [1], ""
        return True, ""

    def check(self):
        return "not ours" if self.token is None else self.lost

    def exit(self):
        self.calls.append("exit")
        self.token = None

    def hand_back(self, ready, cancelled, timeout_s):
        self.calls.append("hand_back")
        self.token = None
        return ""


class FakeNodeStick:
    def __init__(self, samples=None, enter_ok=True):
        self.base = FakeBase(enter_ok)
        self.P = dict(P, base=dict(P["base"]), no_stick_s=1.0, hand_back_wait_s=2.0)
        self.samples = samples

    @property
    def fresh(self):
        ns = self

        class F:
            @staticmethod
            def get(t):
                return ns.samples(t) if callable(ns.samples) else ns.samples
        return F


def started(h):
    h.start()
    if h._thread is not None:
        h._thread.join(2.0)


class TheBase(unittest.TestCase):
    def test_wait_centred(self):
        clk = Clock()
        P2 = dict(P, no_stick_s=1.0)
        samples = {"s": (0.5, 0.0)}
        clk_then = clk.t + 0.5

        def get(t):
            if t > clk_then:
                samples["s"] = (0.0, 0.01)
            return samples["s"]
        self.assertTrue(stick.wait_centred(get, clk, clk.sleep, P2, lambda: False))
        self.assertGreaterEqual(clk.t - clk_then, float(P["centred_s"]) - 0.06)
        self.assertFalse(stick.wait_centred(lambda t: None, clk, clk.sleep, P2, lambda: False))   # (no stick)
        self.assertFalse(stick.wait_centred(lambda t: (0.0, 0.0), clk, clk.sleep, P2, lambda: True))  # (cancelled)

    def test_wait_centred_is_bounded_while_the_stick_stays_off_centre(self):
        clk = Clock()
        t0 = clk.t
        self.assertFalse(stick.wait_centred(lambda t: (0.6, 0.0), clk, clk.sleep, dict(P, hand_back_wait_s=10.0),
                                            lambda: False))
        self.assertAlmostEqual(clk.t - t0, 10.0, delta=0.2)

    def test_hold_without_a_node_stick(self):
        h = stick.Hold(None, lambda: False)
        h.start()
        self.assertFalse(h.ours())
        self.assertIsNone(h.sample(0.0))
        self.assertEqual(h.release("hand_back"), "not held")

    def test_one_hold_kept_and_taken_again_after_a_loss(self):
        ns = FakeNodeStick((0.0, 0.0))
        h = stick.Hold(ns, lambda: False)
        started(h)
        self.assertTrue(h.ours())
        started(h)
        started(h)                                                # (ours: never taken again, no cycling)
        self.assertEqual(ns.base.calls, ["enter"])
        ns.base.lost = "the base left SHARED"
        self.assertFalse(h.ours())
        self.assertIsNone(h.sample(0.0))                          # (lost: the stick is not read)
        started(h)                                                # (the next menu: let go, taken again)
        self.assertEqual(ns.base.calls, ["enter", "exit", "enter"])
        self.assertTrue(h.ours())

    def test_hand_back_waits_for_a_centred_stick_then_enables(self):
        ns = FakeNodeStick((0.0, 0.0))
        h = stick.Hold(ns, lambda: False)
        started(h)
        self.assertEqual(h.release("hand_back"), "enabled")
        self.assertEqual(ns.base.calls, ["enter", "hand_back"])
        started(h)                                                # (released: never taken again this action)
        self.assertEqual(ns.base.calls, ["enter", "hand_back"])

    def test_hand_back_off_centre_ends_idle_in_time_and_stop_ends_it_at_once(self):
        ns = FakeNodeStick((0.7, 0.0))
        h = stick.Hold(ns, lambda: False)
        started(h)
        t0 = time.monotonic()
        self.assertEqual(h.release("hand_back"), "idle: the stick not centred")
        self.assertLess(time.monotonic() - t0, 3.0)               # (hand_back_wait_s 2 s here)
        self.assertEqual(ns.base.calls, ["enter", "exit"])
        ns = FakeNodeStick((0.7, 0.0))
        h = stick.Hold(ns, lambda: False)
        started(h)

        class UI:
            user_stopped = False
            sent = []

            def send(self, message, buttons, **kw):
                self.sent.append(message)

            def _wait(self, wanted, timeout_s, raise_on_cancel=True, **kw):
                self.user_stopped = True                          # (Stop tapped on "Let go of the joystick")
                return None
        ui = UI()
        t0 = time.monotonic()
        self.assertEqual(stick.hand_back(h, ui, Ctx()), stick.HMI_TEXT)
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertEqual(ui.sent, [stick.LET_GO_TEXT])
        self.assertEqual(ns.base.calls, ["enter", "exit"])

    def test_end_meal_once(self):
        class E:
            pass
        for ok, cancelled, want in ((True, False, ["enter", "hand_back"]), (False, False, ["enter", "exit"]),
                                    (True, True, ["enter", "exit"])):
            e = E()
            ns = FakeNodeStick((0.0, 0.0))
            e._meal_hold = stick.Hold(ns, lambda: False)
            started(e._meal_hold)
            ctx = Ctx()
            ctx.c = cancelled
            stick.end_meal(e, FakeUI(), ctx, ok)
            self.assertEqual(ns.base.calls, want, (ok, cancelled))
            self.assertIsNone(e._meal_hold)
            self.assertEqual(stick.end_meal(e, FakeUI(), ctx, ok), "")     # (once: nothing the second time)
            self.assertEqual(ns.base.calls, want)
        e = E()                                                   # (SHARED never reached: the base left IDLE by the
        ns = FakeNodeStick((0.0, 0.0), enter_ok=False)            # failed enter -- Done still hands it back)
        e._meal_hold = stick.Hold(ns, lambda: False)
        started(e._meal_hold)
        stick.end_meal(e, FakeUI(), Ctx(), True)
        self.assertEqual(ns.base.calls, ["enter", "hand_back"])


# ------------------------------------------------------------------ the picture
H, W = 400, 640


def item(role, iid, box, label=None):
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[0:H, 0:W]
    m[((xx - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2 + ((yy - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2 <= 1.0] = True
    return Item(role=role, label=label or role, score=0.9, xyz=[0.5, 0.1 * len(iid), 0.1], radius_m=0.04,
                height_m=0.08, box=list(box), points=200, mask=m, instance_id=iid)


def scene():
    rng = np.random.default_rng(0)
    rgb = (rng.integers(90, 160, (H, W, 3))).astype(np.uint8)
    return rgb, [item("food", "bowl_1", (300, 150, 420, 250)), item("fork", "holder_1", (200, 140, 260, 260)),
                 item("drink", "cup_1", (60, 120, 130, 250), "cup"), item("drink", "cup_2", (470, 160, 530, 260),
                                                                           "cup")]


BUTTONS = [{"button_id": "eat", "label": "Eat"}, {"button_id": "drink:cup_1", "label": "Drink (left cup)"},
           {"button_id": "drink:cup_2", "label": "Drink (right cup)"}, {"button_id": "look", "label": "Look again"},
           {"button_id": "done_meal", "label": "Done"}]


def frame_of(layout, u, v):
    """Source pixel -> the rendered frame's pixel (the inverse of Layout.to_source)."""
    x0, y0, x1, y1 = layout.region
    ax0, ay0, ax1, ay1 = layout.shown
    return ax0 + (u - x0) * (ax1 - ax0) / (x1 - x0), ay0 + (v - y0) * (ay1 - ay0) / (y1 - y0)


class ThePicture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rgb, cls.found = scene()
        cls.pic = meal_menu.Picture(cls.rgb, cls.found)

    def test_a_tap_lands_on_the_item_drawn_there(self):
        L = self.pic.layout
        size = (L.width, L.height)
        for it in self.found:
            vs, us = np.nonzero(it.mask)
            fx, fy = frame_of(L, us.mean(), vs.mean())
            got, xy = self.pic.item_at([fx, fy], size)
            self.assertIs(got, it, it.instance_id)
            self.assertLess(math.hypot(xy[0] - us.mean(), xy[1] - vs.mean()), 2.0)
            gx, gy = self.pic.item_at([fx * 2, fy * 2], (size[0] * 2, size[1] * 2))     # (the bridge's own size)
            self.assertIs(gx, it)

    def test_a_tap_on_nothing_or_off_the_picture(self):
        L = self.pic.layout
        fx, fy = frame_of(L, 20, 20)                                  # (the table's corner, if shown)
        got, xy = self.pic.item_at([fx, fy], (L.width, L.height))
        self.assertIsNone(got)
        got, xy = self.pic.item_at([L.width / 2, 2], (L.width, L.height))   # (the title band)
        self.assertEqual((got, xy), (None, None))

    def test_drawn_outlined_the_selected_gold(self):
        out = self.pic.draw(worker=False, selected="bowl_1", buttons=BUTTONS, sparkle=False)
        self.assertEqual(out.shape, (720, 720, 3))
        L = self.pic.layout
        near = lambda rgb: np.abs(out.astype(int) - np.array(rgb)).max(-1) < 30  # noqa: E731
        food = self.found[0]
        fx0, fy0 = frame_of(L, food.box[0], food.box[1])
        fx1, fy1 = frame_of(L, food.box[2], food.box[3])
        roi = (slice(int(fy0) - 8, int(fy1) + 8), slice(int(fx0) - 8, int(fx1) + 8))
        self.assertGreater(near(style.ROLE_SELECTED)[roi].sum(), 100)            # the food gold
        cup = self.found[2]
        cx0, cy0 = frame_of(L, cup.box[0], cup.box[1])
        cx1, cy1 = frame_of(L, cup.box[2], cup.box[3])
        roi = (slice(int(cy0) - 8, int(cy1) + 8), slice(int(cx0) - 8, int(cx1) + 8))
        self.assertGreater(near(style.ITEM_BLUE)[roi].sum(), 100)                # a drink blue
        self.assertEqual(near(style.ROLE_SELECTED)[roi].sum(), 0)
        vs, us = np.nonzero(food.mask)                                           # (its inside: the picture, no tint)
        cx, cy = frame_of(L, us.mean(), vs.mean())
        inside = out[int(cy) - 5:int(cy) + 5, int(cx) - 5:int(cx) + 5].astype(int)
        self.assertLess(np.abs(inside.mean((0, 1)) - self.rgb.reshape(-1, 3).mean(0)).max(), 25)

    def test_picture_order_and_labels(self):
        self.assertEqual([i.instance_id for i in meal_menu.in_picture_order(self.found)], ["cup_1", "bowl_1", "cup_2"])
        w = meal_menu.labels(self.found)
        self.assertEqual((w["bowl_1"], w["holder_1"], w["cup_1"], w["cup_2"]), ("Food", "Fork", "Left cup",
                                                                                 "Right cup"))


# ------------------------------------------------------------------ the menu, through Menu.ask
class FakeUI:
    """capability_ui.RunUI's polling half: events queued by the test, one per _wait."""

    def __init__(self):
        self.sent, self.events = [], []

    def send(self, message, buttons, **kw):
        self.sent.append((message, [b["button_id"] for b in buttons]))

    def _wait(self, wanted, timeout_s, on_tap=None, raise_on_cancel=True, on_image_tap=None):
        if self.events:
            e = self.events.pop(0)
            if callable(e):
                return e()
            if isinstance(e, dict):
                on_image_tap(e)
                return None
            return e
        return None


class Ctx:
    def __init__(self):
        self.c = False

    def cancelled(self):
        return self.c


class FakeHold:
    def __init__(self, samples, ours=True):
        self.samples, self._ours, self.released = list(samples), ours, []

    def start(self):
        pass

    def ours(self):
        return self._ours

    def sample(self, t=None):
        return self.samples.pop(0) if self.samples else (0.0, 0.0)

    def release(self, how="idle", on_wait=None):
        self.released.append(how)
        return how
    ns = None


class FakeTilter:
    def __init__(self):
        self.aims, self.centred, self.stopped = [], 0, 0

    def aim(self, key):
        self.aims.append(key)

    def centre(self):
        self.centred += 1
        return True

    def stop(self):
        self.stopped += 1


class TheMenu(unittest.TestCase):
    def menu(self, hold=None, began=True):
        rgb, found = scene()
        clk = Clock()
        ui = FakeUI()
        tilt = FakeTilter()
        m = meal_menu.Menu(ui, Ctx(), found, rgb, hold=hold, tilter=tilt, began=began, P=P, clock=clk,
                           sleep=clk.sleep, worker=False)
        return m, ui, tilt, found

    def remake(self, m):
        def f(key):
            return "menu for %s" % key, BUTTONS
        return f

    def tap_on(self, m, iid):
        L = m.pic.layout
        it = next(i for i in m.found if i.instance_id == iid)
        vs, us = np.nonzero(it.mask)
        fx, fy = frame_of(L, us.mean(), vs.mean())
        return {"tap_point": [fx, fy], "image_size": [L.width, L.height]}

    def test_tap_selects_then_confirms(self):
        m, ui, tilt, _ = self.menu()
        ui.events = [self.tap_on(m, "cup_2"), None, self.tap_on(m, "cup_2")]
        got = m.ask("menu", BUTTONS, 60.0, self.remake(m), selected="bowl_1")
        self.assertEqual(got, "drink:cup_2")
        self.assertEqual(m.chosen, "cup_2")
        self.assertEqual(tilt.aims, ["bowl_1", "cup_2"])          # (the default looked at as it opens)
        self.assertIn("Tap food or a drink", ui.sent[0][0])
        self.assertIn("stop", ui.sent[0][1])

    def test_a_button_is_a_button(self):
        m, ui, _, _ = self.menu()
        ui.events = [None, "look"]
        self.assertEqual(m.ask("menu", BUTTONS, 60.0, self.remake(m), selected="bowl_1"), "look")

    def test_the_stick_steps_confirms_and_is_done(self):
        centred = [(0.0, 0.0)] * 20
        flick = [(-0.9, 0.0)] * 3 + [(0.0, 0.0)] * 10                # (selected bowl_1: left is cup_1)
        hold_up = [(0.0, 0.95)] * 30
        m, ui, tilt, _ = self.menu(FakeHold(centred + flick + hold_up))
        got = m.ask("menu", BUTTONS, 60.0, self.remake(m), selected="bowl_1")
        self.assertEqual(got, "drink:cup_1")
        self.assertEqual(tilt.aims, ["bowl_1", "cup_1"])
        self.assertIn("Joystick", ui.sent[0][0])
        m, ui, tilt, _ = self.menu(FakeHold(centred + [(0.0, -0.95)] * 60))
        self.assertEqual(m.ask("menu", BUTTONS, 60.0, self.remake(m), selected="bowl_1"), "done_meal")

    def test_no_stick_while_the_base_is_not_ours(self):
        m, ui, _, _ = self.menu(FakeHold([(0.0, 0.0)] * 20 + [(0.0, 0.95)] * 60, ours=False))
        self.assertIsNone(m.ask("menu", BUTTONS, 3.0, self.remake(m), selected="bowl_1"))   # (timed out)

    def test_close_centres_only_before_a_leg_and_never_touches_the_base(self):
        for result, centred, stopped in (("eat", 1, 0), ("drink:cup_1", 1, 0), ("look", 1, 0), ("done", 0, 1),
                                         ("failed", 0, 1), ("cancelled", 0, 1)):
            h = FakeHold([])
            m, ui, tilt, _ = self.menu(h)
            m.close(result)
            m.close(result)                                           # (once)
            self.assertEqual((tilt.centred, tilt.stopped, h.released), (centred, stopped, []), result)
            self.assertEqual(m._state["starting"], bool(centred), result)   # (the choice shown taken at once)
            self.assertEqual([t for t, _ in ui.sent], [meal_menu.STARTING_TEXT] if centred else [], result)
        m, ui, tilt, _ = self.menu(FakeHold([]))
        m.ctx.c = True
        m.close("eat")
        self.assertEqual((tilt.centred, tilt.stopped), (0, 1))       # (a cancel: no move)

    def test_starting_picture(self):
        m, ui, _, _ = self.menu()
        m._show(selected="bowl_1", buttons=tuple(BUTTONS))
        a = m.frame()
        m.close("eat")
        b = m.frame()
        self.assertIsNotNone(b)                                       # (redrawn: hints gone, "Starting...")
        self.assertGreater(np.abs(a[-80:].astype(int) - b[-80:].astype(int)).max(), 60)

    def test_any_input_restarts_the_idle_timer(self):
        m, ui, _, _ = self.menu(FakeHold([(0.0, 0.0)] * 20 + [(-0.9, 0.0)] * 3 + [(0.0, 0.0)] * 400))
        t_open = m.last_input
        m.ask("menu", BUTTONS, 3.0, self.remake(m), selected="bowl_1")
        self.assertGreater(m.last_input, t_open + 0.5)                # (the flick at ~1 s)
        m, ui, _, _ = self.menu()
        t_open = m.last_input
        ui.events = [None] * 30 + [self.tap_on(m, "cup_2")]
        m.ask("menu", BUTTONS, 3.0, self.remake(m), selected="bowl_1")
        self.assertGreater(m.last_input, t_open + 1.0)

    def test_frames_drawn(self):
        m, ui, _, _ = self.menu()
        m._show(selected="bowl_1", buttons=tuple(BUTTONS))
        f = m.frame()
        self.assertEqual(f.shape, (720, 720, 3))


# ------------------------------------------------------------------ the tilt
def look_down():
    """A camera at (0.5, 0, 0.6) looking straight down (optical z = -base z), x along base x."""
    return np.array([0.5, 0.0, 0.6]), np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])


class FakeArm:
    """Joints are (x, y, z, rx, ry, rz) of the tool in deg-ish units: tool(q) -> (T, R); ik inverts it exactly."""

    def __init__(self, ik_ok=True, scale=1.0):
        self.ik_ok, self.scale, self.went, self._q = ik_ok, scale, [], [0.0] * 6
        self.T0, self.R0 = np.array([0.5, 0.0, 0.7]), look_down()[1]     # (the camera 0.1 m below the tool)

    def tool(self, q=None):
        return self.T0.copy(), self.R0.copy()

    def ik(self, T, R, seed):
        if not self.ik_ok:
            return None
        dR = R @ self.R0.T                                            # (the rotation as its angle per axis, deg)
        rv = np.degrees([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2.0
        return list(np.asarray(seed, float) + self.scale * np.r_[1000 * (T - self.T0), rv])

    def q(self):
        return list(self._q)

    def goto(self, goal, label, dps=None):
        self.went.append((list(goal), label))
        self._q = list(goal)


def cam(arm, q):
    return look_down()


TP = dict(meal_tilt.DEFAULTS)


class TheTilt(unittest.TestCase):
    def test_turn_fraction_and_cap(self):
        o, Rc = look_down()
        p = o + np.array([0.6, 0.0, -0.6])                            # (45 deg off the axis)
        R, a = meal_tilt.turn(o, Rc, p, 0.3, math.radians(20))
        self.assertAlmostEqual(math.degrees(a), 13.5, places=3)
        z1 = R @ Rc[:, 2]
        d = (p - o) / np.linalg.norm(p - o)
        self.assertAlmostEqual(math.degrees(math.acos(z1 @ d)), 31.5, places=3)   # (toward it, the rest left)
        R, a = meal_tilt.turn(o, Rc, p, 0.3, math.radians(4))
        self.assertAlmostEqual(math.degrees(a), 4.0, places=6)
        R, a = meal_tilt.turn(o, Rc, o + np.array([0, 0, -0.5]), 0.3, math.radians(4))    # (on the axis)
        self.assertEqual(a, 0.0)

    def test_goal_keeps_the_camera_centre(self):
        arm = FakeArm()
        o, Rc = look_down()
        q, a, why = meal_tilt.goal(arm, [0.0] * 6, o + np.array([0.3, 0.2, -0.5]), TP, camera_pose=cam)
        self.assertEqual(why, "")
        self.assertAlmostEqual(math.degrees(a), 4.0, places=4)
        T1 = arm.T0 + (np.asarray(q[:3]) / 1000.0)
        rv = np.radians(q[3:])
        R1 = meal_tilt.rotation(rv / np.linalg.norm(rv), np.linalg.norm(rv)) @ arm.R0
        c = arm.R0.T @ (o - arm.T0)
        self.assertLess(np.linalg.norm(T1 + R1 @ c - o), 2e-4)        # (the camera's centre where it was)

    def test_refusals(self):
        o, _ = look_down()
        p = o + np.array([0.3, 0.2, -0.5])
        q, a, why = meal_tilt.goal(FakeArm(ik_ok=False), [0.0] * 6, p, TP, camera_pose=cam)
        self.assertIsNone(q)
        self.assertEqual(why, "no IK solution")
        q, a, why = meal_tilt.goal(FakeArm(scale=50.0), [0.0] * 6, p, TP, camera_pose=cam)
        self.assertIsNone(q)
        self.assertIn("a joint would turn", why)

    def test_tilter_aims_latest_and_centres(self):
        import rammp_feeding.scene as scene_mod
        orig = scene_mod.camera_pose
        scene_mod.camera_pose = cam
        try:
            arm = FakeArm()
            o, _ = look_down()
            t = meal_tilt.Tilter(arm, [0.0] * 6, {"a": list(o + [0.3, 0, -0.5]), "b": list(o + [-0.3, 0, -0.5])},
                                 TP)
            self.assertTrue(t.start())
            t.aim("a")
            for _ in range(200):
                if t.moves:
                    break
                threading.Event().wait(0.01)
            t.aim("b")
            for _ in range(200):
                if len(t.moves) >= 2:
                    break
                threading.Event().wait(0.01)
            self.assertEqual([k for k, _ in t.moves], ["a", "b"])
            self.assertTrue(t.centre())
            self.assertEqual(arm.went[-1][0], [0.0] * 6)              # (back at the look's exact joints)
            arm2 = FakeArm()
            arm2._q = [5.0, 0, 0, 0, 0, 0]
            t2 = meal_tilt.Tilter(arm2, [0.0] * 6, {}, TP)
            self.assertFalse(t2.start())                              # (not at the look: no tilt)
            t2.aim("a")
            self.assertFalse(t2.centre())
            self.assertEqual(arm2.went, [])
        finally:
            scene_mod.camera_pose = orig


# ------------------------------------------------------------------ the bite's piece window
class FakeView:
    def __init__(self, n):
        self.aimed, self.counts, self.n = [], [], n
        self.tap_hits = {}

    def aim(self, target):
        self.aimed.append(target["_view"].chosen)

    def choosing(self, frac, text=""):
        self.counts.append(frac)

    def piece_at(self, tap_point, image_size):
        return self.tap_hits.get(tuple(tap_point))


class V:
    def __init__(self, masks, chosen):
        self.masks, self.chosen, self.q = masks, chosen, [0.0] * 6


def target_with(n=3):
    masks = []
    for i in range(n):                                 # (piece i at x = 300 - 100 i: rank order right to left)
        m = np.zeros((H, W), bool)
        m[100:140, 300 - 100 * i:340 - 100 * i] = True
        masks.append(m)
    cands = [dict(piece=dict(id=i), _view=V(masks, i)) for i in range(n)]
    t = dict(cands[0])
    t["_candidates"] = cands
    return t


class ThePieceWindow(unittest.TestCase):
    def window(self, hold=None, seconds=3.0):
        clk = Clock()
        ui = FakeUI()
        view = FakeView(3)
        tgt = target_with()
        w = piece_choice.Window(ui, view, tgt, seconds, hold=hold, P=P, clock=clk, sleep=clk.sleep)
        return w, ui, view, clk, tgt

    def test_picture_order(self):
        self.assertEqual(piece_choice.order(target_with()["_candidates"]), [2, 1, 0])

    def test_nothing_the_engines_piece_after_the_countdown(self):
        w, ui, view, clk, tgt = self.window()
        t0 = clk.t
        self.assertIs(w.run(), tgt)
        self.assertAlmostEqual(clk.t - t0, 3.0, delta=0.11)
        self.assertEqual(view.counts[-1], None)
        self.assertGreater(len(view.counts), 10)
        self.assertEqual(ui.sent[0][1], ["piece_go", "stop"])

    def test_a_tap_picks_another_a_second_tap_goes_at_once(self):
        w, ui, view, clk, tgt = self.window()
        view.tap_hits = {(1.0, 1.0): 2}
        ui.events = [None] * 20 + [{"tap_point": [1.0, 1.0], "image_size": [800, 500]}, None,
                                   {"tap_point": [1.0, 1.0], "image_size": [800, 500]}]
        t0 = clk.t
        got = w.run()
        self.assertEqual(got["piece"]["id"], 2)
        self.assertEqual(got["_candidates"], tgt["_candidates"])
        self.assertEqual(view.aimed, [2])
        self.assertLess(clk.t - t0, 2.0)

    def test_a_tap_restarts_the_countdown(self):
        w, ui, view, clk, tgt = self.window()
        view.tap_hits = {(1.0, 1.0): 1}
        ui.events = [None] * 50 + [{"tap_point": [1.0, 1.0], "image_size": [800, 500]}]   # (at 2.5 s)
        t0 = clk.t
        got = w.run()
        self.assertEqual(got["piece"]["id"], 1)
        self.assertGreater(clk.t - t0, 5.0)

    def test_the_button_goes_with_the_engines(self):
        w, ui, view, clk, tgt = self.window()
        ui.events = [None, "piece_go"]
        self.assertIs(w.run(), tgt)

    def test_the_stick_steps_and_confirms(self):
        samples = [(0.0, 0.0)] * 20 + [(-0.9, 0.0)] * 3 + [(0.0, 0.0)] * 10 + [(0.0, 0.95)] * 30
        w, ui, view, clk, tgt = self.window(FakeHold(samples))
        got = w.run()                                               # (rank 0 is the rightmost: left is piece 1)
        self.assertEqual(got["piece"]["id"], 1)
        self.assertIn("stick", ui.sent[0][0])

    def test_hook_no_op_cases(self):
        class E:
            _run_ui = None
        tgt = target_with()
        self.assertIs(piece_choice.run(E(), FakeView(3), tgt), tgt)
        E._run_ui = (FakeUI(), Ctx())
        one = target_with(1)
        self.assertIs(piece_choice.run(E(), FakeView(1), one), one)
        self.assertIs(piece_choice.run(E(), None, tgt), tgt)


# ------------------------------------------------------------------ the menu's open and close in Meal (meal.py)
class MCtx(Ctx):
    def checkpoint(self):
        pass

    def progress(self, *a, **k):
        pass


class FakeSession:
    def __init__(self, ask=None):
        self.closed, self._ask, self.last_input = [], ask, time.monotonic()

    def frame(self):
        return None

    def ask(self, text, buttons, timeout_s, remake, selected=""):
        return self._ask(self) if self._ask else None

    def close(self, result):
        self.closed.append(result)


def a_meal(engine=None, began=False, eat_why=""):
    from rammp_feeding import meal
    rgb, found = scene()
    m = meal.Meal.__new__(meal.Meal)
    m.engine, m.ctx, m.ui, m.items, m.rgb = engine or type("E", (), {})(), MCtx(), FakeUI(), found, rgb
    m.ui.connected = True
    m.eat_why, m.began, m.drinks, m.table_z = eat_why, began, None, 0.0
    m._get = lambda: (None, FakeArm())
    return m


class TheMealMenu(unittest.TestCase):
    def test_a_raise_while_opening_still_closes_the_session(self):
        from rammp_feeding import meal
        m = a_meal()
        sess = FakeSession()
        with mock.patch.object(meal.Meal, "_menu_session", lambda self, began: sess), \
                mock.patch.object(meal, "_Still", side_effect=RuntimeError("no thread")):
            with self.assertRaises(RuntimeError):
                m.choose("eat", "")
        self.assertEqual(sess.closed, ["failed"])

    def test_a_raise_in_the_menu_closes_the_session_then_the_picture(self):
        from rammp_feeding import meal
        m = a_meal()
        order = []
        sess = FakeSession(ask=lambda s: (_ for _ in ()).throw(ValueError("bug")))
        sess.close = lambda r: order.append(("session", r))

        class Still:
            def __init__(self, *a, **k):
                pass

            def close(self):
                order.append(("view", None))
        with mock.patch.object(meal.Meal, "_menu_session", lambda self, began: sess), \
                mock.patch.object(meal, "_Still", Still):
            with self.assertRaises(ValueError):
                m.choose("eat", "")
        self.assertEqual(order, [("session", "failed"), ("view", None)])

    def test_the_idle_end_counts_from_the_last_input(self):
        from rammp_feeding import meal
        m = a_meal()
        t0 = time.monotonic()

        def ask(s):
            time.sleep(0.05)
            if time.monotonic() - t0 < 0.4:
                s.last_input = time.monotonic()                   # (the user tapping for 0.4 s)
            return None
        sess = FakeSession(ask=ask)

        class Still:
            def __init__(self, *a, **k):
                pass

            def close(self):
                pass
        with mock.patch.object(meal.Meal, "_menu_session", lambda self, began: sess), \
                mock.patch.object(meal, "_Still", Still), \
                mock.patch.object(meal, "M", lambda: dict(meal.DEFAULTS, idle_s=0.3)):
            self.assertEqual(m.choose("eat", ""), "done")
        self.assertGreater(time.monotonic() - t0, 0.65)           # (0.4 s of taps, then 0.3 s idle)
        self.assertEqual(sess.closed, ["done"])

    def test_a_menu_that_fails_to_open_stops_its_tilter(self):
        from rammp_feeding import meal_look
        m = a_meal()
        tilt = mock.MagicMock()
        tilt.start.return_value = True
        with mock.patch.object(meal_tilt, "Tilter", return_value=tilt), \
                mock.patch.object(meal_look, "joints", return_value=([0.0] * 7, "meal_look")), \
                mock.patch.object(meal_menu, "Menu", side_effect=RuntimeError("renderer")), \
                mock.patch.object(meal_menu.Menu, "usable", return_value=True, create=True):
            self.assertIsNone(m._menu_session(False))
        tilt.stop.assert_called_once()

    def test_the_hold_is_the_meals_and_handed_back_when_the_food_is_out_of_reach_before_the_first_leg(self):
        from rammp_feeding import meal_look
        e = type("E", (), {})()
        e._meal_stick = FakeNodeStick((0.0, 0.0))
        e._meal_hold = None
        m = a_meal(engine=e)
        with mock.patch.object(meal_tilt, "T", return_value=dict(meal_tilt.DEFAULTS, use=False)), \
                mock.patch.object(meal_look, "joints", return_value=([0.0] * 7, "meal_look")):
            s1 = m._menu_session(False)
            h = e._meal_hold
            self.assertIsNotNone(h)
            h._thread.join(2.0)
            m.began = True
            s2 = m._menu_session(True)                            # (after a leg: the same hold, never re-taken)
            self.assertIs(e._meal_hold, h)
            self.assertIs(s2.hold, h)
            self.assertEqual(e._meal_stick.base.calls, ["enter"])
            e2 = type("E", (), {})()
            e2._meal_stick = FakeNodeStick((0.0, 0.0))
            e2._meal_hold = None
            m2 = a_meal(engine=e2)
            m2._menu_session(False)
            e2._meal_hold._thread.join(2.0)
            m2.eat_why = "Move closer, about 5 cm"                # (Look again: now out of reach, nothing begun)
            s3 = m2._menu_session(False)
            self.assertIsNone(e2._meal_hold)
            self.assertEqual(e2._meal_stick.base.calls, ["enter", "hand_back"])
            self.assertFalse(s3.hold.ours())                      # (that menu: taps and the panel only)
        self.assertIs(s1.hold, h)


class ThePieceWindowsBase(unittest.TestCase):
    def test_the_window_reads_the_meals_hold_never_takes_or_lets_go(self):
        ns = FakeNodeStick((0.0, 0.0))
        h = stick.Hold(ns, lambda: False)
        started(h)

        class E:
            _in_meal = True
            _meal_hold = h
            _run_ui = (FakeUI(), Ctx())
        tgt = target_with()
        seen = []

        class W(piece_choice.Window):
            def run(self):
                seen.append(self.hold)
                return self.target
        with mock.patch.object(piece_choice, "Window", W):
            piece_choice.run(E(), FakeView(3), tgt)
            E._in_meal = False
            piece_choice.run(E(), FakeView(3), tgt)
        self.assertEqual(seen, [h, None])                         # (outside meal_mode: taps only)
        self.assertEqual(ns.base.calls, ["enter"])                # (nothing taken or let go by the window)


# ------------------------------------------------------------------ the question between bites (bite_choice.py)
class Cancelled(Exception):
    """capability_engine's (an Exception subclass), as the tests stand it in."""


class FakePrep:
    """poke.Prepared's surface for the question: target (its _candidates), cand_idx, select_piece."""

    def __init__(self, n=3, refuse=()):
        self.target, self.cand_idx, self.refuse, self.asked = target_with(n), 0, set(refuse), []

    def select_piece(self, k, target=None):
        self.asked.append(k)
        if target is not None and target is not self.target:
            raise RuntimeError("looked at again")
        if k in self.refuse:
            from rammp_feeding.arm import MoveError
            raise MoveError("no IK solution at the piece")
        self.cand_idx = k
        return k + 1, len(self.target["_candidates"])


class FootView(FakeView):
    def __init__(self, n):
        super().__init__(n)
        self.feet = []

    def foot(self, hints=(), countdown=None):
        self.feet.append((tuple(hints), countdown))


QBUTTONS = [{"button_id": "feed", "label": "Feed a bite"}, {"button_id": "other_piece", "label": "Different piece"},
            {"button_id": "rescan_bowl", "label": "Re-scan bowl"}, {"button_id": "finish", "label": "Done eating"}]


class TheBiteQuestion(unittest.TestCase):
    def q(self, hold=None, prep=None, view=None):
        from rammp_feeding import bite_choice
        clk = Clock()
        ui = FakeUI()
        prep = prep or FakePrep()
        view = view or FootView(3)
        return bite_choice.Question(ui, prep=prep, view=view, hold=hold, P=P, clock=clk, sleep=clk.sleep), ui, \
            prep, view

    def tap(self, view, at, k):
        view.tap_hits[at] = k
        return {"tap_point": list(at), "image_size": [800, 500]}

    def test_a_tap_on_a_piece_makes_it_the_target_a_tap_on_the_gold_one_feeds(self):
        q, ui, prep, view = self.q()
        ui.events = [None, self.tap(view, (10.0, 10.0), 2), None, self.tap(view, (10.0, 10.0), 2)]
        self.assertEqual(q.ask("Feed?", QBUTTONS, 60.0), "feed")
        self.assertEqual((prep.asked, prep.cand_idx), ([2], 2))
        self.assertIn("Piece 3 of 3 outlined in gold", ui.sent[-1][0])        # (the panel follows the selection)
        self.assertEqual(ui.sent[-1][1], ["feed", "other_piece", "rescan_bowl", "finish", "stop"])
        self.assertIn("Piece 3 of 3", q.note)

    def test_a_tap_on_nothing_does_nothing(self):
        q, ui, prep, view = self.q()
        ui.events = [None, {"tap_point": [1.0, 1.0], "image_size": [800, 500]}]
        self.assertIsNone(q.ask("Feed?", QBUTTONS, 2.0))
        self.assertEqual((prep.asked, prep.cand_idx, len(ui.sent)), ([], 0, 1))

    def test_buttons_unchanged(self):
        for b in ("feed", "other_piece", "rescan_bowl", "finish"):
            q, ui, prep, view = self.q()
            ui.events = [None, b]
            self.assertEqual(q.ask("Feed?", QBUTTONS, 60.0), b)

    def test_a_refused_piece_keeps_the_old_target_and_says_so(self):
        q, ui, prep, view = self.q(prep=FakePrep(refuse={1}))
        ui.events = [self.tap(view, (5.0, 5.0), 1)]
        self.assertIsNone(q.ask("Feed?", QBUTTONS, 1.0))
        self.assertEqual((prep.asked, prep.cand_idx), ([1], 0))
        self.assertIn("can't be reached", ui.sent[-1][0])
        self.assertIn("Still piece 1 of 3", ui.sent[-1][0])
        self.assertEqual(q.choice.selected, 0)

    def test_the_stick_steps_feeds_and_ends_only_while_the_hold_is_ours(self):
        centred = [(0.0, 0.0)] * 20
        flick = [(-0.9, 0.0)] * 3 + [(0.0, 0.0)] * 10                # (target 0 is the rightmost: left is piece 1)
        q, ui, prep, view = self.q(hold=FakeHold(centred + flick + [(0.0, 0.95)] * 30))
        self.assertEqual(q.ask("Feed?", QBUTTONS, 60.0), "feed")
        self.assertEqual((prep.asked, prep.cand_idx), ([1], 1))
        self.assertIn("Joystick", ui.sent[0][0])
        self.assertIn(("< > piece", "hold ^ feed", "hold v done"), [h for h, _ in view.feet])
        self.assertTrue(any(c is not None and c[0] == "Hold ^ to feed" for _, c in view.feet))
        self.assertEqual(view.feet[-1], ((), None))                  # (cleared as the question ends)
        q, ui, prep, view = self.q(hold=FakeHold(centred + [(0.0, -0.95)] * 60))
        self.assertEqual(q.ask("Feed?", QBUTTONS, 60.0), "finish")
        for hold in (None, FakeHold(centred + [(0.0, 0.95)] * 60, ours=False)):   # (no hold: plain start_meal)
            q, ui, prep, view = self.q(hold=hold)
            self.assertIsNone(q.ask("Feed?", QBUTTONS, 4.0))
            self.assertEqual(prep.asked, [])
            self.assertIn("Tap a piece", ui.sent[0][0])

    def test_a_stick_held_as_the_question_opens_never_fires(self):
        q, ui, prep, view = self.q(hold=FakeHold([(0.0, 0.95)] * 80 + [(0.9, 0.0)] * 40))
        self.assertIsNone(q.ask("Feed?", QBUTTONS, 5.0))
        self.assertEqual(prep.asked, [])

    def test_cancelled_passes_through(self):
        q, ui, prep, view = self.q()
        ui.events = [lambda: (_ for _ in ()).throw(Cancelled())]       # (Stop on the question)
        with self.assertRaises(Cancelled):
            q.ask("Feed?", QBUTTONS, 60.0)
        prep = FakePrep()
        prep.select_piece = mock.MagicMock(side_effect=Cancelled())
        q, ui, prep, view = self.q(prep=prep)
        ui.events = [self.tap(view, (3.0, 3.0), 2)]
        with self.assertRaises(Cancelled):
            q.ask("Feed?", QBUTTONS, 60.0)

    def test_the_classic_window_lets_a_stop_through(self):
        class E:
            _in_meal = False
            _meal_hold = None
            _run_ui = (FakeUI(), Ctx())
        with mock.patch.object(piece_choice.Window, "run", side_effect=Cancelled()):
            with self.assertRaises(Cancelled):
                piece_choice.run(E(), FakeView(3), target_with())

    def test_asked_as_before_without_a_pollable_ui(self):
        from rammp_feeding import bite_choice
        ui = mock.MagicMock()                                         # (a made-up _wait is not RunUI's)
        ui.ask.return_value = "feed"
        self.assertFalse(bite_choice.Question.usable(ui))
        self.assertTrue(bite_choice.Question.usable(FakeUI()))
        self.assertEqual(bite_choice.Question(ui, prep=FakePrep()).ask("Feed?", QBUTTONS, 60.0), "feed")
        ui.ask.assert_called_once()
        ui._wait.assert_not_called()

class TheEventsOfASelection(unittest.TestCase):
    """A stick gesture's event reaches the real record.event: on the robot `kind=g.kind` met its own first argument
    and the TypeError ended meal_mode at the first flick in the menu."""

    FLICK_THEN_HOLD = [(0.0, 0.0)] * 20 + [(-0.9, 0.0)] * 3 + [(0.0, 0.0)] * 10 + [(0.0, 0.95)] * 30

    def strict(self, seen):
        def event(*a, **k):
            self.assertEqual(len(a), 1)
            self.assertFalse({"kind", "t"} & set(k), "an event's data may not be named kind or t: %s" % (k,))
            record.event(*a, **k)                                    # (the real signature binds)
            seen.append((a[0], k))
        return event

    def test_the_menus_stick_selection(self):
        t = TheMenu("test_the_stick_steps_confirms_and_is_done")
        m, ui, tilt, _ = t.menu(FakeHold(self.FLICK_THEN_HOLD))
        seen = []
        m.event = self.strict(seen)
        self.assertEqual(m.ask("menu", BUTTONS, 60.0, t.remake(m), selected="bowl_1"), "drink:cup_1")
        got = [k for kind, k in seen if kind == "meal_select"]
        self.assertTrue(got and all("gesture" in g for g in got))

    def test_the_piece_windows_stick_selection(self):
        t = ThePieceWindow("test_the_stick_steps_and_confirms")
        w, ui, view, clk, tgt = t.window(FakeHold(self.FLICK_THEN_HOLD))
        seen = []
        w.event = self.strict(seen)
        self.assertEqual(w.run()["piece"]["id"], 1)
        self.assertTrue([k for kind, k in seen if kind == "piece_choice" and "gesture" in k])

    def test_the_bite_questions_stick_selection(self):
        t = TheBiteQuestion("test_the_stick_steps_feeds_and_ends_only_while_the_hold_is_ours")
        q, ui, prep, view = t.q(hold=FakeHold(self.FLICK_THEN_HOLD))
        seen = []
        q.event = self.strict(seen)
        self.assertEqual(q.ask("Feed?", QBUTTONS, 60.0), "feed")
        self.assertTrue([k for kind, k in seen if kind == "bite_input" and "gesture" in k])

    def test_no_call_site_names_its_data_kind(self):
        import ast
        from pathlib import Path
        bad = []
        for f in sorted(Path(record.__file__).parent.rglob("*.py")):
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("event", "record_event"):
                    bad += ["%s:%d" % (f.name, n.lineno) for k in n.keywords if k.arg in ("kind", "t")]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
