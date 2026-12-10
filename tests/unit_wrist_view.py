"""The wrist camera on the touchscreen (rammp_feeding/wrist_view.py, node.wrist_view), offline, against the UI bridge's
engine-overlay contract as capability_ui's RunUI exposes it at the Dockerfile's ENGINES_SHA (6bf729f):
publish_overlay_image(sensor_msgs/Image) -> /engine_overlay/image_raw with the run's token, show_overlay /
hide_overlay -> SetEngineOverlayVisible (UE OpenCameraFeed / CloseCameraFeed). On a Snorlax 2026-12-06 frame
(tests/data/rank, RAMMP_TEST_SITE=snorlax):
  - a frame (800 x 500 rgb8 as place_container's, step = 3 x width, the data that long) is published before the feed
    is opened, opened once, and sent again at node.wrist_view.rate_hz; closed once after close()
  - drawn as place_container's picker: the pieces tinted its green (0.55 image + 0.45 [40, 220, 90]) while the camera
    is where perceive saw them, its yellow ring ([255, 230, 60], 3 px) round where the fork lands, no words in the
    picture; framed on the bowl (crop) with the ring inside it, the whole frame with crop false
  - the panel: "Over the piece", then "Picking it up" (kept as it rises), each once, through RunUI.moving (the step
    texts' own call), never after close(); never ask / send / update_user_panel
  - the engine's calls (look, aim, close) return at once with a bridge that takes 2 s a frame, and a publish that
    raises is logged once, the feed closed, the caller untouched
  - the engine: look() at "Finding the food", aim() before "Picking up the food", close() before the swing and when
    the pick-up fails; none with node.wrist_view.use false
(RAMMP_TEST_SITE=snorlax python3 tests/unit_wrist_view.py)"""

from __future__ import annotations

import os
import sys
import threading
import time
import types
import unittest
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_wrist_view.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


class _ImageMsg:                                            # sensor_msgs/Image's fields, as the bridge reads them
    def __init__(self, height=0, width=0, encoding="", is_bigendian=0, step=0, data=b""):
        self.height, self.width, self.encoding, self.is_bigendian, self.step, self.data = \
            height, width, encoding, is_bigendian, step, data


try:
    from sensor_msgs.msg import Image as _Real  # noqa: F401
except ImportError:
    sys.modules.setdefault("sensor_msgs", types.ModuleType("sensor_msgs"))
    sys.modules["sensor_msgs.msg"] = types.ModuleType("sensor_msgs.msg")
    sys.modules["sensor_msgs.msg"].Image = _ImageMsg
    sys.modules["sensor_msgs"].msg = sys.modules["sensor_msgs.msg"]

import unit_rank as U  # noqa: E402
from rammp_feeding import perception, wrist_view  # noqa: E402
from unit_motion import setting  # noqa: E402

NAME = "20261206_194805_bite_02"


class FakeRunUI:
    """capability_ui.RunUI's overlay half; the panel half refuses (the view must never call it)."""

    def __init__(self, delay=0.0, fail=False):
        self.calls, self.images, self.delay, self.fail, self.lock = [], [], delay, fail, threading.Lock()

    def publish_overlay_image(self, image):
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("publisher gone")
        with self.lock:
            self.calls.append(("publish", time.time()))
            self.images.append(image)
        return True

    def show_overlay(self):
        self.calls.append(("show", time.time()))
        return True

    def hide_overlay(self):
        self.calls.append(("hide", time.time()))
        return True

    def moving(self, message, pct=None, phase=""):
        self.calls.append(("moving:" + message, time.time()))

    def _panel(self, *a, **k):
        raise AssertionError("the wrist view asked on the panel")

    send = ask = update_user_panel = _panel

    def kinds(self):
        return [k for k, _ in self.calls]


class Cam:
    def __init__(self, rgb):
        self.rgb = rgb

    def frame(self, after=0.0, wait_s=3.0):
        return time.time(), self.rgb


class Bot:
    def __init__(self, rgb, q):
        self.cameras, self.q = {"camera": Cam(rgb)}, list(q)

    def joints(self):
        return list(self.q)


def scene_():
    arm, W, uv, zc, bowl, dets, ws, meta = U.load(NAME)
    r = U.ranked(arm, W, uv, zc, bowl, dets, ws)
    q = [float(v) for v in arm.robot.q]
    g = r[0]["g"]
    target = dict(piece=dict(g, box=r[0]["d"].box), _view=perception.View(q, [x["d"].mask for x in r], 0, bowl))
    rgb = np.asarray(Image.open(U.DATA / NAME / "colour.jpg").convert("RGB"))
    return arm, rgb, q, target, r


def wait_for(fn, s=3.0):
    t_end = time.time() + s
    while time.time() < t_end:
        if fn():
            return True
        time.sleep(0.02)
    return False


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm, cls.rgb, cls.q, cls.target, cls.ranked = scene_()

    def view(self, ui, rate=20.0):
        v = wrist_view.WristView(ui, Bot(self.rgb, self.q), self.arm, rate_hz=rate)
        self.addCleanup(v.close)
        return v

    def test_frames_then_show_then_hide(self):
        ui = FakeRunUI()
        v = self.view(ui)
        time.sleep(0.2)
        self.assertEqual(ui.calls, [])                               # nothing before the engine says look
        v.look()
        self.assertTrue(wait_for(lambda: ui.kinds().count("publish") >= 5))
        k = ui.kinds()
        self.assertEqual(k[0], "publish")                            # a frame first: the feed has one when it opens
        self.assertEqual(k.count("show"), 1)
        m = ui.images[0]
        self.assertEqual((m.encoding, m.height, m.width, m.step), ("rgb8", 500, 800, 800 * 3))
        self.assertEqual(len(m.data), 500 * 800 * 3)
        self.assertEqual(v.caption, wrist_view.LOOKING)
        v.close()
        self.assertTrue(wait_for(lambda: "hide" in ui.kinds()))
        self.assertEqual(ui.kinds().count("hide"), 1)
        n = ui.kinds().count("publish")
        time.sleep(0.3)
        self.assertEqual(ui.kinds().count("publish"), n)             # nothing after the close
        self.assertEqual(ui.kinds()[-1], "hide")

    def _drawn(self, crop):
        v = wrist_view.WristView(FakeRunUI(), Bot(self.rgb, self.q), self.arm, start=False)
        v.crop = crop
        v.aim(self.target)
        with v._lock:
            s = dict(v._state)
        o, Rc = perception.scene.camera_pose(self.arm, self.q)
        box = v._frame_box(self.q, o, Rc, 640, 400, s["target"]) if crop else (0.0, 0.0, 640.0, 400.0)
        return v, s, v.draw(self.rgb, self.q, s), box, o, Rc

    def to_out(self, box, u, v):
        x0, y0, x1, y1 = box
        return (u - x0) * 800 / (x1 - x0), (v - y0) * 500 / (y1 - y0)

    def test_pieces_outlined_blue_the_chosen_gold(self):
        from rammp_feeding.ramms_ui_tools import style
        for crop in (False, True):
            v, s, out, box, o, Rc = self._drawn(crop)
            self.assertEqual(out.shape, (500, 800, 3))
            self.assertEqual(v.caption, wrist_view.AIMING)
            plain = np.asarray(Image.fromarray(self.rgb).resize((800, 500), Image.BILINEAR, box=box)).astype(float)
            changed = np.abs(out.astype(float) - plain).max(-1) > 40
            masks = [r["d"].mask for r in self.ranked]
            import cv2
            def rim(m, px):                                          # a band round the mask's edge, in the output
                sh = np.asarray(Image.fromarray(m).resize((800, 500), Image.NEAREST, box=box)).astype(np.uint8)
                k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
                return (cv2.dilate(sh, k) > 0) & ~(cv2.erode(sh, k) > 0), cv2.erode(sh, k) > 0
            band0, core0 = rim(masks[0], 12)
            near = lambda rgb, m: (np.abs(out[m].astype(int) - np.array(rgb)).max(-1) < 40).sum()  # noqa: E731
            self.assertGreater(near(style.ROLE_SELECTED, band0), 30, crop)       # the chosen one outlined gold
            others = np.zeros((500, 800), bool)
            for m in masks[1:]:
                others |= rim(m, 6)[0]
            inside = np.zeros((500, 800), bool)                      # the pieces' insides, clear of every outline
            for m in masks:
                inside |= rim(m, 12)[1]
            for m in masks:
                inside &= ~rim(m, 12)[0]
            self.assertGreater(inside.sum(), 50, crop)
            self.assertLess(changed[inside].mean(), 0.05, crop)      # the pieces' own texture kept: no tint
            self.assertGreater(near(style.ITEM_BLUE, others & ~band0), 30, crop)  # the rest blue
            allm = np.zeros((400, 640), bool)
            for m in masks:
                allm |= m
            far = ~rim(allm, 30)[0] & ~rim(allm, 30)[1]
            self.assertLess(changed[far].mean(), 0.01, crop)         # nothing away from the pieces: no words, bars
            self.assertEqual(near(wrist_view.RING, far), 0, crop)    # and no ring: the gold outline says it
        v.choosing(0.5, "Going in 2 s")                              # the choice's countdown: drawn at the foot
        with v._lock:
            s = dict(v._state)
        out2 = v.draw(self.rgb, self.q, s)
        self.assertGreater(np.abs(out2[440:].astype(float) - out[440:].astype(float)).max(-1).__gt__(40).mean(), 0.01)
        tap = None                                                   # a tap on a piece names it
        for i, m in enumerate(masks):
            sh = np.asarray(Image.fromarray(m).resize((800, 500), Image.NEAREST, box=box))
            ys, xs = np.nonzero(sh)
            if len(xs):
                j = len(xs) // 2
                tap = (i, (float(xs[j]), float(ys[j])))
                break
        self.assertIsNotNone(tap)
        got = v.piece_at(tap[1], (800, 500))
        self.assertIsNotNone(got)
        self.assertTrue(masks[got][int(box[1] + tap[1][1] * (box[3] - box[1]) / 500),
                                   int(box[0] + tap[1][0] * (box[2] - box[0]) / 800)])
        self.assertIsNone(v.piece_at((2.0, 2.0), (800, 500)) if not any(
            m[int(box[1]), int(box[0])] for m in masks) else None)

    def test_moved_camera_rings_the_landing_point(self):
        v = wrist_view.WristView(FakeRunUI(), Bot(self.rgb, self.q), self.arm, start=False)
        self.addCleanup(v.close)
        v.crop = False
        v.aim(self.target)
        moved = list(self.q)
        moved[5] += 0.8                                              # (moved: the masks no longer fit)
        with v._lock:
            s = dict(v._state)
        out = v.draw(self.rgb, moved, s)
        o, Rc = perception.scene.camera_pose(self.arm, moved)
        box = (0.0, 0.0, 640.0, 400.0)
        u, vv = self.arm.cam.pixel(Rc.T @ (s["target"] - o))      # the ring round the landing point
        cu, cv = self.to_out(box, u, vv)
        ys, xs = np.nonzero(np.all(out == wrist_view.RING, -1))
        self.assertGreater(len(xs), 30)
        d = np.hypot(xs - cu, ys - cv)
        self.assertLess(d.max() - d.min(), 8)                       # one circle-ish ring, ~3 px wide
        self.assertLess(np.hypot(xs.mean() - cu, ys.mean() - cv), 0.2 * d.mean())

    def test_framed_on_the_bowl(self):
        v, s, out, box, o, Rc = self._drawn(True)
        x0, y0, x1, y1 = box                                       # framed on the bowl: smaller than the frame,
        self.assertLess(x1 - x0, 400)                              # its shape the picture's, inside the frame
        self.assertAlmostEqual((x1 - x0) / (y1 - y0), 1.6, places=3)
        self.assertTrue(0 <= x0 and 0 <= y0 and x1 <= 640 and y1 <= 400)
        bowl = U.load(NAME)[4]
        bv, bu = np.nonzero(bowl)
        self.assertGreater(((bu >= x0) & (bu <= x1) & (bv >= y0) & (bv <= y1)).mean(), 0.97)

    def test_the_bite_question_a_tap_on_a_piece_makes_it_the_target(self):
        from rammp_feeding import bite_choice
        from rammp_feeding.ramms_ui_tools import style
        masks = [r["d"].mask for r in self.ranked]
        bowl = U.load(NAME)[4]
        cands = [dict(piece=dict(r["g"], box=r["d"].box), _view=perception.View(self.q, masks, k, bowl))
                 for k, r in enumerate(self.ranked)]
        tgt = dict(cands[0], _candidates=cands)

        class Prep:                                                  # (poke.Prepared's surface)
            target, cand_idx, asked = tgt, 0, []

            def select_piece(self, k, target=None):
                self.asked.append(k)
                self.cand_idx = k
                v.aim(cands[k], ring=True)
                return k + 1, len(cands)
        v = wrist_view.WristView(FakeRunUI(), Bot(self.rgb, self.q), self.arm, start=False)
        self.addCleanup(v.close)
        v.aim(cands[0], ring=True)
        with v._lock:
            s = dict(v._state)
        v.draw(self.rgb, self.q, s)                                  # (the frame the user sees: its box kept)
        x0, y0, x1, y1 = v._box
        k = len(masks) - 1                                           # (a piece no other mask covers, at a pixel)
        others = np.logical_or.reduce([m for i, m in enumerate(masks) if i != k])
        vv, uu = np.nonzero(masks[k] & ~others)
        j = len(uu) // 2
        tap = [(uu[j] - x0) * 800 / (x1 - x0), (vv[j] - y0) * 500 / (y1 - y0)]

        class UI:
            def __init__(self):
                self.events, self.sent = [{"tap_point": tap, "image_size": [800, 500]}, None,
                                          {"tap_point": tap, "image_size": [800, 500]}], []

            def send(self, message, buttons, **kw):
                self.sent.append(message)

            def _wait(self, wanted, timeout_s, on_tap=None, raise_on_cancel=True, on_image_tap=None):
                e = self.events.pop(0) if self.events else None
                if isinstance(e, dict):
                    on_image_tap(e)
                    return None
                return e
        prep = Prep()
        buttons = [{"button_id": "new", "label": "New bite"}, {"button_id": "finish", "label": "Done eating"}]
        got = bite_choice.Question(UI(), prep=prep, view=v, sleep=lambda s: None).ask("Again?", buttons, 30.0)
        self.assertEqual((prep.asked, got), ([k], "new"))            # (the tap chose it; a second tap fed)
        with v._lock:
            s = dict(v._state)
        out = v.draw(self.rgb, self.q, s)
        sh = np.asarray(Image.fromarray(masks[k]).resize((800, 500), Image.NEAREST, box=v._box))
        ys, xs = np.nonzero(sh)
        roi = out[max(0, ys.min() - 8):ys.max() + 8, max(0, xs.min() - 8):xs.max() + 8].astype(int)
        self.assertGreater((np.abs(roi - np.array(style.ROLE_SELECTED)).max(-1) < 40).sum(), 30)   # (now gold)

    def test_over_then_down(self):
        v = wrist_view.WristView(FakeRunUI(), Bot(self.rgb, self.q), self.arm, start=False)
        self.addCleanup(v.close)
        v.aim(self.target)
        moved = list(self.q)
        moved[0] += 3.0                                              # (the camera has moved: no outlines)
        tgt = v._state["target"]
        for tip, want in (([tgt[0] + 0.03, tgt[1], tgt[2] + 0.1], wrist_view.AIMING),
                          ([tgt[0] + 0.002, tgt[1], tgt[2] + 0.1], wrist_view.OVER),
                          ([tgt[0], tgt[1], tgt[2] - 0.01], wrist_view.DOWN),
                          ([tgt[0], tgt[1], tgt[2] + 0.1], wrist_view.DOWN)):     # (rising again: kept)
            with mock.patch.object(self.arm, "tip", return_value=np.array(tip)):
                with v._lock:
                    s = dict(v._state)
                v.draw(self.rgb, moved, s)
            self.assertEqual(v.caption, want, tip)

    def test_panel_words_once_and_never_after_close(self):
        ui = FakeRunUI()
        v = wrist_view.WristView(ui, Bot(self.rgb, self.q), self.arm, start=False)
        v.aim(self.target)
        for cap in (wrist_view.AIMING, wrist_view.OVER, wrist_view.OVER, wrist_view.DOWN, wrist_view.DOWN):
            v.caption = cap
            v._say()
        self.assertEqual(ui.kinds(), ["moving:" + wrist_view.OVER, "moving:" + wrist_view.DOWN])
        v.look()
        v.caption = wrist_view.OVER
        v.close()
        v._say()
        self.assertEqual(len(ui.kinds()), 2)

    def test_the_engine_never_waits(self):
        ui = FakeRunUI(delay=2.0)
        v = self.view(ui)
        t0 = time.perf_counter()
        v.look()
        v.aim(self.target)
        v.close()
        self.assertLess(time.perf_counter() - t0, 0.05)
        self.assertTrue(wait_for(lambda: "hide" in ui.kinds(), 8.0))

    def test_a_failing_publish_stops_the_view_not_the_meal(self):
        ui = FakeRunUI(fail=True)
        v = self.view(ui)
        with self.assertLogs("rammp", "WARNING") as logs:
            v.look()
            self.assertTrue(wait_for(lambda: v._failed))
            time.sleep(0.2)
        self.assertEqual(sum("wrist view" in m for m in logs.output), 1)
        v.aim(self.target)                                           # (still callable, still nothing raised)
        v.close()
        self.assertNotIn("show", ui.kinds())


for name, attrs in (("capability_engine", dict(Action=lambda *a, **k: types.SimpleNamespace(action_id=a[0]),
                                                 Cancelled=type("Cancelled", (Exception,), {}),
                                                 CapabilityEngine=object, EngineError=type("EE", (Exception,), {}),
                                                 run=None)),
                    ("capability_ui", dict(RunUI=None, cancel_own_run=None)),
                    ("rammp_orchestrator_interfaces", {}),
                    ("rammp_orchestrator_interfaces.msg", dict(ActionAvailability=None))):
    sys.modules.setdefault(name, types.ModuleType(name)).__dict__.update(attrs)
from rammp_feeding import engine  # noqa: E402


class Engine(unittest.TestCase):
    def pick_up(self, fail_acquire=False):
        order = []
        view = mock.MagicMock()
        view.look.side_effect = lambda: order.append("look")
        view.aim.side_effect = lambda t: order.append("aim")
        e = engine.Feeding.__new__(engine.Feeding)
        e._gripper = lambda: types.SimpleNamespace(position=None)
        e._fell_back = mock.MagicMock(side_effect=RuntimeError("fell back"))

        def step(name, pct, msg):
            order.append(msg)

        def perceive_target(robot, arm):
            order.append("perceive")
            return 0, {"piece": {"xy": [0.5, -0.2], "top_z": 0.2}}

        def acquire(*a, **k):
            order.append("acquire")
            if fail_acquire:
                raise ValueError("refused before the plunge")
        sc = types.SimpleNamespace(is_at_food_detect_start=lambda arm: True)
        rec = types.SimpleNamespace(stage=lambda name: None)
        fork = types.SimpleNamespace(ForkLost=type("FL", (Exception,), {}), LiftRecovered=type("LR", (Exception,), {}))
        arm = types.SimpleNamespace(fingers_unfit=lambda: False)
        try:
            e._pick_up(None, arm, step, view, sc, acquire, None, perceive_target, rec, fork, KeyError)
        except RuntimeError:
            order.append("raised")
        return order

    def test_order(self):
        self.assertEqual(self.pick_up(), ["Looking for the food", "look", "perceive", "aim", "Going for this piece",
                                          "acquire"])
        self.assertEqual(self.pick_up(True)[-2:], ["acquire", "raised"])

    def test_closed_before_the_swing_and_on_failure(self):
        from rammp_feeding.config import cfg
        for fail in (False, True):
            order = []
            view = mock.MagicMock()
            view.close.side_effect = lambda: order.append("close")
            e = engine.Feeding.__new__(engine.Feeding)
            e._meal, e._holding, e._run_ui, e._press = True, False, None, None
            e._wrist_view = lambda robot, arm: view
            e._pick_up = mock.MagicMock(side_effect=RuntimeError("pickup") if fail else None, return_value=False)
            e._deliver = mock.MagicMock(side_effect=lambda *a, **k: order.append("deliver") or 0)
            e._after_delivery = mock.MagicMock(return_value={"bite_taken": True})
            e._gripper = lambda: types.SimpleNamespace(position=None)
            arm = types.SimpleNamespace(bite_press=None)
            with mock.patch("rammp_feeding.record.stage", return_value=None):
                try:
                    e._feed(None, arm, lambda *a: None)
                except RuntimeError:
                    order.append("raised")
            self.assertEqual(order, ["close", "raised"] if fail else ["close", "deliver"], fail)
        self.assertTrue(cfg.node.wrist_view.use)

    def test_off(self):
        e = engine.Feeding.__new__(engine.Feeding)
        e._run_ui = (FakeRunUI(), None)
        with setting({"node.wrist_view.use": False}):
            self.assertIsNone(e._wrist_view(None, None))
        e._run_ui = None
        self.assertIsNone(e._wrist_view(None, None))


if __name__ == "__main__":
    unittest.main(verbosity=1)
