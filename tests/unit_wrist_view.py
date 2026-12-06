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

    def test_drawn_as_place_containers_picker(self):
        for crop in (False, True):
            v, s, out, box, o, Rc = self._drawn(crop)
            self.assertEqual(out.shape, (500, 800, 3))
            self.assertEqual(v.caption, wrist_view.AIMING)
            m = np.zeros((400, 640), bool)                         # the pieces, in the shown picture
            for r in self.ranked:
                m |= r["d"].mask
            shown = np.asarray(Image.fromarray(m).resize((800, 500), Image.NEAREST, box=box))
            plain = np.asarray(Image.fromarray(self.rgb).resize((800, 500), Image.BILINEAR, box=box)).astype(float)
            want = 0.55 * plain + 0.45 * wrist_view.GREEN
            inner = shown & ~np.any(out == wrist_view.RING, -1)
            self.assertLess(np.abs(out[inner] - want[inner]).mean(), 6.0, crop)
            self.assertLess(np.abs(out[~shown] - plain[~shown]).mean(), 6.0, crop)   # no words, no bars
            u, vv = self.arm.cam.pixel(Rc.T @ (s["target"] - o))      # the ring round the landing point
            cu, cv = self.to_out(box, u, vv)
            ys, xs = np.nonzero(np.all(out == wrist_view.RING, -1))
            self.assertGreater(len(xs), 30, crop)
            d = np.hypot(xs - cu, ys - cv)
            self.assertLess(d.max() - d.min(), 8 * (1 + crop), crop)  # one circle-ish ring, ~3 px wide
            self.assertLess(np.hypot(xs.mean() - cu, ys.mean() - cv), 0.2 * d.mean(), crop)
        x0, y0, x1, y1 = box                                       # framed on the bowl: smaller than the frame,
        self.assertLess(x1 - x0, 400)                              # its shape the picture's, inside the frame
        self.assertAlmostEqual((x1 - x0) / (y1 - y0), 1.6, places=3)
        self.assertTrue(0 <= x0 and 0 <= y0 and x1 <= 640 and y1 <= 400)
        bowl = U.load(NAME)[4]
        bv, bu = np.nonzero(bowl)
        self.assertGreater(((bu >= x0) & (bu <= x1) & (bv >= y0) & (bv <= y1)).mean(), 0.97)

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
