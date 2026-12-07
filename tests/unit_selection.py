"""The first look's bowl from the food container the user tapped (perception.bowl_from_selection: rammp_feeding/selection.py,
scene_camera.from_selection / site_bowl), offline on Snorlax's site (RAMMP_TEST_SITE=snorlax), with world-state
snapshots shaped as the orchestrator sends them (rammp-orchestrator's ObjectRecord, dataclasses.asdict):
  - the recorded one: Snorlax 2026-12-07 ~02:35 UTC, odom3d's food_container_18003 in scene_camera_color_optical_frame and
    static_tf's arm_mount -> scene_camera (cameras.yaml, 2026-12-02): (0.526, -0.166) as the tracker's centre, 11 mm
    from the bowl's last wrist-camera reading (0.534, -0.174); the front-surface bias moved away from the camera
  - which track: the tapped one if fresh; a stale one's nearest fresh track of the class (ids re-born); a stale one alone,
    a missing id, a wrong class (a drink cup), no pose, no selection, no tf: none, each with why
  - the chain: tracked and fresh -> source selection, the first look aimed there, the fork_look reading's distance said;
    tracked stale / refused (the holder, off the table, a radius not the bowl's) -> the fork_look reading, the tracker's
    why said; neither -> where it is laid; the switch off -> as before; never skip_wrist_look on it
(RAMMP_TEST_SITE=snorlax python3 tests/unit_selection.py)"""

from __future__ import annotations

import json
import os
import time
import unittest
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_selection.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from rammp_feeding import scene, scene_camera, selection  # noqa: E402
from rammp_feeding.config import state_dir  # noqa: E402
from rammp_feeding.geometry import quat_matrix  # noqa: E402
from unit_fresh_bowl import BOWL, DAY, LAID, TABLE, aimed_at, at_fork_look  # noqa: E402
from unit_motion import setting  # noqa: E402

FRAME = "scene_camera_color_optical_frame"


def base_from_optical() -> np.ndarray:
    """arm_mount <- scene_camera_color_optical_frame on Snorlax (static_tf cameras.yaml 2026-12-02, the OAK's optical
    rotation): tf2_echo gave the same, its first row (0.382, -0.128, 0.915)."""
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = quat_matrix([0.0215, 0.0612, 0.1964, 0.9784]), [0.1946, -0.6378, 0.3914]
    O = np.eye(4)
    O[:3, :3] = quat_matrix([-0.5, 0.5, -0.5, 0.5])
    return M @ O


T = base_from_optical()


def rec(iid, cls, p_cam, size=(0.098, 0.128, 0.056), seen=0.5, at=None, frame=FRAME):
    """One ObjectRecord as the orchestrator's snapshot carries it; seen: s before `at` it was last VISIBLE."""
    at = time.time() if at is None else at
    return dict(instance_id=iid, perception_class=cls, location="", opened=None, box=[0.0] * 4, stream_id="",
                last_pose=None if p_cam is None else dict(zip("xyz", map(float, p_cam)), qx=0.0, qy=0.0, qz=0.0, qw=1.0),
                last_size=None if p_cam is None else dict(zip("xyz", map(float, size))),
                pose_frame_id=frame if p_cam is not None else "", last_seen=None if seen is None else at - seen)


def snapshot(tapped, *recs, at=None):
    at = time.time() if at is None else at
    return dict(instance_id=tapped, t=at, world=dict(gripper={"holding": None}, objects={r["instance_id"]: r for r in recs},
                                                     world_state_checking_bypass=True))


# Snorlax 2026-12-07, /perception/object_detections (odom3d sha 64a9bb1), in FRAME
REC_1207 = dict(food_container_18003=(-0.29763477, 0.13098594, 0.50422653),
                drink_cup_35021=(-0.54413921, 0.07237134, 0.73633933),
                drink_cup_35048=(-0.63356857, 0.09142411, 0.78321763))


def cam_point(base_xyz) -> np.ndarray:
    return np.linalg.inv(T) @ np.r_[base_xyz, 1.0]


class Robot:
    def __init__(self, T=T, fail=False):
        self.T, self.fail, self.asked = T, fail, []

    def transform(self, target, source, wait_s=3.0):
        self.asked.append((target, source))
        if self.fail:
            raise RuntimeError("no transform %s <- %s" % (target, source))
        return self.T


class Recorded(unittest.TestCase):
    def test_the_recorded_container_lands_where_the_wrist_camera_last_read_the_bowl(self):
        r = rec("food_container_18003", "food container", REC_1207["food_container_18003"])
        raw = selection.point(r, T, 0.0)
        np.testing.assert_allclose(raw["xy"], [0.526, -0.166], atol=0.001)
        self.assertLess(np.hypot(*np.subtract(raw["xy"], [0.534, -0.174])), 0.012)
        self.assertAlmostEqual(raw["raw_xyz"][2], 0.225, delta=0.002)           # (the tracker's heights: ~5 cm high)
        got = selection.point(r, T, 0.5)
        away = np.subtract(got["xy"], raw["xy"])
        self.assertAlmostEqual(np.linalg.norm(away), 0.5 * 0.25 * (0.098 + 0.128), places=6)
        cam = T[:2, 3]
        self.assertGreater(np.linalg.norm(np.subtract(got["xy"], cam)), np.linalg.norm(np.subtract(raw["xy"], cam)))
        self.assertAlmostEqual(got["range_m"], 0.60, delta=0.01)


class Choose(unittest.TestCase):
    def setUp(self):
        self.at = time.time()

    def choose(self, snap, classes="food container"):
        return selection.choose(snap["world"], snap["instance_id"], classes, snap["t"], 3.0, 0.10)

    def test_the_tapped_track_fresh(self):
        s = snapshot("food_container_18003", rec("food_container_18003", "food container",
                                                 REC_1207["food_container_18003"], seen=0.2, at=self.at), at=self.at)
        iid, r, how = self.choose(s)
        self.assertEqual(iid, "food_container_18003")
        self.assertRegex(how, r"the tapped food_container_18003, seen 0\.2 s")

    def test_a_stale_tapped_cup_takes_the_nearest_fresh_cup_its_id_reborn(self):
        old, new = REC_1207["drink_cup_35048"], np.add(REC_1207["drink_cup_35048"], [0.01, 0.0, 0.02])
        s = snapshot("drink_cup_35048",
                     rec("drink_cup_35048", "drink cup", old, seen=40.0, at=self.at),
                     rec("drink_cup_35098", "drink cup", new, seen=0.1, at=self.at),
                     rec("drink_cup_35021", "drink cup", REC_1207["drink_cup_35021"], seen=0.1, at=self.at),
                     rec("food_container_x", "food container", old, seen=0.1, at=self.at), at=self.at)
        iid, _, how = self.choose(s, "drink cup")
        self.assertEqual(iid, "drink_cup_35098")
        self.assertRegex(how, r"nearest the tapped drink_cup_35048 .* 22 mm from where .*40\.0 s stale")

    def test_none_with_why(self):
        fc = REC_1207["food_container_18003"]
        far = np.add(fc, [0.3, 0.0, 0.0])
        cases = (
            (snapshot("food_container_18003", rec("food_container_18003", "food container", fc, seen=10.0, at=self.at),
                      rec("food_container_9", "food container", far, seen=0.1, at=self.at), at=self.at),
             r"last seen 10\.0 s .* no fresh food container is within 100 mm .*nearest food_container_9 at 300 mm"),
            (snapshot("food_container_18003", rec("food_container_18003", "food container", fc, seen=None,
                                                  at=self.at), at=self.at), r"last seen inf s"),
            (snapshot("food_container_1", rec("food_container_18003", "food container", fc, at=self.at), at=self.at),
             r"not in the orchestrator's world state"),
            (snapshot("drink_cup_35021", rec("drink_cup_35021", "drink cup", REC_1207["drink_cup_35021"], at=self.at),
                      at=self.at), r"the tapped drink_cup_35021 is a 'drink cup', not a food container"),
            (snapshot("food_container_18003", rec("food_container_18003", "food container", None, at=self.at),
                      at=self.at), r"no position"),
            (snapshot("", at=self.at), r"no object tapped"),
        )
        for s, why in cases:
            iid, r, how = self.choose(s)
            self.assertIsNone(iid, how)
            self.assertRegex(how, why)

    def test_a_duplicate_in_another_frame_is_never_taken(self):
        fc = REC_1207["food_container_18003"]
        s = snapshot("food_container_18003", rec("food_container_18003", "food container", fc, seen=9.0, at=self.at),
                     rec("food_container_2", "food container", fc, seen=0.1, at=self.at, frame="other"), at=self.at)
        self.assertIsNone(self.choose(s)[0])

    def test_locate_never_raises(self):
        r = rec("food_container_18003", "food container", REC_1207["food_container_18003"])
        s = snapshot("food_container_18003", r)
        self.assertRegex(selection.locate(Robot(fail=True), "arm_mount", ["food container"], snapshot=s)["none"],
                         r"could not be read .*no transform arm_mount <- scene_camera_color_optical_frame")
        bad = dict(s, world=dict(objects={"food_container_18003": dict(r, last_pose={"x": "nan?"})}))
        self.assertIn("none", selection.locate(Robot(), "arm_mount", ["food container"], snapshot=bad))
        self.assertIn("none", selection.locate(Robot(), "arm_mount", ["food container"], snapshot={}))
        got = selection.locate(Robot(), "arm_mount", ["food container"], snapshot=s)
        self.assertEqual((got["instance_id"], got["tapped"]), ("food_container_18003", "food_container_18003"))

    def test_an_old_snapshot_is_refused_where_the_caller_asks(self):
        r = rec("drink_cup_1", "drink cup", REC_1207["drink_cup_35021"])
        s = snapshot("drink_cup_1", r, at=time.time() - 60.0)
        s["world"]["objects"]["drink_cup_1"]["last_seen"] = s["t"] - 0.1
        self.assertRegex(selection.locate(Robot(), "arm_mount", ["drink cup"], snapshot=s, max_kept_s=20.0)["none"],
                         r"kept selection \(drink_cup_1\) is 60 s old, more than 20")
        self.assertNotIn("none", selection.locate(Robot(), "arm_mount", ["drink cup"], snapshot=s))

    def test_keep_is_a_copy_and_forget_clears_it(self):
        world = dict(objects={"a": {"x": 1}})
        selection.keep("a", world)
        world["objects"]["a"]["x"] = 2
        self.assertEqual(selection.kept()["world"]["objects"]["a"]["x"], 1)
        selection.forget()
        self.assertEqual(selection.kept(), {})


def tracked_at(xy, size=(0.10, 0.12, 0.056), seen=0.4, iid="food_container_7", cls="food container", bias=0.5):
    """A snapshot kept as the activate would: the tracker's box centre where the bowl at xy reads from the scene camera
    (moved toward it by its front-surface bias, ~5 cm high as Snorlax's)."""
    r = 0.25 * (size[0] + size[1])
    away = np.subtract(xy, T[:2, 3])
    c = np.r_[np.asarray(xy) - bias * r * away / np.linalg.norm(away), TABLE + 0.028 + 0.05]
    selection.keep(iid, dict(objects={iid: rec(iid, cls, cam_point(c)[:3], size, seen)}))


def state() -> dict:
    return json.loads((state_dir() / "scene_state.json").read_text())


class Chain(unittest.TestCase):
    def setUp(self):
        self._day = setting(DAY)
        self._day.__enter__()
        self.addCleanup(self._day.__exit__, None, None, None)
        self.addCleanup(selection.forget)
        scene._RESOLVED.clear()
        selection.forget()

    def robot(self, bowl_xy=BOWL):
        robot, arm = at_fork_look(bowl_xy)
        robot.transform = Robot().transform
        return robot, arm

    def test_the_tracked_container_first_and_the_first_look_aimed_there(self):
        self.assertTrue(scene_camera.selection_on())
        robot, arm = self.robot()
        seen = scene_camera.from_fork_look(robot, arm)
        there = (BOWL[0] + 0.02, BOWL[1] - 0.01)                       # (the tracker 22 mm off the wrist camera's)
        tracked_at(there)
        with self.assertLogs("rammp", "INFO") as logs:
            scene_camera.locate(robot, None, fresh=seen)
        out = "\n".join(logs.output)
        self.assertRegex(out, r"the tapped food_container_7, seen 0\.\d s .*moved 28 mm away from it")
        self.assertRegex(out, r"from the tapped food container \(food_container_7, the tracker's\): \(0\.720, -0\.210\)"
                              r".*the fork_look reading \(0\.70\d, -0\.\d+\) 2\d mm from it")
        st = state()
        self.assertEqual(st["source"], "selection")
        np.testing.assert_allclose(st["bowl_xy"], there, atol=0.001)
        self.assertAlmostEqual(st["bowl_top_z"], TABLE + 0.056)              # (the site's table, not the tracker's)
        self.assertEqual(st["selected"]["instance_id"], "food_container_7")
        ws = scene.workspace()
        self.assertEqual((ws["source"], ws["error_m"]), ("selection", 0.04))
        self.assertLess(np.hypot(*(aimed_at(arm) - there)), 0.005)
        with setting({"perception.fork_look_bowl.skip_wrist_look": True}):
            self.assertIsNone(scene_camera.skip_wrist_look())                 # (the tracker is never the measurement)

    def test_stale_or_refused_falls_to_the_fork_look_reading_and_says_why(self):
        robot, arm = self.robot()
        seen = scene_camera.from_fork_look(robot, arm)
        for setup, why in ((lambda: tracked_at(BOWL, seen=8.0), r"last seen 8\.0 s"),
                           (lambda: tracked_at((1.30, -0.20)), r"refused: .*off the table"),
                           (lambda: tracked_at(BOWL, size=(0.24, 0.26, 0.1)), r"refused: .*rim radius 0\.125"),
                           (lambda: tracked_at(BOWL, cls="drink cup"), r"is a 'drink cup', not a food container"),
                           (lambda: selection.forget(), r"no selection kept")):
            setup()
            with self.assertLogs("rammp", "INFO") as logs:
                scene_camera.locate(robot, None, fresh=seen)
            st = state()
            self.assertEqual(st["source"], "fork_look", why)
            self.assertRegex(st["selection_none"], why)
            self.assertRegex("\n".join(logs.output), r"from fork_look at this meal's start .*not the tapped food "
                                                       r"container's: .*" + why.split(": ")[-1])

    def test_the_fork_holder_is_never_the_bowl(self):
        robot, arm = self.robot()
        tracked_at(BOWL)
        with mock.patch.object(scene_camera, "_holder_xy", lambda: [BOWL[0] + 0.03, BOWL[1]]):
            got = scene_camera.from_selection(robot)
        self.assertRegex(got["none"], r"refused: .*mm from the fork's holder")

    def test_neither_falls_back_to_where_it_is_laid(self):
        robot, arm = self.robot((0.95, -0.55))                                 # (out of fork_look's view)
        seen = scene_camera.from_fork_look(robot, arm)
        tracked_at((0.95, -0.55), seen=30.0)
        with self.assertLogs("rammp", "INFO") as logs:
            scene_camera.locate(robot, None, fresh=seen)
        st = state()
        self.assertEqual((st["source"], st["bowl_xy"]), ("site", LAID))
        self.assertRegex(st["fallback"], r"sees no bowl from fork_look")
        self.assertRegex(st["selection_none"], r"last seen 30\.0 s")
        self.assertRegex("\n".join(logs.output), r"FALLBACK.*not the tapped food container's: .*30\.0 s")

    def test_off_as_before(self):
        robot, arm = self.robot()
        seen = scene_camera.from_fork_look(robot, arm)
        tracked_at((0.72, -0.21))
        with setting({"perception.bowl_from_selection.use": False}), \
                mock.patch.object(scene_camera, "from_selection", side_effect=AssertionError("asked")):
            self.assertFalse(scene_camera.selection_on())
            scene_camera.locate(robot, None, fresh=seen)
        st = state()
        self.assertEqual(st["source"], "fork_look")
        self.assertNotIn("selection_none", st)
        with setting({"perception.scene.use": True}):
            self.assertFalse(scene_camera.selection_on())

    def test_the_engine_keeps_the_activates_selection(self):
        import unit_engine  # noqa: F401  (its stubs for the engine library)
        import types
        from rammp_feeding import engine
        world = dict(gripper={"holding": None}, objects={"food_container_7": {"perception_class": "food container"}})
        with mock.patch.object(engine, "ActionAvailability", lambda **k: types.SimpleNamespace(**k), create=True):
            got = engine.Feeding.availability(engine.Feeding.__new__(engine.Feeding), "food_container_7", world)
        self.assertEqual([a.action_id for a in got], ["start_meal", "finish_feeding"])
        Feeding = engine.Feeding
        self.assertEqual(selection.kept()["instance_id"], "food_container_7")
        Feeding.hibernate(mock.MagicMock())
        self.assertEqual(selection.kept(), {})

    def test_the_wrist_read_says_how_far_it_moved_the_trackers(self):
        robot, arm = self.robot()
        seen = scene_camera.from_fork_look(robot, arm)
        tracked_at((BOWL[0] + 0.03, BOWL[1]))
        scene_camera.locate(robot, None, fresh=seen)
        from rammp_feeding import cli, reach
        arm.travel = lambda *a, **k: None
        with self.assertLogs("rammp", "INFO") as logs, \
                mock.patch.object(scene, "overlook_joints", lambda arm, bowl_xy=None: arm.q()), \
                mock.patch.object(reach, "on", lambda: False):
            cli.detect(robot, arm)
        out = "\n".join(logs.output)
        self.assertRegex(out, r"the first look: the tapped food container, as the tracker placed it")
        self.assertRegex(out, r"the wrist camera: the bowl at \(0\.70\d, -0\.\d+\), [23]\d mm from the first look's "
                              r"\(source selection\)")
        self.assertRegex(out, r"the tracker's [23]\d mm off, the fork_look reading's \d mm")
        self.assertLess(abs(state()["refine_moved_mm"] - 30), 6)


if __name__ == "__main__":
    unittest.main()
