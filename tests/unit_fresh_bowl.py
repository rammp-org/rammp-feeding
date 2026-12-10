"""Each meal's bowl measured fresh at its start (perception.fork_look_bowl, rammp_feeding/scene_camera.py from_fork_look,
site_bowl), offline on Snorlax's arm model and poses (RAMMP_TEST_SITE=snorlax: its fork_look, its wrist mount, the
0.145 m table) with tests/fake_robot.py's wrist camera rendering the container from fork_look:
  - the container 10 cm from where it is laid (workspace.bowl_centre_m) and in fork_look's frame: read there, written as
    the first look's (scene_state.json: source fork_look, its time), and the first look ("to look at the bowl") aimed at
    the measured place, not the laid one; rammp detect's line says so
  - no container in the frame: the laid place, said as the fallback with why; no reading this meal (the pick skipped),
    or one older than max_age_s (another meal's), or the switch off: the same
  - the sanity limits (choose / not_the_bowl): the fit round the lid the tub stands on (radius 0.078) loses to the
    container's (0.054), and alone is refused; off the table, too far from where it is laid, the fork's holder, a table
    or a height that is not the site's; only with no scene camera
(RAMMP_TEST_SITE=snorlax python3 tests/unit_fresh_bowl.py)"""

from __future__ import annotations

import json
import os
import time
import types
import unittest
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_fresh_bowl.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import scene, scene_camera  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402
from rammp_feeding.config import cfg, state_dir  # noqa: E402
from unit_motion import setting  # noqa: E402

TABLE = 0.145
BOWL = (0.70, -0.20)                          # where the container is ...
LAID = [0.60, -0.20]                          # ... and where the site says it is laid: 10 cm nearer
DAY = {"workspace.bowl_centre_m": LAID, "bowl.rim_radius_m": 0.053, "bowl.height_m": 0.056}


def at_fork_look(bowl_xy=BOWL):
    """The fake robot at fork_look over Snorlax's table, the container (rim radius 0.053, 56 mm high) at bowl_xy."""
    robot = FakeRobot(Scene(table_z=TABLE, bowl_xy=bowl_xy, bowl_radius=0.053, rim_height=0.056, piece_xy=bowl_xy),
                      scene.captured("fork_look"))
    return robot, Arm(robot)


def state() -> dict:
    return json.loads((state_dir() / "scene_state.json").read_text())


def aimed_at(arm) -> np.ndarray:
    """Where the first look's optical axis meets the table: the middle of the wrist camera's image."""
    T, R = scene.overlook_goal(arm)
    o, a = T + R @ scene.cam_in_tool(), R @ scene.cam_rot()[:, 2]
    return (o + a * (TABLE - o[2]) / a[2])[:2]


class Day(unittest.TestCase):
    def setUp(self):
        self._day = setting(DAY)
        self._day.__enter__()
        self.addCleanup(self._day.__exit__, None, None, None)
        scene._RESOLVED.clear()


class FreshAtStart(Day):
    def test_the_first_look_aims_at_the_container_as_fork_look_saw_it_not_where_it_is_laid(self):
        robot, arm = at_fork_look()
        seen = scene_camera.from_fork_look(robot, arm, holder_xy=None)
        self.assertIn("bowl_xy", seen, seen)
        self.assertLess(np.hypot(*np.subtract(seen["bowl_xy"], BOWL)), 0.005, seen)
        self.assertLess(abs(seen["rim_radius_m"] - 0.053), 0.01, seen)
        with self.assertLogs("rammp", "INFO") as logs:
            scene_camera.locate(robot, None, fresh=seen)
        self.assertRegex("\n".join(logs.output), r"from fork_look at this meal's start .*100 mm from where it is laid")
        st = state()
        self.assertEqual(st["source"], "fork_look")
        self.assertNotIn("fallback", st)
        self.assertAlmostEqual(st["measured_at"], seen["t"])
        self.assertEqual(scene.workspace()["source"], "fork_look")
        self.assertLess(np.hypot(*(aimed_at(arm) - BOWL)), 0.005)          # the first look over the container ...
        self.assertGreater(np.hypot(*(aimed_at(arm) - LAID)), 0.095)       # ... not over where it is laid
        self.assertAlmostEqual(scene.workspace()["error_m"], float(cfg.workspace.bowl_centre_error_m))

    def test_rammp_detect_says_where_its_first_look_came_from(self):
        from rammp_feeding import cli
        robot, arm = at_fork_look()
        scene_camera.locate(robot, None, fresh=scene_camera.from_fork_look(robot, arm))
        arm.travel = lambda *a, **k: None                                   # (the move itself: not this test's)
        with self.assertLogs("rammp", "INFO") as logs, \
                mock.patch.object(scene, "overlook_joints", lambda arm, bowl_xy=None: arm.q()):
            cli.detect(robot, arm, plan=True)
        self.assertRegex(logs.output[0], r"the bowl at \(0\.70\d, -0\.\d+\).*the first look: seen from fork_look")

    def test_no_container_in_the_frame_falls_back_to_where_it_is_laid_and_says_so(self):
        robot, arm = at_fork_look((0.95, -0.55))                           # (out of fork_look's view)
        seen = scene_camera.from_fork_look(robot, arm)
        self.assertIn("none", seen)
        with self.assertLogs("rammp", "INFO") as logs:
            scene_camera.locate(robot, None, fresh=seen)
        self.assertRegex("\n".join(logs.output), r"FALLBACK, the bowl where it is laid .*sees no bowl from fork_look")
        st = state()
        self.assertEqual((st["source"], st["bowl_xy"]), ("site", LAID))
        self.assertIn("sees no bowl from fork_look", st["fallback"])
        self.assertLess(np.hypot(*(aimed_at(arm) - LAID)), 0.005)

    def test_no_reading_this_meal_or_another_meals_is_never_used(self):
        robot, arm = at_fork_look()
        seen = scene_camera.from_fork_look(robot, arm)
        scene_camera.locate(robot, None, fresh=None)                         # (the pick skipped or stopped)
        self.assertIn("no look at fork_look this meal", state()["fallback"])
        old = dict(seen, t=seen["t"] - 301.0)                                # (another meal's)
        scene_camera.locate(robot, None, fresh=old)
        self.assertEqual(state()["bowl_xy"], LAID)
        self.assertRegex(state()["fallback"], r"301 s old")

    def test_off_or_with_a_scene_camera_no_reading_is_taken(self):
        self.assertTrue(scene_camera.fork_look_on())
        with setting({"perception.fork_look_bowl.use": False}):
            self.assertFalse(scene_camera.fork_look_on())
            robot, _ = at_fork_look()
            scene_camera.locate(robot, None, fresh=None)
            self.assertEqual(state()["fallback"], "perception.fork_look_bowl.use false")
        with setting({"perception.scene.use": True}):
            self.assertFalse(scene_camera.fork_look_on())

    def test_the_pick_keeps_its_reading_and_a_failed_one_never_stops_it(self):
        from rammp_feeding import fork
        robot, arm = at_fork_look()
        hole = fork.Hole(np.array([0.45, 0.05, 0.25]), np.array([1.0, 0.0, 0.0]), (0.024, 0.058), 0.046)
        seen = fork.bowl_from_here(robot, arm, hole)
        self.assertLess(np.hypot(*np.subtract(seen["bowl_xy"], BOWL)), 0.005, seen)
        robot.detect = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("SAM3 is not up"))
        self.assertIn("SAM3 is not up", fork.bowl_from_here(robot, arm, hole)["none"])
        with setting({"perception.fork_look_bowl.use": False}):
            self.assertIsNone(fork.bowl_from_here(robot, arm, hole))


class Faster(Day):
    """0.8.11: the bowl's look beside the holder's find (beside_find), the wrist look skipped on a fresh fork_look
    reading (skip_wrist_look, off by default), the face landmarker loaded at the meal's start (node.warm_face)."""

    def test_the_bowl_read_beside_the_find_is_the_same_reading_on_another_thread(self):
        import threading
        from rammp_feeding import fork
        robot, arm = at_fork_look()
        hole = fork.Hole(np.array([0.45, 0.05, 0.25]), np.array([1.0, 0.0, 0.0]), (0.024, 0.058), 0.046)
        after = fork.bowl_from_here(robot, arm, hole)
        threads, detect = [], robot.detect

        def on_which(*a, **k):
            threads.append(threading.current_thread().name)
            return detect(*a, **k)
        robot.detect = on_which
        fut = fork.bowl_look_started(robot, arm)
        self.assertIsNotNone(fut)
        beside = fork.bowl_from_here(robot, arm, hole, reading=fut)
        self.assertTrue(threads and threads[0].startswith("fork_look_bowl"), threads)
        for k in ("bowl_xy", "rim_radius_m", "table_z", "bowl_top_z", "range_m", "label", "joints"):
            self.assertEqual(np.round(beside[k], 6).tolist() if k != "label" else beside[k],
                             np.round(after[k], 6).tolist() if k != "label" else after[k], k)
        robot.detect = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("SAM3 is not up"))   # (never stops the pick)
        self.assertIn("SAM3 is not up", fork.bowl_from_here(robot, arm, hole, reading=fork.bowl_look_started(
            robot, arm))["none"])
        with setting({"perception.fork_look_bowl.beside_find": False}):
            self.assertIsNone(fork.bowl_look_started(robot, arm))
        with setting({"perception.fork_look_bowl.use": False}):
            self.assertIsNone(fork.bowl_look_started(robot, arm))

    def test_the_holders_opening_still_keeps_the_holder_out_of_the_bowls_fits(self):
        from rammp_feeding import fork
        robot, arm = at_fork_look()
        hole = fork.Hole(np.array([BOWL[0] + 0.02, BOWL[1], 0.25]), np.array([1.0, 0.0, 0.0]), (0.024, 0.058), 0.046)
        seen = fork.bowl_from_here(robot, arm, hole, reading=fork.bowl_look_started(robot, arm))
        self.assertIn("none", seen)
        self.assertRegex(seen["none"], r"holder")

    def _detect_with(self, robot, arm, skip: bool):
        from rammp_feeding import cli, reach
        scene_camera.locate(robot, None, fresh=scene_camera.from_fork_look(robot, arm))
        arm.travel = lambda *a, **k: None
        refined = []
        with setting({"perception.fork_look_bowl.skip_wrist_look": skip}), \
                mock.patch.object(scene, "overlook_joints", lambda arm, bowl_xy=None: arm.q()), \
                mock.patch.object(reach, "on", lambda: False), \
                mock.patch.object(scene_camera, "refine", lambda *a, **k: refined.append(1)):
            cli.detect(robot, arm)
        return refined

    def test_skip_wrist_look_takes_the_fresh_fork_look_reading_as_the_wrist_cameras(self):
        robot, arm = at_fork_look()
        self.assertEqual(self._detect_with(robot, arm, skip=False), [1])            # off (the default): as before
        robot, arm = at_fork_look()
        with self.assertLogs("rammp", "INFO") as logs:
            self.assertEqual(self._detect_with(robot, arm, skip=True), [])
        self.assertRegex("\n".join(logs.output), r"wrist camera's look over the bowl skipped")
        st = state()
        self.assertEqual(st["refined_by"], "fork_look (wrist look skipped)")
        self.assertAlmostEqual(st["rim_radius_m"], st["measured"]["rim_radius_m"])
        self.assertLess(np.hypot(*np.subtract(st["bowl_xy"], BOWL)), 0.005)
        self.assertAlmostEqual(scene.workspace()["error_m"], float(cfg.perception.wrist_bowl_error_m))

    def test_skip_wrist_look_never_skips_on_the_laid_places_fallback(self):
        robot, arm = at_fork_look((0.95, -0.55))                           # (no container from fork_look)
        scene_camera.locate(robot, None, fresh=scene_camera.from_fork_look(robot, arm))
        with setting({"perception.fork_look_bowl.skip_wrist_look": True}):
            self.assertIsNone(scene_camera.skip_wrist_look())
        self.assertNotIn("refined_by", state())

    def test_the_face_landmarker_loads_on_a_thread_and_the_delivery_gets_the_same_one(self):
        import threading
        from rammp_feeding import face, sensing
        made = []

        class Slow:
            def __init__(self):
                time.sleep(0.2)
                made.append(threading.current_thread().name)
        sensing._FACE.clear()
        self.addCleanup(sensing._FACE.clear)
        with mock.patch.object(face, "Face", Slow), mock.patch.object(sensing, "now", sensing.configured):
            with setting({"node.warm_face": False}):
                self.assertIsNone(sensing.warm_face())
            t = sensing.warm_face()
            self.assertIsNotNone(t)
            got = sensing.configured().face(None)                       # (waits for the thread's, makes no second)
            t.join()
            self.assertIs(got, sensing._FACE["face"])
            self.assertEqual(made, ["warm_face"])
            self.assertIsNone(sensing.warm_face())                       # (loaded: nothing more)
        sensing._FACE.clear()
        with setting({"fakes.mouth": True}):
            self.assertIsNone(sensing.warm_face())                       # (a fake face: nothing loaded)


def fit(xy=BOWL, r=0.054, table=TABLE, top=TABLE + 0.056):
    return dict(bowl_xy=list(xy), rim_radius_m=r, table_z=table, bowl_top_z=top)


class Limits(Day):
    def test_the_lid_ring_loses_to_the_container_and_alone_is_refused(self):
        lid, tub = fit((0.69, -0.21), 0.078), fit(BOWL, 0.054)
        best, _ = scene_camera.choose([lid, tub])
        self.assertIs(best, tub)
        best, fits = scene_camera.choose([fit((0.69, -0.21), 0.078)])
        self.assertIsNone(best)
        self.assertRegex(fits[0]["rejected"], r"rim radius 0\.078 m is not the bowl's 0\.053")

    def test_of_two_alike_the_nearer_where_it_is_laid(self):
        a, b = fit((0.75, -0.20), 0.053), fit((0.65, -0.20), 0.053)
        self.assertIs(scene_camera.choose([a, b])[0], b)

    def test_each_limit(self):
        for f, why in ((fit((1.20, -0.20)), r"off the table"),
                       (fit((0.85, 0.05)), r"mm from where it is laid .* more than 300"),
                       (fit(table=TABLE + 0.08, top=TABLE + 0.136), r"the table round it reads z 0\.225"),
                       (fit(top=TABLE + 0.12), r"stands 0\.120 m over the table")):
            self.assertRegex(scene_camera.not_the_bowl(f) or "", why)
        self.assertRegex(scene_camera.not_the_bowl(fit((0.72, -0.18)), holder_xy=(0.70, -0.20)) or "", r"holder")
        self.assertIsNone(scene_camera.not_the_bowl(fit()))
        self.assertIsNone(scene_camera.not_the_bowl(fit((0.501, -0.187))))   # (2026-12-05's: the near edge, 0.50 -0.10)
        with setting({"perception.fork_look_bowl.max_from_laid_m": 0.05}):
            self.assertRegex(scene_camera.not_the_bowl(fit()) or "", r"100 mm from where it is laid")


class MealLookBowl(Day):
    """meal_mode's eat leg takes the look's bowl (meal.bowl_from_look), whatever perception.bowl_from_selection.use says
    (Snorlax has it false for the stack's tracker: 2026-12-10 16:29 the eat leg took fork_look's bowl instead), with the
    top the look measured; and a reading skip_wrist_look takes as the wrist camera's is that before the move over the
    bowl too (perception.fork_look_bowl.trust_before_first_move), not only after it."""

    def look_world(self, top=TABLE + 0.092):
        from rammp_feeding import meal_look, selection
        bowl = meal_look.Item(role="food", label="bowl", score=0.96, xyz=[0.561, -0.232, top], radius_m=0.074,
                              height_m=top - TABLE, box=[0, 0, 10, 10], points=5000, instance_id="meal_food_1")
        w = meal_look.world([bowl], str(cfg.arm.base_frame), tz=TABLE, front_bias_frac=0.5)
        selection.keep("meal_food_1", w)
        self.addCleanup(selection.forget)
        return types.SimpleNamespace(transform=lambda target, source, wait_s=3.0: np.eye(4), cameras={})

    def test_the_looks_bowl_with_the_trackers_key_off(self):
        robot = self.look_world()
        with setting({"perception.bowl_from_selection.use": False}):
            self.assertTrue(scene_camera.selection_on())
            st = scene_camera.locate(robot, None)
            with setting({"meal.bowl_from_look": False}):
                self.assertFalse(scene_camera.selection_on())
        self.assertEqual(st["source"], "meal_look")
        np.testing.assert_allclose(st["bowl_xy"], [0.561, -0.232], atol=1e-6)
        self.assertAlmostEqual(st["bowl_top_z"], TABLE + 0.092)           # (measured; the profile's is 0.056 high)
        self.assertAlmostEqual(st["measured"]["rim_radius_m"], 0.053 + 0.02)   # (held to the profile's tolerance)
        ws = scene.workspace()
        self.assertAlmostEqual(ws["scene_error_m"], float(cfg.workspace.bowl_centre_error_m))
        with setting({"perception.fork_look_bowl.skip_wrist_look": True}):
            self.assertIsNotNone(scene_camera.skip_wrist_look())
        self.assertEqual(state()["refined_by"], "meal_look (wrist look skipped)")
        self.assertAlmostEqual(scene.workspace()["scene_error_m"], float(cfg.perception.wrist_bowl_error_m))

    def test_a_top_lower_than_the_profiles_is_never_taken(self):
        robot = self.look_world(top=TABLE + 0.03)
        st = scene_camera.locate(robot, None)
        self.assertAlmostEqual(st["bowl_top_z"], TABLE + 0.056)

    SNORLAX_1210 = {"workspace.table_height_m": 0.155, "bowl.rim_radius_m": 0.055, "bowl.height_m": 0.056,
                    "workspace.bowl_centre_m": [0.501, -0.187], "workspace.bowl_centre_error_m": 0.03,
                    "perception.wrist_bowl_error_m": 0.010, "motion.free_space.min_tip_above_bowl_m": 0.015,
                    "motion.free_space.bowl_margin_m": 0.04}

    def floor_at_first_move(self, skip: bool, trust: bool = True) -> float:
        """The tip floor where the path went (0.490, -0.241) as cli.detect's first move is asked, from the scene state
        of Snorlax's 2026-12-10 16:29 run (the bowl from fork_look, its top 0.2548)."""
        from rammp_feeding import cli
        st = {"bowl_xy": [0.5638, -0.2264], "table_z": 0.1663, "bowl_top_z": 0.2548, "rim_radius_m": 0.055,
              "t": time.time(), "source": "fork_look", "measured_at": time.time() - 22, "edge_clipped": False,
              "measured": {"rim_radius_m": 0.065, "table_z": 0.1663, "bowl_top_z": 0.2548, "range_m": 0.469}}
        (state_dir() / "scene_state.json").write_text(json.dumps(st))
        seen = []
        with setting(dict(self.SNORLAX_1210, **{"perception.fork_look_bowl.skip_wrist_look": skip,
                                                "perception.fork_look_bowl.trust_before_first_move": trust})), \
                mock.patch.object(cli, "over_bowl", lambda arm, go: seen.append(scene.tip_floor(0.490, -0.241))), \
                mock.patch.object(scene_camera, "refine", lambda *a, **k: None):
            cli.detect(None, types.SimpleNamespace(q=lambda: [0.0] * 7))
        return seen[0]

    def test_the_snorlax_refusal_and_its_rule(self):
        self.assertAlmostEqual(self.floor_at_first_move(skip=False), 0.2998, places=4)     # (the run's: 0.300 against
        self.assertAlmostEqual(self.floor_at_first_move(skip=True, trust=False), 0.2998, places=4)   # 0.299, refused)
        got = self.floor_at_first_move(skip=True)
        self.assertAlmostEqual(got, 0.2548 + 0.015 + 0.010, places=4)                      # (the wrist camera's, as
        self.assertLess(got, 0.299)                                                          # one move later)


if __name__ == "__main__":
    unittest.main()
