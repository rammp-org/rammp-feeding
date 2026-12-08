"""The fork pick's look aimed from the tracker (utensil.pick.look_from_selection, rammp_feeding/fork_gaze.py) and its
second look (utensil.pick.second_look), offline on Snorlax's arm model (RAMMP_TEST_SITE=snorlax), from the 2026-12-08
night: the holder found at (0.532, -0.070, 0.286), the bowl read at (0.443, -0.282), the stopgap fork_look
(12.02, -65.446, 177.061, -97.483, 8.706, -92.989, 95.259) looking at (0.520, -0.160):
  - both tracks "food container" (the tracker has no holder class): the one by the holder's last place is the holder,
    the other the bowl; the look's view centre at the mean of their offsets, IK from the stopgap, every joint 8 deg
    from its limit, the move small
  - the bowl as the wrist camera read it before the pick (0.8.55's empty-arm look; scene_state.json, fresh) used
    over the tracker's; the holder's track only: aimed from it; no tracks, no selection: the captured fork_look, said (FALLBACK, recorded)
  - an aim past max_from_captured_m (the 2026-12-04 fork_look, 0.3 m away): refused, the captured look
  - look_step: on -> the computed joints travelled; the planner refusing -> fork_look, the screen says "saved look";
    off -> fork_look, as before
  - the second look: off -> the find's failure raised as before; on -> one travel to the holder-centred look and the
    find again
(RAMMP_TEST_SITE=snorlax python3 tests/unit_fork_gaze.py)"""

from __future__ import annotations

import os
import time
import unittest
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_fork_gaze.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import fork, fork_gaze, scene  # noqa: E402
from rammp_feeding.arm import Arm, MoveError, PlanError  # noqa: E402
from unit_motion import setting  # noqa: E402

TABLE = 0.145
HOLDER = [0.532, -0.070, 0.286]
BOWL = (0.443, -0.282)
STOPGAP = [12.02, -65.446, 177.061, -97.483, 8.706, -92.989, 95.259]
WRIST_BOWL = fork_gaze.wrist_bowl                         # (patched to None in the tests but its own)
REPO_LOOK = scene.captured("fork_look")                    # (config/machines/snorlax: the 2026-12-04 capture)
ON = {"utensil.pick.look_from_selection.use": True, "utensil.pick.look_from_selection.front_bias_frac": 0.0,
      "workspace.bowl_centre_m": [0.60, -0.15]}


def rec(iid, xy, z=0.20, seen=0.3, at=None):
    at = time.time() if at is None else at
    return dict(instance_id=iid, perception_class="food container", last_pose=dict(x=xy[0], y=xy[1], z=z),
                last_size=dict(x=0.1, y=0.1, z=0.06), pose_frame_id="arm_mount", last_seen=at - seen)


def snap(tapped, *recs):
    return dict(instance_id=tapped, t=time.time(), world=dict(objects={r["instance_id"]: r for r in recs}))


class Tf:
    def transform(self, target, source, wait_s=3.0):
        return np.eye(4)


def captured(look):
    real = scene.captured
    return mock.patch.object(scene, "captured", side_effect=lambda n: list(look) if n == "fork_look" else real(n))


class Base(unittest.TestCase):
    def setUp(self):
        s = setting(ON)
        s.__enter__()
        self.addCleanup(s.__exit__, None, None, None)
        for p in (captured(STOPGAP), mock.patch.object(fork_gaze, "holder_known", return_value=list(HOLDER)),
                  mock.patch.object(fork_gaze, "wrist_bowl", return_value=None)):
            p.start()
            self.addCleanup(p.stop)
        self.robot = FakeRobot(Scene(table_z=TABLE, bowl_xy=BOWL, bowl_radius=0.053, rim_height=0.056), STOPGAP)
        self.arm = Arm(self.robot)


class Gaze(Base):
    def test_the_stopgap_looks_where_it_was_chosen_to(self):
        # (11 mm: the repo's Snorlax wrist mount, not the robot's 2026-12-08 one, which gave (0.520, -0.160))
        np.testing.assert_allclose(fork_gaze.captured_aim(self.arm, TABLE), [0.520, -0.160], atol=0.015)

    def test_both_tracks_the_holder_by_its_place_the_other_the_bowl(self):
        s = snap("food_container_12788", rec("food_container_12788", [0.545, -0.060]), rec("food_container_9", BOWL))
        b, h = fork_gaze.split(fork_gaze.tracks(Tf(), s)[0], HOLDER)
        self.assertEqual(h["instance_id"], "food_container_12788")        # (the tapped one, but by the holder)
        self.assertEqual(b["instance_id"], "food_container_9")
        with self.assertLogs("rammp", "INFO") as logs:
            g = fork_gaze.plan(Tf(), self.arm, s)
        self.assertIn("q", g, logs.output)
        want = np.mean([np.add(BOWL, [0.03, 0.12]), np.add([0.545, -0.060], [-0.01, -0.09])], axis=0)
        np.testing.assert_allclose(g["aim"], want, atol=1e-6)
        self.assertGreaterEqual(self.arm.margin(g["q"]), 8.0)
        self.assertLess(max(abs(a - b) for a, b in zip(g["q"], STOPGAP)), 15.0)
        with captured(g["q"]):                                           # the computed joints look there
            np.testing.assert_allclose(fork_gaze.captured_aim(self.arm, TABLE), want, atol=0.005)
        self.assertRegex("\n".join(logs.output), r"aimed from the tracker")

    def test_the_holder_alone(self):
        g = fork_gaze.plan(Tf(), self.arm, snap("", rec("food_container_12788", [0.532, -0.070])))
        np.testing.assert_allclose(g["aim"], [0.522, -0.160], atol=1e-6)

    def test_the_wrist_cameras_bowl_from_before_the_pick_over_the_trackers(self):
        wb = dict(xy=[0.450, -0.270], instance_id="(the wrist camera's, 20 s ago)", tapped=False)
        s = snap("food_container_9", rec("food_container_9", [0.40, -0.33]), rec("h", HOLDER[:2]))
        with mock.patch.object(fork_gaze, "wrist_bowl", return_value=wb):
            g = fork_gaze.plan(Tf(), self.arm, s)
            np.testing.assert_allclose(g["aim"], np.mean([np.add(wb["xy"], [0.03, 0.12]),
                                                          np.add(HOLDER[:2], [-0.01, -0.09])], axis=0), atol=1e-6)
            g = fork_gaze.plan(Tf(), self.arm, {})                   # (no selection: the wrist's bowl and the holder's
            self.assertIn("q", g)                                    # last place)

    def test_the_wrist_bowl_read_from_scene_state_only_fresh_and_refined(self):
        import json
        import os
        from rammp_feeding.config import state_dir
        f = state_dir() / "scene_state.json"
        old = f.read_text() if f.exists() else None
        self.addCleanup(lambda: f.write_text(old) if old is not None else f.unlink())
        real = WRIST_BOWL
        f.write_text(json.dumps(dict(bowl_xy=list(BOWL), refined_by="the wrist camera", t=time.time())))
        self.assertEqual(real()["xy"], list(BOWL))
        os.utime(f, (time.time() - 400, time.time() - 400))           # (older than fork_look_bowl.max_age_s 300)
        self.assertIsNone(real())
        f.write_text(json.dumps(dict(bowl_xy=list(BOWL), source="selection", t=time.time())))
        self.assertIsNone(real())

    def test_the_holders_place_unknown_the_saved_look(self):
        """2026-12-08: the tapped "food container" was the holder; with its place not known it cannot be told from
        the bowl, so the saved look, not an aim 12 cm off."""
        s = snap("food_container_12788", rec("food_container_12788", HOLDER[:2]))
        with mock.patch.object(fork_gaze, "holder_known", return_value=None), self.assertLogs("rammp", "INFO") as logs:
            g = fork_gaze.plan(Tf(), self.arm, s)
        self.assertIn("none", g)
        self.assertRegex("\n".join(logs.output), r"FALLBACK.*holder's place is not known")

    def test_a_solve_that_raises_the_saved_look(self):
        s = snap("", rec("a", BOWL), rec("b", HOLDER[:2]))
        for where in ("captured_aim", "joints"):
            with mock.patch.object(fork_gaze, where, side_effect=FileNotFoundError("no fork_look.json")), \
                    self.assertLogs("rammp", "INFO") as logs:
                g = fork_gaze.plan(Tf(), self.arm, s)
            self.assertIn("none", g, where)
            self.assertRegex("\n".join(logs.output), r"FALLBACK.*could not be solved.*FileNotFoundError")

    def test_no_tracks_or_no_selection_the_captured_look_said(self):
        for s in (snap("x"), {}):
            with self.assertLogs("rammp", "INFO") as logs:
                g = fork_gaze.plan(Tf(), self.arm, s)
            self.assertIn("none", g)
            self.assertRegex("\n".join(logs.output), r"FALLBACK, the captured fork_look -- no")

    def test_too_far_from_the_captured_look_refused(self):
        with captured(REPO_LOOK):
            q, why = fork_gaze.joints(self.arm, [0.50, -0.16], TABLE)
        self.assertIsNone(q)
        self.assertRegex(why, r"max_from_captured_m")


class Steps(Base):
    def run_of(self):
        r = mock.Mock()
        r.robot, r.arm = Tf(), mock.Mock(wraps=self.arm)
        r.arm.travel = mock.Mock()
        r.g = None
        return r

    def look(self, r, kept):
        with mock.patch.object(fork, "measure_closed"), mock.patch.object(fork, "_grip"), \
                mock.patch("rammp_feeding.selection.kept", return_value=kept):
            fork.look_step(r)

    def test_on_the_computed_joints(self):
        r = self.run_of()
        self.look(r, snap("", rec("a", BOWL), rec("b", HOLDER[:2])))
        self.assertEqual(r.arm.travel.call_count, 1)
        self.assertIn("aimed from the tracker", r.arm.travel.call_args[0][1])

    def test_the_planner_refusing_it_the_saved_look_on_the_screen(self):
        r = self.run_of()
        r.arm.travel.side_effect = [PlanError("no path"), None]
        with self.assertLogs("rammp", "INFO") as logs:
            self.look(r, snap("", rec("a", BOWL), rec("b", HOLDER[:2])))
        self.assertEqual(r.arm.travel.call_args_list[1][0], (STOPGAP, "to fork_look"))
        self.assertEqual(r.step.call_args_list[-1][0][2], fork_gaze.SAVED)
        self.assertRegex("\n".join(logs.output), r"FALLBACK.*planner refused")

    def test_off_as_before(self):
        r = self.run_of()
        with setting({"utensil.pick.look_from_selection.use": False}):
            self.look(r, snap("", rec("a", BOWL)))
        self.assertEqual(r.arm.travel.call_args_list, [mock.call(STOPGAP, "to fork_look")])

    def test_second_look_off_the_failure_as_before(self):
        r, first = self.run_of(), MoveError("the blue finder found no opening")
        with self.assertRaises(MoveError) as e:
            fork.second_look(r, first)
        self.assertIs(e.exception, first)
        r.arm.travel.assert_not_called()

    def test_second_look_on_one_look_at_the_holder_and_the_find_again(self):
        r, first = self.run_of(), MoveError("the blue finder found no opening")
        found = object()
        with setting({"utensil.pick.second_look": True}), \
                mock.patch("rammp_feeding.selection.kept", return_value={}), \
                mock.patch.object(fork.sensing, "now") as now:
            now.return_value.opening.return_value = found
            self.assertIs(fork.second_look(r, first), found)
        self.assertEqual(r.arm.travel.call_count, 1)
        with captured(r.arm.travel.call_args[0][0]):
            np.testing.assert_allclose(fork_gaze.captured_aim(self.arm, HOLDER[2]), HOLDER[:2], atol=0.005)


if __name__ == "__main__":
    unittest.main()
