"""acquisition.precheck, offline: before the plunge starts, the plunge, the scoop and the lift planned as one motion and
checked as they will run. On by default (the checks each part already gets, run before the plunge: the same moves in
a clear case); joint_margin_deg (0) and arm_links (off) the switches that can refuse more. The cases: the fork's
stand where the wrist ends the scoop (refused before the plunge with arm_links, naming the stand and the link; let
through without, the gap), a joint limit reached late in the scoop (refused before the plunge, naming the joint), the
lift that cannot be run (now before the plunge, not after the scoop), a joint margin wanted, and a clear case.
(python3 tests/unit_precheck.py)"""

from __future__ import annotations

import unittest
from unittest import mock

from fixture import WORK  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import acquire as acq, record, scene  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402
from unit_motion import setting  # noqa: E402
from unit_test import site  # noqa: E402

LINKS = {"acquisition.precheck.arm_links": True}


def at_over():
    """The arm at food_detect_start (the OVER pose for a piece under it), and the depth under the tip: a 30 mm piece
    on the bowl's floor."""
    sc = Scene()
    site(sc)
    robot = FakeRobot(sc, scene.captured("home"))
    scene.measured_mouth(None)
    arm = Arm(robot)
    robot.raw = np.radians(scene.overlook_joints(arm))
    H = arm.tip()[2] - sc.table_z
    u = dict(top_z=sc.table_z + 0.03, gap_top=H - 0.03, floor_z=sc.table_z, gap_floor=H, height=0.03)
    return robot, arm, u


def planned(arm, u):
    """The plunge, the scoop and the lift as plunge() plans them from here (joint paths)."""
    q0 = arm.q()
    T0, R0 = arm.tool(q0)
    down, food = acq.plunge_depth(u, float((T0 + R0 @ arm.tip_tool)[2]))
    n = int(np.ceil(down / float(cfg.acquisition.plunge.ik_step_m)))
    path, _ = arm.homotopy(q0, lambda s: (T0 - np.array([0, 0, down * s]), R0), n)
    scoop = acq.plan_scoop(arm, path[-1], T0 - np.array([0, 0, down]), R0, food)["path"]
    return path, scoop, acq.lift_path(arm, scoop[-1])


def stand_at_wrist_end(arm, scoop, into_m: float) -> dict:
    """The fork's stand (as scene.stand_box gives it: the block round the opening, utensil.pick.block_m) right under the
    wrist where the scoop ends, its top into_m into the bracelet's lowest sphere (negative: that far under it)."""
    name, sp = next((n, s) for n, s in arm.link_spheres() if n.endswith("bracelet_link"))
    P = arm.kin.link_poses(scoop[-1])[name]
    c = sp[:, :3] @ P[:3, :3].T + P[:3, 3]
    low = int(np.argmin(c[:, 2] - sp[:, 3]))
    top = c[low, 2] - sp[low, 3] + into_m
    across, along, down = (float(v) for v in cfg.utensil.pick.block_m)
    return dict(name="fork_stand", position=[c[low, 0], c[low, 1], top - down / 2], dims=[along, across, down],
                rpy_deg=[0.0, 0.0, 0.0])


class Precheck(unittest.TestCase):
    def setUp(self):
        record.event = mock.MagicMock(wraps=record.event)
        self.addCleanup(setattr, record, "event", record.event._mock_wraps)

    def events(self):
        return [c.kwargs for c in record.event.call_args_list if c.args and c.args[0] == "precheck"]

    def test_defaults(self):
        self.assertTrue(cfg.acquisition.precheck.use)
        self.assertEqual(float(cfg.acquisition.precheck.joint_margin_deg), 0.0)
        self.assertFalse(cfg.acquisition.precheck.arm_links)

    def test_the_stand_where_the_wrist_ends_is_refused_before_the_plunge(self):
        """The stand 10 mm into the bracelet where the scoop ends: with arm_links, the plunge refused before anything
        moved, naming the stand, the link and how far along; the event recorded."""
        robot, arm, u = at_over()
        box = stand_at_wrist_end(arm, planned(arm, u)[1], 0.010)
        with mock.patch.object(scene, "stand_box", return_value=box), setting(LINKS):
            with self.assertRaises(MoveError) as e:
                acq.plunge(arm, u, None)
        msg = str(e.exception)
        self.assertEqual(robot.moves, [])
        self.assertIn("before the plunge", msg)
        self.assertIn("fork_stand", msg)
        self.assertRegex(msg, r"the arm's \S+_link \d+ mm into fork_stand, the (scoop|lift) \d+% along \(\d+% of "
                              r"plunge \+ scoop \+ lift\)")
        ev = self.events()[-1]
        self.assertEqual((ev["outcome"], ev["obstacle"]), ("refused", "fork_stand"))
        self.assertLess(ev["gap_m"], 0.0)

    def test_without_arm_links_the_stand_is_in_the_world_but_only_the_utensil_is_checked(self):
        """The gap this closes: the stand is in the scoop's check (scene.utensil_boxes), but that check keeps only the
        utensil off it -- the same stand under the wrist passes, and the plunge, the scoop and the lift run."""
        robot, arm, u = at_over()
        box = stand_at_wrist_end(arm, planned(arm, u)[1], 0.010)
        with mock.patch.object(scene, "stand_box", return_value=box):
            self.assertIn("fork_stand", arm.world_boxes(("bowl",), carrying=True)[3])
            acq.plunge(arm, u, None)
        self.assertEqual(len(robot.moves), 3)
        self.assertEqual(self.events()[-1]["outcome"], "clear")

    def test_the_stand_clear_of_the_wrist_goes_through(self):
        robot, arm, u = at_over()
        box = stand_at_wrist_end(arm, planned(arm, u)[1], -0.03)
        with mock.patch.object(scene, "stand_box", return_value=box), setting(LINKS):
            acq.plunge(arm, u, None)
        self.assertEqual(len(robot.moves), 3)                         # the plunge, the scoop, the lift
        ev = self.events()[-1]
        self.assertEqual((ev["outcome"], ev["obstacle"]), ("clear", "fork_stand"))
        self.assertGreater(ev["link_gap_m"], 0.0)

    def test_a_joint_limit_late_in_the_scoop_is_refused_before_the_plunge(self):
        """Joint 2 limited to where the scoop has it 90 % along: the scoop's own plan (continuous IK, made before the
        plunge -- the behaviour that was there) refuses it before anything moves, naming the joint."""
        robot, arm, u = at_over()
        scoop = planned(arm, u)[1]
        lim = float(np.interp(0.9 * (len(scoop) - 1), range(len(scoop)), [abs(q[1]) for q in scoop]))
        self.assertLess(max(abs(q[1]) for q in planned(arm, u)[0]), lim)    # (the plunge itself clear of it)
        real = acq.plan_scoop

        def tight(*a, **k):
            arm.limits[1] = lim
            return real(*a, **k)
        with mock.patch.object(acq, "plan_scoop", tight):
            with self.assertRaisesRegex(MoveError, r"no continuous scoop path .*IK fails at 9\d% \(joint 2 .*nothing "
                                                   r"moved"):
                acq.plunge(arm, u, None)
        self.assertEqual(robot.moves, [])

    def test_a_lift_that_cannot_be_run_is_refused_before_the_plunge(self):
        """The lift (straight up from where the scoop ends) with no continuous IK path: refused before the plunge --
        it was planned only once the scoop had run (Arm.line: the straight line rise() runs)."""
        robot, arm, u = at_over()
        why = "IK fails at 60% (joint 6 at -118.0 deg there, 1.7 from its limit)"
        with mock.patch.object(arm, "line", return_value=(None, why, 0.2)):
            with self.assertRaisesRegex(MoveError, r"no continuous lift .*joint 6.* nothing moved"):
                acq.plunge(arm, u, None)
        self.assertEqual(robot.moves, [])

    def test_a_joint_margin_wanted_is_refused_before_the_plunge_naming_the_joint(self):
        robot, arm, u = at_over()
        parts = planned(arm, u)
        least = min(arm.margin(q) for p in parts for q in p)
        with setting({"acquisition.precheck.joint_margin_deg": least + 1.0}):
            with self.assertRaisesRegex(MoveError, r"before the plunge starts: joint \d at -?[\d.]+ deg, [\d.]+ deg from "
                                                   r"its limit .* the (plunge|scoop|lift) \d+% along"):
                acq.plunge(arm, u, None)
        self.assertEqual(robot.moves, [])
        self.assertEqual(self.events()[-1]["outcome"], "refused")
        robot, arm, u = at_over()
        with setting({"acquisition.precheck.joint_margin_deg": least - 1.0}):
            acq.plunge(arm, u, None)
        self.assertEqual(len(robot.moves), 3)

    def test_clear_the_same_moves_as_with_it_off(self):
        """A clear case: the plunge, the scoop and the lift sent exactly as with the check off; the event says what it
        checked."""
        sent = []
        for on in (False, True):
            robot, arm, u = at_over()
            with setting({"acquisition.precheck.use": on}):
                acq.plunge(arm, u, None)
            sent.append([np.asarray(g["positions"]) for g in robot.goals])
        self.assertEqual(len(sent[0]), len(sent[1]))
        for a, b in zip(*sent):
            np.testing.assert_allclose(a, b, atol=1e-12)
        ev = self.events()[-1]
        self.assertEqual((ev["outcome"], ev["parts"]), ("clear", ["plunge", "scoop", "lift"]))

    def test_a_scoop_on_its_own_is_checked_with_its_lift(self):
        """--start-at scoop: the scoop and the lift checked before the scoop starts."""
        import json
        import tempfile
        from pathlib import Path
        robot, arm, u = at_over()
        plunge, scoop, _ = planned(arm, u)
        robot.raw = np.radians(plunge[-1])
        out = Path(tempfile.mkdtemp(dir=WORK))
        (out / "food.json").write_text(json.dumps(dict(height=0.025, floor_m=0.005, joints_deg=list(plunge[-1]))))
        box = stand_at_wrist_end(arm, scoop, 0.010)
        with mock.patch.object(scene, "stand_box", return_value=box), setting(LINKS):
            with self.assertRaisesRegex(MoveError, "before the scoop starts: the arm's .* into fork_stand"):
                acq.acquire(robot, arm, {}, out, start_at="scoop")
        self.assertEqual(robot.moves, [])


if __name__ == "__main__":
    unittest.main()
