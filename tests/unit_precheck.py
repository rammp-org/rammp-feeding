"""acquisition.precheck, offline: before the plunge starts, the plunge, the scoop and the lift planned as one motion and
checked as they will run. On by default (the checks each part already gets, run before the plunge: the same moves in
a clear case); joint_margin_deg (0) and arm_links (off) the switches that can refuse more. The cases: the fork's
stand where the wrist ends the scoop (refused before the plunge with arm_links, naming the stand and the link; let
through without, the gap), a joint limit reached late in the scoop (refused before the plunge, naming the joint), the
lift that cannot be run (now before the plunge, not after the scoop), a joint margin wanted, and a clear case; and
the stand's box as the holder's own outline (utensil.pick.holder_outline_m); and the break (acquisition.break): the
pivot not risen, the angle reached and returned, a break past a joint margin refused before the plunge, its pivot
rule, and off: the moves sent exactly as before the key existed.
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
from rammp_feeding.geometry import rot  # noqa: E402
from unit_motion import setting  # noqa: E402
from unit_test import site  # noqa: E402

# (the planner's padding as our utensil check's, 10 mm: these cases were built round the stand's box as that check grows
# it; the planner's own 20 mm is Planner.test_what_the_precheck_allows_the_planner_can_leave_from)
LINKS = {"acquisition.precheck.arm_links": True, "planner.world_padding_m": 0.01}
# RAMMP-CuRobo's wrist and gripper (planner.arm_spheres before the fitted ones): the outline's turn tested on the
# spheres its case was built round, the bracelet wider and the gripper rounder than the fitted ones
CUROBO_WRIST = {"planner.arm_spheres.bracelet_link": [[0.0, 0.0, -0.045, 0.050], [0.0, -0.05, -0.045, 0.050],
                                                      [0.045, 0.0, -0.05, 0.041]],
                "planner.arm_spheres.robotiq_85_base_link": [
                    [0.0, 0.0, 0.04, 0.045], [0.0, 0.0, 0.055, 0.047], [0.0, 0.04, 0.06, 0.037], [0.0, -0.04, 0.06, 0.037],
                    [-0.04, 0.0, 0.06, 0.037], [0.04, 0.0, 0.06, 0.037], [0.0, 0.0, 0.078, 0.040],
                    [0.0, 0.045, 0.1, 0.031], [0.0, -0.045, 0.1, 0.031], [-0.045, 0.0, 0.1, 0.031],
                    [0.045, 0.0, 0.1, 0.031], [0.0, 0.045, 0.13, 0.027], [0.0, -0.045, 0.13, 0.027],
                    [-0.045, 0.0, 0.13, 0.027], [0.045, 0.0, 0.13, 0.027], [0.0, 0.045, 0.145, 0.023],
                    [0.0, -0.045, 0.145, 0.023], [-0.045, 0.0, 0.145, 0.023], [0.045, 0.0, 0.145, 0.023]]}


def at_over():
    """The arm at food_detect_start (the OVER pose for a piece under it), and the depth under the tip: a 30 mm piece
    on the bowl's floor."""
    sc = Scene()
    site(sc)
    robot = FakeRobot(sc, scene.captured("home"))
    robot.fingers = 0.6                                 # (the fork held, as Snorlax holds it: planner.arm_spheres_fingers)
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

    def test_what_the_precheck_allows_the_planner_can_leave_from(self):
        """Snorlax 2026-12-06: the pre-check passed the scoop's end "the wrist and gripper 2 mm from fork_stand" -- 2 mm
        from the box our utensil check grows by 10 mm, less holder_padding_m 0.01 -- and the swing's plan from there
        was refused, "start collides with fork_stand (5 mm)": the planner pads every box 20 mm. Judged against the
        planner's own padding (planner.world_padding_m 0.02), the same place is refused before the plunge; 25 mm
        further off, it goes."""
        robot, arm, u = at_over()
        scoop = planned(arm, u)[1]

        def goes(into, planner_pad):
            box = stand_at_wrist_end(arm, scoop, into)
            with mock.patch.object(scene, "stand_box", return_value=box), \
                    setting({"acquisition.precheck.arm_links": True, "acquisition.precheck.holder_padding_m": 0.01,
                             "planner.world_padding_m": planner_pad}):
                try:
                    acq.precheck(arm, [("scoop", scoop)], "the scoop")
                    return True
                except MoveError as e:
                    self.assertIn("into fork_stand", str(e))
                    return False
        tried = [(round(-0.002 * k, 3), goes(-0.002 * k, 0.01), goes(-0.002 * k, 0.02)) for k in range(0, 40)]
        old_only = [t for t, old, new in tried if old and not new]
        self.assertTrue(old_only, tried)                              # (passed before, now refused)
        self.assertTrue(any(new for _, _, new in tried), tried)       # (further off: clear on the planner's padding)
        self.assertFalse(any(new and not old for _, old, new in tried), tried)   # (never looser than before)
        span = max(old_only) - min(old_only)                          # (about the 10 mm between the two paddings,
        self.assertTrue(0.006 <= span <= 0.016, (span, tried))        # on 2 mm steps and the box's slope)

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


T18 = {"notch_side_m": 0.0511, "far_side_m": 0.0282, "along_m": 0.052, "down_m": 0.117}   # site-t18's


def inside(box: dict, p) -> bool:
    """Whether point p is inside a world box (position, dims, yaw)."""
    yaw = np.radians(box["rpy_deg"][2])
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return bool(np.all(np.abs(R.T @ (np.asarray(p, float) - box["position"])) <= np.asarray(box["dims"]) / 2 + 1e-9))


class HolderOutline(unittest.TestCase):
    """utensil.pick.holder_outline_m: the stand's box as the holder's own outline, turned by the notch where it is
    known, else the symmetric envelope; null: block_m's box, as before."""

    def hole(self, long_deg=81.0, notch_deg=None):
        from rammp_feeding.fork import Hole
        a = np.radians(long_deg)
        h = Hole(np.array([0.6255, 0.0633, 0.261]), np.array([np.cos(a), np.sin(a), 0.0]), (0.031, 0.058), 0.046)
        if notch_deg is not None:
            n = np.radians(notch_deg)
            h.notch = np.array([np.cos(n), np.sin(n), 0.0])
        return h

    def at(self, h, across, along, down=0.01):
        """A point about the opening: across + toward the notch (or 90 deg left of the long side), along it."""
        n = h.notch if h.notch is not None else np.cross([0.0, 0.0, 1.0], h.long_axis)
        x = np.cross(n, [0.0, 0.0, 1.0])
        return h.centre + across * n + along * x - [0.0, 0.0, down]

    def test_null_is_the_block_box_as_before(self):
        self.assertIsNone(cfg.utensil.pick.get("holder_outline_m", None))
        h = self.hole()
        across, along, down = (float(v) for v in cfg.utensil.pick.block_m)
        box = scene.stand_outline(h)
        np.testing.assert_allclose(box["position"], [0.6255, 0.0633, 0.261 - down / 2], atol=1e-12)
        np.testing.assert_allclose(box["dims"], [along, across, down], atol=1e-12)
        self.assertAlmostEqual(box["rpy_deg"][2], 81.0, places=9)

    def test_known_way_round_the_long_side_toward_the_notch(self):
        """The notch seen (-x of the opening, as on Snorlax): 50 mm toward it inside, 30 mm the other way outside;
        the long axis's sign does not matter, the notch's does."""
        for long_deg in (81.0, 261.0):
            h = self.hole(long_deg, notch_deg=171.0)
            with setting({"utensil.pick.holder_outline_m": T18}):
                box = scene.stand_outline(h)
            self.assertTrue(inside(box, self.at(h, 0.050, 0.0)))
            self.assertFalse(inside(box, self.at(h, -0.030, 0.0)))
            self.assertTrue(inside(box, self.at(h, -0.027, 0.051)))
            self.assertTrue(inside(box, self.at(h, 0.0, 0.0, down=0.115)))     # (down to the table)
            np.testing.assert_allclose(box["dims"], [0.104, 0.0793, 0.117], atol=1e-9)

    def test_unknown_way_round_the_symmetric_envelope(self):
        h = self.hole()
        with setting({"utensil.pick.holder_outline_m": T18}):
            box = scene.stand_outline(h)
        for s in (1, -1):
            self.assertTrue(inside(box, self.at(h, s * 0.051, 0.0)))
            self.assertTrue(inside(box, self.at(h, 0.0, s * 0.0519)))
        np.testing.assert_allclose(box["position"][:2], h.centre[:2], atol=1e-12)
        np.testing.assert_allclose(box["dims"], [0.104, 0.1022, 0.117], atol=1e-9)

    def test_never_inside_the_blocks_box(self):
        h = self.hole(notch_deg=171.0)
        small = {"notch_side_m": 0.01, "far_side_m": 0.01, "along_m": 0.01, "down_m": 0.05}
        with setting({"utensil.pick.holder_outline_m": small}):
            box = scene.stand_outline(h)
        across, along, down = (float(v) for v in cfg.utensil.pick.block_m)
        np.testing.assert_allclose(box["dims"], [along, across, down], atol=1e-12)

    def test_both_worlds_take_it(self):
        """The planner's world (scene.world, written for cuRobo) and our boxes (the scoop's, the pre-check's)."""
        h = self.hole(notch_deg=171.0)
        with setting({"utensil.pick.holder_outline_m": T18}), mock.patch.object(scene, "stand_box",
                                                                                lambda: scene.stand_outline(h)):
            planner = next(o for o in scene.world()["obstacles"] if o["name"] == "fork_stand")
            ours = scene.utensil_boxes()
        self.assertTrue(inside(planner, self.at(h, 0.050, 0.0)))
        k = ours[3].index("fork_stand")
        np.testing.assert_allclose(2 * (ours[2][k] - float(cfg.motion.free_space.utensil_padding_m)), planner["dims"])

    def test_the_wrist_inside_the_outline_but_outside_the_old_box_is_refused(self):
        """The stand beside where the bracelet ends the scoop, its notch side toward it: the bracelet 45 mm across from
        the opening -- clear of block_m's box (22.5 + 10 mm padding), 16 mm into the outline's (51.1 + 10). (Of the
        sides round the bracelet, one the rest of the arm keeps clear of the old box.)"""
        with setting(CUROBO_WRIST):
            self._wrist_inside_the_outline()

    def _wrist_inside_the_outline(self):
        from rammp_feeding.fork import Hole
        robot, arm, u = at_over()
        scoop = planned(arm, u)[1]
        name, sp = next((n, s) for n, s in arm.link_spheres() if n.endswith("bracelet_link"))
        P = arm.kin.link_poses(scoop[-1])[name]
        c = sp[:, :3] @ P[:3, :3].T + P[:3, 3]
        low = int(np.argmin(c[:, 2] - sp[:, 3]))
        c, r = c[low], sp[low, 3]
        tried = []
        for deg in range(0, 360, 30):
            out = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0])
            h = Hole(np.array([*(c[:2] + out[:2] * (r + 0.045)), c[2] - r + 0.03]), np.cross([0.0, 0.0, 1.0], out),
                     (0.031, 0.058), 0.046)
            h.notch = -out                                             # (its long side toward the wrist)
            with mock.patch.object(scene, "stand_box", lambda: scene.stand_outline(h)), setting(LINKS):
                try:
                    acq.precheck(arm, [("scoop", scoop)], "the scoop")  # (block_m's box: clear)
                except MoveError as e:
                    tried.append(str(e))
                    continue
                with setting({"utensil.pick.holder_outline_m": T18}):
                    with self.assertRaisesRegex(MoveError, r"arm_bracelet_link \d+ mm into fork_stand"):
                        acq.precheck(arm, [("scoop", scoop)], "the scoop")
                    h.notch = out                                      # (turned the other way: clear again)
                    acq.precheck(arm, [("scoop", scoop)], "the scoop")
                return
        self.fail("no side of the bracelet clear of block_m's box: %s" % tried)


BREAK = {"acquisition.break.use": True}
# a stab as first tried in the twin: a 3 deg scoop over where the tines went in
STAB = {"acquisition.scoop.turn_deg": -3.0, "acquisition.scoop.rot_exp": 0.3, "acquisition.scoop.end_over": "plunge",
        "acquisition.scoop.lift_m": 0.02, "utensil.punch_floor_margin_m": 0.012}


def plunge_end(arm, u):
    """(joints, T, R, food) where the plunge will end, as plunge() plans it."""
    T0, R0 = arm.tool()
    down, food = acq.plunge_depth(u, float((T0 + R0 @ arm.tip_tool)[2]))
    return planned(arm, u)[0][-1], T0 - np.array([0, 0, down]), R0, food


class Break(unittest.TestCase):
    """acquisition.break: the utensil tilted in place where the plunge ends, nothing risen, before the scoop."""

    def setUp(self):
        record.event = mock.MagicMock(wraps=record.event)
        self.addCleanup(setattr, record, "event", record.event._mock_wraps)

    def events(self, kind):
        return [c.kwargs for c in record.event.call_args_list if c.args and c.args[0] == kind]

    def test_defaults(self):
        B = cfg.acquisition["break"]
        self.assertFalse(B["use"])
        self.assertEqual((B["turn_deg"], B["pivot"], B["speed_dps"], B["hold_s"], B["back"]),
                         (3.0, "tip", 10.0, 0.2, True))

    def test_the_pivot_does_not_rise_and_the_turn_is_reached_and_returned(self):
        robot, arm, u = at_over()
        q0, T0, R0, food = plunge_end(arm, u)
        for pivot in ("tip", "piece"):
            for turn in (3.0, -3.0):
                with setting(dict(BREAK, **{"acquisition.break.pivot": pivot, "acquisition.break.turn_deg": turn})):
                    b = acq.plan_break(arm, q0, T0, R0, food)
                o = b["o_piv"]
                if pivot == "tip":
                    np.testing.assert_allclose(o, arm.tip_tool)
                else:
                    self.assertLess(o[2], arm.tip_tool[2])            # (up the tines, at the piece's centre)
                for q in b["path"]:                                 # the pivot stays put: no rise, no slide
                    T, R = arm.tool(q)
                    np.testing.assert_allclose(T + R @ o, b["piv"], atol=2e-4)
                    self.assertTrue(-0.01 <= turn * acq.turned_deg(R, R0) <= turn * turn + 0.01)   # (one way, no more)
                self.assertAlmostEqual(acq.turned_deg(arm.tool(b["out"][-1])[1], R0), turn, delta=0.05)
                R1 = arm.tool(b["out"][-1])[1]                       # about the base's x axis only
                np.testing.assert_allclose(R1 @ R0.T @ [1, 0, 0], [1, 0, 0], atol=2e-3)
                self.assertEqual(len(b["path"]), 2 * len(b["out"]) - 1)
                self.assertEqual(list(b["path"][-1]), list(q0))      # back: exactly where the plunge ended
                self.assertEqual(b["end"][0], list(q0))
                self.assertAlmostEqual(sum(b["durations"]), 1.5 * 3.0 / 10.0, places=9)   # the peak rate speed_dps

    def test_without_back_the_scoop_starts_tilted(self):
        robot, arm, u = at_over()
        with setting(dict(STAB, **BREAK, **{"acquisition.break.back": False})):
            q0, T0, R0, food = plunge_end(arm, u)
            b, scoop = acq.after_plunge(arm, q0, T0, R0, food)
        self.assertEqual(b["path"], b["out"])
        self.assertEqual(scoop["path"][0], b["out"][-1])
        self.assertAlmostEqual(acq.turned_deg(b["end"][2], R0), 3.0, delta=0.05)

    def test_it_runs_out_held_and_back_and_records_the_angles(self):
        robot, arm, u = at_over()
        with setting(dict(STAB, **BREAK, **{"acquisition.break.turn_deg": -3.0})):
            acq.plunge(arm, u, None)
        self.assertEqual(len(robot.moves), 5)                         # the plunge, out, back, the scoop, the lift
        ev = self.events("break")[-1]
        self.assertEqual((ev["outcome"], ev["planned_deg"], ev["pivot"], ev["back"]), ("done", -3.0, "tip", True))
        self.assertAlmostEqual(ev["reached_deg"], -3.0, delta=0.1)
        self.assertAlmostEqual(ev["back_deg"], 0.0, delta=0.1)
        self.assertLess(ev["worst_pivot_off_m"], 0.001)
        self.assertEqual(self.events("precheck")[-1]["parts"], ["plunge", "break", "scoop", "lift"])

    def test_off_the_same_moves_as_without_the_key(self):
        """use: false (and scoop.turn_after_tip_clears_m null, plan_level false) sends exactly what the module sent before
        they existed (the keys removed from the config)."""
        S = cfg["acquisition"]["scoop"]
        sent, saved = [], (cfg["acquisition"].pop("break"), S.pop("turn_after_tip_clears_m"), S.pop("plan_level"))
        try:
            robot, arm, u = at_over()
            acq.plunge(arm, u, None)
            sent.append([np.asarray(g["positions"]) for g in robot.goals])
        finally:
            cfg["acquisition"]["break"] = saved[0]
            S.update(turn_after_tip_clears_m=saved[1], plan_level=saved[2])
        robot, arm, u = at_over()
        acq.plunge(arm, u, None)
        sent.append([np.asarray(g["positions"]) for g in robot.goals])
        self.assertEqual(len(sent[0]), 3)
        self.assertEqual(len(sent[0]), len(sent[1]))
        for a, b in zip(*sent):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(self.events("break"), [])
        self.assertEqual(self.events("scoop_route"), [])
        self.assertEqual(self.events("precheck")[-1]["parts"], ["plunge", "scoop", "lift"])

    def test_a_break_past_a_joint_margin_is_refused_before_the_plunge(self):
        """A break that takes a limited joint nearer its limit than the plunge, the scoop and the lift do: with the
        margin between the two, refused before the plunge naming the break; nothing moved."""
        robot, arm, u = at_over()
        with setting(dict(STAB, **BREAK, **{"acquisition.break.turn_deg": 15.0})):
            q0, T0, R0, food = plunge_end(arm, u)
            b, scoop = acq.after_plunge(arm, q0, T0, R0, food)
            rest = min(arm.margin(q) for p in (planned(arm, u)[0], scoop["path"], acq.lift_path(arm, scoop["path"][-1]))
                       for q in p)
            least = min(arm.margin(q) for q in b["path"])
            self.assertLess(least + 1.0, rest)
            with setting({"acquisition.precheck.joint_margin_deg": least + 0.5}):
                with self.assertRaisesRegex(MoveError, r"before the plunge starts: joint \d at -?[\d.]+ deg, [\d.]+ deg "
                                                       r"from its limit .* the break \d+% along \(\d+% of plunge \+ break "
                                                       r"\+ scoop \+ lift\)"):
                    acq.plunge(arm, u, None)
            self.assertEqual(robot.moves, [])
            self.assertEqual(self.events("precheck")[-1]["part"], "break")
            robot, arm, u = at_over()
            with setting({"acquisition.precheck.joint_margin_deg": least - 0.5}):
                acq.plunge(arm, u, None)
            self.assertEqual(len(robot.moves), 5)

    def test_the_break_stops_when_the_pivot_leaves_its_place(self):
        """The scoop's food-point rule on the pivot: the tip dragged 20 mm across stops it, and the event says where."""
        robot, arm, u = at_over()
        q0, T0, R0, food = plunge_end(arm, u)
        robot.raw = np.radians(q0)
        with setting(BREAK):
            b = acq.plan_break(arm, q0, T0, R0, food)
        b["piv"] = b["piv"] + np.array([0.0, 0.02, 0.0])
        with self.assertRaisesRegex(MoveError, r"break STOPPED: the tip 20 mm off its place"):
            acq.run_break(arm, b)
        self.assertEqual(self.events("break")[-1]["outcome"], "stopped")



class LevelAfterTheRim(unittest.TestCase):
    """acquisition.scoop.turn_after_tip_clears_m (straight up until the tips clear the bowl, the turn from there) and
    plan_level (the turn planned where the arm cannot follow it)."""

    def setUp(self):
        record.event = mock.MagicMock(wraps=record.event)
        self.addCleanup(setattr, record, "event", record.event._mock_wraps)

    def events(self, kind):
        return [c.kwargs for c in record.event.call_args_list if c.args and c.args[0] == kind]

    def test_defaults(self):
        self.assertIsNone(cfg.acquisition.scoop.turn_after_tip_clears_m)
        self.assertFalse(cfg.acquisition.scoop.plan_level)

    def test_upright_until_the_tips_clear_then_level_at_the_end(self):
        robot, arm, u = at_over()
        q0, T0, R0, food = plunge_end(arm, u)
        top = scene.workspace()["bowl_top_z"]
        turn = float(cfg.acquisition.scoop.turn_deg)
        for clear in (0.01, 0.03):
            with setting({"acquisition.scoop.turn_after_tip_clears_m": clear, "acquisition.scoop.waypoints": 80,
                          "acquisition.scoop.rot_exp": 1.0}):
                sc = acq.plan_scoop(arm, q0, T0, R0, food)
            from rammp_feeding.geometry import densify
            cleared = False
            for q in densify(sc["path"], 0.25):                       # (as the arm runs it)
                T, R = arm.tool(q)
                if (T + R @ arm.tip_tool)[2] <= top + clear:
                    self.assertLess(abs(acq.turned_deg(R, R0)), 0.05)
                else:
                    cleared = True
            self.assertTrue(cleared)
            self.assertAlmostEqual(acq.turned_deg(arm.tool(sc["path"][-1])[1], R0), turn, delta=0.5)
        with setting({"acquisition.scoop.turn_after_tip_clears_m": 0.5}):
            with self.assertRaisesRegex(MoveError, r"the tips clear the bowl's top \+ 500 mm only after .*raise "
                                                   r"acquisition.scoop.lift_m"):
                acq.plan_scoop(arm, q0, T0, R0, food)

    def test_a_turn_the_arm_cannot_follow_is_planned_with_plan_level(self):
        """The continuation failing (joint 6, as from Snorlax's saved overlook): without plan_level refused before the
        plunge; with it the straight part runs, the planner (a stand-in here: cuRobo's own path is untested until the
        robot) takes it to the same level pose, checked before the plunge, then the lift."""
        LV = {"acquisition.scoop.turn_after_tip_clears_m": 0.08, "acquisition.scoop.waypoints": 80,
              "acquisition.scoop.rot_exp": 1.0}
        real, turns = Arm.homotopy, []

        def stuck(self_, q0, at, n, *a, **k):
            if n == int(cfg.acquisition.scoop.waypoints):            # (the full scoop only)
                turns.append(at)
                return None, "IK fails at 96% (joint 6 at -119.1 deg there, 0.6 from its limit)"
            return real(self_, q0, at, n, *a, **k)

        def planner(start_deg, T, R, timeout_s, hold=1):
            """A stand-in for cuRobo: the scoop's own turn from the straight part's top, in joint space."""
            at, s0 = turns[-1], None
            Tq = arm.tool(start_deg)[0]
            s0 = min((k / 400 for k in range(401)), key=lambda s: np.linalg.norm(at(s)[0] - Tq))
            path, why = real(arm, list(start_deg), lambda s: at(s0 + (1 - s0) * s), 40)
            self.assertIsNotNone(path, why)
            return np.array(path), np.linspace(0, 3, len(path))
        for plan_level in (False, True):
            robot, arm, u = at_over()
            robot.plan_pose = planner
            q0, T0, R0, food = plunge_end(arm, u)
            with mock.patch.object(Arm, "homotopy", stuck), setting(dict(LV, **{"acquisition.scoop.plan_level":
                                                                                plan_level})):
                if not plan_level:
                    with self.assertRaisesRegex(MoveError, r"no continuous scoop path .*joint 6"):
                        acq.plunge(arm, u, None)
                    self.assertEqual(robot.moves, [])
                    continue
                goal = acq.plan_scoop(arm, q0, T0, R0, food, planned=True)["goal"]
                acq.plunge(arm, u, None)
            ev = self.events("scoop_route")[-1]
            self.assertEqual(ev["route"], "planned")
            self.assertIn("joint 6", ev["why"])
            self.assertEqual(self.events("precheck")[-1]["parts"], ["plunge", "scoop", "level", "lift"])
            self.assertGreaterEqual(len(robot.moves), 4)                # the plunge, straight up, the planned turn, the lift
            Tg, Rg = arm.tool(goal)
            T, R = arm.tool()
            self.assertAlmostEqual(acq.turned_deg(R, Rg), 0.0, delta=0.5)     # level, as the scoop would have ended
            np.testing.assert_allclose(T[:2], Tg[:2], atol=0.002)
            self.assertGreater(T[2], Tg[2])                              # (then the lift)


class Rolled(unittest.TestCase):
    """acquisition.scoop.roll_deg: the fork rolled about its own axis at the top of the straight rise; the delivery
    look rolled with it (scene.deliver_joints) and the wrist camera's image still turned upright (face.orient)."""
    ROLL = {"acquisition.scoop.turn_after_tip_clears_m": 0.03, "acquisition.scoop.waypoints": 80,
            "acquisition.scoop.rot_exp": 1.0, "acquisition.scoop.roll_deg": 180.0}

    def test_default_none(self):
        self.assertEqual(float(cfg.acquisition.scoop.roll_deg), 0.0)
        self.assertEqual(scene.deliver_joints(), scene.captured("deliver"))

    def test_the_roll_in_place_then_level_rolled(self):
        robot, arm, u = at_over()
        q0, T0, R0, food = plunge_end(arm, u)
        turn = float(cfg.acquisition.scoop.turn_deg)
        with mock.patch.object(record, "event", wraps=record.event) as event, setting(self.ROLL):
            sc = acq.plan_scoop(arm, q0, T0, R0, food)
        ev = [c.kwargs for c in event.call_args_list if c.args[0] == "scoop_roll"][-1]
        self.assertAlmostEqual(abs(ev["roll_deg"]), 180.0)
        self.assertTrue(150.0 < ev["j7_travel_deg"] < 190.0, ev)            # (most of the roll on joint 7)
        pv = [arm.tool(q)[0] + arm.tool(q)[1] @ sc["o_piv"] for q in sc["path"]]
        def tilt(q):
            return np.degrees(np.arccos(min(1.0, arm.tool(q)[1][:, 2] @ R0[:, 2])))
        P = sc["path"]                                          # the roll: upright, joint 7 turning
        rolling = [k for k in range(1, len(P)) if tilt(P[k]) < 0.1 and tilt(P[k - 1]) < 0.1 and
                   abs(P[k][6] - P[k - 1][6]) > 1.0]
        self.assertGreaterEqual(len(rolling), 20)
        for k in rolling:                                       # in place: the food point still
            np.testing.assert_allclose(pv[k], pv[k - 1], atol=2e-4)
        Re = arm.tool(sc["path"][-1])[1]
        np.testing.assert_allclose(Re, rot("x", turn) @ R0 @ rot("z", 180.0), atol=2e-3)
        with setting(dict(self.ROLL, **{"acquisition.scoop.turn_after_tip_clears_m": None})):
            with self.assertRaisesRegex(MoveError, r"roll_deg needs turn_after_tip_clears_m"):
                acq.plan_scoop(arm, q0, T0, R0, food)

    def test_the_delivery_look_rolled_about_the_tools_axis(self):
        robot, arm, u = at_over()
        q = scene.captured("deliver")
        with setting({"acquisition.scoop.roll_deg": 180.0}):
            qr = scene.deliver_joints()
        self.assertEqual(qr[:6], q[:6])
        (T, R), (Tr, Rr) = arm.tool(q), arm.tool(qr)
        np.testing.assert_allclose(Tr, T, atol=1e-9)                # the same tool point, the same axis ...
        np.testing.assert_allclose(Rr, R @ rot("z", 180.0), atol=1e-9)   # ... rolled half a turn about it
        off = float(np.hypot(*arm.tip_tool[:2]))                    # (the tip moves twice its offset off the axis)
        self.assertAlmostEqual(float(np.linalg.norm(arm.tip(qr) - arm.tip(q))), 2 * off, places=6)

    def test_the_faces_image_upright_from_a_rolled_camera(self):
        """At the delivery look and at it rolled 180 deg: face.orient turns the image so that the world's up is up, and
        to_image takes an upright pixel back to the camera's own (the depth looked up there)."""
        from rammp_feeding.face import Face
        robot, arm, u = at_over()
        cam = arm.cam.colour
        for roll in (0.0, 180.0):
            with setting({"acquisition.scoop.roll_deg": roll}):
                q = scene.deliver_joints()
            o, Rc = scene.camera_pose(arm, q)
            f = Face.__new__(Face)
            f.orient(Rc)
            ahead = o + Rc[:, 2] * 0.4                                  # a mouth 0.4 m ahead, and 5 cm over it
            px = [arm.cam.pixel(Rc.T @ (p - o)) for p in (ahead, ahead + [0.0, 0.0, 0.05])]
            img = np.zeros((cam.height, cam.width), np.uint8)
            for i, (x, y) in enumerate(px):
                img[int(round(y)), int(round(x))] = i + 1
            up = f.upright(img)
            (y0, x0), (y1, x1) = (np.argwhere(up == i + 1)[0] for i in range(2))
            self.assertLess(y1, y0, "roll %.0f: the point above the mouth is not above it upright" % roll)
            H, W = img.shape
            self.assertEqual(f.to_image(x0, y0, H, W), (int(round(px[0][0])), int(round(px[0][1]))))
            if roll:
                self.assertEqual((f.k - k0) % 4, 2)                    # (half a turn more)
            k0 = f.k

class ClearOfThePlannersPadding(unittest.TestCase):
    """Snorlax 2026-12-07 15:07: the pre-check passed the lift's end 2.6 mm off fork_stand as the planner pads it, and
    the swing's plan from there was refused, "start collides with fork_stand (1 mm)" (cuRobo's spheres a few mm off
    ours), the bite failed with the food on the fork. The lift now goes higher until the end is
    acquisition.precheck.planner_margin_m clear (capped at acquisition.scoop.extra_lift_max_m), and a swing refused for
    its start in the stand rises clear and plans once more."""
    KEYS = {"acquisition.precheck.arm_links": True, "planner.world_padding_m": 0.02}

    def setUp(self):
        record.event = mock.MagicMock(wraps=record.event)
        self.addCleanup(setattr, record, "event", record.event._mock_wraps)

    def stand_gap(self, arm, q):
        boxes = arm.world_boxes(("bowl",), carrying=True)
        gap, _, _ = arm.link_gaps([q], boxes, planner=True)
        return float(gap[0][:, list(boxes[3]).index("fork_stand")].min())

    def near_the_end(self, arm, u, planner_gap_m):
        """The stand under the wrist where the lift ends, the wrist planner_gap_m off it as the planner pads it."""
        lift = planned(arm, u)[2]
        into = -0.02
        for _ in range(6):                                # (the nearest sphere's own slope: settle in a few rounds)
            box = stand_at_wrist_end(arm, [lift[-1]], into)
            with mock.patch.object(scene, "stand_box", return_value=box):
                into += self.stand_gap(arm, lift[-1]) - planner_gap_m
        return stand_at_wrist_end(arm, [lift[-1]], into), lift

    def test_the_lift_rises_until_the_end_clears_the_planners_padding(self):
        robot, arm, u = at_over()
        with setting(self.KEYS):
            box, old = self.near_the_end(arm, u, 0.003)
            with mock.patch.object(scene, "stand_box", return_value=box):
                self.assertAlmostEqual(self.stand_gap(arm, old[-1]), 0.003, delta=0.001)   # (as on 15:07: 2.6 mm)
                new = acq.lift_path(arm, planned(arm, u)[1][-1])
                end = self.stand_gap(arm, new[-1])
                up = arm.tool(new[-1])[0][2] - arm.tool(old[-1])[0][2]
        self.assertGreaterEqual(end, 0.01 - 1e-6)
        self.assertGreater(up, 0.0)
        self.assertLessEqual(up, 0.10 + 1e-6)
        ev = [c.kwargs for c in record.event.call_args_list if c.args and c.args[0] == "lift_clear"]
        self.assertTrue(ev and ev[-1]["obstacle"] == "fork_stand", ev)

    def test_clear_already_the_lift_is_as_before(self):
        robot, arm, u = at_over()
        with setting(self.KEYS):
            box, old = self.near_the_end(arm, u, 0.03)
            with mock.patch.object(scene, "stand_box", return_value=box):
                new = acq.lift_path(arm, planned(arm, u)[1][-1])
        np.testing.assert_allclose(new[-1], old[-1], atol=1e-9)

    def test_the_extra_rise_is_capped(self):
        robot, arm, u = at_over()
        with setting(dict(self.KEYS, **{"acquisition.scoop.extra_lift_max_m": 0.004})):
            box, old = self.near_the_end(arm, u, 0.0)
            with mock.patch.object(scene, "stand_box", return_value=box):
                new = acq.lift_path(arm, planned(arm, u)[1][-1])
        self.assertAlmostEqual(arm.tool(new[-1])[0][2] - arm.tool(old[-1])[0][2], 0.004, delta=1e-4)

    def test_rise_clear_goes_up_in_guarded_steps_until_clear(self):
        robot, arm, u = at_over()
        with setting(self.KEYS):
            box, lift = self.near_the_end(arm, u, -0.001)            # (the planner's "collides 1 mm")
            robot.raw = np.radians(lift[-1])
            with mock.patch.object(scene, "stand_box", return_value=box):
                up = acq.rise_clear(arm)
                end = arm.planner_gap(arm.q())
        self.assertGreaterEqual(end[0], 0.01 - 1e-6)
        self.assertTrue(0.01 <= up <= 0.03, up)
        self.assertEqual(len(robot.moves), round(up / 0.01))       # (one straight move per 10 mm step)

    def test_a_swing_refused_for_its_start_in_the_stand_rises_and_plans_again(self):
        from rammp_feeding import deliver
        from rammp_feeding.arm import PlanError
        bad = PlanError("swing to the user: cuRobo found no collision-free path: MotionGenStatus."
                        "INVALID_START_STATE_WORLD_COLLISION: ... [start collides with fork_stand (1 mm)]")
        with mock.patch.object(deliver, "_swing", side_effect=[bad, None]) as sw, \
                mock.patch.object(acq, "rise_clear", return_value=0.01) as rc:
            deliver.swing(mock.Mock())
        self.assertEqual((sw.call_count, rc.call_count), (2, 1))
        other = PlanError("swing to the user: cuRobo found no collision-free path: MotionGenStatus.IK_FAIL")
        with mock.patch.object(deliver, "_swing", side_effect=[other, None]) as sw, \
                mock.patch.object(acq, "rise_clear", return_value=0.01) as rc:
            with self.assertRaises(PlanError):
                deliver.swing(mock.Mock())
        self.assertEqual((sw.call_count, rc.call_count), (1, 0))

    def test_the_planners_refusal_wins_over_our_spheres(self):
        """2026-12-07 campaign, chain c0017: ours 12 mm clear of the padded stand at the scoop's end, the planner's
        "start collides with fork_stand (0 mm)": rise_clear rose nothing and the swing was refused with the food on
        the fork. Given the refusal, it rises at least the planner's depth + planner_margin_m."""
        robot, arm, u = at_over()
        with setting(self.KEYS):
            box, lift = self.near_the_end(arm, u, 0.012)
            robot.raw = np.radians(lift[-1])
            with mock.patch.object(scene, "stand_box", return_value=box):
                self.assertEqual(acq.rise_clear(arm), 0.0)                 # (our spheres alone: clear, nothing)
                up = acq.rise_clear(arm, refused="INVALID_START_STATE_WORLD_COLLISION ... [start collides with "
                                                 "fork_stand (0 mm)] [world: 39 boxes]")
        self.assertAlmostEqual(up, 0.01, delta=1e-6)
        ev = [c.kwargs for c in record.event.call_args_list if c.args and c.args[0] == "rise_clear"]
        self.assertEqual(ev[-1]["planner_mm"], 0.0)

    def test_the_planners_refusal_names_the_stand_with_or_without_the_update_scene_prefix(self):
        """planner.world_via update_scene names our boxes feeding_fork_stand: the same depth read as fork_stand's."""
        robot, arm, u = at_over()
        with setting(self.KEYS):
            box, lift = self.near_the_end(arm, u, 0.012)
            for name in ("feeding_fork_stand", "fork_stand"):
                robot.raw = np.radians(lift[-1])
                with mock.patch.object(scene, "stand_box", return_value=box):
                    acq.rise_clear(arm, refused="INVALID_START_STATE_WORLD_COLLISION ... [start collides with "
                                                + name + " (44 mm)]")
                ev = [c.kwargs for c in record.event.call_args_list if c.args and c.args[0] == "rise_clear"]
                self.assertEqual(ev[-1]["planner_mm"], 44.0, name)

    def test_a_swing_refused_again_rises_again_up_to_the_cap(self):
        from rammp_feeding import deliver
        from rammp_feeding.arm import PlanError
        bad = PlanError("swing to the user: cuRobo found no collision-free path: MotionGenStatus."
                        "INVALID_START_STATE_WORLD_COLLISION: ... [start collides with fork_stand (0 mm)]")
        with mock.patch.object(deliver, "_swing", side_effect=[bad, bad, None]) as sw, \
                mock.patch.object(acq, "rise_clear", side_effect=[0.01, 0.01]) as rc:
            deliver.swing(mock.Mock())
        self.assertEqual((sw.call_count, rc.call_count), (3, 2))
        self.assertEqual(rc.call_args_list[1].kwargs["already_m"], 0.01)
        with mock.patch.object(deliver, "_swing", side_effect=[bad, bad]) as sw, \
                mock.patch.object(acq, "rise_clear", side_effect=[0.01, 0.0]):
            with self.assertRaises(PlanError):                             # (at the cap: refused)
                deliver.swing(mock.Mock())


if __name__ == "__main__":
    unittest.main()
