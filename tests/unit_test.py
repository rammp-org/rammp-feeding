"""Unit tests: no ROS, no arm, no GPU (python3 tests/unit_test.py)."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import unittest
from pathlib import Path

from fixture import ROOT, WORK  # noqa: E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import geometry as g, scene  # noqa: E402
from rammp_feeding.arm import (Arm, Held, MoveError, TorqueGuard, chain, planner_timing, smooth_timing,  # noqa: E402
                               time_scale)
from rammp_feeding.config import cfg, state_dir  # noqa: E402
from rammp_feeding.ros import Detection  # noqa: E402

RNG = np.random.default_rng(0)


def over_the_bowl(robot, arm, sc: Scene) -> None:
    """The arm as OVER leaves it: from food_detect_start, slid level until the tip is over the bowl's centre."""
    q = scene.overlook_joints(arm)
    T, R = arm.tool(q)
    tip = arm.tip(q)
    robot.raw = np.radians(arm.ik(T + np.array([sc.bowl_xy[0] - tip[0], sc.bowl_xy[1] - tip[1], 0.0]), R, q))


def site(sc: Scene) -> None:
    (state_dir() / "scene_state.json").write_text(json.dumps(dict(
        bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height, rim_radius_m=sc.bowl_radius, t=time.time())))


class Geometry(unittest.TestCase):
    def test_rotations(self):
        for _ in range(50):
            w = RNG.normal(size=3) * RNG.uniform(0, 3)
            R = g.rodrigues(w)
            self.assertTrue(np.allclose(g.rodrigues(g.rot_log(R)), R, atol=1e-9))
            self.assertTrue(np.allclose(g.quat_matrix(g.matrix_quat(R)), R, atol=1e-9))

    def test_fold(self):
        self.assertAlmostEqual(g.fold(190.0), -170.0)
        self.assertAlmostEqual(g.max_step([179] + [0] * 6, [-179] + [0] * 6), 2.0)

    def test_limited_joints_take_their_true_difference(self):
        """Joints 2/4/6 more than 180 deg apart go the long way, through 0 -- the short way leaves their limits; the
        continuous ones take the short way round."""
        a, b = [170.0, 0, 0, -125.0, 0, 110.0, 0], [-170.0, 0, 0, 58.6, 0, -100.0, 0]
        d = g.joint_delta(a, b)
        self.assertTrue(np.allclose(d, [20.0, 0, 0, 183.6, 0, -210.0, 0]))
        self.assertAlmostEqual(g.max_step(a, b), 210.0)
        path = g.densify([a, b], 1.0)
        for i in (1, 3, 5):
            self.assertTrue(all(abs(q[i]) <= max(abs(a[i]), abs(b[i])) + 1e-9 for q in path))
        self.assertTrue(np.allclose(path[-1][1:], b[1:]) and abs(g.fold(path[-1][0] - b[0])) < 1e-9)


class Kinematics(unittest.TestCase):
    kin = chain(FakeRobot(Scene(), [0.0] * 7))

    def test_the_model_is_the_served_one_rooted_at_arm_mount(self):
        """The model is the description node's (rooted at arm.base_frame, its joints arm_joint_1..7); none, or one
        rooted elsewhere, is refused."""
        from unittest import mock
        self.assertEqual(self.kin.base, "arm_mount")
        self.assertEqual([j.name for j in self.kin.arm], ["arm_joint_%d" % i for i in range(1, 8)])
        robot = FakeRobot(Scene(), [0.0] * 7)
        with mock.patch.object(robot, "robot_description", lambda: None):
            with self.assertRaisesRegex(RuntimeError, "no arm model"):
                chain(robot)
        from fake_robot import MODEL
        with mock.patch.object(robot, "robot_description", lambda: MODEL.replace('"arm_mount"', '"world"')):
            with self.assertRaisesRegex(RuntimeError, "rooted at world"):
                chain(robot)

    def test_jacobian_matches_finite_differences(self):
        q = scene.captured("overlook")
        J = self.kin.jacobian(q)
        p0, R0 = self.kin.fk(q)
        for i in range(7):
            dq = np.zeros(7)
            dq[i] = 1e-4
            p1, R1 = self.kin.fk(np.asarray(q) + dq)
            num = np.concatenate([(p1 - p0), g.rot_log(R1 @ R0.T)]) / np.radians(1e-4)
            self.assertTrue(np.allclose(J[:, i], num, atol=1e-4), "joint %d" % (i + 1))

    def test_ik_round_trip(self):
        for name in ("home", "overlook"):
            q0 = scene.captured(name)
            n = 0
            while n < 10:
                qt = np.asarray(q0) + RNG.normal(scale=6, size=7)
                if any(not lo <= qt[i] <= hi for i, (lo, hi) in self.kin.limits.items()):
                    continue                                  # past a limit: no solution is the right answer
                n += 1
                T, R = self.kin.fk(qt)
                q = self.kin.ik(T, R, q0)
                self.assertIsNotNone(q)
                T2, R2 = self.kin.fk(q)
                self.assertLess(np.linalg.norm(T2 - T), 2e-4)
                self.assertLess(np.linalg.norm(g.rot_log(R2 @ R.T)), 2e-3)

    def test_tool_frame_is_flange_plus_tcp(self):
        q = scene.captured("home")
        F = self.kin.flange(q)
        T, _ = self.kin.fk(q)
        self.assertTrue(np.allclose(T, F[:3, 3] + F[:3, :3] @ self.kin.tool_from_flange_m))


class Motion(unittest.TestCase):
    @staticmethod
    def _profile(Q, dt):
        """Every sample's joint speeds, and every change of speed from one sample to the next (from rest, to rest)."""
        V = np.vstack([np.zeros(7), np.diff(np.array(Q), axis=0) / np.array(dt)[:, None], np.zeros(7)])
        return np.abs(V), np.abs(np.diff(V, axis=0))

    def test_smooth_timing_caps_speed_and_acceleration(self):
        """A planned path from rest to rest under vmax and amax, sampled every sample_s, its speed never jumping:
        time_scale's timing changes speed in steps at its waypoints, the jolt the arm feels."""
        path = [[0.0] * 7, [4.0] + [0] * 6, [30.0, 5.0] + [0] * 5, [60.0, 5.0] + [0] * 5]
        Q, dt = smooth_timing(path, 20.0, 45.0, 0.02)
        self.assertTrue(np.allclose(Q[0], path[0]) and np.allclose(Q[-1], path[-1]))
        self.assertGreaterEqual(sum(dt), 3.0)                    # 60 deg at <= 20 deg/s
        self.assertLessEqual(max(dt), 0.02 + 1e-9)
        V, dV = self._profile(Q, dt)
        self.assertLessEqual(V.max(), 1.1 * 20.0)
        self.assertLessEqual(dV.max(), 1.1 * 45.0 * 0.02)        # at most amax over one sample, anywhere
        old = time_scale(path, 20.0, 45.0)
        Vo, dVo = self._profile(np.array(path), old)
        self.assertGreater(dVo.max(), 5 * dV.max())              # (the stepped timing's jump at a waypoint)

    def test_smooth_timing_across_the_fold_and_where_a_joint_turns_back(self):
        """A continuous joint crossing +-180 runs the short way; a joint turning back stops there, no overshoot."""
        Q, dt = smooth_timing([[170.0] + [0] * 6, [-170.0] + [0] * 6], 30.0, 45.0, 0.02)
        self.assertAlmostEqual(float(Q[-1][0] - Q[0][0]), 20.0, places=6)
        Q, dt = smooth_timing([[0.0] * 7, [20.0] + [0] * 6, [10.0] + [0] * 6], 60.0, 45.0, 0.02)
        self.assertLessEqual(max(q[0] for q in Q), 20.0 + 1e-9)
        V, dV = self._profile(Q, dt)
        self.assertLessEqual(dV.max(), 1.1 * 45.0 * 0.02)

    def test_planner_timing_stretched_to_the_caps(self):
        """The planner's own timed path, too fast for the caps, stretched evenly until no joint passes either."""
        t = np.linspace(0.0, 1.0, 51)
        pos = [[90.0 * (3 * x ** 2 - 2 * x ** 3)] + [0.0] * 6 for x in t]    # 90 deg in 1 s, from rest to rest
        Q, dt = planner_timing(pos, t, 60.0, 45.0)
        V = np.abs(np.diff(np.array(Q), axis=0) / np.array(dt)[:, None])
        A = np.abs(np.diff(V, axis=0) / ((np.array(dt[:-1]) + np.array(dt[1:])) / 2)[:, None])
        self.assertLessEqual(V.max(), 60.0 + 1e-6)
        self.assertLessEqual(A.max(), 45.0 + 1e-6)
        self.assertTrue(np.allclose(Q[0], pos[0]) and np.allclose(Q[-1], pos[-1]))
        self.assertIsNone(planner_timing(pos, np.zeros(51), 60.0, 45.0))       # no usable times: the caller's timing

    def test_retrace_turns_back_the_way_it_came(self):
        """A travel's path run backwards: every joint back where it started, none a turn further round."""
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        raw0 = np.array(robot.raw, float)
        arm.travel(scene.overlook_joints(arm), "out")
        way = arm.last_run
        self.assertTrue(arm.retrace(way, "back"))
        self.assertTrue(np.allclose(np.degrees(robot.raw), np.degrees(raw0), atol=0.05))
        self.assertIsNone(arm.last_run)                           # (any later move: no path kept to retrace)
        self.assertFalse(arm.retrace(None, "back"))
        far = ([list(np.array(p) + np.r_[40.0, [0.0] * 6]) for p in way[0]], way[1])
        self.assertFalse(arm.retrace(far, "back"))                # (its end 40 deg off: planned instead)

    def test_the_short_way_round_the_base(self):
        """Joint 1 turned 300 deg one way reaches where 60 deg the other way does: only the short way passes."""
        sc = Scene()
        site(sc)
        arm = Arm(FakeRobot(sc, scene.captured("home")))
        q0 = np.array(scene.captured("home"), float)
        goal = q0 + np.r_[-60.0, [0.0] * 6]
        short = [q0 + np.r_[-60.0 * x, [0.0] * 6] for x in np.linspace(0, 1, 41)]
        far = [q0 + np.r_[300.0 * x, [0.0] * 6] for x in np.linspace(0, 1, 41)]
        self.assertFalse(arm._short_way(far, goal))
        self.assertTrue(arm._short_way(short, goal))

    def test_torque_guard(self):
        G = TorqueGuard(2.5)
        for k in range(40):                                      # a slow ramp: no contact
            self.assertIsNone(G.update([0.05 * k] + [0] * 6))
        hits = [G.update([2.0 + 3.0] + [0] * 6) for _ in range(3)]
        self.assertTrue(any(hits))

    def test_plunge_guard_is_zoned(self):
        """A torque step above the food stops the plunge; the same step once the tines are in the food does not."""
        from rammp_feeding.acquire import plunge
        sc = Scene()
        site(sc)
        for step, stops in ((4.0, True), (5.0, False)):
            robot = FakeRobot(sc, scene.captured("home"))
            arm = Arm(robot)
            robot.raw = np.radians(scene.overlook_joints(arm))
            tip = arm.tip()
            H = tip[2] - sc.table_z                               # the tip over the table (a clear bowl reads it)
            u = dict(top_z=sc.table_z + 0.055, gap_top=H - 0.055, floor_z=sc.table_z, gap_floor=H, height=0.055)   # 55 mm
            robot.inject[0] = (0.15 if stops else 0.97, [step] + [0] * 6)  # early (by time): above the food; at the end: in it
            out = Path(tempfile.mkdtemp(dir=WORK))
            if stops:
                with self.assertRaises(MoveError):
                    plunge(arm, u, out, scoop_after=False)
            else:
                plunge(arm, u, out, scoop_after=False)
                kept = json.loads((out / "food.json").read_text())["height"]       # for --start-at scoop: its top
                self.assertAlmostEqual(kept, 0.055 - float(cfg.bowl.floor_above_table_m), places=6)   # over the bowl's floor
                self.assertLess(arm.tip()[2], tip[2] - 0.1)


class Restored(unittest.TestCase):
    """What the port keeps from the stack before it."""

    def _at_overlook(self):
        sc = Scene(floor_lift=0.007)
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        robot.raw = np.radians(scene.overlook_joints(arm))          # food_detect_start
        sc.piece_xy = tuple(sc.bowl_xy)                             # a piece in the middle of the bowl
        return sc, robot, arm

    @staticmethod
    def slide_over(arm, xy) -> dict:
        """The target perceive would give: the level slide that puts the tip over xy."""
        T, tip = arm.tool()[0], arm.tip()
        return dict(tool_goal=[float(T[0] + xy[0] - tip[0]), float(T[1] + xy[1] - tip[1]), float(T[2])])

    def test_bite_waits_for_the_force_to_settle(self):
        """3 N at the tool for 0.4 s (a bite), then gone: detected, and the wait ends once it has settled."""
        from rammp_feeding.deliver import bite
        sc, robot, arm = self._at_overlook()
        J = arm.kin.jacobian(arm.q())[:3]
        t0 = time.time()
        f = lambda t: J.T @ np.array([0, 0, 3.0]) if 1.0 < t - t0 < 1.4 else np.zeros(7)   # noqa: E731
        robot.effort_fn = f
        self.assertEqual(bite(robot, arm, 5.0), 0)
        self.assertLess(time.time() - t0, 3.5)                   # settled soon after, not bite_settle_s
        robot.effort_fn = lambda t: np.zeros(7)
        self.assertEqual(bite(robot, arm, 1.0), 4)               # no bite

    def test_hover_then_rise(self):
        """The aim check for tip_px: down to a 10 mm hover over the piece, then straight back up."""
        from rammp_feeding.acquire import acquire, rise
        sc, robot, arm = self._at_overlook()
        z0 = arm.tip()[2]
        acquire(robot, arm, self.slide_over(arm, sc.piece_xy), Path(tempfile.mkdtemp()), stop_after="hover10")
        self.assertAlmostEqual(arm.tip()[2] - (sc.table_z + sc.floor_lift + sc.piece_height), 0.010, delta=0.002)
        rise(arm)
        self.assertAlmostEqual(arm.tip()[2], z0, delta=0.002)

    def test_food_detect_start_centres_the_bowl_in_the_wrist_image(self):
        """The bowl's centre in the middle of the wrist image, the camera overlook_camera_height_m above the table."""
        from fake_robot import INTR
        sc, robot, arm = self._at_overlook()
        robot.raw = np.radians(scene.overlook_joints(arm))
        u, v = robot.project([sc.bowl_xy[0], sc.bowl_xy[1], sc.table_z])
        self.assertLess(np.hypot(u - INTR.cx, v - INTR.cy), 3.0)
        self.assertAlmostEqual(robot.camera_pose()[0][2] - sc.table_z, float(cfg.workspace.overlook_camera_height_m),
                               delta=0.002)

    def test_direct_home(self):
        from rammp_feeding.cli import home
        sc, robot, arm = self._at_overlook()
        home(robot, arm, direct=True)
        self.assertLess(g.max_step(arm.q(), scene.captured("home")), 0.1)

    def test_the_hover_never_goes_under_the_bowls_floor(self):
        """Nothing under the tines and a clear bowl: the depth reads the table, and the hover stops over the bowl's own
        floor instead."""
        from rammp_feeding.acquire import acquire
        sc, robot, arm = self._at_overlook()
        sc.floor_lift, sc.piece_xy = 0.0, (sc.bowl_xy[0] + 0.5, sc.bowl_xy[1])         # the piece out of the way
        acquire(robot, arm, self.slide_over(arm, sc.bowl_xy), Path(tempfile.mkdtemp()), stop_after="hover10")
        self.assertAlmostEqual(arm.tip()[2], sc.table_z + float(cfg.bowl.floor_above_table_m) + 0.010, delta=0.002)

    def test_a_scoop_on_its_own_starts_only_where_its_plunge_ended(self):
        from rammp_feeding.acquire import acquire
        sc, robot, arm = self._at_overlook()
        out = Path(tempfile.mkdtemp(dir=WORK))
        with self.assertRaisesRegex(FileNotFoundError, "no plunge"):
            acquire(robot, arm, {}, out, start_at="scoop")
        (out / "food.json").write_text(json.dumps(dict(height=0.03, floor_m=0.008, joints_deg=scene.captured("home"))))
        with self.assertRaisesRegex(MoveError, "not where this bite's plunge ended"):
            acquire(robot, arm, {}, out, start_at="scoop")
        self.assertEqual(robot.moves, [])


class FaceTurn(unittest.TestCase):
    def test_the_image_turned_upright_from_the_cameras_pose(self):
        """However the wrist holds the camera, the world's down becomes the image's down; pixels map back."""
        from rammp_feeding.face import Face
        f = Face.__new__(Face)
        down, fwd = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
        for k, right in ((0, np.cross(down, fwd)), (3, down), (2, -np.cross(down, fwd)), (1, -down)):
            y = np.cross(fwd, right)                          # the optical frame: x right, y down, z ahead
            f.orient(np.stack([right, y, fwd], 1))
            self.assertEqual(f.k, k)
            img = np.arange(4 * 6).reshape(4, 6)
            up = f.upright(img)
            for v in range(up.shape[0]):
                for u in range(up.shape[1]):
                    x, y_ = f.to_image(u, v, 4, 6)
                    self.assertEqual(up[v, u], img[y_, x])


class Delivery(unittest.TestCase):
    def _at_look(self):
        from fake_robot import FakeFace
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("deliver"))
        scene.measured_mouth(None)                                  # (no mouth measured yet in this command)
        return sc, robot, Arm(robot), FakeFace(robot)

    def test_a_compliant_move_never_takes_a_continuous_joint_across_180(self):
        """The driver's impedance mode runs a continuous joint the long way round past +-180: refused before moving;
        the same path in position control runs, the short way."""
        sc, robot, arm, face = self._at_look()
        q0 = np.array(arm.q())
        self.assertLess(q0[0], -170.0)                           # (the delivery look: joint 1 near -180)
        path = [list(q0 + [-15.0 * k / 10, 0, 0, 0, 0, 0, 0]) for k in range(11)]
        n = len(robot.moves)
        with self.assertRaisesRegex(MoveError, "joint 1 would cross"):
            arm.run(path, "approach", dps=10.0, impedance="approach")
        self.assertEqual(len(robot.moves), n)                    # nothing sent
        arm.run(path, "approach", dps=10.0)
        self.assertLess(g.max_step(arm.q(), path[-1]), 0.1)
        self.assertEqual(robot.moves[-1], "position")
        self.assertFalse(cfg.delivery.approach_impedance)        # the approach runs in position control

    def test_the_swing_starts_from_a_fork_tipped_past_its_limit(self):
        """A swing from where a stopped move left the fork tipped up past swing_max_tilt_deg runs (no further than it
        starts), back to the delivery look's pose."""
        from rammp_feeding.deliver import swing
        sc, robot, arm, face = self._at_look()
        Tl, Rl = arm.tool(scene.captured("deliver"))
        q = [90.54, -100.81, -91.98, -141.43, -16.78, -29.70, 98.96]      # where a faulted approach left the arm
        self.assertGreater(g.tilt_deg(arm.tool(q)[1]), float(cfg.delivery.swing_max_tilt_deg) + 2)
        robot.raw = np.radians(q)
        swing(arm)
        T, R = arm.tool()
        self.assertLess(np.linalg.norm(T - Tl), 0.001)
        self.assertLess(np.degrees(np.linalg.norm(g.rot_log(R @ Rl.T))), 0.1)

    def test_the_swing_is_planned_to_the_looks_pose_not_its_joints(self):
        """The delivery look's captured joints inside the planner's joint-limit margin do not matter: the swing asks the
        planner for the look's pose (no hold), in whatever arm shape it picks, and is not settled onto those joints."""
        from rammp_feeding.deliver import swing
        sc, robot, arm, face = self._at_look()
        robot.raw = np.radians(scene.overlook_joints(arm))
        asked, plan_pose = [], robot.plan_pose
        robot.plan_pose = lambda q, T, R, timeout, hold=1: asked.append((T, R, hold)) or plan_pose(q, T, R, timeout, hold)
        robot.plan_joints = lambda *a: self.fail("the swing planned to the look's joints")
        swing(arm)
        Tl, Rl = arm.tool(scene.captured("deliver"))
        self.assertEqual(len(asked), 1)
        np.testing.assert_allclose(asked[0][0], Tl, atol=1e-9)
        np.testing.assert_allclose(asked[0][1], Rl, atol=1e-9)
        self.assertEqual(asked[0][2], 0)
        self.assertLess(np.linalg.norm(arm.tool()[0] - Tl), 0.001)

    def test_a_swing_from_the_looks_pose_does_not_move(self):
        """Already at the delivery look's pose, in another arm shape than its captured joints (where the planner's swing
        left it): nothing planned, nothing sent."""
        from rammp_feeding.deliver import swing
        sc, robot, arm, face = self._at_look()
        Tl, Rl = arm.tool(scene.captured("deliver"))
        robot.raw = np.radians(robot.plan_pose(arm.q(), Tl, Rl, 1.0)[0][-1])      # (the pose, the fake planner's shape)
        n = len(robot.moves)
        robot.plan_pose = robot.plan_joints = lambda *a, **k: self.fail("planned")
        swing(arm)
        self.assertEqual(len(robot.moves), n)

    def test_no_face_from_the_delivery_look_then_the_second(self):
        from rammp_feeding.deliver import present
        sc, robot, arm, face = self._at_look()
        look1, finds = arm.tool()[0], []
        face.find = lambda cam, s: finds.append(arm.tool()[0]) or len(finds) > 1    # no face from the first look
        self.assertEqual(present(robot, arm, face, Path(tempfile.mkdtemp())), 0)
        self.assertLess(np.linalg.norm(finds[1] - (look1 + np.array(cfg.delivery.second_look_m))), 0.002)
        mouth = np.array(sc.mouth) + [0, 0, float(cfg.delivery.aim_dz_m)]
        self.assertAlmostEqual(np.linalg.norm(arm.tip() - mouth), float(cfg.delivery.stop_m), delta=0.01)

    def test_no_bite_is_exit_4_after_retracting(self):
        from unittest import mock
        from rammp_feeding import deliver as dv
        sc, robot, arm, face = self._at_look()
        with mock.patch.dict(dv.DL, {"bite_timeout_s": 0.3}):
            self.assertEqual(dv.deliver(robot, arm, face, Path(tempfile.mkdtemp()), start_at="bite"), 4)
        self.assertLess(g.max_step(arm.q(), scene.overlook_joints(arm)), 1.0)        # retracted

    def test_the_retract_backs_off_straight_only_from_in_front_of_the_look(self):
        """From the scoop's end (level, over the bowl, behind the look) the return is planned, never a straight line."""
        from rammp_feeding.acquire import Food, plan_scoop
        from rammp_feeding.deliver import retract
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        over_the_bowl(robot, arm, sc)
        q = arm.q()
        T, R = arm.tool(q)
        robot.raw = np.radians(plan_scoop(arm, q, T, R, Food(0.02, 0.005))["path"][-1])
        arm.straight = lambda *a, **k: self.fail("a straight back-off from the scoop end")
        retract(robot, arm)
        self.assertLess(g.max_step(arm.q(), scene.overlook_joints(arm)), 1.0)

    def test_a_free_space_move_settles_onto_a_level_goal(self):
        """Within a degree of the delivery look (the utensil level), travel settles onto it, not refuses it."""
        sc, robot, arm, face = self._at_look()
        robot.raw = np.radians(np.asarray(scene.captured("deliver")) + [0.5, 0, 0, 0, 0, 0, 0])
        arm.travel(scene.captured("deliver"), "swing to the user")
        self.assertLess(g.max_step(arm.q(), scene.captured("deliver")), 0.1)

    def test_no_face_from_either_look_is_refused(self):
        from rammp_feeding.deliver import present
        sc, robot, arm, face = self._at_look()
        face.find = lambda cam, s: False
        with self.assertRaises(MoveError):
            present(robot, arm, face, Path(tempfile.mkdtemp()))

    def test_the_user_in_the_planners_world_is_where_the_mouth_was_measured(self):
        """No user in the planner's world until the mouth is measured from the delivery look; then the user round it,
        wherever they sit (here 15 cm from where the look points), until the retract is back over the bowl, and for
        this bite's later stages run on their own."""
        from rammp_feeding import deliver as dv
        sc, robot, arm, face = self._at_look()
        self.assertFalse([o for o in scene.world()["obstacles"] if o["name"].startswith("user_")])
        sc.mouth = tuple(np.array(sc.mouth) + [0.05, -0.10, 0.10])
        out = Path(tempfile.mkdtemp())
        self.assertEqual(dv.present(robot, arm, face, out), 0)
        m = np.array(json.loads((out / "mouth.json").read_text())["mouth"])
        self.assertLess(np.linalg.norm(m - np.array(sc.mouth)), 0.01)
        head = next(o for o in scene.world()["obstacles"] if o["name"] == "user_head")
        self.assertLess(np.linalg.norm(np.array(head["position"]) - (m + [-0.09, 0.0, 0.05])), 1e-9)
        scene.measured_mouth(None)                                  # a new command: --start-at retract of this bite
        from unittest import mock
        seen, real = [], Arm.travel

        def travel(arm_, *a, **k):
            seen.append(scene.user_mouth())
            return real(arm_, *a, **k)
        with mock.patch.object(Arm, "travel", autospec=True, side_effect=travel):
            self.assertEqual(dv.deliver(robot, arm, face, out, start_at="retract"), 0)
        self.assertLess(np.linalg.norm(seen[0] - m), 1e-9)          # (the retract planned with the user in it ...)
        self.assertIsNone(scene.user_mouth())                       # (... and back over the bowl, out of the world)


class Perception(unittest.TestCase):
    def test_food_filters(self):
        from rammp_feeding.perception import food
        rgb = np.full((480, 848, 3), (200, 170, 90), np.uint8)

        def box(score, b):                                     # a detection whose mask fills its box
            m = np.zeros(rgb.shape[:2], bool)
            m[b[1]:b[3] + 1, b[0]:b[2] + 1] = True
            return Detection("f", score, b, m)
        bowl = box(1.0, [300, 100, 600, 400]).mask
        dets = [box(0.9, [400, 200, 440, 240]),                 # kept
                box(0.8, [402, 202, 441, 241]),                 # the same piece again
                box(0.7, [450, 380, 480, 420]),                 # inside the utensil's region
                box(0.6, [100, 100, 140, 140]),                 # outside the bowl
                box(0.5, [500, 200, 505, 260]),                 # a sliver
                box(0.4, [320, 120, 560, 380])]                 # bowl-sized
        self.assertEqual([d.box for d in food(rgb, dets, bowl)], [[400, 200, 440, 240]])

    def test_no_bowl_found_is_the_meal_reading(self):
        """SAM3 finds the food but no bowl: the bowl's rim from this meal's reading is its mask, and the piece is found;
        a bowl seen elsewhere (it has moved) is refused."""
        from rammp_feeding.perception import perceive
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        robot.raw = np.radians(scene.overlook_joints(arm))
        found = robot.detect
        robot.detect = lambda role, prompts, t: [d for d in found(role, prompts, t) if d.label == cfg.food.prompt]
        tgt = perceive(robot, arm, Path(tempfile.mkdtemp(dir=WORK)))
        self.assertLess(math.hypot(tgt["piece"]["xy"][0] - sc.piece_xy[0], tgt["piece"]["xy"][1] - sc.piece_xy[1]), 0.005)
        moved = (sc.bowl_xy[0] + 0.2, sc.bowl_xy[1])
        robot.detect = lambda role, prompts, t: (
            [d for d in found(role, prompts, t) if d.label == cfg.food.prompt]
            + [Detection(cfg.perception.bowl_prompts[0], 0.9, [0, 0, 1, 1], robot._disc(moved, sc.bowl_radius, sc.table_z + 0.06))])
        with self.assertRaisesRegex(MoveError, "seen elsewhere"):
            perceive(robot, arm, Path(tempfile.mkdtemp(dir=WORK)))

    def test_the_bowl_is_the_mask_round_the_measured_centre(self):
        """SAM3's best-scored bowl with an empty mask, and a "plate" mask over the whole table round the bowl: perceive
        takes the bowl's own mask (the smallest round the centre rammp detect measured) and finds the piece."""
        from rammp_feeding.perception import perceive
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        robot.raw = np.radians(scene.overlook_joints(arm))
        found = robot.detect

        def detect(role, prompts, t):
            dets = found(role, prompts, t)
            m = next(d for d in dets if d.label in cfg.perception.bowl_prompts).mask
            return dets + [Detection("bowl", 0.99, [0, 0, 1, 1], np.zeros_like(m)),
                           Detection("plate", 0.95, [0, 0, m.shape[1], m.shape[0]], np.ones_like(m))]
        robot.detect = detect
        tgt = perceive(robot, arm, Path(tempfile.mkdtemp(dir=WORK)))
        self.assertLess(np.linalg.norm(np.array(tgt["piece"]["xy"]) - np.array(sc.piece_xy)), 0.01)

    def test_the_bowl_is_the_circle_through_its_rim(self):
        """Depth points of a bowl on a table (its rim 60 mm up, 80 mm round, the near half only, as from the side):
        the centre and radius of the whole rim; with no rim seen, refused."""
        from rammp_feeding.scene_camera import bowl_at
        rng = np.random.default_rng(3)
        a = rng.uniform(-math.pi / 2, math.pi / 2, 400)              # the near half of the rim
        rim = np.c_[0.4 + 0.08 * np.cos(a), 0.1 + 0.08 * np.sin(a), np.full(400, 0.06)]
        table = np.c_[rng.uniform(0.2, 0.6, 2000), rng.uniform(-0.1, 0.3, 2000), np.zeros(2000)]
        p = np.vstack([rim, table])
        uv = np.c_[np.r_[np.full(400, 50), np.full(2000, 65)], np.full(2400, 50)]   # the rim in its mask, the table round it
        mask = np.zeros((100, 300), bool)
        mask[40:60, 40:60] = True
        got = bowl_at(mask, [40, 40, 60, 60], uv, p)
        np.testing.assert_allclose(got["bowl_xy"], [0.4, 0.1], atol=1e-6)
        self.assertAlmostEqual(got["rim_radius_m"], 0.08, places=3)
        self.assertAlmostEqual(got["table_z"], 0.0, places=6)
        got = bowl_at(mask, [40, 40, 60, 60], uv, np.vstack([rim * [1, 1, 0], table]))      # nothing above the table
        self.assertIn("rejected", got)

    def test_the_utensils_own_points_are_neither_bowl_nor_table(self):
        """The fork over the bowl in the wrist camera's view (its points in the bowl's mask, 0.12-0.18 m up, and some in
        the ring round it): left out, the rim's circle, top and the table are the bowl's own; kept in, they spoil it."""
        from rammp_feeding.scene_camera import bowl_at
        rng = np.random.default_rng(4)
        a = rng.uniform(-math.pi, math.pi, 400)
        rim = np.c_[0.4 + 0.08 * np.cos(a), 0.1 + 0.08 * np.sin(a), np.full(400, 0.06)]
        table = np.c_[rng.uniform(0.2, 0.6, 2000), rng.uniform(-0.1, 0.3, 2000), np.zeros(2000)]
        fork = np.c_[rng.uniform(0.38, 0.42, 300), rng.uniform(0.08, 0.12, 300), rng.uniform(0.12, 0.18, 300)]
        p = np.vstack([rim, table, fork])
        uv = np.c_[np.r_[np.full(400, 50), np.full(2000, 65), np.full(150, 50), np.full(150, 65)], np.full(2700, 50)]
        mask = np.zeros((100, 300), bool)
        mask[40:60, 40:60] = True
        ute = np.r_[np.zeros(2400, bool), np.ones(300, bool)]
        got = bowl_at(mask, [40, 40, 60, 60], uv, p, leave_out=ute)
        np.testing.assert_allclose(got["bowl_xy"], [0.4, 0.1], atol=1e-6)
        self.assertAlmostEqual(got["bowl_top_z"], 0.06, places=3)
        self.assertAlmostEqual(got["table_z"], 0.0, places=6)
        kept = bowl_at(mask, [40, 40, 60, 60], uv, p)                       # the fork's points spoil the reading
        self.assertTrue("rejected" in kept or kept["bowl_top_z"] > 0.10, kept)

    def test_an_empty_bowl_reads_empty_with_the_utensil_over_it(self):
        """The inner floor alone counts: its walls rising toward the rim, and the utensil hanging over the bowl (above
        its rim), are not food; a piece standing on the floor is."""
        from rammp_feeding.perception import food_left
        rng = np.random.default_rng(4)
        ws = dict(bowl_xy=[0.5, 0.0], bowl_radius=0.08, bowl_top_z=0.07)
        r = 0.08 * np.sqrt(rng.uniform(0, 1, 6000))
        a = rng.uniform(0, 2 * np.pi, 6000)
        floor = np.c_[0.5 + r * np.cos(a), r * np.sin(a), 0.07 * (r / 0.08) ** 3]          # a bowl: flat, then its walls
        fork = np.c_[rng.uniform(0.48, 0.52, 800), rng.uniform(-0.01, 0.01, 800), np.full(800, 0.30)]
        uv = np.zeros((6800, 2), int)
        mask = np.ones((1, 1), bool)
        self.assertLess(food_left(np.vstack([floor, fork]), uv, mask, ws), float(cfg.perception.food_left_min_frac))
        piece = np.c_[rng.uniform(0.49, 0.51, 600), rng.uniform(-0.01, 0.01, 600), np.full(600, 0.025)]
        self.assertGreater(food_left(np.vstack([floor, fork, piece]), np.zeros((7400, 2), int), mask, ws),
                           float(cfg.perception.food_left_min_frac))

    def test_under_tip_from_the_rendered_depth(self):
        from rammp_feeding.perception import under_tip
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        over_the_bowl(robot, arm, sc)
        tip = arm.tip()
        sc.piece_xy = tuple(tip[:2])                              # the piece right under the tip
        u = under_tip(robot.render_depth(), arm)
        self.assertAlmostEqual(u["top_z"], sc.table_z + sc.piece_height, delta=0.002)
        self.assertAlmostEqual(u["gap_top"], tip[2] - (sc.table_z + sc.piece_height), delta=0.002)
        self.assertAlmostEqual(u["gap_floor"], tip[2] - sc.table_z, delta=0.002)


class Plunge(unittest.TestCase):
    def test_never_under_the_bowls_own_floor(self):
        from rammp_feeding.acquire import plunge_depth
        sc = Scene()
        site(sc)
        tip_z = sc.table_z + 0.20
        u = dict(gap_top=0.175, gap_floor=0.20, height=0.025, top_z=sc.table_z + 0.025, floor_z=sc.table_z)   # the floor through the glass
        down, food = plunge_depth(u, tip_z)
        self.assertAlmostEqual(tip_z - down, sc.table_z + float(cfg.bowl.floor_above_table_m)
                               + float(cfg.utensil.punch_floor_margin_m), places=6)

    def test_no_floor_seen_is_refused(self):
        from rammp_feeding.acquire import plunge_depth
        sc = Scene()
        site(sc)
        with self.assertRaises(MoveError):
            plunge_depth(dict(gap_top=0.15, top_z=sc.table_z + 0.05), sc.table_z + 0.20)

    def _depth(self, gap_top, gap_floor, tip_up=0.13, **keys):
        """plunge_depth on the robot's readings (2026-12-05, 20 mm cubes in a tub), the tip tip_up over the table,
        utensil.punch_floor_margin_m 0.004 and the given keys."""
        from rammp_feeding import config
        from rammp_feeding.acquire import plunge_depth
        sc = Scene()
        site(sc)
        tip_z = sc.table_z + tip_up
        u = dict(gap_top=gap_top, gap_floor=gap_floor, height=gap_floor - gap_top, top_z=tip_z - gap_top,
                 floor_z=tip_z - gap_floor)
        keys = {"utensil.punch_floor_margin_m": 0.004, **keys}
        old = {k: cfg.get(k, None) for k in keys}
        for k, v in keys.items():
            config._set(cfg, k, v)
        try:
            down, food = plunge_depth(u, tip_z)
        finally:
            for k, v in old.items():
                config._set(cfg, k, v)
        return sc, tip_z, down, food

    def test_bite_off_by_default_as_before(self):
        self.assertEqual(float(cfg.acquisition.plunge.bite_m), 0.0)
        _, _, down, food = self._depth(0.082, 0.096)                     # a cube on a pile: 4 mm over the floor read
        self.assertAlmostEqual(down, 0.092, places=9)
        self.assertAlmostEqual(food.height, 0.014, places=9)
        self.assertAlmostEqual(food.floor_m, 0.004, places=9)
        _, _, down, _ = self._depth(0.060, 0.098)                        # a heap: 94 mm, through two cubes, as before
        self.assertAlmostEqual(down, 0.094, places=9)
        with self.assertRaisesRegex(MoveError, "1 mm tall is implausible"):   # a flat layer: refused, as before
            self._depth(0.096, 0.097)
        with self.assertRaisesRegex(MoveError, "1 mm tall is implausible"):
            self._depth(0.096, 0.097, **{"acquisition.plunge.bite_m": 0.0})

    def test_bite_on_a_heap(self):
        """A heap 38 mm 'tall' (the floor read far under two cubes): 14 mm under the top, not 4 mm over that floor."""
        _, _, down, food = self._depth(0.060, 0.098, **{"acquisition.plunge.bite_m": 0.014})
        self.assertAlmostEqual(down, 0.074, places=9)
        self.assertAlmostEqual(food.height, 0.014, places=9)          # the bite over the tips' end
        self.assertAlmostEqual(food.floor_m, 0.0, places=9)

    def test_bite_into_a_flat_layer(self):
        """The floor read beside the cube is its neighbours' tops (1 mm 'tall'): 14 mm under its top, not refused."""
        _, _, down, food = self._depth(0.096, 0.097, **{"acquisition.plunge.bite_m": 0.014})
        self.assertAlmostEqual(down, 0.110, places=9)
        self.assertAlmostEqual(food.height, 0.014, places=9)
        self.assertAlmostEqual(food.floor_m, 0.0, places=9)

    def test_bite_never_under_the_bowls_own_floor(self):
        on = {"acquisition.plunge.bite_m": 0.014}
        sc = Scene()
        lowest = sc.table_z + float(cfg.bowl.floor_above_table_m) + 0.004
        tip_up = 0.13
        gap_top = sc.table_z + tip_up - (lowest + 0.005)                # the top 5 mm over the bound
        _, tip_z, down, food = self._depth(gap_top, gap_top + 0.001, **on)
        self.assertAlmostEqual(tip_z - down, lowest, places=9)
        self.assertAlmostEqual(food.height, 0.005, places=9)
        self.assertAlmostEqual(food.floor_m, 0.0, places=9)
        with self.assertRaisesRegex(MoveError, "under the bowl's own floor bound"):
            self._depth(gap_top + 0.006, gap_top + 0.007, **on)          # the top read under it
        with self.assertRaisesRegex(MoveError, "over the bowl's rim"):   # a layer's top over the rim (+ its error)
            self._depth(0.010, 0.011, **on)
        with self.assertRaises(MoveError):                                # no depth reading: refused as before
            from rammp_feeding.acquire import plunge_depth
            site(sc)
            plunge_depth(dict(gap_top=0.096), sc.table_z + tip_up)

class World(unittest.TestCase):
    def test_world(self):
        sc = Scene()
        site(sc)
        w = scene.world()
        names = [o["name"] for o in w["obstacles"]]
        self.assertEqual(sum(n.startswith("bowl_wall") for n in names), 12)
        table = next(o for o in w["obstacles"] if o["name"] == "table")
        top = table["position"][2] + table["dims"][2] / 2
        self.assertAlmostEqual(top, sc.table_z + float(cfg.scene_camera.error_m) + float(cfg.motion.free_space.min_tip_above_table_m))

    def test_the_scoop_ends_level_over_the_bowls_centre_above_its_rim(self):
        """The scoop's end, computed from the bowl: the piece lift_m over the free-space floor above the bowl's centre
        (so the swing may start there), the utensil level and pointing along the base's +y."""
        from rammp_feeding.acquire import Food, plan_scoop
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        over_the_bowl(robot, arm, sc)
        q = arm.q()
        T, R = arm.tool(q)
        plan = plan_scoop(arm, q, T, R, Food(0.02, 0.005))
        Te, Re = arm.tool(plan["path"][-1])
        piv = Te + Re @ plan["o_piv"]
        np.testing.assert_allclose(piv, [*sc.bowl_xy, scene.tip_floor(*sc.bowl_xy) + float(cfg.acquisition.scoop.lift_m)],
                                   atol=2e-3)
        self.assertGreater(Re[:, 2][1], 0.99)

    def test_out_of_the_bowl_straight_back_to_food_detect_start(self):
        """After a stopped plunge: straight up out of the bowl, then straight across to food_detect_start (OVER
        reversed), no planned path; refused where the utensil is not near vertical."""
        from rammp_feeding.acquire import back_over, rise
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        over_the_bowl(robot, arm, sc)
        T, R = arm.tool()
        robot.raw = np.radians(arm.ik(T - np.array([0, 0, 0.08]), R, arm.q()))      # where a stopped plunge left it
        robot.plan_joints = robot.plan_pose = lambda *a, **k: self.fail("planned")
        rise(arm, "out of the bowl")
        self.assertTrue(back_over(arm))
        self.assertLess(g.max_step(arm.q(), scene.overlook_joints(arm)), float(cfg.motion.near_pose_deg))
        q = arm.q()
        T, R = arm.tool()
        robot.raw = np.radians(arm.ik(T, g.rot("x", 40.0) @ R, q))                     # tipped: not this way
        self.assertFalse(back_over(arm))

    def test_the_scoop_turns_to_the_side_configured(self):
        """acquisition.scoop.turn_deg's sign is the side the tines end toward (+y, or -y: the user to the arm's right),
        here 45 deg each way (the full -90 at this site's bowl is out of the arm's reach: tests/fixture.py's tilt30 site
        scoops it); a late turn (rot_exp 3) keeps the utensil near vertical while the food rises the first half."""
        from unittest import mock
        from rammp_feeding import acquire
        from rammp_feeding.acquire import Food, plan_scoop
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        over_the_bowl(robot, arm, sc)
        q = arm.q()
        T, R = arm.tool(q)
        for turn in (45.0, -45.0):
            with mock.patch.dict(acquire.A["scoop"], {"turn_deg": turn, "rot_exp": 3.0}):     # (the section it keeps)
                plan = plan_scoop(arm, q, T, R, Food(0.02, 0.005))
            Re = arm.tool(plan["path"][-1])[1]
            self.assertGreater(np.sign(turn) * Re[:, 2][1], 0.65)
            self.assertAlmostEqual(g.tilt_deg(Re), 45.0, delta=3.0)
            half = plan["path"][len(plan["path"]) // 2]
            self.assertLess(g.tilt_deg(arm.tool(half)[1]), 10.0)

    def test_the_planners_bowl_floor_is_where_the_plunge_stops_above(self):
        """One height for the bowl's floor: the planner's floor box ends at bowl.floor_above_table_m over the table
        (plus the scene's error), the height the plunge never goes under."""
        sc = Scene()
        site(sc)
        box = next(o for o in scene.world()["obstacles"] if o["name"] == "bowl_floor")
        self.assertAlmostEqual(box["position"][2] + box["dims"][2] / 2,
                               sc.table_z + float(cfg.scene_camera.error_m) + float(cfg.bowl.floor_above_table_m))
        self.assertAlmostEqual(float(cfg.bowl.floor_above_table_m), 0.005)

    def test_the_bowl_is_padded_by_the_camera_that_read_it(self):
        """The scene camera's reading pads the bowl and the table by its error_m; once the wrist camera has read them
        (rammp detect), by wrist_bowl_error_m -- the bowl's top, still the scene camera's, keeps that camera's error."""
        sc = Scene()
        site(sc)
        f = state_dir() / "scene_state.json"
        walls = lambda: [o for o in scene.world()["obstacles"] if o["name"].startswith("bowl_wall")]    # noqa: E731
        top = lambda: max(o["position"][2] + o["dims"][2] / 2 for o in walls())                     # noqa: E731
        over = scene.tip_floor(*sc.bowl_xy)
        self.assertAlmostEqual(walls()[0]["dims"][0], 0.006 + 2 * float(cfg.scene_camera.error_m), places=9)
        top0 = top()
        f.write_text(json.dumps(dict(json.loads(f.read_text()), refined_by="the wrist camera")))
        self.assertAlmostEqual(walls()[0]["dims"][0], 0.006 + 2 * float(cfg.perception.wrist_bowl_error_m), places=9)
        self.assertAlmostEqual(top(), top0, places=9)
        self.assertAlmostEqual(scene.tip_floor(*sc.bowl_xy), over, places=9)          # the scoop's end unchanged
        table = next(o for o in scene.world()["obstacles"] if o["name"] == "table")      # its near edge as before:
        near = table["position"][0] - table["dims"][0] / 2                                # the planner's padded table
        self.assertAlmostEqual(near, max(float(cfg.workspace.table_extent_m.x[0]) + float(cfg.scene_camera.error_m),
                                         float(cfg.motion.free_space.table_clear_of_base_m)))
        self.assertGreater(near - 0.02, 0.075 + 0.005)            # clear of its base sphere (r 0.075 + 0.005 buffer)

    def test_the_sites_table_height_over_the_reading(self):
        """workspace.table_height_m, where set, is the table's top for every use (the floor, the planner's table);
        unset, the scene camera's reading."""
        sc = Scene()
        site(sc)
        self.assertAlmostEqual(scene.workspace()["table_z"], sc.table_z)
        was, cfg["workspace"]["table_height_m"] = cfg["workspace"]["table_height_m"], sc.table_z + 0.02
        try:
            self.assertAlmostEqual(scene.workspace()["table_z"], sc.table_z + 0.02)
            table = next(o for o in scene.world()["obstacles"] if o["name"] == "table")
            self.assertAlmostEqual(table["position"][2] + table["dims"][2] / 2, sc.table_z + 0.02 + float(
                cfg.scene_camera.error_m) + float(cfg.motion.free_space.min_tip_above_table_m))
        finally:
            cfg["workspace"]["table_height_m"] = was

    def test_the_planners_table_clear_of_the_arms_base(self):
        """With no scene camera and the wrist camera's small error, a site table edge of 0.08 m still leaves the
        planner's table table_clear_of_base_m from the base (with the bowl read, and before it is: the fork's routine);
        a further edge is kept."""
        from unittest import mock
        sc = Scene()
        site(sc)
        f = state_dir() / "scene_state.json"
        f.write_text(json.dumps(dict(json.loads(f.read_text()), source="site", refined_by="the wrist camera")))
        near = lambda w: next(o["position"][0] - o["dims"][0] / 2 for o in w["obstacles"] if o["name"] == "table")  # noqa: E731

        def unread():                                    # the world before the meal's bowl is read
            kept = f.read_text()
            f.unlink()
            try:
                return scene.world()
            finally:
                f.write_text(kept)
        clear = float(cfg.motion.free_space.table_clear_of_base_m)
        with mock.patch.dict(cfg["perception"]["scene"], {"use": False}):
            with mock.patch.dict(cfg["workspace"]["table_extent_m"], {"x": [0.08, 0.76]}):
                self.assertAlmostEqual(near(scene.world()), clear)
                self.assertAlmostEqual(near(unread()), clear)
            with mock.patch.dict(cfg["workspace"]["table_extent_m"], {"x": [0.30, 0.76]}):
                self.assertAlmostEqual(near(scene.world()), 0.30 + float(cfg.perception.wrist_bowl_error_m))
                self.assertAlmostEqual(near(unread()), 0.30 + float(cfg.workspace.bowl_centre_error_m))
                self.assertFalse([o for o in unread()["obstacles"] if o["name"].startswith("bowl_")])

    def test_each_planned_move_pushes_our_world_and_the_command_restores_the_planners(self):
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        arm.travel(scene.overlook_joints(arm), "to food_detect_start")
        self.assertTrue(robot.world_pushed)
        want = scene.planner_boxes(scene.world()["obstacles"]) if scene.world_via() == "update_scene" else scene.world()["obstacles"]
        self.assertEqual([b["name"] for b in robot.worlds[-1]["obstacles"]], [b["name"] for b in want])
        if scene.world_via() == "file":
            self.assertEqual(robot.worlds[-1]["base_frame"], "arm_mount")
        else:
            self.assertEqual(robot.worlds[-1]["via"], "update_scene")
        scene.restore_world(robot)                      # the planner's own world back: /reset
        self.assertEqual((robot.worlds[-1], robot.world_pushed), ("reset", False))

    def test_the_utensil_is_kept_clear_of_our_boxes(self):
        """A path that brings a utensil sphere into a box, or nearer than the clearance, is refused; one that keeps
        clear passes. The geometry against a brute-force distance, a rotated box included."""
        R = g.rpy_matrix(0.0, 0.0, math.radians(30))
        boxes = (np.array([[0.4, 0.0, 0.1]]), np.array([R]), np.array([[0.05, 0.1, 0.02]]), ["box"])
        rng = np.random.default_rng(1)
        pts = rng.uniform(-0.3, 0.3, (200, 3)) + boxes[0][0]
        got = g.sphere_box_clearance(pts[:, None, :], np.zeros(1), *boxes[:3])[:, 0, 0]
        local = (pts - boxes[0][0]) @ R
        grid = np.stack(np.meshgrid(*[np.linspace(-h, h, 41) for h in boxes[2][0]], indexing="ij"), -1).reshape(-1, 3)
        brute = np.array([np.min(np.linalg.norm(grid - p, axis=1)) for p in local])
        inside = np.all(np.abs(local) <= boxes[2][0], axis=1)
        np.testing.assert_allclose(got[~inside], brute[~inside], atol=0.006)       # (the grid's spacing)
        self.assertTrue(np.all(got[inside] <= 0))

        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        q = scene.overlook_joints(arm)
        tip = arm.tip(q)
        spheres = scene.utensil_spheres(arm)
        clear = float(cfg.motion.free_space.utensil_clearance_m)
        half = np.array([0.02, 0.02, 0.02])
        start, goal = list(q), list(q)
        start[0] -= 20.0
        goal[0] += 20.0                                  # a swing about the base: the tip passes over q's tip at mid-path

        def probe(gap):                                  # a box under q's tip sphere, gap below it
            return (np.array([tip + np.array([0.0, 0.0, -(spheres[-1][3] + gap + half[2])])]), np.array([np.eye(3)]),
                    np.array([half]), ["probe"])
        for gap, refused in ((-0.01, True), (clear - 0.003, True), (clear + 0.005, False)):
            if refused:
                with self.assertRaisesRegex(MoveError, "within .* of probe"):
                    arm.check_path([start, q, goal], lambda x, y: -np.inf, None, spheres, probe(gap))
            else:
                arm.check_path([start, q, goal], lambda x, y: -np.inf, None, spheres, probe(gap))
        # a path that starts that near (or inside) may leave from there, but never go nearer
        arm.check_path([q, goal], lambda x, y: -np.inf, None, spheres, probe(clear - 0.005))
        with self.assertRaisesRegex(MoveError, "within .* of probe"):     # out and back over it: nearer than either end
            arm.check_path([goal, q, goal], lambda x, y: -np.inf, None, spheres, probe(clear - 0.005))

    def test_a_planned_path_past_our_joint_limits_is_refused(self):
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        q = scene.captured("home")
        past = list(q)
        past[3] = -arm.limits[3] - 1.0                                       # J4 a degree past the model's
        with self.assertRaisesRegex(MoveError, "past its limit"):
            arm.check_path([q, past, q], lambda x, y: -np.inf)

    def test_a_planned_path_that_tilts_too_far_is_refused_before_it_runs(self):
        """One rule for every move: the utensil at most max_tilt_deg (or a move's own cap) off vertical, or 5 deg past
        the move's own start or end -- a path that tips it further on the way is refused before anything moves."""
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        home = np.array(scene.captured("home"))
        path = [list(home), list(home + [0, 0, 0, 0, 0, 40.0, 0]), list(home)]         # tips the fork on the way
        worst = max(g.tilt_deg(arm.tool(q)[1]) for q in g.densify(path, 0.5))
        self.assertGreater(worst, float(cfg.motion.max_tilt_deg) + 5)
        with self.assertRaisesRegex(MoveError, "tilts the utensil"):
            arm.check_path(path, lambda x, y: -np.inf)
        arm.check_path(path, lambda x, y: -np.inf, tilt_cap=worst + 0.5)
        self.assertEqual(arm.tilt_limit([path[0], path[1]]), g.tilt_deg(arm.tool(path[1])[1]) + 5.0)   # its own end
        self.assertEqual(robot.moves, [])

    def test_the_utensil_checks_our_boxes_the_bowl_exact(self):
        sc = Scene()
        site(sc)
        centres, rots, half, names = scene.utensil_boxes()
        raw = {o["name"]: o for o in scene.world()["obstacles"]}
        self.assertEqual(sorted(names), sorted(n for n in raw if n not in ("pedestal", "table")))
        pad = float(cfg.motion.free_space.utensil_padding_m)
        for k, n in enumerate(names):
            np.testing.assert_allclose(half[k] * 2, np.asarray(raw[n]["dims"]) + (0 if n.startswith("bowl_") else 2 * pad))
            np.testing.assert_allclose(rots[k], g.rpy_matrix(*np.radians(raw[n]["rpy_deg"])))

    def test_the_utensil_spheres_are_the_old_stacks(self):
        """The old planner server's spoon_spheres (flange frame, from the pads at 0.17 m) as cuRobo used them -- on
        bracelet_link, so grown by the robot model's 5 mm collision_sphere_buffer -- in the tool frame."""
        robot = FakeRobot(Scene(), scene.captured("home"))
        arm = Arm(robot)
        tip_f, buf = np.asarray(arm.tip_tool) + [0, 0, 0.12], 0.005
        old = [list(np.array([0, 0, 0.17]) + s * (tip_f - [0, 0, 0.17]) - [0, 0, 0.12]) + [(0.012 if s < 0.8 else 0.02) + buf]
               for s in np.linspace(0, 1, 5)]
        np.testing.assert_allclose(scene.utensil_spheres(arm), old, atol=1e-12)
        np.testing.assert_allclose(scene.utensil_spheres(arm, food=True)[-1],
                                   list(tip_f - [0, 0, 0.01] - [0, 0, 0.12]) + [0.02 + buf], atol=1e-12)

    def test_a_planned_path_never_dips_the_utensil_into_the_bowl(self):
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        q = scene.overlook_joints(arm)
        T, R = arm.tool(q)
        low = arm.ik(T - np.array([0.0, 0.0, 0.17]), R, q)            # the tip down into the bowl's opening
        with self.assertRaisesRegex(MoveError, "under the floor"):
            arm.check_path([q, low, q], scene.tip_floor, None, scene.utensil_spheres(arm), scene.utensil_boxes())

    def test_tip_floor(self):
        sc = Scene()
        site(sc)
        e = float(cfg.scene_camera.error_m)
        self.assertAlmostEqual(scene.tip_floor(*sc.bowl_xy), sc.table_z + 0.06 + float(cfg.motion.free_space.min_tip_above_bowl_m) + e)
        self.assertAlmostEqual(scene.tip_floor(0.5, 0.5), sc.table_z + float(cfg.motion.free_space.min_tip_above_table_m) + e)
        self.assertEqual(scene.tip_floor(-0.5, 0.0), -np.inf)


class Mug(Held):
    """A mug held by its handle, as a drinking module built on this one holds it: upright when the tool's +y is up."""
    name, camera = "the drink", False
    tip_in_tool = np.array([0.07, 0.10, 0.18])
    tilt_axis_in_tool, tilt_ref, max_tilt_deg = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 15.0

    def __init__(self):
        self.floor_z, self.box, self.pushed = -np.inf, None, 0

    def spheres(self, arm, carrying):
        return [[0.0, 0.05, 0.12, 0.04]]

    def boxes(self):
        if self.box is None:
            return super().boxes()
        return np.array([self.box]), np.array([np.eye(3)]), np.array([[0.02, 0.02, 0.02]]), ["probe"]

    def floor(self, x, y):
        return self.floor_z

    def push_world(self, robot):
        self.pushed += 1


class HeldObject(unittest.TestCase):
    """An arm holding something other than the fork: its own tip, tilt and limit, spheres, boxes, floor and world, and
    none of the fork's measurements."""

    def setUp(self):
        self.robot = FakeRobot(Scene(), scene.captured("home"))
        self.mug = Mug()
        self.arm = Arm(self.robot, held=self.mug)

    def upright(self):
        """Joints holding the mug upright near feeding_start (the tool's +y straight up)."""
        home = scene.captured("home")
        T0, _ = self.arm.tool(home)
        for yaw in range(0, 360, 15):
            q = self.arm.ik(T0, g.rot("z", yaw) @ g.rot("x", 90.0), home)
            if q is not None:
                return q
        self.fail("no upright pose near feeding_start")

    def test_none_of_the_forks_measurements_is_needed(self):
        from unittest import mock
        with mock.patch.dict(cfg["utensil"], {"glass_to_tip_m": None}):
            arm = Arm(self.robot, held=Mug())
        np.testing.assert_allclose(arm.tip_tool, Mug.tip_in_tool)
        self.assertIsNone(arm.cam)
        other = Mug()
        other.tip_in_tool = np.array([0.0, 0.0, 0.05])
        arm.hold(other)
        self.assertIs(arm.held, other)
        np.testing.assert_allclose(arm.tip(arm.q()), arm.tool()[0] + arm.tool()[1] @ other.tip_in_tool)

    def test_its_tilt_is_its_own_axis_against_its_reference(self):
        R = self.arm.tool(self.upright())[1]
        self.assertAlmostEqual(self.arm.tilt(R), 0.0, delta=0.05)       # (the IK's own tolerance)
        self.assertAlmostEqual(g.tilt_deg(R), 90.0, delta=0.05)         # (the fork's measure: level)
        for deg in (10.0, 25.0):                                         # turned about the tool's axis
            self.assertAlmostEqual(self.arm.tilt(R @ g.rot("z", deg)), deg, delta=0.05)
        self.assertEqual(Arm(self.robot).tilt(R), g.tilt_deg(R))        # (the fork's, as before)

    def test_its_limit_is_its_own(self):
        q = self.upright()
        self.assertAlmostEqual(self.arm.tilt_limit([q, q]), 15.0)
        self.assertEqual(self.arm.tilt_limit([q, q], cap=40.0), 40.0)
        self.assertAlmostEqual(Arm(self.robot).tilt_limit([q, q]), 95.0, delta=0.05)   # (the fork's: 5 past level)

    def test_a_path_that_tips_it_past_its_limit_is_refused_and_a_move_that_does_is_stopped(self):
        q = self.upright()
        tipped = list(q)
        tipped[6] += 30.0                                                # joint 7: about the tool's axis
        path = [q, tipped, q]
        with self.assertRaisesRegex(MoveError, "tilts the drink"):
            self.arm.check_path(path, lambda x, y: -np.inf)
        worst = max(self.arm.tilt(self.arm.tool(p)[1]) for p in g.densify(path, 0.5))
        self.arm.check_path(path, lambda x, y: -np.inf, tilt_cap=worst + 0.5)
        self.assertEqual(self.robot.moves, [])
        self.robot.raw = np.radians(q)
        with self.assertRaisesRegex(MoveError, "STOPPED: the drink .* off vertical"):
            self.arm.run(path, "tip it", dps=20.0)

    def test_a_planned_move_takes_its_world_spheres_boxes_and_floor(self):
        q = self.upright()
        self.robot.raw = np.radians(q)
        goal = list(q)
        goal[0] += 20.0
        self.arm.travel(goal, "carry", carrying=True)
        self.assertEqual((self.mug.pushed, self.robot.worlds), (1, []))  # its world pushed, never the scene's
        self.assertLess(g.max_step(self.arm.q(), goal), 1.0)
        T, R = self.arm.tool(goal)
        self.mug.floor_z = (T + R @ self.mug.tip_in_tool)[2] + 0.05
        with self.assertRaisesRegex(MoveError, "carry back: .*the drink tip .*under the floor.*not moving"):
            self.arm.travel(q, "carry back")
        self.mug.floor_z = -np.inf
        mid = list(np.asarray(goal) + g.joint_delta(goal, q) / 2)
        Tm, Rm = self.arm.tool(mid)
        self.mug.box = Tm + Rm @ np.array(self.mug.spheres(self.arm, True)[0][:3])
        with self.assertRaisesRegex(MoveError, "carry back: .*the drink within .* of probe.*not moving"):
            self.arm.travel(q, "carry back")
        self.mug.box = None
        self.arm.travel(q, "carry back")
        self.assertLess(g.max_step(self.arm.q(), q), 1.0)

    def test_a_level_path_the_planner_refuses_for_bending_its_hold_is_planned_again(self):
        """The planner verifies its HOLD_LEVEL (a cost to cuRobo) and refuses a path that bent it: planned again, up to
        free_space.replans; any other refusal ends the move."""
        q = self.upright()
        self.robot.raw = np.radians(q)
        goal = list(q)
        goal[0] += 20.0
        plan, calls = self.robot.plan_pose, []

        def refuse(n, why):
            def f(*a, **k):
                calls.append(why)
                if len(calls) <= n:
                    raise RuntimeError("cuRobo found no collision-free path: %s" % why)
                return plan(*a, **k)
            return f
        self.robot.plan_pose = refuse(2, "CONSTRAINT_VIOLATED: the plan does not honour the 'level' hold")
        self.arm.travel(goal, "carry", carrying=True, level=True)
        self.assertEqual(len(calls), 3)
        self.assertLess(np.linalg.norm(self.arm.tool()[0] - self.arm.tool(goal)[0]), 1e-3)
        n = int(cfg.motion.free_space.replans) + 1
        calls.clear()
        self.robot.plan_pose = refuse(n, "CONSTRAINT_VIOLATED: the plan does not honour the 'level' hold")
        with self.assertRaisesRegex(MoveError, "carry back: .*CONSTRAINT_VIOLATED"):
            self.arm.travel(q, "carry back", carrying=True, level=True)
        self.assertEqual(len(calls), n)
        calls.clear()
        self.robot.plan_pose = refuse(1, "IK_FAIL: no goal configuration")
        with self.assertRaisesRegex(MoveError, "carry back: .*IK_FAIL"):
            self.arm.travel(q, "carry back", carrying=True, level=True)
        self.assertEqual(len(calls), 1)


class Refine(unittest.TestCase):
    def test_the_wrist_camera_takes_the_bowl_nearest_the_scene_cameras(self):
        """Two bowls in the wrist camera's view: the one nearer the scene camera's reading is taken, not the better-scored
        one further away; a single bowl however far off is taken; the scene camera's own reading is kept for the log;
        no bowl at all: refused."""
        from unittest import mock
        from rammp_feeding import scene_camera as sc_
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        e = float(cfg.scene_camera.error_m)
        near, far = [sc.bowl_xy[0] + 0.5 * e, sc.bowl_xy[1]], [sc.bowl_xy[0] + 3 * e, sc.bowl_xy[1]]
        m = np.zeros((480, 848), bool)
        robot.detect = lambda role, prompts, t: [Detection("bowl", 0.9, [0, 0, 1, 1], m), Detection("bowl", 0.5, [0, 0, 1, 1], m)]
        fits = iter([dict(bowl_xy=far, rim_radius_m=0.08, table_z=0.0), dict(bowl_xy=near, rim_radius_m=0.07, table_z=0.003)])
        with mock.patch.object(sc_, "bowl_at", lambda *a, **k: next(fits)):
            st = sc_.refine(robot, arm)
        self.assertEqual((st["bowl_xy"], st["table_z"]), (near, 0.003))        # the wrist camera's table
        self.assertEqual(st["scene_bowl_xy"], list(sc.bowl_xy))
        site(sc)
        with mock.patch.object(sc_, "bowl_at", lambda *a, **k: dict(bowl_xy=far, rim_radius_m=0.08, table_z=0.0)):
            self.assertEqual(sc_.refine(robot, arm)["bowl_xy"], far)            # 3 x error_m off: taken
        with mock.patch.object(sc_, "bowl_at", lambda *a, **k: dict(rejected="nothing bowl-sized on the table")):
            with self.assertRaisesRegex(RuntimeError, "sees no bowl"):
                sc_.refine(robot, arm)


class LevelHome(unittest.TestCase):
    """motion.home_max_tilt_deg: the two planned moves between feeding_start and the bowl may tilt the utensil that far
    (a home holding it level); every other move the usual rule."""

    def _caps(self, run):
        from unittest import mock
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        caps = []
        arm.travel = lambda goal, label, **kw: caps.append((label, kw.get("tilt_cap")))
        with mock.patch.dict(cfg["motion"], {"home_max_tilt_deg": 135.0}):
            run(robot, arm)
        return caps

    def test_from_home_to_the_bowl_and_back(self):
        from unittest import mock
        from rammp_feeding import scene_camera
        from rammp_feeding.cli import detect, home
        with mock.patch.object(scene_camera, "refine", lambda robot, arm: None):
            caps = self._caps(lambda robot, arm: (detect(robot, arm), home(robot, arm)))
        self.assertEqual(caps, [("to look at the bowl", 135.0), ("to food_detect_start", None), ("to feeding_start", 135.0)])

    def test_not_from_elsewhere(self):
        from unittest import mock
        from rammp_feeding import scene_camera
        from rammp_feeding.cli import detect

        def run(robot, arm):
            robot.raw = np.radians(scene.overlook_joints(arm))            # not at home: the usual rule
            detect(robot, arm)
        with mock.patch.object(scene_camera, "refine", lambda robot, arm: None):
            caps = self._caps(run)
        self.assertEqual([c for _, c in caps], [None, None])

    def test_unset_it_is_the_usual_rule(self):
        from unittest import mock
        from rammp_feeding.cli import home_tilt_cap
        self.assertIsNone(home_tilt_cap(scene.captured("home")))
        with mock.patch.dict(cfg["motion"], {"home_max_tilt_deg": 135.0}):
            self.assertEqual(home_tilt_cap(scene.captured("home")), 135.0)
            self.assertIsNone(home_tilt_cap(scene.captured("overlook")))


class NoSceneCamera(unittest.TestCase):
    """perception.scene.use false: the first look's bowl is the site's own (where it is laid, its profile's size, the
    site's table), trusted to workspace.bowl_centre_error_m until the wrist camera measures it."""

    def _site(self, **over):
        from unittest import mock
        vals = {"rim_radius_m": 0.045, "height_m": 0.08}
        vals.update({k: v for k, v in over.items() if k in vals})
        return [mock.patch.dict(cfg["perception"]["scene"], {"use": False}), mock.patch.dict(cfg["bowl"], vals),
                mock.patch.dict(cfg["workspace"], {"table_height_m": over.get("table_height_m", 0.02)})]

    def test_the_first_look_is_the_bowl_where_it_is_laid(self):
        from contextlib import ExitStack
        from rammp_feeding import scene_camera as sc_
        robot = FakeRobot(Scene(), scene.captured("home"))
        with ExitStack() as st:
            for p in self._site():
                st.enter_context(p)
            got = sc_.locate(robot, None)
            ws = scene.workspace()
        self.assertEqual(got["bowl_xy"], [float(v) for v in cfg.workspace.bowl_centre_m])
        self.assertAlmostEqual(got["bowl_top_z"], 0.02 + 0.08)
        self.assertAlmostEqual(got["rim_radius_m"], 0.045)
        self.assertEqual(got["source"], "site")
        self.assertAlmostEqual(ws["scene_error_m"], float(cfg.workspace.bowl_centre_error_m))
        self.assertAlmostEqual(ws["error_m"], float(cfg.workspace.bowl_centre_error_m))
        self.assertAlmostEqual(ws["table_z"], 0.02)

    def test_without_its_size_and_table_nothing_moves(self):
        """The bowl's size and the table's height are then required: unmeasured() names them and the first look is
        refused."""
        from contextlib import ExitStack
        from rammp_feeding import scene_camera as sc_
        from rammp_feeding.config import unmeasured
        with ExitStack() as st:
            for p in self._site(height_m=None, table_height_m=None):
                st.enter_context(p)
            self.assertEqual(set(unmeasured()) & {"bowl.height_m", "workspace.table_height_m", "bowl.rim_radius_m"},
                             {"bowl.height_m", "workspace.table_height_m"})
            with self.assertRaisesRegex(RuntimeError, "workspace.table_height_m, bowl.height_m"):
                sc_.locate(FakeRobot(Scene(), scene.captured("home")), None)
        self.assertNotIn("bowl.height_m", unmeasured())                     # (with a scene camera: not required)

    def test_the_wrist_camera_refines_it_and_the_top_stays_the_sites(self):
        """From over it, the wrist camera's bowl replaces its centre, radius and table; the top stays the ruler's; the
        errors, the place's and the top's, are the wrist camera's from then on."""
        from contextlib import ExitStack
        from rammp_feeding import scene_camera as sc_
        sc = Scene()
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        with ExitStack() as st:
            for p in self._site(table_height_m=sc.table_z):
                st.enter_context(p)
            sc_.locate(robot, None)
            robot.raw = np.radians(scene.overlook_joints(arm))
            got = sc_.refine(robot, arm)
            ws = scene.workspace()
        self.assertLess(np.linalg.norm(np.subtract(got["bowl_xy"], sc.bowl_xy)), 0.005)
        self.assertAlmostEqual(got["bowl_top_z"], sc.table_z + 0.08)
        self.assertAlmostEqual(ws["error_m"], float(cfg.perception.wrist_bowl_error_m))
        self.assertAlmostEqual(ws["scene_error_m"], float(cfg.perception.wrist_bowl_error_m))   # the ruler's top, placed


class ForkPick(unittest.TestCase):
    """The fork on its stand (rammp_feeding/fork.py): the level test site's stand beside the bowl, the block on the
    fork's handle with its rectangular opening (the lab's size), turned 4 deg from fork_look's fingers."""

    def setUp(self):
        from rammp_feeding import fork
        self.sc = Scene()
        site(self.sc)
        self.robot = FakeRobot(self.sc, scene.captured("home"))
        self.arm = Arm(self.robot)
        fork.save_state(dict(holding=False))
        self.P = cfg.utensil.pick
        self.in_hole = np.asarray(self.sc.hole_at) - [0.0, 0.0, float(self.P.insert_m)]
        self.g = fork.Gripper(self.robot.gripper, self.robot.gripper_position)

    def tearDown(self):
        from rammp_feeding import fork
        fork.save_state(dict(holding=False))

    def _at_look(self):
        from rammp_feeding import fork
        self.robot.raw = np.radians(scene.captured("fork_look"))
        self.arm.hold(fork.AtStand())

    def test_the_opening_is_found_where_it_is(self):
        """Its centre and the rim's height (the block's top, not the opening's floor), its long side and its size."""
        from rammp_feeding import fork
        self._at_look()
        h = fork.find(self.robot, self.arm)
        self.assertLess(np.linalg.norm(h.centre - np.asarray(self.sc.hole_at)), 0.003)
        a = math.radians(self.sc.hole_yaw_deg)
        self.assertGreater(abs(float(h.long_axis @ [math.cos(a), math.sin(a), 0.0])), math.cos(math.radians(2.0)))
        np.testing.assert_allclose(h.size_m, self.sc.hole_size, atol=0.003)
        self.sc.hole_size = (0.012, 0.030)                       # too narrow for the closed fingers
        with self.assertRaisesRegex(MoveError, "not within"):
            fork.find(self.robot, self.arm)
        self.sc.hole_at = None
        with self.assertRaisesRegex(MoveError, "no opening"):
            fork.find(self.robot, self.arm)

    def test_the_fingers_open_along_the_openings_long_side(self):
        """The tool axis they open along (x) laid along its long side, pointing straight down; of the two ways round
        (the gripper the same turned 180 deg), the one whose way in keeps the joints furthest from their limits;
        refused past max_turn_deg from fork_look's either way round."""
        from rammp_feeding import fork
        self._at_look()
        R_look = self.arm.tool()[1]
        h = fork.find(self.robot, self.arm)
        R = fork.insertion(self.arm, R_look, h)[0]
        a = math.radians(self.sc.hole_yaw_deg)
        np.testing.assert_allclose(R[:, 2], [0.0, 0.0, -1.0], atol=1e-9)
        self.assertGreater(abs(float(R[:, 0] @ [math.cos(a), math.sin(a), 0.0])), math.cos(math.radians(2.0)))
        self.assertAlmostEqual(np.linalg.det(R), 1.0)

        def margin(Rr):                                          # (over the opening seeded half round both ways too)
            q0, m = self.arm.q(), math.inf
            qs = [self.arm.ik(fork.tool_at(h, Rr, float(self.P.above_m)), Rr, list(np.asarray(q0) + np.array([0] * 6 + [t])))
                  for t in (0.0, 180.0, -180.0)]
            q = max((v for v in qs if v is not None), key=self.arm.margin, default=None)
            for dz in (float(self.P.above_m), -float(self.P.insert_m), float(self.P.lift_m) - float(self.P.insert_m)):
                q = None if q is None else self.arm.ik(fork.tool_at(h, Rr, dz), Rr, q)
                if q is None:
                    return -math.inf
                m = min(m, self.arm.margin(q))
            return m
        other = R @ np.diag([-1.0, -1.0, 1.0])                   # (turned 180 deg about its axis)
        self.assertGreaterEqual(margin(R) + 1e-6, margin(other))   # (a tie either way)
        h.long_axis = -h.long_axis                               # (the same opening, its axis the other way)
        np.testing.assert_allclose(fork.insertion(self.arm, R_look, h)[0], R, atol=1e-9)
        b = a + math.radians(float(self.P.max_turn_deg) + 5.0)
        h.long_axis = np.array([math.cos(b), math.sin(b), 0.0])
        with self.assertRaisesRegex(MoveError, "fork_look's fingers"):
            fork.insertion(self.arm, R_look, h)

    def test_the_pick_goes_in_closed_and_opens_only_in_the_opening(self):
        """The fingers closed before the arm moves, opened only once they are insert_m into the opening under its
        centre; the fork held after (its state saved, the arm's checks the fork's), the arm home."""
        from rammp_feeding import fork
        out = fork.pick_up(self.robot, self.arm, self.g)
        (closed, at_close), (opened, at_open), (held, _) = self.robot.grips     # (held: opened again, firm)
        self.assertEqual(held, float(self.P.gripper_open))
        self.assertEqual((closed, opened), (float(self.P.gripper_closed), float(self.P.gripper_open)))
        soft, firm = (float(self.P.gripper_speed), float(self.P.gripper_force)), (float(self.P.gripper_speed), float(self.P.hold_force))
        self.assertEqual(list(self.robot.grip_settings), [soft, soft, firm])   # (soft in the stand, firm once out)
        T, R = self.arm.tool(scene.captured("home"))
        self.assertLess(np.linalg.norm(at_close - (T + R @ fork.fingertips_in_tool())), 1e-6)       # before moving
        self.assertLess(np.linalg.norm(at_open - self.in_hole), 0.004)
        s = fork.state()
        self.assertTrue(s["holding"] and not s["in_holder"] and len(s["lifted_joints"]) == 7)
        self.assertLess(np.linalg.norm(np.subtract(s["hole"]["centre"], self.sc.hole_at)), 0.003)
        self.assertTrue(fork.holding())
        self.assertTrue(self.arm.held.fork)                         # (the fork's own tip and tilt rule)
        self.assertLess(g.max_step(self.arm.q(), scene.captured("home")), 0.1)
        self.assertEqual(out["holding"], True)
        with self.assertRaisesRegex(MoveError, "already holds"):
            fork.pick_up(self.robot, self.arm, self.g)
        self.robot.raw = np.radians(scene.captured("fork_look"))   # the seat kept against the strip: placed from the
        self.arm.hold(fork._fork(self.arm, self.sc.hole_at))        # strip as found again, the stand unmoved
        h, R, _ = fork.seat_now(s["seat"], *fork.strip(self.robot, self.arm, like=s["seat"]["a"]))
        self.assertLess(np.linalg.norm(h.centre - np.asarray(self.sc.hole_at)), 0.003)

    def test_the_put_back_finds_the_stand_where_it_is_now(self):
        """The stand moved 2 cm and turned 8 deg after the pick: from fork_look the strip found, the seat placed from
        it, in through the open side, down onto it, the fingers closed there (it lets go), straight up out of the
        opening, home; the place forgotten (the next pick finds it anew). Moved past max_stand_move_m: refused, the fork
        still held, the arm not past fork_look."""
        from rammp_feeding import fork
        fork.pick_up(self.robot, self.arm, self.g)
        self.sc.move_stand(0.015, -0.013, 8.0)
        in_hole = np.asarray(self.sc.hole_at) - [0.0, 0.0, float(self.P.insert_m)]
        self.robot.grips.clear()
        fork.put_down(self.robot, self.arm, self.g)
        (soft, _), (closed, at) = self.robot.grips                     # (soft again before the stand, then let go)
        self.assertEqual((soft, closed), (float(self.P.gripper_open), float(self.P.gripper_closed)))
        self.assertLess(np.linalg.norm(at - in_hole), 0.004)
        self.assertEqual(fork.state().get("holding"), False)
        self.assertNotIn("hole", fork.state())
        self.assertFalse(fork.holding())
        self.assertLess(g.max_step(self.arm.q(), scene.captured("home")), 0.1)
        with self.assertRaisesRegex(MoveError, "not in the gripper"):
            fork.put_down(self.robot, self.arm, self.g)
        fork.pick_up(self.robot, self.arm, self.g)
        self.sc.move_stand(float(self.P.max_stand_move_m) + 0.01, 0.0, 0.0)
        self.robot.grips.clear()
        with self.assertRaisesRegex(MoveError, "the stand moved .* put the fork back by hand"):
            fork.put_down(self.robot, self.arm, self.g)
        self.assertEqual(self.robot.grips, [])
        self.assertTrue(fork.holding())
        self.assertLess(g.max_step(self.arm.q(), scene.captured("fork_look")), 0.5)
        self.sc.move_stand(-float(self.P.max_stand_move_m) + 0.02, 0.0, 0.0)     # (3 cm from the pick's: in reach)
        in_hole = np.asarray(self.sc.hole_at) - [0.0, 0.0, float(self.P.insert_m)]
        out = fork.put_down(self.robot, self.arm, self.g, stop_after="back")    # over the seat, then on down from there
        self.assertLess(np.linalg.norm(np.subtract(out["opening_m"], self.sc.hole_at)), 0.004)
        n = len(self.robot.moves)
        fork.put_down(self.robot, self.arm, self.g)
        self.assertEqual(self.robot.moves[n:n + 1], ["position"])                # (straight down: no way round first)
        self.assertLess(np.linalg.norm(self.robot.grips[-1][1] - in_hole), 0.004)

    def test_a_fork_moved_in_the_fingers_is_not_put_back(self):
        """The fork hung 10 px elsewhere in the wrist image at the put-back than at the pick (it slipped in the
        fingers): refused at fork_look, before the stand, the fork still held; not moved: put back."""
        from rammp_feeding import fork
        fork.pick_up(self.robot, self.arm, self.g)
        self.robot.fork_slip_px = (10, 0)
        self.robot.grips.clear()
        with self.assertRaisesRegex(MoveError, "moved .* in the fingers since the pick"):
            fork.put_down(self.robot, self.arm, self.g)
        self.assertEqual(self.robot.grips, [])
        self.assertTrue(fork.holding())
        self.assertLess(g.max_step(self.arm.q(), scene.captured("fork_look")), 0.5)
        self.robot.fork_slip_px = (0, 0)
        fork.put_down(self.robot, self.arm, self.g)
        self.assertFalse(fork.holding())

    def test_the_strip_is_read_several_times(self):
        """Its readings' median: one stray reading in three (its mask 20 px off) moves nothing; readings that keep
        spreading past stand_spread_m are looked at again, then refused (the fork back by hand)."""
        from rammp_feeding import fork
        self._at_look()
        E0, a0 = fork.strip(self.robot, self.arm)
        real, calls = self.robot.detect, []

        def stray(role, prompts, t):
            calls.append(1)
            return [Detection(d.label, d.score, d.box, np.roll(d.mask, 20 if len(calls) % 3 == 2 else 0, axis=1))
                    for d in real(role, prompts, t)]
        self.robot.detect = stray
        E1, a1 = fork.strip(self.robot, self.arm)
        self.assertLess(np.linalg.norm(E1 - E0), 0.001)
        self.assertGreater(float(a1 @ a0), math.cos(math.radians(1.0)))

        def spread(role, prompts, t):
            calls.append(1)
            return [Detection(d.label, d.score, d.box, np.roll(d.mask, 15 * (len(calls) % 3), axis=1))
                    for d in real(role, prompts, t)]
        self.robot.detect = spread
        with self.assertRaisesRegex(MoveError, "readings spread .* by hand"):
            fork.strip(self.robot, self.arm)

    def test_the_stands_own_seat_is_taken_when_set(self):
        """utensil.pick.seat_in_strip_m set (the stand is rigid): the seat placed by it, not by the pick's reading."""
        from unittest import mock
        from rammp_feeding import fork
        h = fork.Hole(np.array([0.42, 0.02, 0.20]), np.array([1.0, 0.0, 0.0]), (0.024, 0.058))
        R = np.stack([h.long_axis, np.cross(fork.DOWN, h.long_axis), fork.DOWN], 1)
        E, a = np.array([0.40, 0.08, 0.14]), np.array([0.0, -1.0, 0.0])
        rec = fork.seat_record(h, R, E, a)
        own = [rec["along"] + 0.004, rec["across"] - 0.002, rec["up"]]
        with mock.patch.dict(cfg["utensil"]["pick"], {"seat_in_strip_m": own}):
            h2, _, _ = fork.seat_now(rec, E, a)
        np.testing.assert_allclose(h2.centre, h.centre + 0.004 * a - 0.002 * fork._turn(a, 90.0), atol=1e-9)

    def test_the_seat_moves_with_the_strip(self):
        """seat_record / seat_now: the opening kept in the strip's frame comes back exactly where a moved and turned
        strip puts it, its long side and the fingers turned with it, the open side too."""
        from rammp_feeding import fork
        h = fork.Hole(np.array([0.42, 0.02, 0.20]), np.array([math.cos(1.1), math.sin(1.1), 0.0]), (0.024, 0.058))
        R = np.stack([h.long_axis, np.cross(fork.DOWN, h.long_axis), fork.DOWN], 1)
        E, a = np.array([0.40, 0.08, 0.14]), np.array([math.cos(2.3), math.sin(2.3), 0.0])
        rec = fork.seat_record(h, R, E, a)
        c, s_, t = math.cos(math.radians(12)), math.sin(math.radians(12)), np.array([0.03, -0.02, 0.0])
        Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        h2, R2, out = fork.seat_now(rec, Rz @ (E - h.centre) + h.centre + t, Rz @ a)
        np.testing.assert_allclose(h2.centre, h.centre + t, atol=1e-9)
        np.testing.assert_allclose(h2.long_axis, Rz @ h.long_axis, atol=1e-9)
        np.testing.assert_allclose(R2, Rz @ R, atol=1e-9)
        np.testing.assert_allclose(out, Rz @ fork.open_side(h), atol=1e-9)

    def test_a_stop_in_the_opening_comes_straight_back_out(self):
        """in_holder: empty, straight up to above_m over the rim; holding the fork, on up to where the lift ends."""
        from rammp_feeding import fork
        self._at_look()
        h = fork.find(self.robot, self.arm)
        R = fork.insertion(self.arm, self.arm.tool()[1], h)[0]
        for held, dz in ((False, float(self.P.above_m)), (True, float(self.P.lift_m) - float(self.P.insert_m))):
            q = self.arm.ik(fork.tool_at(h, R, -float(self.P.insert_m)), R, scene.captured("fork_look"))
            self.robot.raw = np.radians(q)
            fork.save_state(dict(holding=held, in_holder=True, hole=h.to_json(), R=R.tolist()))
            fork.recover(self.robot, self.arm)
            self.assertLess(np.linalg.norm(self.arm.tool()[0] - fork.tool_at(h, R, dz)), 0.002)
            self.assertFalse(fork.state()["in_holder"])
            self.assertEqual(self.arm.held.fork, held)
        n = len(self.robot.moves)
        fork.recover(self.robot, self.arm)                          # (out already: nothing)
        self.assertEqual(len(self.robot.moves), n)

    def test_by_hand_and_what_the_routine_needs(self):
        """rammp gripper open|close: held / not, where it stood unknown (put-fork refuses it). Without a stand, the
        table or the finger ends' ruler, the routine refuses and names them."""
        from unittest import mock
        from rammp_feeding import fork
        grips = []
        hand = fork.Gripper(lambda p, speed, force: grips.append(p), lambda: None)
        fork.by_hand(hand, True)
        self.assertEqual(grips, [float(self.P.gripper_open)])
        self.assertTrue(fork.holding())
        with self.assertRaisesRegex(MoveError, "not known"):
            fork.put_down(self.robot, self.arm, hand)
        fork.by_hand(hand, False)
        self.assertFalse(fork.holding())
        with mock.patch.dict(cfg["workspace"], {"table_height_m": None}), \
                mock.patch.dict(cfg["utensil"]["pick"], {"glass_to_fingertips_m": None, "use": False}):
            with self.assertRaisesRegex(RuntimeError, "not measured: utensil.pick.use .*, workspace.table_height_m, "
                                                      "utensil.pick.glass_to_fingertips_m"):
                fork.pick_up(self.robot, self.arm, hand)

    def test_the_finger_ends_from_the_glass_ruler(self):
        """glass_to_fingertips_m along the wrist camera's axis from its glass (its glass_to_optical_m added), on the
        tool's axis: the level site's D405 0.125 m behind the tool point, 0.162 + 0.003 out -> 0.040 m past it."""
        from rammp_feeding import fork
        np.testing.assert_allclose(fork.fingertips_in_tool(), [0.0, 0.0, 0.040], atol=1e-9)

    def test_fingers_creeping_open_are_not_a_hold(self):
        """The twin's cup pick: the gripper loop ended at 0.64 while the fingers crept open (stick-slip). The hold is
        judged where they come to rest: still moving after hold_settle.timeout_s, or at rest past open: refused."""
        from rammp_feeding import fork
        t0 = [None]
        move = self.g.move

        def opened(position, speed, force):                 # (the creep from the fingers' opening command)
            t0[0] = time.time() if position == float(self.P.gripper_open) else None
            return move(position, speed, force)

        def creeping():
            return 1.0 if t0[0] is None else max(0.0, 0.64 - 0.05 * (time.time() - t0[0]))   # open in ~13 s
        self.g.move, self.g.position = opened, creeping
        from unittest import mock
        with mock.patch.dict(cfg["utensil"]["pick"]["hold_settle"], {"timeout_s": 1.0}):
            with self.assertRaisesRegex(MoveError, "the fingers still moving 1.0 s after they first stopped"):
                fork.pick_up(self.robot, self.arm, self.g)
        self.assertEqual([p for p, _ in self.robot.grips][-1], float(self.P.gripper_closed))
        self.assertFalse(fork.state()["holding"])

    def test_settled_fingers(self):
        from rammp_feeding.fork import settled_fingers
        self.assertEqual(settled_fingers(lambda: 0.64, 0.2, 0.01, 1.0), (0.64, True))
        self.assertEqual(settled_fingers(lambda: None, 0.2, 0.01, 1.0), (None, True))
        t0 = time.time()
        at, still = settled_fingers(lambda: max(0.3, 0.64 - 0.5 * (time.time() - t0)), 0.2, 0.01, 2.0)
        self.assertTrue(still)
        self.assertAlmostEqual(at, 0.3, places=6)                 # (crept, then came to rest: its rest judged)

    def test_the_fingers_must_be_held_by_the_opening(self):
        """Opened fully in it (nothing held them): refused, closed again, the arm where it is (the next pick comes
        back up first); no position served: not checked. Closing to let go and still held open: refused."""
        from rammp_feeding import fork
        real = self.robot.gripper_position
        self.g.position = lambda: None if real() is None else (0.0 if real() < 0.5 else real())
        with self.assertRaisesRegex(MoveError, "opened fully"):
            fork.pick_up(self.robot, self.arm, self.g)
        self.assertEqual([p for p, _ in self.robot.grips][-2:], [float(self.P.gripper_open),
                                                                 float(self.P.gripper_closed)])
        s = fork.state()
        self.assertTrue(s["in_holder"] and not s["holding"])
        self.robot.fingers = None                                   # the arm node serves no position
        fork.pick_up(self.robot, self.arm, fork.Gripper(self.robot.gripper, self.robot.gripper_position))
        self.assertTrue(fork.holding())
        fork.put_down(self.robot, self.arm, fork.Gripper(self.robot.gripper, self.robot.gripper_position))
        self.robot.fingers = 0.0
        fork.pick_up(self.robot, self.arm, fork.Gripper(self.robot.gripper, self.robot.gripper_position))
        with self.assertRaisesRegex(MoveError, "did not close"):     # (held at 0.32 by the walls, still there)
            fork.put_down(self.robot, self.arm, fork.Gripper(self.robot.gripper, lambda: 0.3))
        self.assertTrue(fork.state()["holding"] and fork.state()["in_holder"])
        fork.put_down(self.robot, self.arm, fork.Gripper(self.robot.gripper, lambda: 0.8), start_at="release")
        self.assertFalse(fork.holding())                            # (stopped short of closed, but let go: moved)

    def test_the_put_back_waits_for_the_fingers_to_close_before_rising(self):
        """Released, the fingers must be closed and still before the arm rises (closing yet, the tips' ridge lifts the
        block): still closing after hold_settle.timeout_s, refused there, the arm not risen."""
        from unittest import mock
        from rammp_feeding import fork
        fork.pick_up(self.robot, self.arm, self.g)
        t0 = [None]

        def closing():
            t0[0] = t0[0] or time.time()
            return min(1.0, 0.70 + 0.05 * (time.time() - t0[0]))
        n = len(self.robot.goals)
        with mock.patch.dict(cfg["utensil"]["pick"]["hold_settle"], {"timeout_s": 1.0}):
            with self.assertRaisesRegex(MoveError, "the fingers still closing 1.0 s after the gripper stopped"):
                fork.put_down(self.robot, self.arm, fork.Gripper(self.robot.gripper, closing), start_at="release")
        self.assertEqual(len(self.robot.goals), n)                  # (nothing moved: not risen)
        self.assertTrue(fork.state()["holding"])

    def test_a_fork_lost_from_the_fingers_is_never_taken_to_the_face(self):
        """utensil.pick.held_check: the fingers' position against where the firm hold put them after the pick. Off (the
        default): not checked. On: held, the bite goes on; the block slid off the open fingers (they spring open),
        refused before the swing with nothing moved, or before the approach once retracted -- the approach never run."""
        from unittest import mock
        from fake_robot import FakeFace
        from rammp_feeding import deliver as dv, fork
        fork.pick_up(self.robot, self.arm, self.g)
        s = fork.state()
        self.assertAlmostEqual(s["held_meal_at"], s["held_at"], places=6)    # (the firm hold: the block still on them)
        arm = Arm(self.robot)
        self.robot.raw = np.radians(scene.overlook_joints(arm))            # (where a bite's acquire leaves it)
        fork.check_held(lambda: 0.0, "before the swing")                     # (off: nothing checked)
        HC = cfg["utensil"]["pick"]["held_check"]
        with mock.patch.dict(HC, {"use": True}):
            fork.check_held(self.robot.gripper_position, "before the swing")   # (held: no error)
            fork.check_held(lambda: None, "before the swing")                  # (no position served: not checked)
            with self.assertRaisesRegex(fork.ForkLost, "at most 0.05 off"):
                fork.check_held(lambda: s["held_meal_at"] + 0.08, "before the swing")
            self.robot.drop_fork()
            n = len(self.robot.goals)
            with self.assertRaisesRegex(fork.ForkLost, "before the swing: the fingers are at 0.00.*open: nothing"):
                dv.deliver(self.robot, arm, FakeFace(self.robot), None)
            self.assertEqual(len(self.robot.goals), n)                       # (nothing moved)
            self.assertTrue(fork.state()["holding"] and fork.state()["lost"]["where"] == "before the swing")
            reads = iter([0.32, 0.0])                                         # (held at the swing, gone by the approach)
            with mock.patch.object(dv, "approach") as approach, mock.patch.object(dv, "retract") as retract:
                with self.assertRaisesRegex(fork.ForkLost, "before the approach"):
                    dv.deliver(self.robot, arm, FakeFace(self.robot), None, fingers=lambda: next(reads))
            approach.assert_not_called()
            retract.assert_called_once()
        with mock.patch.dict(HC, {"use": True}), mock.patch.dict(cfg["utensil"]["pick"], {"use": False}):
            fork.check_held(lambda: 0.0, "before the swing")                 # (the fork put in by hand: not checked)

    def test_the_fork_checked_before_the_plunge_and_after_the_bite(self):
        """utensil.pick.held_check.use: also before the plunge (nothing has moved toward the food: refused there) and
        after the bite (retracted first, then refused); off, neither checked."""
        from unittest import mock
        from fake_robot import FakeFace
        from rammp_feeding import acquire as aq, deliver as dv, fork
        fork.pick_up(self.robot, self.arm, self.g)
        arm = Arm(self.robot)
        self.robot.raw = np.radians(scene.overlook_joints(arm))
        self.robot.drop_fork()
        HC = cfg["utensil"]["pick"]["held_check"]
        with mock.patch.object(aq, "over", side_effect=AssertionError("moved")):
            with self.assertRaises(AssertionError):                    # (off: on to OVER, unchecked)
                aq.acquire(self.robot, arm, {}, None)
            with mock.patch.dict(HC, {"use": True}):
                n = len(self.robot.goals)
                with self.assertRaisesRegex(fork.ForkLost, "before the plunge: .*nothing moved toward the food"):
                    aq.acquire(self.robot, arm, {}, None)
                with self.assertRaisesRegex(fork.ForkLost, "before the plunge"):
                    aq.acquire(self.robot, arm, {}, None, start_at="plunge")
                self.assertEqual(len(self.robot.goals), n)
        with mock.patch.object(dv, "take_bite", return_value=0), mock.patch.object(dv, "retract") as retract:
            self.assertEqual(dv.deliver(self.robot, arm, FakeFace(self.robot), None, start_at="bite"), 0)   # (off)
            retract.reset_mock()
            with mock.patch.dict(HC, {"use": True}):
                with self.assertRaisesRegex(fork.ForkLost, "after the bite: .*retracted, then stopped"):
                    dv.deliver(self.robot, arm, FakeFace(self.robot), None, start_at="bite")
                retract.assert_called_once()
                self.assertEqual(dv.deliver(self.robot, arm, FakeFace(self.robot), None, start_at="bite",
                                            fingers=lambda: fork.state()["held_meal_at"]), 0)   # (still held: on)

    def test_the_put_back_refuses_empty_fingers_before_it_moves(self):
        """utensil.pick.held_check.put_down (on by default): the fingers read as not holding (open past lock_margin,
        or more than tol from the hold): refused before anything moves, saying how to go on; held: put back. A fork
        hung on the fingers by hand (rammp gripper open: no hold position kept) judged by the open rule alone.
        put_down false: not checked, as before."""
        from unittest import mock
        from rammp_feeding import fork
        fork.pick_up(self.robot, self.arm, self.g)
        self.robot.drop_fork()
        n = len(self.robot.goals)
        self.robot.grips.clear()
        with self.assertRaisesRegex(fork.ForkLost, "before the put-back: the fingers are at 0.00.*not put back, "
                                                   "nothing moved.*rammp gripper open"):
            fork.put_down(self.robot, self.arm, self.g)
        self.assertEqual((len(self.robot.goals), self.robot.grips), (n, []))
        self.assertTrue(fork.holding())
        with self.assertRaisesRegex(fork.ForkLost, "at most 0.05 off"):             # (crept 0.08 from the hold)
            fork.put_down(self.robot, self.arm, fork.Gripper(self.robot.gripper,
                                                             lambda: fork.state()["held_meal_at"] + 0.08))
        fork.save_state(dict(holding=True))                                 # (rammp gripper open, the fork by hand)
        with self.assertRaisesRegex(fork.ForkLost, "open: nothing holds them"):
            fork.put_down(self.robot, self.arm, self.g)
        with mock.patch.dict(cfg["utensil"]["pick"]["held_check"], {"put_down": False}), \
                mock.patch.object(fork, "recover", side_effect=RuntimeError("went on")):
            with self.assertRaisesRegex(RuntimeError, "went on"):
                fork.put_down(self.robot, self.arm, self.g)

    def test_a_rise_clear_of_the_holder_before_planning_home(self):
        """utensil.pick.home_rise_m: held and clear of the holder, straight up that much more before the first planned
        move, at home_rise_mps (null: lift_mps); 0 (the default): none, as before. The put-back still comes back down
        from where the lift ended."""
        from unittest import mock
        from rammp_feeding import fork
        for holder in ("side", "top"):
            with mock.patch.dict(cfg["utensil"]["pick"], {"holder": holder, "open_side": None if holder == "top"
                                                          else cfg.utensil.pick.open_side}):
                with mock.patch.object(fork, "_straight", wraps=fork._straight) as st:
                    fork.pick_up(self.robot, self.arm, self.g)
                self.assertNotIn("rise clear of the holder", [c.args[4] for c in st.call_args_list])
                fork.put_down(self.robot, self.arm, self.g)
                with mock.patch.dict(cfg["utensil"]["pick"], {"home_rise_m": 0.05}), \
                        mock.patch.object(fork, "_straight", wraps=fork._straight) as st:
                    fork.pick_up(self.robot, self.arm, self.g)
                labels = [c.args[4] for c in st.call_args_list]
                self.assertEqual(labels.count("rise clear of the holder"), 1, holder)
                i = labels.index("rise clear of the holder")
                self.assertEqual(labels[i - 1], "lift the fork" if holder == "top" else "out of the holder's open side")
                rise = st.call_args_list[i]
                self.assertAlmostEqual(rise.args[3], float(self.P.lift_mps))
                self.assertLess(g.max_step(self.arm.q(), scene.captured("home")), 0.1)
                self.robot.grips.clear()
                fork.put_down(self.robot, self.arm, self.g)
                self.assertLess(np.linalg.norm(self.robot.grips[-1][1] - self.in_hole), 0.004, holder)

    def test_the_fingers_way_round_toward_the_notch_when_set(self):
        """utensil.pick.grip_notch_side: of insertion's two ways round, the one with that tool axis toward the block's
        notch (as the blue finder sees it); null, or no notch seen: as before; the other way round only where the one
        asked for has no way in; an axis along the fingers' opening refused."""
        from unittest import mock
        from rammp_feeding import fork
        self._at_look()
        R_look = self.arm.tool()[1]
        h = fork.find(self.robot, self.arm)
        before = fork.insertion(self.arm, R_look, h)[0]
        notch = np.array([-h.long_axis[1], h.long_axis[0], 0.0])
        with mock.patch.dict(cfg["utensil"]["pick"], {"grip_notch_side": "+y"}):
            np.testing.assert_allclose(fork.insertion(self.arm, R_look, h)[0], before, atol=1e-9)   # (no notch seen)
            h.notch = notch
            self.assertGreater(float(fork.insertion(self.arm, R_look, h)[0][:, 1] @ notch), 0.9)
            h.notch = -notch
            self.assertGreater(float(fork.insertion(self.arm, R_look, h)[0][:, 1] @ -notch), 0.9)
            with mock.patch.dict(cfg["utensil"]["pick"], {"quick_way_in": True}):
                self.assertGreater(float(fork.insertion(self.arm, R_look, h)[0][:, 1] @ -notch), 0.9)
            real = fork._way_in                                    # (the way asked for has no way in: the other)
            with mock.patch.object(fork, "_way_in", lambda arm, hh, R, over: None if float(R[:, 1] @ -notch) > 0
                                   else real(arm, hh, R, over)):
                self.assertLess(float(fork.insertion(self.arm, R_look, h)[0][:, 1] @ -notch), -0.9)
        with mock.patch.dict(cfg["utensil"]["pick"], {"grip_notch_side": "-y"}):
            self.assertGreater(float(fork.insertion(self.arm, R_look, h)[0][:, 1] @ notch), 0.9)
        with mock.patch.dict(cfg["utensil"]["pick"], {"grip_notch_side": "+x"}):
            with self.assertRaisesRegex(MoveError, "grip_notch_side"):
                fork.insertion(self.arm, R_look, h)
        np.testing.assert_allclose(fork.insertion(self.arm, R_look, h)[0], before, atol=1e-9)        # (null)
        self.assertEqual(fork.Hole.from_json(h.to_json()).notch.tolist(), h.notch.tolist())

    def test_the_empty_holder_from_several_looks(self):
        """utensil.pick.back_look.frames: each look the lip found on its own frame; the centres' median (a stray depth
        reading left out), the long sides averaged once turned the notch's way; refused where fewer than min_found (null:
        more than half) find it. 1 (the default): one look, as before."""
        from types import SimpleNamespace
        from unittest import mock
        from rammp_feeding import blue_rim, fork
        looks = iter([])

        def found(centre, axis, known=False):
            return SimpleNamespace(ok=True, centre=np.array(centre, float), long_axis=np.array(axis, float),
                                   direction_known=known, why="", tried=[], confidence=0.9, rms_mm=0.3, height_m=0.3,
                                   height_from="depth", time_s=0.01, to_json=lambda: {})
        gone = SimpleNamespace(ok=False, why="no blue", tried=[], to_json=lambda: {})
        frame = (None, None, np.eye(3), (np.zeros(3), np.eye(3)), [0.0] * 7)
        BL = cfg["utensil"]["pick"]["back_look"]
        with mock.patch.object(fork, "_blue_frame", lambda *a, **k: frame), \
                mock.patch.object(blue_rim, "find_rim", lambda *a, **k: next(looks)):
            looks = iter([found([0.5, 0.1, 0.3], [1.0, 0.02, 0.0])])
            E, a, known = fork.rim(self.robot, self.arm, like=[-1.0, 0.0, 0.0])
            np.testing.assert_allclose(E, [0.5, 0.1, 0.3])
            self.assertLess(float(a[0]), -0.99)                     # (one look, the notch not seen: like's way round)
            self.assertFalse(known)
            with mock.patch.dict(BL, {"frames": 5}):
                looks = iter([found([0.500, 0.100, 0.300], [1.0, 0.0, 0.0]),
                              found([0.501, 0.100, 0.302], [-1.0, 0.02, 0.0], known=True),
                              gone,
                              found([0.499, 0.101, 0.299], [1.0, -0.02, 0.0]),
                              found([0.530, 0.100, 0.340], [0.0, 1.0, 0.0])])   # (a stray one)
                E, a, known = fork.rim(self.robot, self.arm, like=[1.0, 0.0, 0.0])
                np.testing.assert_allclose(E, [0.5005, 0.1, 0.301], atol=1e-6)
                self.assertTrue(known)
                self.assertLess(float(a[0]), -0.9)                  # (the notch's way round, seen in one look)
                looks = iter([found([0.5, 0.1, 0.3], [1.0, 0.0, 0.0]), gone, gone, gone,
                              found([0.5, 0.1, 0.3], [1.0, 0.0, 0.0])])
                with self.assertRaisesRegex(MoveError, "found in 2 of 5 looks, at least 3"):
                    fork.rim(self.robot, self.arm)
                with mock.patch.dict(BL, {"min_found": 2}):
                    looks = iter([found([0.5, 0.1, 0.3], [1.0, 0.0, 0.0]), gone, gone, gone,
                                  found([0.5, 0.1, 0.3], [1.0, 0.0, 0.0])])
                    fork.rim(self.robot, self.arm)

    def test_each_step_stops_and_the_next_goes_on_from_it(self):
        """--stop-after hover: over the opening, its place kept, not in it; then step by step (--start-at): in, closed;
        hold, opened in it; from lift on: lifted, out, home. A put-back stopped after release: on the seat, let go. A
        pick from its first step comes back up out of the opening first; a stop before the start is refused."""
        from rammp_feeding import fork
        out = fork.pick_up(self.robot, self.arm, self.g, stop_after="hover")
        self.assertEqual(out["stopped_after"], "hover")
        s = fork.state()
        self.assertFalse(s["holding"] or s["in_holder"])
        self.assertLess(np.linalg.norm(np.subtract(s["hole"]["centre"], self.sc.hole_at)), 0.003)
        self.assertAlmostEqual(self.arm.tip()[2] - self.sc.hole_at[2], float(self.P.above_m), delta=0.002)
        fork.pick_up(self.robot, self.arm, self.g, start_at="in", stop_after="in")
        s = fork.state()
        self.assertTrue(s["in_holder"] and not s["holding"])
        self.assertLess(np.linalg.norm(self.arm.tip() - self.in_hole), 0.003)
        fork.pick_up(self.robot, self.arm, self.g, start_at="hold", stop_after="hold")
        s = fork.state()
        self.assertTrue(s["in_holder"] and s["holding"])
        out = fork.pick_up(self.robot, self.arm, self.g, start_at="lift")
        self.assertTrue(out["holding"] and fork.holding() and not fork.state()["in_holder"] and "seat" in fork.state())
        self.assertLess(g.max_step(self.arm.q(), scene.captured("home")), 0.1)
        out = fork.put_down(self.robot, self.arm, self.g, stop_after="release")
        self.assertEqual(out["stopped_after"], "release")
        s = fork.state()
        self.assertTrue(s["in_holder"] and not s["holding"])
        self.assertLess(np.linalg.norm(self.arm.tip() - self.in_hole), 0.004)
        fork.pick_up(self.robot, self.arm, self.g, stop_after="in")      # (up out of it first, then in again)
        self.assertTrue(fork.state()["in_holder"])
        with self.assertRaisesRegex(ValueError, "comes before"):
            fork.pick_up(self.robot, self.arm, self.g, start_at="lift", stop_after="in")

    def test_the_gripper_by_hand_in_the_opening_is_that_step(self):
        """rammp gripper open with the fingers in the opening: the hold, its place kept -- the pick goes on from lift;
        rammp gripper close there after a put-back's lower: the release."""
        from rammp_feeding import fork
        fork.pick_up(self.robot, self.arm, self.g, stop_after="in")
        fork.by_hand(self.g, True)
        s = fork.state()
        self.assertTrue(s["holding"] and s["in_holder"] and "hole" in s)
        self.assertAlmostEqual(s["held_at"], self.robot.fingers)
        fork.pick_up(self.robot, self.arm, self.g, start_at="lift", stop_after="lift")
        fork.put_down(self.robot, self.arm, self.g, stop_after="lower")
        fork.by_hand(self.g, False)
        self.assertTrue(fork.state()["in_holder"] and not fork.holding())
        fork.put_down(self.robot, self.arm, self.g, start_at="up")
        self.assertFalse(fork.state().get("in_holder"))
        self.assertLess(g.max_step(self.arm.q(), scene.captured("home")), 0.1)

    def test_a_top_holder_straight_up_and_straight_back_down(self):
        """utensil.pick.holder top: lifted straight up, no way out sideways and no strip, then home; put back by a
        planned path to where the lift ended, straight down onto the seat, let go, up, home. No open_side needed."""
        from unittest import mock
        from rammp_feeding import fork
        with mock.patch.dict(cfg["utensil"]["pick"], {"holder": "top", "open_side": None}):
            fork.pick_up(self.robot, self.arm, self.g)
            s = fork.state()
            self.assertTrue(s["holding"] and not s["in_holder"] and "seat" not in s)
            T, R = self.arm.tool(s["lifted_joints"])
            lifted = T + R @ fork.fingertips_in_tool()
            np.testing.assert_allclose(lifted[:2], self.in_hole[:2], atol=0.003)       # (straight up from the hold)
            self.assertAlmostEqual(lifted[2] - self.in_hole[2], float(self.P.lift_m), delta=0.003)
            self.assertLess(g.max_step(self.arm.q(), scene.captured("home")), 0.1)
            self.robot.grips.clear()
            fork.put_down(self.robot, self.arm, self.g)
            (soft, at_soft), (closed, at) = self.robot.grips
            self.assertEqual((soft, closed), (float(self.P.gripper_open), float(self.P.gripper_closed)))
            self.assertLess(np.linalg.norm(at_soft - lifted), 0.003)                   # (back where the lift ended)
            self.assertLess(np.linalg.norm(at - self.in_hole), 0.004)
            self.assertFalse(fork.holding())
            self.assertLess(g.max_step(self.arm.q(), scene.captured("home")), 0.1)

    def _ik_counted(self) -> list:
        """Every IK solve the arm makes from here on, counted (the straight lines' steps too)."""
        n, real = [], self.arm.kin.ik
        self.arm.kin.ik = lambda *a, **k: n.append(1) or real(*a, **k)
        self.addCleanup(setattr, self.arm.kin, "ik", real)
        return n

    def test_the_quick_way_in_stops_at_the_first_fit_the_same_way_round(self):
        """utensil.pick.quick_way_in: an arm shape that keeps quick_margin_deg all the way in and up, found in a few
        seeds (the arm's own joints first), the same way round as the full search's -- the planner is sent to the same
        pose over the opening -- in a fraction of its IK solves."""
        from unittest import mock
        from rammp_feeding import fork
        self._at_look()
        R_look, h = self.arm.tool()[1], fork.find(self.robot, self.arm)
        n = self._ik_counted()
        R_full, _ = fork.insertion(self.arm, R_look, h)
        full = len(n)
        n.clear()
        with mock.patch.dict(cfg["utensil"]["pick"], {"quick_way_in": True}):
            with self.assertLogs("rammp", "INFO") as logs:
                R, over = fork.insertion(self.arm, R_look, h)
        np.testing.assert_allclose(R, R_full, atol=1e-9)
        self.assertLess(len(n), full / 4)
        self.assertGreaterEqual(fork._way_in(self.arm, h, R, over), float(self.P.quick_margin_deg))
        self.assertLessEqual(g.max_step(over, self.arm.q()), float(self.P.near_shape_deg))
        self.assertTrue(any("the first fit, seed 1 " in m for m in logs.output), logs.output)

    def test_the_quick_way_in_with_no_first_fit_is_the_full_search(self):
        """No arm shape keeps quick_margin_deg: every seed tried, and the full search's own pick -- the same way round
        and the same arm shape; none reaches the opening: the full search's own refusal."""
        from unittest import mock
        from rammp_feeding import fork
        self._at_look()
        R_look, h = self.arm.tool()[1], fork.find(self.robot, self.arm)
        R_full, over_full = fork.insertion(self.arm, R_look, h)
        with mock.patch.dict(cfg["utensil"]["pick"], {"quick_way_in": True, "quick_margin_deg": 1000.0}):
            with self.assertLogs("rammp", "INFO") as logs:
                R, over = fork.insertion(self.arm, R_look, h)
            np.testing.assert_allclose(R, R_full, atol=1e-9)
            np.testing.assert_allclose(over, over_full, atol=1e-9)
            self.assertTrue(any("the full search's pick" in m for m in logs.output), logs.output)
            far = fork.Hole(h.centre + [1.5, 0.0, 0.0], h.long_axis, h.size_m, h.depth_m)   # (out of reach)
            with self.assertRaisesRegex(MoveError, "no arm shape reaches"):
                fork.insertion(self.arm, R_look, far)
        with self.assertRaisesRegex(MoveError, "no arm shape reaches"):
            fork.insertion(self.arm, R_look, far)

    def test_the_whole_round_with_the_quick_way_in(self):
        """The pick and the put-back with quick_way_in on: picked up, a fork held, hung back."""
        from unittest import mock
        from rammp_feeding import fork
        with mock.patch.dict(cfg["utensil"]["pick"], {"quick_way_in": True}):
            fork.pick_up(self.robot, self.arm, self.g)
            self.assertTrue(fork.holding())
            fork.put_down(self.robot, self.arm, self.g)
        self.assertFalse(fork.holding())
        self.assertLess(g.max_step(self.arm.q(), scene.captured("home")), 0.1)

    def _travels(self) -> list:
        """The labels of the planned moves (Arm.travel) from here on."""
        labels, real = [], self.arm.travel
        self.arm.travel = lambda goal, label, **kw: labels.append(label) or real(goal, label, **kw)
        return labels

    def test_the_put_back_retraces_the_picks_way_home(self):
        """utensil.pick.retrace_put_back: the pick keeps its planned path home in the utensil's state (a fresh Arm, as
        the meal's, still has it); the put-back runs it reversed to fork_look, settled onto its joints -- not planned
        -- then goes on as always and hangs the fork back (the user's boxes, new since the pick, far off its way). Off:
        nothing kept, and planned."""
        from unittest import mock
        from rammp_feeding import fork
        planned = self._travels()
        fork.pick_up(self.robot, self.arm, self.g)
        self.assertNotIn("way_home", fork.state())                    # (off: nothing kept)
        fork.put_down(self.robot, self.arm, self.g)
        self.assertIn("to fork_look", planned[planned.index("to feeding_start") + 1:])
        with mock.patch.dict(cfg["utensil"]["pick"], {"retrace_put_back": True}):
            fork.pick_up(self.robot, self.arm, self.g)
            way = fork.state()["way_home"]
            self.assertLess(g.max_step(way["points"][0], scene.captured("fork_look")), 1.0)   # (a side holder's)
            self.assertLess(g.max_step(way["points"][-1], scene.captured("home")), 1.0)
            self.assertEqual(len(way["points"]), len(way["durations"]) + 1)
            self.arm = Arm(self.robot)                                 # (the meal's own Arm: the way is in the state)
            planned = self._travels()
            scene.measured_mouth([-0.2, 0.9, 0.6])                    # (a user measured in the meal, far off the way)
            try:
                with self.assertLogs("rammp", "INFO") as logs:
                    fork.put_down(self.robot, self.arm, self.g)
            finally:
                scene.measured_mouth(None)
            self.assertNotIn("to fork_look", planned)
            self.assertTrue(any("the pick's own way home, reversed" in m for m in logs.output))
            self.assertFalse(fork.holding())
            self.assertNotIn("way_home", fork.state())                 # (back on its stand: forgotten)
            self.assertLess(g.max_step(self.arm.q(), scene.captured("home")), 0.1)

    def test_the_put_back_plans_where_the_way_home_does_not_hold(self):
        """retrace_put_back on, the put-back planned as always (and why, logged) where: no way was kept; the arm is not
        where it ended; it did not begin at this move's goal; a box new since the pick (the user, measured in the meal)
        comes near the arm along it; the retrace's own check refuses it (a joint past its limit on the way)."""
        from unittest import mock
        from rammp_feeding import fork
        home = scene.captured("home")

        def put_back(why, edit=None, at=None, before=None):
            fork.pick_up(self.robot, self.arm, self.g)
            s = fork.state()
            if edit is not None:
                edit(s)
                fork.save_state(s)
            if at is not None:
                self.robot.raw = np.radians(at)
            if before is not None:
                before()
            planned = self._travels()
            with self.assertLogs("rammp", "INFO") as logs:
                fork.put_down(self.robot, self.arm, self.g)
            self.assertIn("to fork_look", planned)
            self.assertTrue(any("planned instead: " in m and why in m for m in logs.output),
                            [m for m in logs.output if "fork_look" in m])
            self.assertFalse(fork.holding())

        with mock.patch.dict(cfg["utensil"]["pick"], {"retrace_put_back": True}):
            put_back("no way home kept", edit=lambda s: s.pop("way_home"))
            q = list(home)
            q[0] += 8.0
            put_back("from where the pick's way home ended", at=q)
            put_back("began", edit=lambda s: s["way_home"]["points"][0].__setitem__(0, s["way_home"]["points"][0][0]
                                                                                    + 8.0))

            def user_on_the_way():                                   # (the user measured in the meal, on the way)
                pts = fork.state()["way_home"]["points"]
                scene.measured_mouth(self.arm.tool(pts[len(pts) // 2])[0] + [0.0, 0.0, -0.1])
            try:
                put_back("is new or moved since the pick", before=user_on_the_way)
            finally:
                scene.measured_mouth(None)

            def past_a_limit(s):
                pts = s["way_home"]["points"]
                for p in pts[len(pts) // 3: 2 * len(pts) // 3]:
                    p[1] = 170.0
            put_back("the retrace's check refused it", edit=past_a_limit)

    def test_a_top_holders_put_back_retraces_the_way_home_to_the_lift(self):
        """A top holder: the pick's way home began where the lift ended; the put-back runs it reversed back over the
        holder, then straight down onto the seat."""
        from unittest import mock
        from rammp_feeding import fork
        with mock.patch.dict(cfg["utensil"]["pick"], {"holder": "top", "open_side": None, "retrace_put_back": True}):
            fork.pick_up(self.robot, self.arm, self.g)
            lifted = fork.state()["lifted_joints"]
            self.assertLess(g.max_step(fork.state()["way_home"]["points"][0], lifted), 0.1)
            planned = self._travels()
            self.robot.grips.clear()
            fork.put_down(self.robot, self.arm, self.g)
            self.assertNotIn("back over the holder", planned)
            self.assertLess(np.linalg.norm(self.robot.grips[-1][1] - self.in_hole), 0.004)
            self.assertFalse(fork.holding())

    def test_a_push_on_the_stand_stops_the_move(self):
        """Our contact guard at guards.torque_step_nm.fork on the way in (a site raising the others leaves it): a 4 N.m
        step stops it, and the stop says to check the stand; the fingers stay where they stopped, in the opening's
        state (the next pick or put comes straight back up first)."""
        from rammp_feeding import fork
        real = self.arm.straight

        def straight(T, R, mps, label, **kw):
            if label == "into the opening":
                self.robot.inject[len(self.robot.moves)] = (0.5, [0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            return real(T, R, mps, label, **kw)
        self.arm.straight = straight
        with self.assertRaisesRegex(MoveError, "into the opening STOPPED: joint 2 torque.*check the stand.*nothing else "
                                               "moved"):
            fork.pick_up(self.robot, self.arm, self.g)
        self.assertEqual([p for p, _ in self.robot.grips], [float(self.P.gripper_closed)])     # never opened
        self.assertTrue(fork.state()["in_holder"])

    def test_a_shallow_opening_is_refused(self):
        from rammp_feeding import fork
        self._at_look()
        self.sc.hole_depth = float(self.P.insert_m) + 0.004
        with self.assertRaisesRegex(MoveError, "mm deep"):
            fork.find(self.robot, self.arm)

    def test_the_routines_world_is_the_table_then_the_stand_and_its_floor_spares_the_stand(self):
        """Before a meal's bowl is read: the table (its near edge clear of the arm's base); once the stand is found
        (the utensil's state), its block too, its top at the rim and turned with the opening."""
        from rammp_feeding import fork
        at = np.asarray(self.sc.hole_at, float)
        f = state_dir() / "scene_state.json"
        kept = f.read_text() if f.exists() else None
        f.unlink(missing_ok=True)
        scene.measured_mouth(None)                       # (no user measured in this command)
        try:
            fork.save_state({})
            self.assertEqual([o["name"] for o in scene.world()["obstacles"]], ["pedestal", "table"])
            floor = float(cfg.workspace.table_height_m) + float(cfg.motion.free_space.min_tip_above_table_m)
            table = scene.world()["obstacles"][1]
            self.assertAlmostEqual(table["position"][2] + table["dims"][2] / 2, floor)
            self.assertAlmostEqual(table["position"][0] - table["dims"][0] / 2,     # its near edge clear of the base
                                   max(float(cfg.workspace.table_extent_m.x[0]) + float(cfg.scene_camera.error_m),
                                       float(cfg.motion.free_space.table_clear_of_base_m)))
            a = math.radians(self.sc.hole_yaw_deg)
            fork.save_state(dict(holding=False, stand=fork.Hole(at, np.array([math.cos(a), math.sin(a), 0.0]),
                                                                (0.024, 0.058)).to_json()))
            st = next(o for o in scene.world()["obstacles"] if o["name"] == "fork_stand")
            self.assertAlmostEqual(st["position"][2] + st["dims"][2] / 2, at[2])
            self.assertAlmostEqual(st["rpy_deg"][2], self.sc.hole_yaw_deg)
        finally:
            fork.save_state({})
            if kept is not None:
                f.write_text(kept)
        self.assertAlmostEqual(fork.AtStand(at).floor(0.5, -0.2), floor)
        self.assertEqual(fork.AtStand(at).floor(at[0] + 0.02, at[1]), -math.inf)
        self.assertAlmostEqual(fork.AtStand().floor(at[0] + 0.02, at[1]), floor)


class ClosedByStall(unittest.TestCase):
    """utensil.pick.closed_by_stall (off by default): the fingers' closed position taken once a process from where the
    pads stall the empty fingers at a low current ceiling, less the site's squeeze (back_off), held to a band. The
    numbers are Snorlax's: closed to 1.0 at force 0.1, the fingers stalled at 1.00 (12-04/05), 0.98-0.99 (12-06), 0.97
    (12-07 03:49), the pads met at 0.90 by eye on 12-07; at 0.90 on 12-08 they stood ~2.5 mm apart."""

    def setUp(self):
        from rammp_feeding import config, fork
        self.fork, self.config = fork, config
        fork._CLOSED.clear()
        self.old = {k: cfg.get(k, None) for k in ("utensil.pick.closed_by_stall.use",
                                                    "utensil.pick.closed_by_stall.back_off")}

    def tearDown(self):
        for k, v in self.old.items():
            self.config._set(cfg, k, v)
        self.fork._CLOSED.clear()

    def gripper(self, stall):
        moves = []
        return moves, self.fork.Gripper(lambda p, s, f: moves.append((p, s, f)), lambda: stall)

    def on(self, back_off=0.07):
        self.config._set(cfg, "utensil.pick.closed_by_stall.use", True)
        self.config._set(cfg, "utensil.pick.closed_by_stall.back_off", back_off)

    def test_off_by_default_closed_is_gripper_closed_and_nothing_moves(self):
        moves, g = self.gripper(0.97)
        self.assertFalse(cfg.utensil.pick.closed_by_stall.use)
        self.assertIsNone(self.fork.measure_closed(g))
        self.assertEqual(moves, [])
        self.assertEqual(self.fork.closed(), float(cfg.utensil.pick.gripper_closed))

    def test_the_12_07_stall_gives_the_12_07_meet_once_a_process(self):
        self.on()
        moves, g = self.gripper(0.97)
        self.assertAlmostEqual(self.fork.measure_closed(g), 0.90)
        S = cfg.utensil.pick.closed_by_stall
        self.assertEqual(moves, [(1.0, float(S.speed), float(S.force))])     # (the least ceiling, slow)
        self.assertAlmostEqual(self.fork.closed(), 0.90)
        self.fork.measure_closed(g)
        self.assertEqual(len(moves), 1)                                       # (once a process)

    def test_pads_worn_flat_refused_at_the_travels_end(self):
        self.on()
        _, g = self.gripper(1.00)                                             # (12-04/05's reading: no push back)
        with self.assertRaisesRegex(MoveError, "end of their travel.*pads never pushed back"):
            self.fork.measure_closed(g)
        self.assertEqual(self.fork.closed(), float(cfg.utensil.pick.gripper_closed))

    def test_outside_the_band_refused(self):
        self.on()
        _, g = self.gripper(0.90)                                             # (something between the fingers)
        with self.assertRaisesRegex(MoveError, r"measured 0.83 .*outside 0.85..0.97"):
            self.fork.measure_closed(g)

    def test_no_back_off_measured_refused(self):
        self.on(None)
        moves, g = self.gripper(0.97)
        with self.assertRaisesRegex(MoveError, "back_off is not set"):
            self.fork.measure_closed(g)
        self.assertEqual(moves, [])


class Fakes(unittest.TestCase):
    """The stand-ins (rammp_feeding/fakes.py), chosen in config, through sensing: the arm moves to them as to the real
    things."""

    def setUp(self):
        from rammp_feeding import fakes
        self.sc = Scene()
        site(self.sc)
        self.robot = FakeRobot(self.sc, scene.captured("home"))
        self.arm = Arm(self.robot)
        fakes.refill()

    def tearDown(self):
        from rammp_feeding import fakes, sensing
        fakes.refill()
        sensing.use(None)

    def fake(self, **kinds):
        from unittest import mock
        return mock.patch.dict(cfg["fakes"], kinds)

    def test_fake_food_is_targeted_measured_and_taken_in_turn(self):
        """Two fake pieces: the one nearer the bowl's centre first, the tool's goal the level slide that puts the tip
        over it, its top read under the tip there (the floor beside it); once taken, the other; then the bowl is empty
        (exit 3)."""
        from rammp_feeding import fakes, sensing
        from rammp_feeding.perception import NoTarget
        bx, by = self.sc.bowl_xy
        near, far = [bx + 0.01, by], [bx - 0.02, by + 0.02]
        with self.fake(food={"pieces_m": [far, near]}):
            self.robot.raw = np.radians(scene.overlook_joints(self.arm))
            S = sensing.now()
            self.assertIs(S.target, fakes.perceive)
            t = S.target(self.robot, self.arm, None)
            np.testing.assert_allclose(t["piece"]["xy"], near)
            T, R = self.arm.tool()
            self.robot.raw = np.radians(self.arm.ik(np.array(t["tool_goal"]), R, self.arm.q()))
            np.testing.assert_allclose(self.arm.tip()[:2], near, atol=1e-3)
            u = S.under(self.robot, self.arm, None, "over")
            floor = self.sc.table_z + float(cfg.bowl.floor_above_table_m)
            self.assertAlmostEqual(u["floor_z"], floor)
            self.assertAlmostEqual(u["height"], float(cfg.fakes.piece_height_m))
            fakes.taken(near)
            self.robot.raw = np.radians(scene.overlook_joints(self.arm))
            np.testing.assert_allclose(S.target(self.robot, self.arm, None)["piece"]["xy"], far)
            fakes.taken(far)
            with self.assertRaises(NoTarget) as e:
                S.target(self.robot, self.arm, None)
            self.assertEqual(e.exception.rc, 3)

    def test_a_fake_mouth_is_measured_where_it_is(self):
        """From the delivery look, the mouth found where the scene puts it, through the camera's pose as a real one is
        (deliver.measure_mouth); out of the image, no face."""
        from rammp_feeding import sensing
        from rammp_feeding.deliver import measure_mouth
        self.robot.raw = np.radians(scene.captured("deliver"))
        with self.fake(mouth={"at_m": list(self.sc.mouth)}):
            face = sensing.now().face(self.arm)
            self.assertTrue(face.find(None, 1.0))
            m = measure_mouth(self.robot, self.arm, face, time.time(), None, None, 1)
            np.testing.assert_allclose(m, self.sc.mouth, atol=1e-6)
        with self.fake(mouth={"at_m": list(self.sc.mouth)}, bite_after_s=0.05):
            self.assertEqual(sensing.now().bite(self.robot, self.arm, 1.0), 0)      # felt
            self.assertEqual(sensing.now().bite(self.robot, self.arm, 0.01), 4)     # none in time
        with self.fake(mouth={"at_m": [3.0, 3.0, 0.5]}):
            self.assertFalse(sensing.now().face(self.arm).find(None, 1.0))

    def test_a_fake_holder_is_found_and_in_the_world(self):
        """The fake holder's opening (its size the ruler's), and its block in the collision world."""
        from rammp_feeding import fakes, fork, sensing
        at = [0.42, 0.02, 0.21]
        with self.fake(holder={"centre_m": at, "long_deg": 30.0}):
            h = sensing.now().opening(self.robot, self.arm, None)
            self.assertIs(sensing.now().opening, fakes.find)
            np.testing.assert_allclose(h.centre, at)
            self.assertAlmostEqual(math.degrees(math.atan2(h.long_axis[1], h.long_axis[0])), 30.0)
            st = next(o for o in scene.world()["obstacles"] if o["name"] == "fork_stand")
            self.assertAlmostEqual(st["position"][2] + st["dims"][2] / 2, at[2])
            E, a = sensing.now().strip(self.robot, self.arm)
            rec = fork.seat_record(h, np.eye(3), E, a)
            h2, _, _ = fork.seat_now(rec, E, a)                  # (the seat from the strip: back where it was)
            np.testing.assert_allclose(h2.centre, at, atol=1e-9)

    def test_any_sensing_can_be_put_in_place(self):
        from rammp_feeding import sensing
        from dataclasses import replace
        mine = replace(sensing.configured(), target=lambda robot, arm, out: {"mine": True})
        sensing.use(mine)
        self.assertEqual(sensing.now().target(None, None, None), {"mine": True})
        sensing.use(None)
        self.assertIsNot(sensing.now().target, mine.target)


class Settle(unittest.TestCase):
    def test_a_planned_path_ending_in_another_arm_shape_is_not_swung_round(self):
        """After a planned path: within settle_max_deg of the goal's joints, settled onto them; at the goal's pose in
        another arm shape, kept (a joint move between the two shapes swings the wrist round where the tool is);
        anywhere else, stopped there."""
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        goal = scene.overlook_joints(arm)
        T, R = arm.tool(goal)
        other = None
        for seed in np.random.default_rng(1).uniform(-170, 170, (300, 7)):
            q = arm.ik(T, R, list(seed))
            if q is not None and g.max_step(q, goal) > 60:
                other = q
                break
        self.assertIsNotNone(other)
        robot.raw = np.radians(other)
        n = len(robot.moves)
        arm.settle(goal, "onto the goal")
        self.assertEqual(len(robot.moves), n)                    # kept: no joint move between the shapes
        far = arm.ik(T + [0.10, 0, 0], R, goal)                  # (a 3 cm miss is a few degrees: settled)
        self.assertGreater(g.max_step(far, goal), float(cfg.motion.settle_max_deg))
        robot.raw = np.radians(far)
        with self.assertRaisesRegex(MoveError, "ended 100 mm"):
            arm.settle(goal, "onto the goal")
        robot.raw = np.radians(np.asarray(goal) + [0, 0, 0, 0, 0, 0, 2.0])
        n = len(robot.moves)
        arm.settle(goal, "onto the goal")                        # a small gap: settled onto its joints
        self.assertEqual(len(robot.moves), n + 1)
        self.assertLess(g.max_step(arm.q(), goal), 0.1)


class SettlePose(unittest.TestCase):
    def test_a_planned_path_to_a_pose_ends_on_it(self):
        """Ended within settle_max_m of the goal's pose: a straight line onto it; further: stopped there."""
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        goal = scene.overlook_joints(arm)
        T, R = arm.tool(goal)
        robot.raw = np.radians(arm.ik(T + [0.0, 0.0, 0.012], R, goal))
        arm.settle_pose(goal, "over the bowl")
        self.assertLess(np.linalg.norm(arm.tool()[0] - T), 0.001)
        robot.raw = np.radians(arm.ik(T + [0.0, 0.0, float(cfg.motion.settle_max_m) + 0.01], R, goal))
        with self.assertRaisesRegex(MoveError, "ended 40 mm"):
            arm.settle_pose(goal, "over the bowl")


class Jog(unittest.TestCase):
    """rammp move / up / down / turn / point-down / joint (rammp_feeding/jog.py): one small move, checked."""

    def setUp(self):
        self.sc = Scene()
        site(self.sc)
        self.robot = FakeRobot(self.sc, scene.captured("home"))
        self.arm = Arm(self.robot)
        self.robot.raw = np.radians(scene.overlook_joints(self.arm))

    def test_a_line_moves_the_tool_and_is_checked(self):
        from unittest import mock
        from rammp_feeding import jog
        T, R = self.arm.tool()
        jog.run(self.arm, "up", [0.03])
        jog.run(self.arm, "move", [0.01, -0.02, 0.0])
        np.testing.assert_allclose(self.arm.tool()[0], T + [0.01, -0.02, 0.03], atol=0.001)
        np.testing.assert_allclose(self.arm.tool()[1], R, atol=1e-3)
        n = len(self.robot.moves)
        with self.assertRaisesRegex(MoveError, "metres, not centimetres"):
            jog.run(self.arm, "down", [3.0])
        down = self.arm.tip()[2] - (self.sc.table_z + self.sc.rim_height - 0.02)    # the tip 2 cm under the rim
        with mock.patch.dict(cfg["motion"]["jog"], {"max_m": 0.5}):
            with self.assertRaisesRegex(MoveError, "REFUSED.*under the floor"):
                jog.run(self.arm, "down", [down])
            self.assertEqual(len(self.robot.moves), n)             # nothing moved
            jog.run(self.arm, "down", [down], into=("bowl",))
        self.assertEqual(len(self.robot.moves), n + 1)

    def test_turns_keep_the_tip_where_it_is(self):
        from rammp_feeding import jog
        from rammp_feeding.geometry import rot
        tip, R = self.arm.tip(), self.arm.tool()[1]
        jog.run(self.arm, "turn", [30.0])
        np.testing.assert_allclose(self.arm.tip(), tip, atol=0.001)
        np.testing.assert_allclose(self.arm.tool()[1], rot("z", 30.0) @ R, atol=1e-3)
        jog.turn_to(self.arm, rot("x", 10.0) @ self.arm.tool()[1], "tilted")
        jog.run(self.arm, "point-down", [])
        np.testing.assert_allclose(self.arm.tool()[1][:, 2], [0.0, 0.0, -1.0], atol=1e-3)
        np.testing.assert_allclose(self.arm.tip(), tip, atol=0.001)
        q = self.arm.q()
        jog.run(self.arm, "joint", [7, -10.0])
        self.assertAlmostEqual(g.joint_delta(q, self.arm.q())[6], -10.0, delta=0.1)
        with self.assertRaisesRegex(MoveError, "at most"):
            jog.run(self.arm, "turn", [120.0])

    def test_what_the_gripper_holds(self):
        """The fork when held (or with no stand), else the empty gripper in the stand's column."""
        from unittest import mock
        from rammp_feeding import fork, jog
        try:
            with mock.patch.dict(cfg["utensil"]["pick"], {"use": True}):
                fork.save_state(dict(holding=True))
                self.assertIsNone(jog.held())
                fork.save_state(dict(holding=False))
                self.assertIsInstance(jog.held(), fork.AtStand)
            with mock.patch.dict(cfg["utensil"]["pick"], {"use": False}):
                self.assertIsNone(jog.held())
        finally:
            fork.save_state(dict(holding=False))


class OurPathsChecked(unittest.TestCase):
    """Our own paths against the world a planned path is checked against (Arm.check_world), but for what the move goes
    into; a planned path sweeping a joint round is planned again."""

    def setUp(self):
        self.sc = Scene()
        site(self.sc)
        self.robot = FakeRobot(self.sc, scene.captured("home"))
        self.arm = Arm(self.robot)
        self.robot.raw = np.radians(scene.overlook_joints(self.arm))

    def test_a_straight_line_into_the_bowl_only_where_it_goes_in(self):
        T, R = self.arm.tool()
        down = self.arm.tip()[2] - (self.sc.table_z + self.sc.rim_height - 0.02)    # the tip 2 cm under the rim
        n = len(self.robot.moves)
        with self.assertRaisesRegex(MoveError, "REFUSED.*under the floor"):
            self.arm.straight(T - [0, 0, down], R, 0.05, "down")
        self.assertEqual(len(self.robot.moves), n)                 # nothing moved
        self.arm.straight(T - [0, 0, down], R, 0.05, "down", inside=("bowl",))
        self.assertEqual(len(self.robot.moves), n + 1)

    def test_the_held_utensil_is_kept_off_the_user(self):
        """With the user measured in front of the delivery look, a line from the look into their head is refused; the
        approach (inside the user's boxes: its own guards) is not."""
        self.robot.raw = np.radians(scene.captured("deliver"))
        T, R = self.arm.tool()
        tip = self.arm.tip()
        scene.measured_mouth(tip + R[:, 2] * 0.15)                # a mouth 15 cm ahead of the tip, along the fork
        try:
            with self.assertRaisesRegex(MoveError, "REFUSED.*user_"):
                self.arm.straight(T + R[:, 2] * 0.18, R, 0.05, "at the user")      # (the tip 3 cm past the mouth)
            self.arm.check_world([self.arm.q()], "approach", inside=("user",), carrying=True)
        finally:
            scene.measured_mouth(None)

    def test_a_planned_path_sweeping_a_joint_round_is_planned_again(self):
        from unittest import mock
        q0 = np.array(scene.captured("home"))                   # (from home: its wrist turned round and back)
        self.robot.raw = np.radians(q0)
        goal = list(q0 + [0, 0, 0, 0, 0, 0, 10.0])
        swing = [list(q0 + [0, 0, 0, 0, 0, 0, 10.0 * k / 30 + 130.0 * math.sin(math.pi * k / 30)]) for k in range(31)]
        with mock.patch.object(self.robot, "plan_joints", lambda *a, **k: (np.array(swing), np.linspace(0, 3, 31))):
            with self.assertRaisesRegex(MoveError, "turns joint 7 260 deg in all"):
                self.arm.travel(goal, "home", go=False)

    ACCEL = ("cuRobo found no collision-free path: LIBRARY_VALIDATION_FAILED: plan rejected by post-validation: "
             "joint_2 acceleration 13.512 > limit 12.000 rad/s^2")

    def test_which_planner_refusals_are_asked_again(self):
        """Only the planner's post-validation refusing its path for joints' speeds or accelerations (RAMMP-CuRobo's
        LIBRARY_VALIDATION_FAILED messages, as its node words them): never a collision, a position limit, a
        discontinuity, a constraint re-check or any other status."""
        from rammp_feeding.arm import post_validation_limits as ok
        self.assertTrue(ok(self.ACCEL))
        self.assertTrue(ok(self.ACCEL + "; joint_4 velocity 1.400 > limit 1.390 rad/s (example robot)"))
        self.assertFalse(ok(self.ACCEL + "; joint_2 exceeds position limits [-2.410, 2.410]: range [-2.500, 0.100]"))
        self.assertFalse(ok(self.ACCEL + "; constraint re-check unavailable: no GPU"))
        self.assertFalse(ok("cuRobo found no collision-free path: LIBRARY_VALIDATION_FAILED: plan rejected by "
                            "post-validation: discontinuity: joint_1 jumps 0.300 rad between points 3->4"))
        self.assertFalse(ok("cuRobo found no collision-free path: INVALID_START_STATE_WORLD_COLLISION: in collision"))
        self.assertFalse(ok("cuRobo found no collision-free path: CONSTRAINT_VIOLATED: the hold bent 3 deg"))
        self.assertFalse(ok("joint_2 acceleration 13.512 > limit 12.000 rad/s^2"))     # (not the planner's refusal)

    def test_a_plan_refused_by_post_validation_is_asked_again_only_when_set(self):
        """motion.free_space.validation_replans 0: the refusal is the move's, as before. 2 (the default): asked again
        (logged, the event replan), and the second answer runs; never for another refusal; at most that often."""
        from unittest import mock
        from rammp_feeding import record
        from rammp_feeding.ros import RobotError
        q0 = np.array(scene.captured("home"))
        self.robot.raw = np.radians(q0)
        goal = list(q0 + [10.0, 0, 0, 0, 0, 0, 0])
        real, calls = self.robot.plan_joints, []

        def planner(refusals, message=self.ACCEL):
            def plan(*a, **k):
                calls.append(1)
                if len(calls) <= refusals:
                    raise RobotError(message)
                return real(*a, **k)
            return plan
        from rammp_feeding import arm as arm_module
        FS = arm_module.M["free_space"]                              # (what Arm.travel reads: a reload aside)
        with mock.patch.dict(FS, {"validation_replans": 0}), mock.patch.object(self.robot, "plan_joints", planner(1)):
            with self.assertRaisesRegex(MoveError, "post-validation"):
                self.arm.travel(goal, "home", go=False)
        self.assertEqual(len(calls), 1)                              # (0: not asked again)
        calls.clear()
        events = []
        with mock.patch.dict(FS, {"validation_replans": 2}), mock.patch.object(self.robot, "plan_joints", planner(1)), \
                mock.patch.object(record, "event", lambda kind, **d: events.append((kind, d))):
            self.arm.travel(goal, "home")
        self.assertEqual(len(calls), 2)
        self.assertLess(g.max_step(self.arm.q(), goal), 0.1)
        self.assertEqual([(k, d["why"], d["attempt"]) for k, d in events if k == "replan"], [("replan", "post_validation", 1)])
        calls.clear()
        self.robot.raw = np.radians(q0)
        with mock.patch.dict(FS, {"validation_replans": 2}), mock.patch.object(self.robot, "plan_joints", planner(5)):
            with self.assertRaisesRegex(MoveError, "post-validation"):
                self.arm.travel(goal, "home", go=False)
        self.assertEqual(len(calls), 3)                              # (at most validation_replans more)
        calls.clear()
        coll = "cuRobo found no collision-free path: INVALID_START_STATE_WORLD_COLLISION: the arm in the table"
        with mock.patch.dict(FS, {"validation_replans": 2}), mock.patch.object(self.robot, "plan_joints",
                                                                                planner(1, coll)):
            with self.assertRaisesRegex(MoveError, "WORLD_COLLISION"):
                self.arm.travel(goal, "home", go=False)
        self.assertEqual(len(calls), 1)                              # (a collision: never asked again)

    def test_each_ask_again_is_a_different_request_and_a_short_move_goes_direct(self):
        """The planner reseeds per request (RAMMP-CuRobo reseed_each_plan): the same request gets the same refused
        path back (2026-12-07 campaign: 6 of 6). Each ask again nudges the joint goal by validation_nudge_deg (the
        arm settled onto the exact goal after); a move within validation_direct_deg refused so is a straight joint
        line onto its goal, not asked again (1-3 deg moves home: 0 of 20 planned in the campaign)."""
        from unittest import mock
        from rammp_feeding import arm as arm_module, record
        from rammp_feeding.ros import RobotError
        FS = arm_module.M["free_space"]
        q0 = np.array(scene.captured("home"))
        self.robot.raw = np.radians(q0)
        goal = list(q0 + [10.0, 0, 0, 0, 0, 0, 0])
        real, asked = self.robot.plan_joints, []

        def plan(q, g, *a, **k):
            asked.append(np.array(g, float))
            if len(asked) <= 2:
                raise RobotError(self.ACCEL)
            return real(q, g, *a, **k)
        with mock.patch.dict(FS, {"validation_replans": 2, "validation_nudge_deg": 0.3}), \
                mock.patch.object(self.robot, "plan_joints", plan):
            self.arm.travel(goal, "home")
        self.assertEqual(len(asked), 3)
        self.assertEqual(len({tuple(np.round(a, 6)) for a in asked}), 3)      # (three different requests)
        self.assertAlmostEqual(g.max_step(asked[1], goal), 0.3, places=6)
        self.assertLess(g.max_step(self.arm.q(), goal), 0.1)                  # (settled onto the exact goal)
        self.robot.raw = np.radians(q0)
        near, asked[:] = list(q0 + [2.5, 0, 0, 0, 0, 0, 0]), []
        events = []
        with mock.patch.dict(FS, {"validation_replans": 2, "validation_direct_deg": 3.0}), \
                mock.patch.object(self.robot, "plan_joints", lambda *a, **k: (asked.append(1), (_ for _ in ()).throw(
                    RobotError(self.ACCEL)))), \
                mock.patch.object(record, "event", lambda kind, **d: events.append((kind, d))):
            self.arm.travel(near, "home")
        self.assertEqual(len(asked), 1)
        self.assertLess(g.max_step(self.arm.q(), near), 0.1)
        self.assertEqual([d.get("then") for k, d in events if k == "replan"], ["direct"])

    START = ("cuRobo found no collision-free path: MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: the start state "
             "collides with the world (or exceeds limits) -- check the world config against where the arm actually is. "
             "[start collides with seat/armrest (3 mm)] [world: 38 boxes]")

    def test_a_start_a_little_inside_the_seat_steps_onto_home_and_plans_from_there(self):
        """The arm resting 0.5 deg off home on every joint (tracking error), 0-3 mm inside the planner's padded seat:
        planned from home instead, a straight joint step onto home first, run as one path (event start_escape)."""
        from unittest import mock
        from rammp_feeding import record
        from rammp_feeding.ros import RobotError
        home = np.array(scene.captured("home"))
        q0 = home + 0.5 * np.array([1, -1, 1, -1, 1, -1, 1])
        self.robot.raw = np.radians(q0)
        goal = list(home + [20.0, -10.0, 0, 15.0, 0, 10.0, 0])
        real, starts, events = self.robot.plan_joints, [], []

        def plan(q, g, *a, **k):
            starts.append(np.array(q, float))
            if g_max(q, home) > 0.1:
                raise RobotError(self.START)
            return real(q, g, *a, **k)
        g_max = g.max_step
        with mock.patch.object(self.robot, "plan_joints", plan), \
                mock.patch.object(record, "event", lambda kind, **d: events.append((kind, d))):
            self.arm.travel(goal, "fork_look")
        self.assertEqual(len(starts), 2)
        self.assertLess(g.max_step(starts[1], home), 1e-6)                   # (planned from home)
        self.assertLess(g.max_step(self.arm.q(), goal), 0.1)
        esc = [d for k, d in events if k == "start_escape"]
        self.assertEqual(len(esc), 1)
        self.assertEqual(esc[0]["onto"], "home")
        self.assertEqual(esc[0]["hits"], [("seat/armrest", 3.0)])

    def test_every_nudged_ask_refused_by_post_validation_plans_from_home(self):
        """2026-12-07 campaign, home + 1 deg on every joint: the move to fork_look refused by post-validation (J2 25.8 >
        25 rad/s^2) on all three asks -- the same start, the same answer. From home, 1 deg away, it plans: a straight
        step onto home first (start_escape.on_validation)."""
        from unittest import mock
        from rammp_feeding import arm as arm_module, record
        from rammp_feeding.ros import RobotError
        FS = arm_module.M["free_space"]
        home = np.array(scene.captured("home"))
        self.robot.raw = np.radians(home + 1.0 * np.array([1, -1, 1, -1, 1, -1, 1]))
        self.arm._settled = None
        goal = list(home + [20.0, -10.0, 0, 15.0, 0, 10.0, 0])
        real, starts, events = self.robot.plan_joints, [], []

        def plan(q, g_, *a, **k):
            starts.append(np.array(q, float))
            if g.max_step(q, home) > 0.1:
                raise RobotError(self.ACCEL)
            return real(q, g_, *a, **k)
        with mock.patch.dict(FS, {"validation_replans": 2}), mock.patch.object(self.robot, "plan_joints", plan), \
                mock.patch.object(record, "event", lambda kind, **d: events.append((kind, d))):
            self.arm.travel(goal, "fork_look")
        self.assertEqual(len(starts), 4)                                     # (3 asks from here, 1 from home)
        self.assertLess(g.max_step(self.arm.q(), goal), 0.1)
        self.assertEqual([d["why"] for k, d in events if k == "start_escape"], ["post_validation"])

    def test_a_deep_start_another_layer_or_no_clear_pose_near_is_still_refused(self):
        """Refused as before (PlanError, nothing moved): 12 mm into the seat (past start_escape.max_mm), a start in a
        box of the scene (the bowl's, not a chair layer), or home 3 deg away (past max_deg)."""
        from unittest import mock
        from rammp_feeding.arm import PlanError
        from rammp_feeding.ros import RobotError
        home = np.array(scene.captured("home"))
        for off, msg in ((0.5, self.START.replace("(3 mm)", "(12 mm)")),
                         (0.5, self.START.replace("seat/armrest", "scene/bowl_0")),
                         (3.0, self.START)):
            self.robot.raw = np.radians(home + off * np.array([1, -1, 1, -1, 1, -1, 1]))
            self.arm._settled = None
            q_before = self.arm.q()
            with mock.patch.object(self.robot, "plan_joints",
                                   lambda *a, **k: (_ for _ in ()).throw(RobotError(msg))):
                with self.assertRaisesRegex(PlanError, "INVALID_START"):
                    self.arm.travel(list(home + [20.0, 0, 0, 0, 0, 0, 0]), "fork_look")
            self.assertLess(g.max_step(self.arm.q(), q_before), 1e-6)       # (nothing moved)

    @staticmethod
    def limit_message(room_rad: float, lim_rad: float, j: int = 6) -> str:
        """RAMMP-CuRobo 2.1.0's refusal, as Snorlax logged it (2026-12-07 20:45:05)."""
        return ("cuRobo found no collision-free path: START_IN_LIMIT_MARGIN: start: arm_joint_%d is %.3f rad from its "
                "position limit [%.3f, %.3f], inside joint_limit_margin_rad 0.100 — jog it away from the limit first"
                % (j, max(room_rad, 0.0), -lim_rad, lim_rad))

    def _limit_planner(self, lim6_deg: float, starts: list):
        """plan_joints refusing, as the planner does, any start with joint 6 inside 0.100 rad of lim6_deg."""
        from rammp_feeding.ros import RobotError
        real = self.robot.plan_joints

        def plan(q, g_, *a, **k):
            starts.append(np.array(q, float))
            room = math.radians(lim6_deg - abs(q[5]))
            if room < 0.1:
                raise RobotError(self.limit_message(room, math.radians(lim6_deg)))
            return real(q, g_, *a, **k)
        return plan

    def test_a_start_inside_the_planners_limit_margin_steps_off_it_and_plans_from_there(self):
        """Snorlax 2026-12-07 20:45: Stop at the poke's rise end left joint 6 0.098 rad from its limit; the put-back's
        plan was refused START_IN_LIMIT_MARGIN four times and the fork stayed in the hand. Now joint 6 is stepped
        straight off the limit to the planner's margin (from its message) + limit_escape.extra_deg, and the plan made
        from there, run as one path (event limit_escape)."""
        from unittest import mock
        from rammp_feeding import record
        home = np.array(scene.captured("home"))
        self.robot.raw = np.radians(home)
        lim6 = abs(home[5]) + math.degrees(0.098)            # (the limit as the planner names it: 0.098 rad away)
        goal = list(home + [20.0, -10.0, 0, 15.0, 0, 0, 0])
        starts, events = [], []
        with mock.patch.object(self.robot, "plan_joints", self._limit_planner(lim6, starts)), \
                mock.patch.object(record, "event", lambda kind, **d: events.append((kind, d))):
            self.arm.travel(goal, "back over the holder")
        self.assertEqual(len(starts), 2)
        self.assertAlmostEqual(lim6 - abs(starts[1][5]), math.degrees(0.1) + 0.5, delta=0.05)   # (the margin + 0.5; the
        #                                                     message's limit to 1 mrad)
        self.assertLess(float(np.abs(np.delete(np.asarray(starts[1]) - home, 5)).max()), 1e-6)   # (J6 alone)
        self.assertLess(g.max_step(self.arm.q(), goal), 0.1)
        esc = [d for k, d in events if k == "limit_escape"]
        self.assertEqual(len(esc), 1)
        self.assertEqual(esc[0]["joints"], [6])
        self.assertAlmostEqual(esc[0]["step_deg"], math.degrees(0.1 - 0.098) + 0.5, delta=0.05)

    def test_a_start_too_far_into_the_limit_margin_or_escape_off_is_still_refused(self):
        """Refused as before (PlanError, nothing moved): joint 6 at the limit itself (6.2 deg off it is past
        limit_escape.max_deg 5), or limit_escape off."""
        from unittest import mock
        from rammp_feeding import arm as arm_module
        from rammp_feeding.arm import PlanError
        FS = arm_module.M["free_space"]
        home = np.array(scene.captured("home"))
        for room, use in ((0.0, True), (0.098, False)):
            self.robot.raw = np.radians(home)
            q_before, starts = self.arm.q(), []
            with mock.patch.dict(FS, {"limit_escape": {"use": use, "extra_deg": 0.5, "max_deg": 5.0}}), \
                    mock.patch.object(self.robot, "plan_joints",
                                      self._limit_planner(abs(home[5]) + math.degrees(room), starts)):
                with self.assertRaisesRegex(PlanError, "START_IN_LIMIT_MARGIN"):
                    self.arm.travel(list(home + [20.0, 0, 0, 0, 0, 0, 0]), "back over the holder")
            self.assertEqual(len(starts), 1)
            self.assertLess(g.max_step(self.arm.q(), q_before), 1e-6)

    def test_the_limit_margin_refusal_is_read(self):
        from rammp_feeding.arm import start_in_limit_margin
        self.assertEqual(start_in_limit_margin(self.limit_message(0.098, 2.09)), (5, -2.09, 2.09, 0.1))
        self.assertIsNone(start_in_limit_margin(self.START))
        self.assertIsNone(start_in_limit_margin(self.limit_message(0.098, 2.09).replace("START_", "GOAL_")))

    def test_the_start_refusal_is_read_box_by_box(self):
        from rammp_feeding.arm import start_collision
        self.assertEqual(start_collision(self.START), [("seat/armrest", 3.0)])
        self.assertEqual(start_collision(self.START.replace("(3 mm)]", "(3 mm), person/lap (1 mm)]")),
                         [("seat/armrest", 3.0), ("person/lap", 1.0)])
        self.assertEqual(start_collision("MotionGenStatus.IK_FAIL"), [])

    def test_the_start_refusal_loses_the_update_scene_prefix(self):
        from rammp_feeding.arm import start_collision
        head = "MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: [start collides with "
        self.assertEqual(start_collision(head + "feeding_fork_stand (44 mm)]"), [("fork_stand", 44.0)])
        self.assertEqual(start_collision(head + "fork_stand (44 mm)]"), [("fork_stand", 44.0)])
        self.assertEqual(start_collision(head + "feeding_fork_stand (44 mm), seat/armrest (3 mm)]"),
                         [("fork_stand", 44.0), ("seat/armrest", 3.0)])


class Setup(unittest.TestCase):
    def test_setup_captures_each_pose_and_skips_what_it_is_told(self):
        """rammp setup home overlook deliver: each pose captured where the arm is when Enter is pressed, the delivery
        look checked for a face; s skips a step, and the last (home, then check) can be skipped too."""
        from fake_robot import FakeFace
        from rammp_feeding import setup_steps as su
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        keep = {n: (state_dir() / (n + ".json")).read_text() for n in ("home", "overlook", "deliver")}
        try:
            robot.raw = np.radians(np.asarray(scene.captured("deliver")) + [1.0, 0, 0, 0, 0, 0, 0])
            answers = iter(["s", "s", "", "s"])                     # home: skip; overlook: skip; deliver: go; end: skip
            self.assertEqual(su.run(robot, arm, ("home", "overlook", "deliver"), ask=lambda _: next(answers),
                                    face=FakeFace(robot)), 0)
            self.assertLess(g.max_step(scene.captured("deliver"), np.degrees(robot.raw)), 0.01)
            self.assertEqual((state_dir() / "home.json").read_text(), keep["home"])           # skipped: untouched
        finally:
            for n, t in keep.items():
                (state_dir() / (n + ".json")).write_text(t)

    def test_setup_writes_the_bowl_centre_in_place(self):
        from rammp_feeding import setup_steps as su
        p = state_dir() / "local.yaml"
        p.write_text("workspace:\n  table_extent_m: {x: [0.1, 0.7], y: [-0.3, 0.8]}\n  bowl_centre_m: [0.29, 0.16]   # old\n")
        try:
            self.assertTrue(su.write_bowl_centre([0.501, -0.089]))
            self.assertIn("bowl_centre_m: [0.501, -0.089]", p.read_text())
            self.assertIn("table_extent_m: {x: [0.1, 0.7]", p.read_text())
            p.write_text("utensil: {}\n")
            self.assertFalse(su.write_bowl_centre([0.5, 0.0]))
        finally:
            p.unlink()


class Cli(unittest.TestCase):
    def test_each_command_takes_only_its_own_stages(self):
        from rammp_feeding.cli import main
        for argv in (["acquire", "--stop-after", "hover1"], ["deliver", "--start-at", "scoop"],
                     ["home", "--stop-after", "over"], ["capture", "nowhere"]):
            with self.assertRaises(SystemExit, msg=" ".join(argv)):
                main(argv)


class Record(unittest.TestCase):
    def test_an_event_keeps_its_data_and_its_own_time(self):
        from rammp_feeding import record
        s = record.session("unit")
        record.event("located", t=1.0, bowl_xy=[0.4, 0.1])
        e = json.loads((s / "events.jsonl").read_text().splitlines()[-1])
        self.assertEqual((e["kind"], e["bowl_xy"]), ("located", [0.4, 0.1]))
        self.assertGreater(e["t"], 1.0)


class Profiles(unittest.TestCase):
    def test_every_camera_profile_has_its_roles_keys(self):
        import yaml
        for f in sorted((ROOT / "config/camera").glob("*.yaml")):
            c = yaml.safe_load(f.read_text())
            role = {"glass_to_optical_m", "mount"} if "mount" in c else {"link_frame", "error_m"}
            self.assertLessEqual(role | {"streams"}, set(c), f.name)
            self.assertLessEqual({"colour_topic", "depth_topic"}, set(c["streams"]), f.name)

    def test_the_arm_is_not_built_until_the_robots_measurements_are_in(self):
        from unittest import mock
        robot = FakeRobot(Scene(), scene.captured("home"))
        with mock.patch.dict(cfg["utensil"], {"glass_to_tip_m": None}):
            with self.assertRaisesRegex(RuntimeError, r"not measured on this robot yet: utensil\.glass_to_tip_m"):
                Arm(robot)
            arm = Arm(robot, measured=False)          # state, home --direct, calibrate-wrist: no tip model
            self.assertIsNone(arm.tip_tool)
            from rammp_feeding.cli import report
            report(arm, "now")

    def test_the_arm_is_not_built_without_the_sites_own_values(self):
        from unittest import mock
        robot = FakeRobot(Scene(), scene.captured("home"))
        for section, key in (("workspace", "table_extent_m"), ("workspace", "bowl_centre_m")):
            with mock.patch.dict(cfg[section], {key: None}):
                with self.assertRaisesRegex(RuntimeError, r"not measured on this robot yet: %s\.%s" % (section, key)):
                    Arm(robot)

    def test_the_measured_mount_is_taken_for_its_camera_only(self):
        from rammp_feeding import config as C
        d = Path(tempfile.mkdtemp(dir=WORK))
        (d / "local.yaml").write_text("profiles: {camera: realsense_d435i}\n")
        m = dict(camera_in_tool_m=[0.04, 0.07, -0.11], rotation_quat_xyzw=[0.0, 0.0, 1.0, 0.0])
        env = dict(os.environ)
        try:
            os.environ.pop("RAMMP_NO_LOCAL")
            os.environ["RAMMP_STATE_DIR"] = str(d)
            self.assertIn("camera.mount.camera_in_tool_m", C.unmeasured(C.load()))
            (d / "wrist_mount.json").write_text(json.dumps(dict(m, camera="realsense_d435i")))
            self.assertEqual(C.load().camera.mount.camera_in_tool_m, m["camera_in_tool_m"])
            (d / "wrist_mount.json").write_text(json.dumps(dict(m, camera="realsense_d405")))
            self.assertIsNone(C.load().camera.mount.camera_in_tool_m)
        finally:
            os.environ.clear()
            os.environ.update(env)


    def test_an_existing_calibration_entered_by_hand_is_taken(self):
        """The two files as docs/porting.md (6b) has a site write them, with only the keys it lists: the wrist camera's
        mount and the utensil's pixels are measured, and the scene camera's pose is the one published."""
        from unittest import mock
        from rammp_feeding import config as C, scene_camera as sc_
        d = Path(tempfile.mkdtemp(dir=WORK))
        (d / "local.yaml").write_text("profiles: {camera: realsense_d435i, utensil: fork}\nutensil: {glass_to_tip_m: 0.205}\n")
        mount = dict(camera="realsense_d435i", utensil="fork", camera_in_tool_m=[0.023, 0.05, -0.103],
                     rotation_quat_xyzw=[0.0, 0.0, 1.0, 0.0], tip_px=[438.0, 443.0], image_region_px=[300, 380, 640, 480])
        (d / "wrist_mount.json").write_text(json.dumps(mount))
        pose = dict(parent_frame="arm_mount", child_frame="scene_camera_link", xyz=[0.6, -0.5, 0.12],
                    quat_xyzw=[0.0, 0.0, 0.7071068, 0.7071068])
        (d / "scene_extrinsic.json").write_text(json.dumps(pose))
        env = dict(os.environ)
        try:
            os.environ.pop("RAMMP_NO_LOCAL")
            os.environ["RAMMP_STATE_DIR"] = str(d)
            c = C.load()
            self.assertEqual(C.unmeasured(c), [])
            self.assertEqual(c.camera.mount.camera_in_tool_m, mount["camera_in_tool_m"])
            self.assertEqual((c.utensil.tip_px, c.utensil.image_region_px), (mount["tip_px"], mount["image_region_px"]))
        finally:
            os.environ.clear()
            os.environ.update(env)
        with mock.patch.object(sc_, "state_dir", lambda: d):
            T, _ = sc_.extrinsic()
        np.testing.assert_allclose(T[:3, 3], pose["xyz"])
        np.testing.assert_allclose(T[:3, :3], g.rot("z", 90.0), atol=1e-6)

    def test_a_mount_file_without_its_tool_frame_is_warned_about_every_time_and_nothing_moves(self):
        """wrist_mount.json made before 0.7.1 has no tool_from_flange_m (its frame is not recorded): the arm
        says so on every build, names the arm's tool frame, and places the camera as the file says."""
        from unittest import mock
        from rammp_feeding import config as C
        kin = chain(FakeRobot(Scene(), [0.0] * 7))
        tool = float(np.linalg.norm(kin.tool_from_flange_m))

        class NoCam(Held):
            camera = False
        before = cfg.camera.mount.get("camera_in_tool_m", None)
        for _ in range(2):
            with mock.patch.object(C, "NO_TOOL_FRAME", ["/s/wrist_mount.json"]), self.assertLogs("rammp", "WARNING") as logs:
                Arm(FakeRobot(Scene(), [0.0] * 7), kin=kin, held=NoCam())
            text = "\n".join(logs.output)
            self.assertIn("/s/wrist_mount.json does not record which tool frame", text)
            self.assertIn("touch-off", text)
            self.assertIn("%.3f m" % tool, text)
            self.assertIn("calibrate-wrist", text)
        self.assertEqual(cfg.camera.mount.get("camera_in_tool_m", None), before)

    def test_a_mount_file_with_its_tool_frame_is_not_flagged(self):
        from rammp_feeding import config as C
        d = Path(tempfile.mkdtemp(dir=WORK))
        m = dict(camera="realsense_d405", camera_in_tool_m=[0.0, 0.07, -0.12], rotation_quat_xyzw=[0, 0, 1, 0])
        env = dict(os.environ)
        try:
            os.environ["RAMMP_STATE_DIR"] = str(d)
            (d / "wrist_mount.json").write_text(json.dumps(m))
            os.environ["RAMMP_SET"] = os.environ.get("RAMMP_SET", "") + ",profiles.camera=realsense_d405"
            C.load()
            self.assertEqual(C.NO_TOOL_FRAME, [str(d / "wrist_mount.json")])
            (d / "wrist_mount.json").write_text(json.dumps(dict(m, tool_from_flange_m=[0, 0, 0.134])))
            C.load()
            self.assertEqual(C.NO_TOOL_FRAME, [])
        finally:
            os.environ.clear()
            os.environ.update(env)
            C.load()

    def test_an_unreadable_state_file_is_a_missing_one(self):
        """A state file that cannot be parsed loads as missing and is named (the node starts, its log says so, and the
        actions answer not_set_up); never a crash."""
        import logging
        from unittest import mock
        from rammp_feeding import config as C, scene_camera as sc_
        d = Path(tempfile.mkdtemp(dir=WORK))
        (d / "local.yaml").write_text("utensil: {glass_to_tip_m: 0.205\n")                   # (an unclosed mapping)
        (d / "wrist_mount.json").write_text('{"camera": "realsense_d405", "camera_in_tool_m": [0.02')
        (d / "home.json").write_text("not json")
        (d / "scene_extrinsic.json").write_text(json.dumps(dict(xyz=[0.6, -0.5, 0.12])))   # (no quat_xyzw)
        env = dict(os.environ)
        try:
            os.environ.pop("RAMMP_NO_LOCAL")
            os.environ["RAMMP_STATE_DIR"] = str(d)
            c = C.load()
            self.assertEqual([u.split(":")[0] for u in C.UNREADABLE],
                             [str(d / "local.yaml"), str(d / "wrist_mount.json")])
            self.assertIn("camera.mount.camera_in_tool_m", C.unmeasured(c))   # (the mount: as if never measured)
            with mock.patch.dict(cfg["deployment"], {"state_dir": str(d)}):
                report = C.state_report()
            self.assertEqual([lv for lv, _ in report], [logging.INFO, logging.WARNING, logging.WARNING])
            self.assertIn("home.json", report[0][1])
            (d / "wrist_mount.json").write_text(json.dumps(dict(camera="realsense_d405", camera_in_tool_m="here")))
            C.load()
            self.assertEqual(len(C.UNREADABLE), 2, "a mount of the wrong shape taken")
        finally:
            os.environ.clear()
            os.environ.update(env)
            C.load()                                  # (UNREADABLE back to the test site's)
        self.assertEqual(C.UNREADABLE, [])
        with mock.patch.object(C, "state_dir", lambda: d):
            with self.assertRaisesRegex(C.Unreadable, "unreadable .*home.json"):
                C.calibration("home")
        with mock.patch.object(sc_, "state_dir", lambda: d):
            with self.assertRaises(FileNotFoundError):                                     # (start_meal: not_set_up)
                sc_.extrinsic()


class Defaults(unittest.TestCase):
    def test_a_modules_defaults_sit_under_the_sites_own_file(self):
        """RAMMP_DEFAULTS: a module built on this one sets its own values for these settings; a site's local.yaml (and
        a profile) still wins."""
        from rammp_feeding import config as C
        d = Path(tempfile.mkdtemp(dir=WORK))
        f = d / "defaults.yaml"
        f.write_text("delivery: {stop_m: 0.123, max_turn_deg: 7.0}\n")
        env = dict(os.environ)
        try:
            os.environ.pop("RAMMP_NO_LOCAL")
            os.environ["RAMMP_STATE_DIR"] = str(d)
            os.environ["RAMMP_DEFAULTS"] = str(f)
            c = C.load()
            self.assertEqual((c.delivery.stop_m, c.delivery.max_turn_deg), (0.123, 7.0))
            (d / "local.yaml").write_text("delivery: {stop_m: 0.15}\n")
            c = C.load()
            self.assertEqual((c.delivery.stop_m, c.delivery.max_turn_deg), (0.15, 7.0))
            os.environ.pop("RAMMP_DEFAULTS")
            self.assertEqual(C.load().delivery.max_turn_deg, cfg.delivery.max_turn_deg)
        finally:
            os.environ.clear()
            os.environ.update(env)
            C.load()


class WristCalibration(unittest.TestCase):
    def test_the_hand_eye_solve_finds_the_mount_from_the_calibrations_poses(self):
        """The board seen from rammp calibrate-wrist's own poses round its start over feeding_start, through a known
        mount, each board pose 0.5 mm and 0.1 deg off: the solve finds the mount again, and the board's place agrees."""
        from rammp_feeding import wrist_calibration as wc
        arm = Arm(FakeRobot(Scene(), scene.captured("home")))
        T, R = arm.tool(scene.captured("home"))
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = g.rodrigues([0.03, -0.02, math.pi]), [0.04, 0.07, -0.11]
        B = np.eye(4)
        B[:3, :3], B[:3, 3] = g.rodrigues([math.pi, 0.0, 0.3]), T + np.array([0.03, 0.02, -0.2])
        caps, rng = [], np.random.default_rng(1)          # its own noise, whatever ran before
        for Tk, Rk in wc.poses(T + np.array([0.0, 0.0, 0.1]), R):
            G = np.eye(4)
            G[:3, :3], G[:3, 3] = Rk, Tk
            Cb = np.linalg.inv(G @ X) @ B
            Cb[:3, :3] = g.rodrigues(rng.normal(0.0, math.radians(0.1), 3)) @ Cb[:3, :3]
            Cb[:3, 3] += rng.normal(0.0, 0.0005, 3)
            caps.append((Rk, Tk, Cb, None))                 # as the route records them: with the frame
        Xs, spread_m, _ = wc.solve(caps)
        self.assertLess(np.linalg.norm(Xs[:3, 3] - X[:3, 3]), float(cfg.perception.wrist_calibration.max_spread_m))
        self.assertLess(math.degrees(np.linalg.norm(g.rot_log(Xs[:3, :3] @ X[:3, :3].T))), 0.5)
        self.assertLess(spread_m, float(cfg.perception.wrist_calibration.max_spread_m))

    def test_the_utensil_is_the_still_part_of_the_frames(self):
        """A fork along the tool's axis (to 0.11 m out of the tool point), the same in every frame, over a background that
        changes from frame to frame: its tips and its region are found where it was drawn."""
        from PIL import Image, ImageDraw
        from rammp_feeding import wrist_calibration as wc
        from rammp_feeding.camera import CameraModel, Intrinsics
        k = Intrinsics(607.3, 607.4, 323.8, 244.7, 640, 480)
        cam = CameraModel(k, k, np.eye(4))
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = g.rodrigues([0.03, -0.02, math.pi]), [0.023, 0.050, -0.103]
        Xi = np.linalg.inv(X)
        def px(z):
            return cam.pixel(Xi[:3, :3] @ np.array([0.0, 0.0, z]) + Xi[:3, 3])
        rng = np.random.default_rng(2)
        frames = []
        for _ in range(7):
            im = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8).repeat(1, 0))
            ImageDraw.Draw(im).line([px(-0.03), px(0.11)], fill=(230, 230, 230), width=14)
            frames.append(np.asarray(im))
        tip, box = wc.fork_in_image(frames, X, cam)
        self.assertLess(np.hypot(*np.subtract(tip, px(0.11))), 8.0)
        u, v = px(0.05)
        self.assertTrue(box[0] <= u <= box[2] and box[1] <= v <= box[3])

    def test_the_fork_pass_hangs_the_tips_over_the_boards_centre(self):
        from rammp_feeding import wrist_calibration as wc
        WC = cfg.perception.wrist_calibration
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = g.rodrigues([0.0, 0.0, math.pi]), [0.02, 0.05, -0.10]
        B = np.eye(4)
        B[:3, :3], B[:3, 3] = g.rodrigues([0.0, 0.0, 0.5]), [0.05, -0.35, -0.02]
        R = g.rot("x", 180.0)                                     # the utensil straight down
        pts = wc.fork_poses(B, X, R, B[:3, 3] + [0.0, 0.0, 0.4])
        nx, ny = (int(n) for n in WC.squares)
        centre = B[:3, :3] @ [nx * float(WC.square_m) / 2, ny * float(WC.square_m) / 2, 0.0] + B[:3, 3]
        depth = -0.10 + float(cfg.utensil.camera_to_tip_m)          # how far along the tool axis the tips hang
        np.testing.assert_allclose(pts[0] + R @ [0, 0, depth], centre + [0, 0, float(WC.fork_height_m)], atol=1e-9)
        shifts = sorted(np.round(np.linalg.norm(p - pts[0]), 6) for p in pts[1:])
        self.assertEqual(shifts, [float(WC.fork_shift_m)] * 4)
        np.testing.assert_allclose([p[2] for p in pts], pts[0][2], atol=1e-9)    # shifted level

    def test_the_fork_pass_holds_the_tips_in_front_of_a_standing_board(self):
        """The board standing on the table facing the arm (its face either way out), the utensil level and pointing at
        it: the tips fork_height_m in front of its centre, on the arm's side, and every shift keeps them that far off."""
        from rammp_feeding import wrist_calibration as wc
        WC = cfg.perception.wrist_calibration
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = g.rodrigues([0.0, 0.0, math.pi]), [0.02, 0.05, -0.10]
        R = g.rot("y", 90.0)                                      # the utensil level, pointing along the base's +x
        depth = -0.10 + float(cfg.utensil.camera_to_tip_m)
        nx, ny = (int(n) for n in WC.squares)
        for face in (1.0, -1.0):
            B = np.eye(4)
            B[:3, :3] = g.rot("y", -90.0 * face)                  # its z along the base's -x or +x
            B[:3, 3] = [0.95, 0.0, 0.25]
            centre = B[:3, :3] @ [nx * float(WC.square_m) / 2, ny * float(WC.square_m) / 2, 0.0] + B[:3, 3]
            pts = wc.fork_poses(B, X, R, np.array([0.6, 0.0, 0.4]))
            tips = [p + R @ [0, 0, depth] for p in pts]
            np.testing.assert_allclose(tips[0], centre - [float(WC.fork_height_m), 0, 0], atol=1e-9)
            np.testing.assert_allclose([t[0] for t in tips], centre[0] - float(WC.fork_height_m), atol=1e-9)
            self.assertEqual(sorted(np.round(np.linalg.norm(p - pts[0]), 6) for p in pts[1:]), [float(WC.fork_shift_m)] * 4)

    def test_no_board_beyond_the_tips_is_refused(self):
        """The fork drawn the same in every frame, the background changing except just beyond its tips (white table
        there, as when the board lies elsewhere): refused rather than a tip read off the still table."""
        from PIL import Image, ImageDraw
        from rammp_feeding import wrist_calibration as wc
        from rammp_feeding.camera import CameraModel, Intrinsics
        k = Intrinsics(607.3, 607.4, 323.8, 244.7, 640, 480)
        cam = CameraModel(k, k, np.eye(4))
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = g.rodrigues([0.03, -0.02, math.pi]), [0.023, 0.050, -0.103]
        Xi = np.linalg.inv(X)

        def px(z):
            return cam.pixel(Xi[:3, :3] @ np.array([0.0, 0.0, z]) + Xi[:3, 3])
        rng = np.random.default_rng(5)
        frames = []
        for _ in range(7):
            im = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
            d = ImageDraw.Draw(im)
            d.ellipse([px(0.13)[0] - 40, px(0.13)[1] - 40, px(0.13)[0] + 40, px(0.13)[1] + 40], fill=(240, 240, 240))
            d.line([px(-0.03), px(0.11)], fill=(230, 230, 230), width=14)
            frames.append(np.asarray(im))
        self.assertIsNone(wc.fork_in_image(frames, X, cam))

    def test_the_printed_board_is_found_at_its_size(self):
        """The board's own image, as a camera 0.4 m straight above it would see it: every corner found, 0.4 m away, and
        the depth check reads the print's scale; and the sheet to print is a PDF."""
        from rammp_feeding import wrist_calibration as wc
        from rammp_feeding.camera import CameraModel, Intrinsics
        nx, ny = (int(n) for n in cfg.perception.wrist_calibration.squares)
        px_per_m, margin = 4000.0, 40
        sq = float(cfg.perception.wrist_calibration.square_m)
        w, h = int(round(nx * sq * px_per_m)), int(round(ny * sq * px_per_m))
        img = wc.board().generateImage((w + 2 * margin, h + 2 * margin), marginSize=margin, borderBits=1)
        f = px_per_m * 0.4
        cam = CameraModel(*[Intrinsics(f, f, margin, margin, w + 2 * margin, h + 2 * margin)] * 2, np.eye(4))
        rgb = np.dstack([img] * 3)
        C, n = wc.board_pose(cam, rgb)
        self.assertEqual(n, (nx - 1) * (ny - 1))
        self.assertAlmostEqual(C[2, 3], 0.4, delta=0.001)
        flat = np.ones(img.shape, np.uint16)                 # the depth of the board's plane, 0.4 m away
        self.assertAlmostEqual(wc.depth_scale(cam, 400 * flat, rgb, C), 1.0, delta=0.005)
        self.assertAlmostEqual(wc.depth_scale(cam, 364 * flat, rgb, C), 0.91, delta=0.005)   # printed at 91 %
        p = WORK / "charuco_board.pdf"
        wc.board_pdf(p)
        self.assertTrue(p.read_bytes().startswith(b"%PDF"))


class SceneCalibration(unittest.TestCase):
    def test_the_scene_camera_through_the_board(self):
        """The board on the table, seen by the scene camera from a known pose and by the wrist camera from
        calibrate-wrist's poses (a known mount, each view 0.5 mm and 0.1 deg off): the scene camera's pose again."""
        from rammp_feeding import scene_camera as sc_
        from rammp_feeding import wrist_calibration as wc
        arm = Arm(FakeRobot(Scene(), scene.captured("home")))
        T, R = arm.tool(scene.captured("home"))
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = g.rodrigues([0.03, -0.02, math.pi]), [0.023, 0.050, -0.103]
        B = np.eye(4)
        B[:3, :3], B[:3, 3] = g.rodrigues([0.0, 0.0, 0.4]), T + np.array([0.03, -0.12, -0.2])
        E = np.eye(4)                                       # base <- the scene camera's link frame
        E[:3, :3], E[:3, 3] = g.rodrigues([0.1, 0.2, 2.5]), [0.6, -0.5, 0.12]
        L = np.eye(4)                                       # its link <- its colour optical frame (its driver's)
        L[:3, :3], L[:3, 3] = g.rodrigues([-math.pi / 2, 0.0, 0.0]) @ g.rodrigues([0.0, -math.pi / 2, 0.0]), [0.0, 0.015, 0.0]
        caps, rng = [], np.random.default_rng(1)          # its own noise, whatever ran before
        for Tk, Rk in wc.poses(T + np.array([0.0, 0.0, 0.1]), R):
            G = np.eye(4)
            G[:3, :3], G[:3, 3] = Rk, Tk
            Cw = np.linalg.inv(G @ X) @ B
            Cw[:3, :3] = g.rodrigues(rng.normal(0.0, math.radians(0.1), 3)) @ Cw[:3, :3]
            Cw[:3, 3] += rng.normal(0.0, 0.0005, 3)
            caps.append((Rk, Tk, Cw, None))
        Bm, spread_m, _ = wc.board_in_base(caps, X)
        self.assertLess(spread_m, float(cfg.perception.wrist_calibration.max_spread_m))
        Es = sc_.camera_in_base(Bm, np.linalg.inv(E @ L) @ B, L)
        self.assertLess(np.linalg.norm(Es[:3, 3] - E[:3, 3]), float(cfg.perception.wrist_calibration.max_spread_m))
        self.assertLess(math.degrees(np.linalg.norm(g.rot_log(Es[:3, :3] @ E[:3, :3].T))), 0.5)



class Node(unittest.TestCase):
    """What the capability engine (rammp_feeding/engine.py) relies on, without ROS."""

    def test_with_the_record_off_nothing_is_written(self):
        from rammp_feeding import record
        from rammp_feeding.config import runs_dir
        was, before = cfg["record"]["enabled"], sorted(runs_dir().rglob("*"))
        cfg["record"]["enabled"] = False
        try:
            record.end_session()
            self.assertIsNone(record.session("off"))
            self.assertIsNone(record.bite())
            self.assertIsNone(record.stage("perceive"))
            self.assertIsNone(record.here())
            record.event("x", a=1)
            self.assertIsNone(record.save_arrays("y", a=[1.0]))
            record.save_json(record.stage("s"), "f.json", {})
            record.save_image(record.here(), "f.jpg", np.zeros((2, 2, 3), np.uint8))
            with self.assertRaises(FileNotFoundError):
                record.latest_bite()
            self.assertEqual(sorted(runs_dir().rglob("*")), before)
        finally:
            cfg["record"]["enabled"] = was
            record.end_session()

    def test_the_nodes_parameters_select_the_sites_profiles(self):
        from rammp_feeding import config
        env = dict(os.environ)
        try:
            config.apply_parameters(dict(state_dir=str(state_dir()), runs_dir=str(WORK / "runs"), record=True,
                                         camera_profile="oak_d_pro", scene_camera_profile="oak_d_pro_w",
                                         config="delivery.stop_m=0.09"))
            self.assertEqual((cfg.profiles.camera, cfg.profiles.scene_camera), ("oak_d_pro", "oak_d_pro_w"))
            self.assertEqual(cfg.camera.streams.depth_info_topic, "/wrist_camera/color/camera_info")
            self.assertEqual(cfg.scene_camera.streams.depth_topic, "/scene_camera/depth/image_rect_raw")
            self.assertEqual(cfg.scene_camera.pose_from, "platform")
            self.assertAlmostEqual(float(cfg.delivery.stop_m), 0.09)
            self.assertIs(cfg.record.enabled, True)
        finally:
            os.environ.clear()
            os.environ.update(env)
            config.reload()
        self.assertEqual(cfg.profiles.camera, "realsense_d405")

    def test_record_false_leaves_the_record_to_the_config_layers(self):
        """The node's record parameter at false (its default) does not override a kit preset's record.enabled."""
        from rammp_feeding import config
        env = dict(os.environ)
        try:
            os.environ["RAMMP_SET"] = "record.enabled=true"            # (as a config layer would)
            config.apply_parameters(dict(state_dir=str(state_dir()), runs_dir=str(WORK / "runs"), record=False,
                                         camera_profile="", scene_camera_profile="", config=""))
            self.assertNotIn("record.enabled=false", os.environ["RAMMP_SET"])
            self.assertIs(cfg.record.enabled, True)
        finally:
            os.environ.clear()
            os.environ.update(env)
            config.reload()

    def test_the_robots_own_tf_places_the_scene_camera(self):
        from rammp_feeding import scene_camera as sc_
        from rammp_feeding.config import Cfg

        class Tf:
            published = []

            def transform(self, target, source, wait_s=3.0):
                T = np.eye(4)
                T[:3, 3] = [0.1, -0.5, 0.4]
                return T if (target, source) == (str(cfg.arm.base_frame), "scene_camera") else None

            def publish_static(self, *a):
                self.published.append(a)
        was = sc_.SC
        sc_.SC = Cfg(dict(was, pose_from="platform", link_frame="scene_camera"))
        f = state_dir() / "scene_extrinsic.json"
        existed = f.exists()
        try:
            f.write_text(json.dumps(dict(xyz=[0, 0, 0], quat_xyzw=[0, 0, 0, 1])))
            T, source = sc_.extrinsic(Tf())
            self.assertEqual(list(T[:3, 3]), [0.1, -0.5, 0.4])
            self.assertIn("tf_static", source)
            sc_.publish(Tf())
            self.assertEqual(Tf.published, [], "our pose published over the robot's own")
            with self.assertRaises(RuntimeError):
                sc_.calibrate(Tf(), None)
        finally:
            sc_.SC = was
            if not existed:
                f.unlink()

    def test_the_planners_world_file_is_written_only_when_it_changes(self):
        from rammp_feeding import config
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        p = Path(str(cfg.planner.world_file)).expanduser()
        old_via = cfg.planner.get("world_via", None)
        config._set(cfg, "planner.world_via", "file")
        try:
            scene.push_world(robot)
            m0 = p.stat().st_mtime_ns
            time.sleep(0.02)
            scene.push_world(robot)
            self.assertEqual(p.stat().st_mtime_ns, m0, "rewritten unchanged")
            try:
                scene.measured_mouth([-0.6, 0.3, 0.4])
                scene.push_world(robot)
                self.assertNotEqual(p.stat().st_mtime_ns, m0, "not written when it changed")
            finally:
                scene.measured_mouth(None)
            self.assertEqual(len(robot.worlds), 3, "the planner not told every time")
        finally:
            config._set(cfg, "planner.world_via", old_via)

    def test_a_camera_keeps_a_few_frames_undecoded_and_sees_a_cancel(self):
        from types import SimpleNamespace
        from rammp_feeding.ros import Camera

        def depth(v):
            return SimpleNamespace(encoding="16UC1", height=2, width=3, data=np.full(6, v, np.uint16).tobytes())
        cam, t0 = Camera("/c", "/d", keep=30), time.time()
        for v in range(40):
            cam.on_depth(depth(v + 1))
        self.assertEqual(len(cam.depth), 30)
        self.assertIsInstance(cam.depth[-1][1], SimpleNamespace, "decoded as it arrived")
        self.assertTrue((cam.depth_median(5, t0) == 13).all())
        polls = []

        def check():
            polls.append(1)
            if len(polls) > 2:
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            Camera("/c", "/d", check=check).frame(wait_s=5.0)

class FlatbotPortability(unittest.TestCase):
    def test_chain_reads_arm_tool_frame_from_urdf_including_sensor_puck(self):
        from rammp_feeding.kinematics import Chain
        c_lvl = Chain(ROOT / "tests" / "arm_level.urdf")
        c_fb = Chain(ROOT / "tests" / "arm_flatbot.urdf")
        self.assertTrue(np.allclose(c_lvl.tool_from_flange_m, [0.0, 0.0, 0.120]))
        self.assertTrue(np.allclose(c_fb.tool_from_flange_m, [0.0, 0.0, 0.134]))
        q = [0.0] * 7
        poses = c_fb.link_poses(q)
        self.assertIn("arm_sensor_puck_link", poses)
        self.assertIn("arm_robotiq_85_base_link", poses)
        self.assertTrue(np.allclose(poses["arm_tool_frame"][:3, 3], c_fb.fk(q)[0]))

    def test_held_exempt_allows_non_feeding_contact_zones(self):
        from unittest import mock
        from rammp_feeding.arm import Held

        class Cup(Held):
            name = "the cup"
            camera = False
            tip_in_tool = np.array([0.0, 0.0, 0.05])
            max_tilt_deg = 180.0

            def spheres(self, arm, carrying):
                return [[0.0, 0.0, 0.05, 0.04]]

            def boxes(self):
                return (np.array([[0.5, 0.0, 0.2]]), np.array([np.eye(3)]), np.array([[0.3, 0.3, 0.025]]), ["table"])

            def exempt(self, inside):
                return [], tuple("table" for k in inside if k == "table")

        robot = FakeRobot(Scene(), scene.captured("home"))
        arm = Arm(robot, held=Cup())
        # Move from q0 (clear of box) to q1 (sphere inside box): non-exempt refuses, inside=("table",) passes
        q0 = arm.q()
        T0, R0 = arm.tool(q0)
        q1 = arm.ik(T0 - np.array([0.0, 0.0, 0.06]), R0, q0)
        self.assertIsNotNone(q1)
        T1, R1 = arm.tool(q1)
        p = [q0, q1]
        with mock.patch.object(Cup, "boxes", return_value=(
                np.array([T1 + R1 @ np.array([0.0, 0.0, 0.05])]), np.array([np.eye(3)]),
                np.array([[0.03, 0.03, 0.02]]), ["table"])):
            with self.assertRaises(MoveError):
                arm.check_world(p, "into table")
            arm.check_world(p, "set down", inside=("table",))

    def test_user_obstacles_orient_behind_approach_axis(self):
        m = np.array([0.0, 0.0, 0.5])
        o_def = scene.user_obstacles(m)
        self.assertTrue(np.allclose(o_def[0]["position"], [-0.09, 0.0, 0.55]))
        o_y = scene.user_obstacles(m, approach_axis=[0.0, -1.0, 0.0])
        self.assertTrue(np.allclose(o_y[0]["position"], [0.0, -0.09, 0.55]))

    def test_certify_flatbot_urdf_with_sensor_puck(self):
        from rammp_feeding.certify import SiteSpec, WorldCollider, certify_fork_holder, certify_home
        from rammp_feeding.kinematics import Chain
        kin = Chain(ROOT / "tests" / "arm_flatbot.urdf")
        col = WorldCollider(kin)
        spec = SiteSpec()
        h = certify_home(kin, col, spec, fork_level=True)
        self.assertTrue(h["ok"], h)
        self.assertGreaterEqual(h["margin_deg"], spec.min_margin_deg)
        fk = certify_fork_holder(kin, col, spec, quick=True)
        self.assertTrue(fk["ok"], fk)
        self.assertGreaterEqual(fk["margin_deg"], spec.min_margin_deg)


class FirstSample(unittest.TestCase):
    """A fresh process's first /joint_states (and /ee_state): DDS discovery took 0.4-1.7 s in the twin (once 2.4 s), and
    the 2 s wait every read had made `rammp touch-table` fail at its first read. The first sample after the Robot is made
    waits ros.first_sample_s (10 s); every later read keeps 2 s, fresh under 0.5 s."""

    def robot(self):
        import threading
        from rammp_feeding.ros import Robot
        r = object.__new__(Robot)                     # (its state and reads, no rclpy: the callbacks fed by hand)
        r.check, r._lock, r._joint, r._ee, r._made = (lambda: None), threading.Lock(), None, None, time.time()
        r._subscribe_ee = lambda: None
        return r

    def later(self, s, fn):
        import threading
        threading.Timer(s, fn).start()

    def test_the_first_joint_sample_waits_past_2_s(self):
        from rammp_feeding.ros import RobotError
        r = self.robot()
        self.later(2.4, lambda: setattr(r, "_joint", (time.time(), np.zeros(7), np.zeros(7))))
        t0 = time.time()
        r.joint_sample()                                   # (the twin's slowest: 2.4 s)
        self.assertGreater(time.time() - t0, 2.3)
        r._joint = (time.time() - 1.0, np.zeros(7), np.zeros(7))   # (stale: the arm node gone)
        t0 = time.time()
        with self.assertRaisesRegex(RobotError, "no fresh /joint_states in 2.0 s"):
            r.joint_sample()                               # (later reads: 2 s as before)
        self.assertLess(time.time() - t0, 2.5)

    def test_no_first_joint_sample_by_first_sample_s(self):
        from rammp_feeding.ros import RobotError
        r = self.robot()
        r._made = time.time() - 9.0                        # (made 9 s ago: 1 s of the 10 left)
        t0 = time.time()
        with self.assertRaisesRegex(RobotError, "no fresh /joint_states"):
            r.joint_sample()
        self.assertLess(time.time() - t0, 2.5)

    def test_the_first_force_estimate_waits_past_its_1_s(self):
        r = self.robot()
        self.later(1.5, lambda: setattr(r, "_ee", (time.time(), np.zeros(6))))
        t0 = time.time()
        r.ee_wrench(0.1)
        self.assertGreater(time.time() - t0, 1.4)


class PlannerBaseLayers(unittest.TestCase):
    """The world we push lists the robot world's own layers again (planner.base_layers: the floor), as the kitchen
    engines' planner_base_layers do: set_world replaces the planner's world.yaml, floor and all."""

    def push(self, layers):
        from rammp_feeding import config
        old = cfg.planner.get("base_layers", None)
        old_via = cfg.planner.get("world_via", None)
        config._set(cfg, "planner.base_layers", layers)
        config._set(cfg, "planner.world_via", "file")
        sent = []
        robot = type("R", (), {"set_world": lambda self, path: sent.append(path)})()
        try:
            scene.write_world(robot, {"base_frame": "arm_mount", "obstacles": []})
        finally:
            config._set(cfg, "planner.base_layers", old)
            config._set(cfg, "planner.world_via", old_via)
        import yaml
        return yaml.safe_load(Path(sent[-1]).read_text())

    def test_the_floor_listed_by_default(self):
        self.assertEqual(cfg.planner.base_layers, ["/config/robot/curobo/layer_mebot_floor.yaml"])
        self.assertEqual(self.push(["/config/robot/curobo/layer_mebot_floor.yaml"])["layers"],
                         ["/config/robot/curobo/layer_mebot_floor.yaml"])

    def test_none_lists_none(self):
        self.assertNotIn("layers", self.push([]))


class CliHomeHeld(unittest.TestCase):
    """Snorlax 2026-12-05: `rammp home` with nothing held (utensil_state.json holding false) modelled the fork and was
    refused just above the holder ("the path takes the utensil within -42 mm of fork_stand"). It now takes what the
    gripper holds as pick-fork and the jog commands do (jog.held): the empty gripper (AtStand) when the fork is on its
    stand, the fork when it is held."""

    def run_home(self, holding):
        from unittest import mock
        from rammp_feeding import cli, fork
        from rammp_feeding.config import _set
        robot = FakeRobot(Scene(), scene.captured("home"))
        seen = []
        old = cfg.get("utensil.pick.use", False)
        _set(cfg, "utensil.pick.use", True)
        self.addCleanup(_set, cfg, "utensil.pick.use", old)
        fork.save_state(dict(holding=holding, stand=dict(centre=[0.4, 0.2, 0.2], long_axis=[1.0, 0.0, 0.0], size_m=[0.03, 0.01])))
        with mock.patch.object(cli, "_robot", lambda: robot), \
                mock.patch.object(Arm, "travel", autospec=True, side_effect=lambda arm_, *a, **k: seen.append(arm_.held)):
            self.assertEqual(cli.main(["home"]), 0)
        return seen

    def test_home_with_the_fork_on_its_stand_is_the_empty_gripper(self):
        from rammp_feeding import fork
        held = self.run_home(False)
        self.assertIsInstance(held[0], fork.AtStand)
        self.assertFalse(held[0].fork)

    def test_home_holding_the_fork_is_the_meals_fork(self):
        self.assertEqual(self.run_home(True), [None])



class WayBackViaLook(unittest.TestCase):
    def test_the_way_back_refused_by_our_floor_goes_up_to_fork_look_first(self):
        """2026-12-07 campaign zf05 r0095: every plan of the way back over the holder from food_detect_start took the
        tip under our floor (the planner does not see the fork), 11 of 20 runs left the fork held. Up to fork_look
        first, then once more; any other refusal raised as it came."""
        from unittest import mock
        from rammp_feeding import fork
        from rammp_feeding.arm import PlanError
        floor = PlanError("back over the holder: the path takes the fork tip to z 0.231 at (0.530, -0.177), under the "
                          "floor there (0.231) -- not moving")
        arm, calls = mock.Mock(), []
        arm.q.return_value = [0.0] * 7
        move = mock.Mock(side_effect=[floor, None])
        with mock.patch.object(fork.scene, "captured", return_value=[1.0] * 7), \
                mock.patch("rammp_feeding.cli.home_tilt_cap", return_value=None):
            fork._or_via_look(arm, move)
            self.assertEqual(move.call_count, 2)
            self.assertEqual(arm.travel.call_args[0][1], "up to fork_look first")
            other = mock.Mock(side_effect=PlanError("back over the holder: IK_FAIL -- not moving"))
            arm.travel.reset_mock()
            with self.assertRaisesRegex(PlanError, "IK_FAIL"):
                fork._or_via_look(arm, other)
            arm.travel.assert_not_called()

if __name__ == "__main__":
    unittest.main(verbosity=1)
