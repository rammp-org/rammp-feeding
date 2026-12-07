"""The motion switches, offline: motion.free_space.retime (every planned path re-timed along its own waypoints under the
engine's caps, arm.optimal_timing) and delivery.swing_to_joints (the swing planned to the delivery look's captured
joints). Both off by default, and with them off the swing and every planned move are timed and planned as before. The
re-timing over the 18 logged Snorlax cuRobo paths (tests/data/snorlax_planned_paths.npz) and random paths: the same
waypoints, every joint under its speed and acceleration caps as the arm runs them, from rest to rest; each fall-back.
(python3 tests/unit_motion.py)"""

from __future__ import annotations

import math
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from fixture import ROOT  # noqa: E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import arm as arm_mod, config, record, scene  # noqa: E402
from rammp_feeding import geometry as g  # noqa: E402
from rammp_feeding.arm import Arm, MoveError, PlanError, optimal_timing, planner_timing, smooth_timing  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402
from rammp_feeding.geometry import joint_delta  # noqa: E402
from unit_test import site  # noqa: E402

RNG = np.random.default_rng(11)
PATHS = np.load(ROOT / "tests" / "data" / "snorlax_planned_paths.npz")
LOGGED = [PATHS["path_%02d" % k] for k in range(len(PATHS["names"]))]
V, A = 61.0, 45.0                                           # the engine's own caps (free_space.dps under the joint cap)
RT = cfg["motion"]["free_space"]["retime"]
CV, CA = float(RT["carrying_dps"]), float(RT["carrying_accel_dps2"])
MOTION = {"motion.free_space.retime.use": True, "delivery.swing_to_joints.use": True}
RETIMED: list = []                                          # (vmax, amax, seconds) of every re-timed planned move


def watch_timing(robot) -> None:
    """For a whole scenario with MOTION on (tests/test_bite.py --motion): every planned path's re-timing checked as it
    is made -- no fall-back, the waypoints kept, under the caps it was given."""
    real = arm_mod.optimal_timing

    def checked(pos, vmax, amax):
        got = real(pos, vmax, amax)
        assert got is not None, "a planned path fell back to the planner's timing"
        P, dt = np.array(got[0]), np.array(got[1])
        assert np.allclose(P, unwrapped(pos), atol=1e-9), "a re-timed path's waypoints changed"
        vp, ap, _ = as_run(P, dt)
        assert vp <= np.min(vmax) * (1 + 1e-6) and ap <= amax * (1 + 1e-6), "re-timed over its caps: %.1f, %.1f" % (vp, ap)
        RETIMED.append((float(np.min(vmax)), float(amax), float(dt.sum())))
        return got
    arm_mod.optimal_timing = checked


@contextmanager
def setting(values: dict):
    """Config keys set for a block, put back after."""
    old = {k: cfg.get(k, KeyError) for k in values}
    for k, v in values.items():
        config._set(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            config._set(cfg, k, v) if v is not KeyError else None


def as_run(P, dt):
    """Per joint, the peak speed and acceleration of waypoints P run with segment durations dt as the arm runs them --
    the speed held over a segment, from rest and back to rest -- computed here, not by the module."""
    P, dt = np.asarray(P, float), np.asarray(dt, float)
    vel = np.diff(P, axis=0) / dt[:, None]
    full = np.concatenate([np.zeros((1, P.shape[1])), vel, np.zeros((1, P.shape[1]))])
    half = np.concatenate([[dt[0] / 2], (dt[:-1] + dt[1:]) / 2, [dt[-1] / 2]])
    acc = np.diff(full, axis=0) / half[:, None]
    return np.abs(vel).max(), np.abs(acc).max(), vel


def random_path() -> np.ndarray:
    """A planner-like path: a smooth random curve in the joints (some joints still, some turning back, one crossing
    +-180), sampled unevenly, slow near its ends, sometimes with repeated waypoints."""
    n = int(RNG.integers(20, 400))
    u = np.sort(RNG.uniform(0, 1, n))
    u = np.concatenate([[0.0], 0.5 - 0.5 * np.cos(np.pi * u), [1.0]])    # (dense near the ends, as a timed path is)
    P = np.zeros((len(u), 7))
    for j in range(7):
        if RNG.uniform() < 0.15:
            P[:, j] = RNG.uniform(-100, 100)                               # still
            continue
        span = RNG.uniform(-150, 150)
        wig = sum(RNG.normal(0, 15) * np.sin(np.pi * (k + 1) * u) for k in range(int(RNG.integers(0, 4))))
        P[:, j] = RNG.uniform(-170, 170) + span * u + wig
    if RNG.uniform() < 0.3:
        k = int(RNG.integers(1, len(P) - 1))
        P = np.insert(P, k, P[k], axis=0)                                  # a repeated waypoint
    return np.array([g.fold(q) for q in P])                                # (wrapped, as a planner's joints may be)


def unwrapped(pos):
    P = [np.asarray(pos[0], float)]
    for q in pos[1:]:
        d = joint_delta(P[-1], q)
        if np.abs(d).max() > 1e-6:
            P.append(P[-1] + d)
    return np.array(P)


class Retiming(unittest.TestCase):
    def check(self, pos, got, vmax, amax):
        P, dt = np.array(got[0]), np.array(got[1])
        np.testing.assert_allclose(P, unwrapped(pos), atol=1e-9)           # the same waypoints, repeats dropped
        self.assertTrue(np.all(dt > 0) and np.all(np.isfinite(dt)))
        vp, ap, vel = as_run(P, dt)
        self.assertLessEqual(vp, vmax * (1 + 1e-6))
        self.assertLessEqual(ap, amax * (1 + 1e-6))
        self.assertLessEqual(np.abs(vel[0]).max(), amax * dt[0] / 2 * (1 + 1e-6))     # from rest ...
        self.assertLessEqual(np.abs(vel[-1]).max(), amax * dt[-1] / 2 * (1 + 1e-6))   # ... to rest

    def test_the_logged_paths_keep_their_waypoints_and_the_caps(self):
        """Every logged Snorlax path re-times (no fall-back), on its own waypoints, under the caps and the carrying
        caps, from rest to rest; in all about 60% of the time they ran (planner_timing's stretch)."""
        total = 0.0
        for k, P in enumerate(LOGGED):
            for vmax, amax in ((V, A), (CV, CA)):
                got = optimal_timing(P, vmax, amax)
                self.assertIsNotNone(got, PATHS["names"][k])
                self.check(P, got, vmax, amax)
            total += sum(optimal_timing(P, V, A)[1])
        ran = float(PATHS["ran_s"].sum())
        self.assertAlmostEqual(ran, 123.6, delta=0.1)
        self.assertLess(total, 0.65 * ran)

    def test_random_paths_never_pass_the_caps(self):
        """300 random paths at random caps: whatever it returns keeps the waypoints and the caps; nearly all re-time."""
        failed = 0
        for _ in range(300):
            P = random_path()
            vmax = RNG.uniform(10, 80, 7) if RNG.uniform() < 0.3 else float(RNG.uniform(10, 80))
            amax = float(RNG.uniform(10, 80))
            got = optimal_timing(P, vmax, amax)
            if got is None:
                failed += 1
                continue
            self.check(P, got, np.min(vmax), amax) if np.ndim(vmax) == 0 else self._check_per_joint(P, got, vmax, amax)
        self.assertLess(failed, 10)

    def _check_per_joint(self, pos, got, vmax, amax):
        P, dt = np.array(got[0]), np.array(got[1])
        np.testing.assert_allclose(P, unwrapped(pos), atol=1e-9)
        vel = np.diff(P, axis=0) / dt[:, None]
        self.assertTrue(np.all(np.abs(vel) <= np.asarray(vmax) * (1 + 1e-6)))
        self.assertLessEqual(as_run(P, dt)[1], amax * (1 + 1e-6))

    def test_faster_than_the_even_stretch_and_never_over_it_where_that_is_optimal(self):
        """A joint line timed as the planner would (evenly): the even stretch is already a trapezoid's worst case;
        re-timed, it is no slower than planner_timing's and under the same caps."""
        a, b = np.zeros(7), np.array([90.0, -40, 30, 0, 10, -60, 120])
        pos = np.array([a + (b - a) * (0.5 - 0.5 * math.cos(math.pi * k / 100)) for k in range(101)])
        stretched = planner_timing(pos, np.linspace(0, 2, 101), V, A)
        got = optimal_timing(pos, V, A)
        self.check(pos, got, V, A)
        self.assertLess(sum(got[1]), sum(stretched[1]))

    def test_numerical_failures_return_none(self):
        P = LOGGED[0].copy()
        self.assertIsNone(optimal_timing(P[:2], V, A))                     # too few waypoints
        self.assertIsNone(optimal_timing([P[0]] * 10, V, A))               # no length
        self.assertIsNone(optimal_timing(P, 0.0, A))                       # no caps
        self.assertIsNone(optimal_timing(P, V, -1.0))
        bad = P.copy()
        bad[5, 2] = np.nan
        self.assertIsNone(optimal_timing(bad, V, A))
        with mock.patch("scipy.interpolate.CubicSpline", side_effect=ValueError("singular")):
            self.assertIsNone(optimal_timing(P, V, A))
        with setting({"motion.free_space.retime.max_stretch": 1.0}), \
                mock.patch.object(arm_mod, "timing_peaks", lambda P, dt: (np.full(7, 1e3), np.full(7, 1e5))):
            self.assertIsNone(optimal_timing(P, V, A))                     # over the caps past max_stretch


def at_overlook():
    sc = Scene()
    site(sc)
    robot = FakeRobot(sc, scene.captured("deliver"))
    scene.measured_mouth(None)
    arm = Arm(robot)
    robot.raw = np.radians(scene.overlook_joints(arm))
    return robot, arm


def sent(robot) -> tuple[np.ndarray, np.ndarray]:
    """The last trajectory sent: (positions deg, times s)."""
    return np.degrees(robot.goals[-1]["positions"]), np.asarray(robot.goals[-1]["times"])


class Travel(unittest.TestCase):
    """Arm.travel's timing with the switch off and on, on the fake robot (its planner: a joint line, evenly timed)."""

    def setUp(self):
        record.event = mock.MagicMock(wraps=record.event)
        self.addCleanup(setattr, record, "event", record.event._mock_wraps)

    def travel(self, **kw):
        robot, arm = at_overlook()
        planned = {}
        plan = robot.plan_joints
        robot.plan_joints = lambda q, goal, t: planned.setdefault("p", plan(q, goal, t))
        arm.travel(scene.captured("deliver"), "swing to the user", tilt_cap=float(cfg.delivery.swing_max_tilt_deg),
                   **kw)
        pos, times = planned["p"]
        i = next(i for i, m in enumerate(robot.goals) if len(m["positions"]) > 10)        # (the path, not a settle)
        return robot, arm, pos, times, np.degrees(robot.goals[i]["positions"]), robot.goals[i]

    def test_off_the_planners_timing_stretched_as_before(self):
        self.assertFalse(cfg.motion.free_space.retime.use)
        robot, arm, pos, times, P, goal = self.travel(carrying=True)
        want = planner_timing(pos, times, V, A)
        np.testing.assert_allclose(np.diff(goal["times"]), want[1], rtol=1e-9)
        np.testing.assert_allclose(P - P[0], np.array(want[0]) - want[0][0], atol=1e-9)

    def test_on_the_same_waypoints_faster_and_under_the_caps(self):
        off = self.travel()[5]["times"][-1]
        with setting({"motion.free_space.retime.use": True}):
            robot, arm, pos, times, P, goal = self.travel()
        np.testing.assert_allclose(P - P[0], unwrapped(pos) - pos[0], atol=1e-9)
        vp, ap, _ = as_run(P, np.diff(goal["times"]))
        self.assertLessEqual(vp, V * (1 + 1e-6))
        self.assertLessEqual(ap, A * (1 + 1e-6))
        self.assertLess(goal["times"][-1], off)
        self.assertLess(g.max_step(arm.q(), scene.captured("deliver")), 0.1)

    def test_on_carrying_under_the_carrying_caps(self):
        with setting({"motion.free_space.retime.use": True}):
            free = self.travel()[5]["times"][-1]
            robot, arm, pos, times, P, goal = self.travel(carrying=True)
        vp, ap, _ = as_run(P, np.diff(goal["times"]))
        self.assertLessEqual(vp, CV * (1 + 1e-6))
        self.assertLessEqual(ap, CA * (1 + 1e-6))
        self.assertGreater(goal["times"][-1], free)                       # (slower than the same move not carrying)
        self.assertLess(CV, V)
        self.assertLess(CA, A)

    def test_on_a_failure_times_it_as_before_and_says_so(self):
        robot0, arm0, pos0, times0, P0, goal0 = self.travel(carrying=True)
        with setting({"motion.free_space.retime.use": True}), \
                mock.patch.object(arm_mod, "optimal_timing", return_value=None), self.assertLogs("rammp", "WARNING"):
            robot, arm, pos, times, P, goal = self.travel(carrying=True)
        np.testing.assert_allclose(goal["times"], goal0["times"], rtol=1e-9)
        self.assertIn("retime_fallback", [c.args[0] for c in record.event.call_args_list])

    def test_on_without_planner_times_the_same_fall_back(self):
        """No usable planner times and no re-timing either: smooth_timing through the thinned path, as before."""
        robot, arm = at_overlook()
        with setting({"motion.free_space.retime.use": True}), \
                mock.patch.object(arm_mod, "optimal_timing", return_value=None):
            pos = [list(p) for p in np.linspace(arm.q(), scene.captured("deliver"), 31)]
            got = arm.time_path(pos, np.zeros(31), pos[::3] + [pos[-1]], "x")
        want = smooth_timing(pos[::3] + [pos[-1]], V, A, float(cfg.motion.trajectory_sample_s))
        np.testing.assert_allclose(got[1], want[1])


class SwingToJoints(unittest.TestCase):
    def setUp(self):
        record.event = mock.MagicMock(wraps=record.event)
        self.addCleanup(setattr, record, "event", record.event._mock_wraps)

    def spy(self, robot):
        asked = []
        pj, pp = robot.plan_joints, robot.plan_pose
        robot.plan_joints = lambda *a, **k: asked.append("joints") or pj(*a, **k)
        robot.plan_pose = lambda *a, **k: asked.append("pose") or pp(*a, **k)
        return asked

    def events(self, kind):
        return [c.kwargs for c in record.event.call_args_list if c.args and c.args[0] == kind]

    def test_off_to_the_pose_as_before(self):
        from rammp_feeding.deliver import swing
        self.assertFalse(cfg.delivery.swing_to_joints.use)
        robot, arm = at_overlook()
        asked = self.spy(robot)
        swing(arm)
        self.assertEqual(asked, ["pose"])
        self.assertEqual(self.events("swing_goal"), [])

    def test_on_to_the_joints_exactly_and_the_same_camera_view(self):
        """To the captured joints: ends on them (no settle), the tool -- and so the wrist camera -- where the captured
        look has it, and where the pose swing leaves it."""
        from rammp_feeding.deliver import swing
        robot, arm = at_overlook()
        asked = self.spy(robot)
        swing(arm)                                                     # (off: to the pose)
        cam_pose = scene.camera_pose(arm)
        n_pose = len(robot.moves)
        robot, arm = at_overlook()
        asked = self.spy(robot)
        with setting({"delivery.swing_to_joints.use": True}):
            swing(arm)
        self.assertEqual(asked, ["joints"])
        self.assertLess(g.max_step(arm.q(), scene.captured("deliver")), 0.05)
        T, R = scene.camera_pose(arm)
        Tc, Rc = scene.camera_pose(arm, scene.captured("deliver"))
        np.testing.assert_allclose(T, Tc, atol=1e-9)
        np.testing.assert_allclose(R, Rc, atol=1e-9)
        self.assertLess(np.linalg.norm(T - cam_pose[0]), float(cfg.motion.near_pose_m))
        self.assertLess(np.degrees(np.linalg.norm(g.rot_log(R @ cam_pose[1].T))), float(cfg.motion.near_pose_deg))
        self.assertLessEqual(len(robot.moves), n_pose)
        self.assertEqual(self.events("swing_goal")[-1]["goal"], "joints")

    def test_on_too_near_a_limit_to_the_pose_logged(self):
        from rammp_feeding.deliver import swing
        robot, arm = at_overlook()
        asked = self.spy(robot)
        margin = arm.margin(scene.captured("deliver"))
        with setting({"delivery.swing_to_joints.use": True, "delivery.swing_to_joints.margin_deg": margin + 1.0}), \
                self.assertLogs("rammp", "INFO") as logs:
            swing(arm)
        self.assertEqual(asked, ["pose"])
        self.assertTrue(any("to its pose" in m and "from a limit" in m for m in logs.output))
        self.assertEqual(self.events("swing_goal")[-1]["goal"], "pose")

    def test_on_the_planner_refusing_the_joints_to_the_pose_nothing_moved_first(self):
        from rammp_feeding.deliver import swing
        robot, arm = at_overlook()
        asked = self.spy(robot)
        n = len(robot.moves)

        def refuse(*a, **k):
            asked.append("joints")
            raise RuntimeError("cuRobo found no collision-free path: GOAL_IN_LIMIT_MARGIN")
        robot.plan_joints = refuse
        with setting({"delivery.swing_to_joints.use": True}):
            swing(arm)
        self.assertEqual(asked, ["joints", "pose"])
        self.assertEqual(len(robot.moves) - n, 1)                         # (the pose swing alone: no settle needed)
        self.assertIn("GOAL_IN_LIMIT_MARGIN", self.events("swing_goal")[-1]["why"])
        Tl, Rl = arm.tool(scene.captured("deliver"))
        self.assertLess(np.linalg.norm(arm.tool()[0] - Tl), 0.001)

    def test_on_a_stop_while_moving_is_not_planned_again(self):
        """A guard stopping the joint swing is a stop, not a refusal: raised, never re-planned to the pose."""
        from rammp_feeding.deliver import swing
        robot, arm = at_overlook()
        asked = self.spy(robot)
        robot.inject[len(robot.moves)] = (0.3, [0, 50.0, 0, 0, 0, 0, 0])   # (a torque step 30% into the swing)
        with setting({"delivery.swing_to_joints.use": True}):
            with self.assertRaises(MoveError) as e:
                swing(arm)
        self.assertNotIsInstance(e.exception, PlanError)
        self.assertEqual(asked, ["joints"])

    def test_on_ended_off_the_joints_at_the_pose_settled_onto_the_pose(self):
        """The planner's own fall-back for a joint goal (to its pose: another arm shape, ending within its tolerance):
        settled onto the pose by a straight line, as the pose swing is."""
        from rammp_feeding.deliver import swing
        robot, arm = at_overlook()
        Tl, Rl = arm.tool(scene.captured("deliver"))
        robot.plan_joints = lambda q, goal, t: robot.plan_pose(q, Tl + [0.0, 0.0, 0.01], Rl, t)   # 10 mm short
        with setting({"delivery.swing_to_joints.use": True}):
            swing(arm)
        self.assertLess(np.linalg.norm(arm.tool()[0] - Tl), float(cfg.motion.near_pose_m))
        self.assertIn("settle swing to the user", [m.kwargs.get("label") for m in record.event.call_args_list
                                                   if m.args and m.args[0] == "move"])


class SteerRamp(unittest.TestCase):
    """Snorlax 2026-12-07 06:28, the sip's approach (the drink at drink_deliver, J6 at -101 deg: 6 deg into the steer
    zone of its 119.7 deg limit): the IK seeds nudged J6 by the full steer_step_deg for 5 steps, then not at all -- a
    corner in the joint path 14% along (joints 1, 5, 7 reversing at once, 0.80 deg/step), where the force estimate
    jumped 2.1-2.4 N back along the cup against the approach guard's 2.0 N, nobody touching (both sips stopped there;
    before the corner the guard read at most 0.17 N). Its start joints and line, on Snorlax's arm model (the tilt30
    one, with its sensor puck's 0.134 m tool frame): the nudge ramped in, no corner."""

    Q0 = [72.59, -59.385, 170.33, -89.601, 52.188, -101.018, 36.472]
    LINE = np.array([-0.1737, -0.1748, 0.0032])               # (the recorded approach: 246 mm toward the mouth)

    def corner(self, ramp: float) -> float:
        from rammp_feeding.kinematics import Chain
        kin = Chain(open(ROOT / "tests" / "arm_tilt30.urdf").read(), tool_from_flange_m=[0.0, 0.0, 0.134])

        class Still:
            def joints(self):
                return list(SteerRamp.Q0)
        arm = Arm(Still(), kin=kin, measured=False)
        T0, R0 = arm.tool(self.Q0)
        with mock.patch.dict(arm_mod.M, {"steer_ramp_deg": ramp}):   # (the arm's own motion settings)
            path, err = arm.homotopy(self.Q0, lambda s: (T0 + self.LINE * s, R0), 50)
        self.assertIsNone(err)
        d = (np.diff(np.array(path), axis=0) + 180.0) % 360.0 - 180.0
        return float(np.abs(np.diff(d, axis=0)).max())

    def test_no_corner_where_the_nudge_ends(self):
        self.assertGreater(self.corner(0.0), 0.5)               # (as before: the full nudge on, then off)
        self.assertLess(self.corner(float(arm_mod.M.get("steer_ramp_deg", 0.0))), 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
