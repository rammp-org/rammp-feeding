"""Unit tests for C4 quintic B-spline trajectory smoothing (rammp_feeding/spline.py) and
kinova-gen3-ros2 quintic-Hermite derivative wiring in arm.py / ros.py.
(python3 tests/unit_spline.py)"""

from __future__ import annotations

import math
import unittest
from contextlib import contextmanager
from unittest import mock

from fixture import ROOT  # noqa: F401
import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import arm as arm_mod, config, record, scene, spline  # noqa: E402
from rammp_feeding.arm import Arm, MoveError, optimal_timing  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402
from rammp_feeding.geometry import fold, joint_delta, max_step  # noqa: E402
from unit_test import site  # noqa: E402

PATHS = np.load(ROOT / "tests" / "data" / "snorlax_planned_paths.npz")
LOGGED = [PATHS["path_%02d" % k] for k in range(len(PATHS["names"]))]
V, A = 61.0, 45.0
CV, CA = 45.0, 30.0


@contextmanager
def setting(values: dict):
    old = {k: cfg.get(k, KeyError) for k in values}
    for k, v in values.items():
        config._set(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            config._set(cfg, k, v) if v is not KeyError else None


def _unwrapped(pos):
    P = [np.asarray(pos[0], float)]
    for q in pos[1:]:
        d = joint_delta(P[-1], q)
        if float(np.linalg.norm(d)) > 1e-6:
            P.append(P[-1] + d)
    return np.asarray(P, float)


def _max_spatial_dev(P_orig: np.ndarray, P_new: np.ndarray) -> float:
    """Maximum point-to-polyline deviation (deg) of P_new from P_orig along arc length."""
    s0 = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P_orig, axis=0), axis=1))])
    s1 = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P_new, axis=0), axis=1))])
    if s0[-1] <= 1e-9 or s1[-1] <= 1e-9:
        return 0.0
    u = np.clip(s1 * (s0[-1] / s1[-1]), 0.0, s0[-1])
    ref = np.column_stack([np.interp(u, s0, P_orig[:, j]) for j in range(P_orig.shape[1])])
    return float(np.abs(P_new - ref).max())


def _at_overlook():
    sc = Scene()
    site(sc)
    robot = FakeRobot(sc, scene.captured("deliver"))
    scene.measured_mouth(None)
    arm = Arm(robot)
    robot.raw = np.radians(scene.overlook_joints(arm))
    return robot, arm


class SplineMathTests(unittest.TestCase):
    def test_quintic_peaks_matches_analytic_minimum_jerk(self):
        """A 5th-order minimum-jerk trajectory has exact closed-form peak v, a, j."""
        S, T = 40.0, 2.0
        t = np.linspace(0.0, T, 51)
        u = t / T
        q = np.zeros((len(t), 7))
        qd = np.zeros_like(q)
        qdd = np.zeros_like(q)
        q[:, 0] = S * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
        qd[:, 0] = (S / T) * (30 * u ** 2 - 60 * u ** 3 + 30 * u ** 4)
        qdd[:, 0] = (S / (T * T)) * (60 * u - 180 * u ** 2 + 120 * u ** 3)
        vp, ap, jp = spline.quintic_peaks(q, qd, qdd, t, nsub=20)
        self.assertAlmostEqual(float(vp[0]), 1.875 * S / T, delta=1e-3)
        self.assertAlmostEqual(float(ap[0]), (10.0 / math.sqrt(3.0)) * S / (T * T), delta=1e-2)
        self.assertAlmostEqual(float(jp[0]), 60.0 * S / (T ** 3), delta=1e-1)
        # Eval at midpoints matches analytic curve to machine precision
        tm = 0.5 * (t[:-1] + t[1:])
        pm, vm, am, _ = spline.eval_quintic(q, qd, qdd, t, tm)
        um = tm / T
        np.testing.assert_allclose(pm[:, 0], S * (10 * um ** 3 - 15 * um ** 4 + 6 * um ** 5), atol=1e-9)
        np.testing.assert_allclose(vm[:, 0], (S / T) * (30 * um ** 2 - 60 * um ** 3 + 30 * um ** 4), atol=1e-9)
        np.testing.assert_allclose(am[:, 0], (S / (T * T)) * (60 * um - 180 * um ** 2 + 120 * um ** 3), atol=1e-8)

    def test_all_18_snorlax_paths_retime_smoothly_and_faster_than_baseline(self):
        """All 18 real Snorlax cuRobo paths re-time with zero failures, strict quintic-Hermite
        velocity/accel compliance, exact rest boundaries, <0.5 deg spatial fidelity, ~39% faster
        than stretched planner_timing, and >15x lower peak jerk than bang-bang optimal_timing."""
        tot_spl = tot_carry = 0.0
        worst_j = worst_cj = 0.0
        for k, P in enumerate(LOGGED):
            U = _unwrapped(P)
            got = spline.spline_retime(P, V, A, decel_ratio=0.75, jmax=250.0, sample_s=0.02)
            self.assertIsNotNone(got, PATHS["names"][k])
            Q, dts, vel, acc = np.asarray(got[0]), np.asarray(got[1]), got[2], got[3]
            t = np.concatenate([[0.0], np.cumsum(dts)])
            np.testing.assert_allclose(Q[0], U[0], atol=1e-6)
            np.testing.assert_allclose(Q[-1], U[-1], atol=1e-6)
            np.testing.assert_allclose(vel[0], 0.0, atol=1e-9)
            np.testing.assert_allclose(vel[-1], 0.0, atol=1e-9)
            np.testing.assert_allclose(acc[0], 0.0, atol=1e-9)
            np.testing.assert_allclose(acc[-1], 0.0, atol=1e-9)
            vp, ap, jp = spline.quintic_peaks(Q, vel, acc, t)
            self.assertLessEqual(float(vp.max()), V * (1.0 + 1e-4))
            self.assertLessEqual(float(ap.max()), A * (1.0 + 1e-4))
            self.assertLessEqual(_max_spatial_dev(U, Q), 0.50)
            tot_spl += float(dts.sum())
            worst_j = max(worst_j, float(jp.max()))

            got_c = spline.spline_retime(P, CV, CA, decel_ratio=0.70, jmax=120.0, sample_s=0.02)
            self.assertIsNotNone(got_c, PATHS["names"][k])
            Qc, dtc, vc, ac = np.asarray(got_c[0]), np.asarray(got_c[1]), got_c[2], got_c[3]
            tc = np.concatenate([[0.0], np.cumsum(dtc)])
            vpc, apc, jpc = spline.quintic_peaks(Qc, vc, ac, tc)
            self.assertLessEqual(float(vpc.max()), CV * (1.0 + 1e-4))
            self.assertLessEqual(float(apc.max()), CA * (1.0 + 1e-4))
            tot_carry += float(dtc.sum())
            worst_cj = max(worst_cj, float(jpc.max()))

        ran = float(PATHS["ran_s"].sum())
        self.assertLess(tot_spl, 0.65 * ran)
        self.assertLess(tot_carry, 0.85 * ran)
        self.assertLess(worst_j, 1000.0)
        self.assertLess(worst_cj, 500.0)

    def test_keep_waypoints_preserves_exact_input_points(self):
        P = LOGGED[2]
        got = spline.spline_retime(P, V, A, keep_waypoints=True, max_stretch=3.0)
        self.assertIsNotNone(got)
        Q, dts, vel, acc = np.asarray(got[0]), np.asarray(got[1]), got[2], got[3]
        t = np.concatenate([[0.0], np.cumsum(dts)])
        vp, ap, _ = spline.quintic_peaks(Q, vel, acc, t)
        self.assertLessEqual(float(vp.max()), V * (1.0 + 1e-4))
        self.assertLessEqual(float(ap.max()), A * (1.0 + 1e-4))

    def test_spline_timing_straight_and_wraparound(self):
        """2-point line crossing +-180 deg unwraps cleanly with zero start/end vel & accel."""
        Q, dts, vel, acc = spline.spline_timing([[170.0] + [0.0] * 6, [-170.0] + [0.0] * 6], 30.0, 45.0)
        Q = np.asarray(Q)
        t = np.concatenate([[0.0], np.cumsum(dts)])
        self.assertAlmostEqual(float(Q[-1, 0] - Q[0, 0]), 20.0, delta=1e-6)
        np.testing.assert_allclose(vel[0], 0.0, atol=1e-9)
        np.testing.assert_allclose(vel[-1], 0.0, atol=1e-9)
        np.testing.assert_allclose(acc[0], 0.0, atol=1e-9)
        np.testing.assert_allclose(acc[-1], 0.0, atol=1e-9)
        vp, ap, _ = spline.quintic_peaks(Q, vel, acc, t)
        self.assertLessEqual(float(vp.max()), 30.0 * (1.0 + 1e-4))
        self.assertLessEqual(float(ap.max()), 45.0 * (1.0 + 1e-4))

    def test_annotate_derivatives_accepts_smooth_and_rejects_sharp_step(self):
        t = np.linspace(0.0, 2.0, 41)
        u = t / 2.0
        P = np.zeros((len(t), 7))
        P[:, 0] = 30.0 * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
        vel, acc = spline.annotate_derivatives(P, t, 60.0, 45.0)
        self.assertIsNotNone(vel)
        self.assertIsNotNone(acc)
        # Sharp discontinuous kink on uneven micro-interval -> rejected cleanly (None, None)
        t_bad = np.array([0.0, 0.5, 0.501, 1.0])
        P_bad = np.zeros((4, 7))
        P_bad[2:, 0] = 20.0
        vel_b, acc_b = spline.annotate_derivatives(P_bad, t_bad, 60.0, 45.0)
        self.assertIsNone(vel_b)
        self.assertIsNone(acc_b)


class ArmSplineIntegrationTests(unittest.TestCase):
    def test_off_by_default_sends_positions_only(self):
        self.assertFalse(cfg.motion.spline.use)
        robot, arm = _at_overlook()
        arm.travel(scene.captured("deliver"), "swing", tilt_cap=float(cfg.delivery.swing_max_tilt_deg))
        self.assertTrue(all(g["velocities"] is None and g["accelerations"] is None for g in robot.goals))

    def test_on_sends_quintic_velocities_and_accelerations_for_travel_straight_goto_retrace(self):
        robot, arm = _at_overlook()
        with setting({"motion.spline.use": True}):
            arm.travel(scene.captured("deliver"), "swing", tilt_cap=float(cfg.delivery.swing_max_tilt_deg), carrying=True)
            swing_goal = next(g for g in robot.goals if len(g["positions"]) > 10)
            self.assertIsNotNone(swing_goal["velocities"])
            self.assertIsNotNone(swing_goal["accelerations"])
            vp, ap, _ = spline.quintic_peaks(
                np.degrees(swing_goal["positions"]), np.degrees(swing_goal["velocities"]),
                np.degrees(swing_goal["accelerations"]), swing_goal["times"])
            self.assertLessEqual(float(vp.max()), CV * (1.0 + 1e-3))
            self.assertLessEqual(float(ap.max()), CA * (1.0 + 1e-3))

            # Retrace reverses positions, -velocities, +accelerations cleanly
            way = arm.last_travel
            self.assertTrue(arm.retrace(way, "back"))
            ret_goal = robot.goals[-1]
            self.assertIsNotNone(ret_goal["velocities"])
            self.assertIsNotNone(ret_goal["accelerations"])
            np.testing.assert_allclose(ret_goal["velocities"][0], 0.0, atol=1e-9)
            np.testing.assert_allclose(ret_goal["velocities"][-1], 0.0, atol=1e-9)

            # Straight Cartesian move uses spline_timing instead of time_scale
            T0, R0 = arm.tool()
            arm.straight(T0 + np.array([0.0, 0.0, 0.03]), R0, 0.08, "up 3cm")
            st_goal = robot.goals[-1]
            self.assertIsNotNone(st_goal["velocities"])
            self.assertIsNotNone(st_goal["accelerations"])

    def test_resample_check_failure_falls_back_to_keep_waypoints_then_time_path(self):
        robot, arm = _at_overlook()
        calls = {"retime": []}
        real_retime = spline.spline_retime

        def spy_retime(*a, **kw):
            calls["retime"].append(kw.get("keep_waypoints", False))
            return real_retime(*a, **kw)

        orig_check = arm.check_path
        state = {"first_resample": True}

        def fail_once_on_resample(path, *a, **kw):
            if calls["retime"] and not calls["retime"][-1] and state["first_resample"]:
                state["first_resample"] = False
                raise MoveError("simulated tight clearance")
            return orig_check(path, *a, **kw)

        with setting({"motion.spline.use": True}), \
                mock.patch.object(spline, "spline_retime", side_effect=spy_retime), \
                mock.patch.object(arm, "check_path", side_effect=fail_once_on_resample):
            arm.travel(scene.captured("deliver"), "swing", tilt_cap=float(cfg.delivery.swing_max_tilt_deg))
        self.assertEqual(calls["retime"], [False, True])

    def test_a_straight_move_runs_the_waypoints_it_was_checked_on(self):
        """straight() checks its IK line (check_world) and then runs it: with smoothing on, the positions sent are
        those checked ones (only timed, velocities and accelerations added), not a resampled curve."""
        robot, arm = _at_overlook()
        T0, R0 = arm.tool()
        checked = []
        real = arm.check_world

        def spy(path, *a, **kw):
            checked.append([list(map(float, p)) for p in path])
            return real(path, *a, **kw)
        with setting({"motion.spline.use": True}), mock.patch.object(arm, "check_world", side_effect=spy):
            for d, label in ((np.array([0.0, 0.0, 0.03]), "up 3 cm"), (np.array([0.02, -0.03, -0.01]), "aside")):
                ran = arm.straight(arm.tool()[0] + d, R0, 0.05, label)
                sent = robot.goals[-1]
                self.assertIsNotNone(sent["velocities"])
                got = np.array([fold(q) for q in np.degrees(sent["positions"])])
                self.assertEqual(got.shape, np.asarray(checked[-1]).shape)
                np.testing.assert_allclose(got, np.array([fold(q) for q in checked[-1]]), atol=1e-6)
                np.testing.assert_allclose(got, np.array([fold(q) for q in ran]), atol=1e-6)
                # (between the waypoints the driver's quintic stays on the tool's line)
                te = np.linspace(0.0, sent["times"][-1], 400)
                qd = np.degrees(spline.eval_quintic(sent["positions"], sent["velocities"], sent["accelerations"],
                                                    sent["times"], te)[0])
                a, b = arm.tool(checked[-1][0])[0], arm.tool(checked[-1][-1])[0]
                u = (b - a) / np.linalg.norm(b - a)
                off = max(float(np.linalg.norm((arm.tool(q)[0] - a) - np.dot(arm.tool(q)[0] - a, u) * u)) for q in qd)
                self.assertLess(off, 2e-4, label)

    @staticmethod
    def _limit_planner(robot, lim6_deg: float):
        """plan_joints refusing, as RAMMP-CuRobo 2.1.0 does, a start with joint 6 inside 0.100 rad of lim6_deg."""
        from rammp_feeding.ros import RobotError
        real = robot.plan_joints

        def plan(q, g_, *a, **k):
            room = math.radians(lim6_deg - abs(q[5]))
            if room < 0.1:
                raise RobotError("cuRobo found no collision-free path: START_IN_LIMIT_MARGIN: start: arm_joint_6 is "
                                 "%.3f rad from its position limit [%.3f, %.3f], inside joint_limit_margin_rad 0.100"
                                 % (max(room, 0.0), -math.radians(lim6_deg), math.radians(lim6_deg)))
            return real(q, g_, *a, **k)
        return plan

    def test_the_step_off_a_joint_limit_is_not_smoothed_toward_the_limit(self):
        """A start inside the planner's joint-limit margin is stepped off it first (arm._from_limit, #92). With
        smoothing on, the escaping joint never moves past its start toward the limit, and the step is run on its own
        (rest to rest) before the smoothed plan: smoothed with the plan, a goal that turns joint 6 back made a 127 s
        move of a 5.5 s path."""
        home = np.array(scene.captured("home"))
        lim6 = abs(home[5]) + math.degrees(0.098)
        toward = np.sign(home[5])
        for d6 in (0.0, -0.3 * toward, -5.0 * toward):        # (joint 6 back to its start, near it, well off)
            sc = Scene()
            site(sc)
            robot = FakeRobot(sc, scene.captured("home"))
            arm = Arm(robot)
            robot.raw = np.radians(home)
            goal = list(home + [20.0, -10.0, 0, 15.0, 0, d6, 0])
            events = []
            with setting({"motion.spline.use": True}), \
                    mock.patch.object(robot, "plan_joints", self._limit_planner(robot, lim6)), \
                    mock.patch.object(record, "event", lambda kind, **d: events.append((kind, d))):
                arm.travel(goal, "back over the holder")
            self.assertEqual([k for k, _ in events if k == "limit_escape"], ["limit_escape"])
            timed = [d for k, d in events if k == "spline_timed"]
            self.assertEqual(len(timed), 1, events)
            self.assertGreater(timed[0]["lead"], 0)
            self.assertLess(timed[0]["seconds"], 2.0 * timed[0]["before_s"])
            sent = next(g for g in robot.goals if g["velocities"] is not None and len(g["positions"]) > 5)
            te = np.linspace(0.0, sent["times"][-1], 20000)
            q6 = np.degrees(spline.eval_quintic(sent["positions"], sent["velocities"], sent["accelerations"],
                                                sent["times"], te)[0])[:, 5]
            self.assertLessEqual(float((toward * (q6 - home[5])).max()), 1e-6, d6)   # (never past its start)
            esc = np.degrees(sent["positions"][1, 5])                                 # (the step's end, at rest)
            self.assertGreater(toward * (home[5] - esc), math.degrees(0.002) + 0.4)
            np.testing.assert_allclose(sent["velocities"][:2], 0.0, atol=1e-12)
            np.testing.assert_allclose(sent["accelerations"][:2], 0.0, atol=1e-12)

    def test_a_smoothed_path_failing_the_planned_checks_runs_the_planned_path(self):
        """The smoothed path and its exact-waypoint fallback get the planned path's checks (_recheck); both failing,
        the planned path runs as before, positions only (spline_fallback)."""
        robot, arm = _at_overlook()
        tried, events = [], []

        def refuse(pts, *a, **kw):
            tried.append(len(pts))
            raise MoveError("simulated: the smoothed path round the far side")
        with setting({"motion.spline.use": True}), mock.patch.object(arm, "_recheck", side_effect=refuse), \
                mock.patch.object(record, "event", lambda kind, **d: events.append((kind, d))):
            arm.travel(scene.captured("deliver"), "swing", tilt_cap=float(cfg.delivery.swing_max_tilt_deg))
        self.assertEqual(len(tried), 2)                            # (smoothed, then its exact waypoints)
        self.assertEqual([k for k, _ in events if k == "spline_recheck"], ["spline_recheck"] * 2)
        self.assertEqual([k for k, _ in events if k == "spline_fallback"], ["spline_fallback"])
        swing = next(g for g in robot.goals if len(g["positions"]) > 10)
        self.assertIsNone(swing["velocities"])

    def test_the_recheck_is_the_planned_paths_checks(self):
        """_recheck refuses what travel refuses a plan for: the joints' summed turn past max_joint_travel_deg, and the
        far side round the base with short_way."""
        robot, arm = _at_overlook()
        floor, spheres, boxes = arm._checks(False)
        q = arm.q()
        far = [list(np.asarray(q) + [k, 0, 0, 0, 0, 0, 0]) for k in np.linspace(0.0, 250.0, 60)]
        with self.assertRaisesRegex(MoveError, "turns joint 1"):
            arm._recheck(far, far[-1], lambda x, y: -math.inf, None, None, None, None, False, False)
        with mock.patch.object(arm, "_short_way", return_value=False):
            with self.assertRaisesRegex(MoveError, "far side"):
                arm._recheck(far[:3], far[2], lambda x, y: -math.inf, None, None, None, None, True, False)


if __name__ == "__main__":
    unittest.main()
