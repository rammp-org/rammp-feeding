"""The force switches (rammp_feeding/force.py and where it is used), offline: synthetic /ee_state traces on
tests/fake_robot.py -- contact, no contact, stale and NaN readings, noise at the measured floor of the observer (0.1-0.2
N at rest on a bench) and of the engine's own estimate (median 0.47 N, 99th percentile 4.9 N on snorlax) -- the stop,
back-off, retreat and refusal branches, the contact thresholds restored on an error and a cancel, and the compliant
hold. Every switch is off by default, and with them off nothing reads /ee_state. (python3 tests/unit_force.py)"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import types
import unittest
from contextlib import contextmanager
from pathlib import Path

from fixture import WORK  # noqa: E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from fake_robot import FakeFace, FakeRobot, Scene  # noqa: E402
from rammp_feeding import config, force, scene  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402
from rammp_feeding.config import cfg, state_dir  # noqa: E402

RNG = np.random.default_rng(7)
OBSERVER_SIGMA_N = 0.15          # per axis: the observer at rest on a bench, 0.1-0.2 N
FORK_N = np.array([0.0, 0.0, -0.6, 0.0, 0.0, 0.0])     # the fork's weight as the driver reads it (no payload model)
ALL = {"force.stand.use": True, "force.plunge.use": True, "delivery.guard_approach": True,
       "delivery.guard_back_off": True, "delivery.bite_source": "ee_state", "delivery.sensitive_contact": True,
       "delivery.hold.use": True}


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


def observer_noise() -> np.ndarray:
    return np.concatenate([RNG.normal(0.0, OBSERVER_SIGMA_N, 3), RNG.normal(0.0, 0.02, 3)])


def old_estimate_noise() -> np.ndarray:
    """A force of the engine's own estimate's spread at rest: its size lognormal, median 0.47 N, 99th pct 4.9 N."""
    mag = float(np.exp(np.log(0.47) + RNG.normal() * np.log(4.9 / 0.47) / 2.326))
    d = RNG.normal(size=3)
    return np.concatenate([mag * d / np.linalg.norm(d), np.zeros(3)])


def site(sc: Scene) -> None:
    (state_dir() / "scene_state.json").write_text(json.dumps(dict(
        bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height,
        rim_radius_m=sc.bowl_radius, t=time.time())))


def at_look():
    sc = Scene()
    site(sc)
    robot = FakeRobot(sc, scene.captured("deliver"))
    scene.measured_mouth(None)
    return sc, robot, Arm(robot), FakeFace(robot)


class Defaults(unittest.TestCase):
    def test_every_switch_is_off_and_nothing_reads_the_force(self):
        from rammp_feeding.deliver import deliver, take_bite
        self.assertFalse(force.in_use())
        for k in ("force.stand.use", "force.plunge.use", "delivery.guard_approach", "delivery.guard_back_off",
                  "delivery.sensitive_contact", "delivery.hold.use"):
            self.assertFalse(cfg.get(k), k)
        self.assertEqual(cfg.delivery.bite_source, "joint_torques")
        self.assertIsNone(cfg.delivery.approach_impedance)
        sc, robot, arm, face = at_look()
        robot.wrench_fn = lambda r: np.full(6, np.nan)           # (read, it would refuse)
        self.assertEqual(deliver(robot, arm, face, None, start_at="look", stop_after="approach"), 0)
        self.assertEqual(take_bite(robot, arm, 0.3), 4)
        self.assertEqual(robot.ee_reads, 0)
        self.assertEqual(robot.contact_profiles, [])
        self.assertTrue(all(g["impedance"] is None and not g["replace"] for g in robot.goals))


class Reading(unittest.TestCase):
    def _robot(self):
        return FakeRobot(Scene(), scene.captured("deliver"))

    def test_the_zero_is_the_mean_at_rest(self):
        robot = self._robot()
        robot.wrench_fn = lambda r: FORK_N + observer_noise()
        z = force.zero(robot, "t")
        self.assertLess(np.linalg.norm(z[:3] - FORK_N[:3]), 0.15)

    def test_stale_nan_and_moving_refuse(self):
        robot = self._robot()
        robot.ee_stale = True
        with self.assertRaisesRegex(MoveError, "REFUSED: no fresh force estimate"):
            force.zero(robot, "t")
        robot.ee_stale, robot.wrench_fn = False, lambda r: np.full(6, np.nan)
        with self.assertRaisesRegex(MoveError, "REFUSED: .*NaN"):
            force.zero(robot, "t")
        robot.wrench_fn = lambda r: FORK_N + np.concatenate([RNG.normal(0, 1.5, 3), np.zeros(3)])   # someone touching
        with self.assertRaisesRegex(MoveError, "REFUSED: the force on the tool varies"):
            force.zero(robot, "t")


class Guard(unittest.TestCase):
    def _guard(self, fn, **kw):
        robot = FakeRobot(Scene(), scene.captured("deliver"))
        robot.wrench_fn = fn
        return robot, force.ForceGuard(robot, "t", **kw).start()

    def test_no_false_stop_at_the_observers_noise(self):
        robot, g = self._guard(lambda r: FORK_N + observer_noise(), limit_n=float(cfg.delivery.approach_n))
        self.assertTrue(all(g() is None for _ in range(5000)))          # (100 s at 50 Hz)
        robot, g = self._guard(lambda r: FORK_N + observer_noise(), axis=[0, 0, -1],
                               along_n=float(cfg.force.stand.along_n), across_n=float(cfg.force.stand.across_n))
        self.assertTrue(all(g() is None for _ in range(5000)))

    def test_the_engines_own_estimates_noise_would_stop_approaches(self):
        """Why the guards read the observer: at the old estimate's spread, the same 4 N guard stops ~1 in 10 approaches
        of 3 s (150 readings) on nothing."""
        robot, g = self._guard(lambda r: FORK_N, limit_n=float(cfg.delivery.approach_n))
        robot.wrench_fn = lambda r: FORK_N + old_estimate_noise()       # (its zero would be refused at this spread)
        stops = 0
        for _ in range(200):
            g._over, tripped = 0, False
            for _ in range(150):
                tripped = tripped or g() is not None
            stops += tripped
        self.assertGreater(stops, 5)

    def test_contact_stops_and_a_single_spike_does_not(self):
        k = [0]

        def fn(r):
            k[0] += 1
            spike = 10.0 if k[0] == 30 else 0.0
            step = 6.0 if k[0] >= 60 else 0.0
            return FORK_N + observer_noise() + [-(spike + step), 0, 0, 0, 0, 0]
        robot, g = self._guard(fn, limit_n=4.0)
        whys = [g() for _ in range(80)]
        first = next(i for i, w in enumerate(whys) if w)
        self.assertEqual(first + 10 + 1, 60 + 1)                       # (10 readings went to the zero)
        self.assertEqual(g.hit["kind"], "contact")
        self.assertAlmostEqual(g.hit["magnitude_n"], 6.0, delta=0.6)
        self.assertIn("it met something", whys[first])

    def test_along_and_across_the_way_in(self):
        for f, kind in (([0, 0, 4.0], "along"), ([3.5, 0, 0], "across"), ([0, 0, -4.0], None)):   # (down: pulled on)
            robot, g = self._guard(lambda r, f=f: np.concatenate([f, np.zeros(3)]) if r.ee_reads > 10 else np.zeros(6),
                                   axis=[0, 0, -1], along_n=3.0, across_n=3.0)
            [g() for _ in range(5)]
            self.assertEqual(None if g.hit is None else g.hit["kind"], kind)

    def test_a_stale_estimate_stops_the_move(self):
        robot, g = self._guard(lambda r: np.zeros(6), limit_n=4.0)
        robot.ee_stale = True
        self.assertIn("unusable", g())


class Approach(unittest.TestCase):
    def test_contact_on_the_way_stops_backs_off_and_is_refused(self):
        """The fork meets the face 50 mm before its stop: stopped, 30 mm straight back along the approach, the
        presentation refused (8) and retracted."""
        from rammp_feeding.deliver import deliver
        sc, robot, arm, face = at_look()
        mouth = np.array(sc.mouth)
        reach = float(cfg.delivery.stop_m) + 0.05

        def fn(r):
            T, R = r.kin.fk(r.joints())
            d = float(np.linalg.norm(T + R @ arm.tip_tool - mouth))
            return FORK_N + observer_noise() + (np.r_[8.0 * R[:, 2] * -1, 0, 0, 0] if d < reach else 0)
        robot.wrench_fn = fn
        stops = []
        real = arm.straight

        def straight(*a, **kw):
            if a[3] == "back off the contact":
                stops.append(float(np.linalg.norm(arm.tip() - mouth)))
            path = real(*a, **kw)
            if a[3] == "back off the contact":
                stops.append(float(np.linalg.norm(arm.tip() - mouth)))
            return path
        arm.straight = straight
        with setting({"delivery.guard_approach": True}):
            rc = deliver(robot, arm, face, None, start_at="look", stop_after="approach")
        self.assertEqual(rc, 8)
        self.assertLess(abs(stops[0] - reach), 0.01)                    # stopped within 10 mm of the contact
        self.assertAlmostEqual(stops[1] - stops[0], float(cfg.delivery.approach_retreat_m), delta=0.004)
        from rammp_feeding.geometry import max_step
        self.assertLess(max_step(arm.q(), scene.overlook_joints(arm)), 1.0)    # retracted to food_detect_start

    def test_no_contact_presents_as_before(self):
        from rammp_feeding.deliver import deliver
        sc, robot, arm, face = at_look()
        robot.wrench_fn = lambda r: FORK_N + observer_noise()
        with setting({"delivery.guard_approach": True, "delivery.sensitive_contact": True}):
            self.assertEqual(deliver(robot, arm, face, None, start_at="look", stop_after="approach"), 0)
        gap = float(np.linalg.norm(arm.tip() - (np.array(sc.mouth) + [0, 0, float(cfg.delivery.aim_dz_m)])))
        self.assertAlmostEqual(gap, float(cfg.delivery.stop_m), delta=0.01)
        self.assertEqual(robot.contact_profiles, ["sensitive", "default"])

    def test_stale_estimate_refuses_the_approach(self):
        from rammp_feeding.deliver import approach
        sc, robot, arm, face = at_look()
        robot.ee_stale = True
        n = len(robot.moves)
        with setting({"delivery.guard_approach": True}):
            with self.assertRaisesRegex(MoveError, "approach REFUSED"):
                approach(arm, np.array(sc.mouth))
        self.assertEqual(len(robot.moves), n)


class BackOff(unittest.TestCase):
    def _at_mouth(self):
        from rammp_feeding.deliver import approach
        sc, robot, arm, face = at_look()
        q_look = arm.q()
        approach(arm, np.array(sc.mouth))
        return sc, robot, arm, arm.tool(q_look)

    def test_held_then_let_go_goes_on(self):
        from rammp_feeding.deliver import back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        until, before = [None], robot.traj

        def fn(r):                                                     # bitten on for 0.5 s once it starts back
            if until[0] is None and r.traj is not before and r.traj.k / r.traj.n > 0.2:
                until[0] = time.time() + 0.5
            held = until[0] is not None and time.time() < until[0]
            return FORK_N + observer_noise() + (np.r_[0, 7.0, 0, 0, 0, 0] if held else 0)
        robot.wrench_fn = fn
        n = len(robot.moves)
        with setting({"delivery.guard_back_off": True}):
            back_off(arm, Te, Re, 0.2, "back to the delivery look")
        self.assertLess(np.linalg.norm(arm.tool()[0] - Te), 0.003)
        self.assertEqual(len(robot.moves) - n, 2)                      # stopped once, then on

    def test_held_on_stays_and_reports(self):
        from rammp_feeding.deliver import back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        on, before = [False], robot.traj

        def fn(r):
            on[0] = on[0] or (r.traj is not before and r.traj.k > 5)
            return FORK_N + observer_noise() + (np.r_[0, 7.0, 0, 0, 0, 0] if on[0] else 0)
        robot.wrench_fn = fn
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.5}):
            with self.assertRaisesRegex(MoveError, "is held"):
                back_off(arm, Te, Re, 0.2, "back to the delivery look")
        self.assertGreater(np.linalg.norm(arm.tool()[0] - Te), 0.01)


class Cancelled(Exception):
    """The engine library's cancel, as the action's check() raises it."""


class Thresholds(unittest.TestCase):
    def test_restored_after_success_error_and_cancel(self):
        robot = FakeRobot(Scene(), scene.captured("deliver"))
        with setting({"delivery.sensitive_contact": True}):
            with force.contact_profile(robot, "t"):
                self.assertEqual(robot.contact_profiles, ["sensitive"])
            for exc in (MoveError("stopped"), Cancelled()):
                with self.assertRaises(type(exc)):
                    with force.contact_profile(robot, "t"):
                        raise exc
        self.assertEqual(robot.contact_profiles, ["sensitive", "default"] * 3)

    def test_refused_runs_nothing_and_a_failed_restore_never_hides_the_error(self):
        robot = FakeRobot(Scene(), scene.captured("deliver"))
        robot.contact_refuse = True
        ran = []
        with setting({"delivery.sensitive_contact": True}):
            with self.assertRaisesRegex(MoveError, "REFUSED"):
                with force.contact_profile(robot, "t"):
                    ran.append(1)
            self.assertEqual(ran, [])
            real = robot.set_contact_profile

            def only_sensitive(name, cancellable=True, wait_s=2.0):
                if name == "default":
                    raise RuntimeError("the arm did not answer")
                robot.contact_refuse = False
                return real(name, cancellable, wait_s)
            robot.set_contact_profile = only_sensitive
            with self.assertRaisesRegex(MoveError, "the real reason"):
                with force.contact_profile(robot, "t"):
                    raise MoveError("the real reason")

    def test_the_restore_is_not_interrupted_by_the_cancel(self):
        """ros.Robot.set_contact_profile(cancellable=False) waits out the reply though check() raises the cancel."""
        from rammp_feeding.ros import Robot

        class Req:
            def __init__(self, profile, custom, token):
                self.profile = profile

        srv = types.ModuleType("rammp_arm_interfaces.srv")
        srv.SetContactThresholds = types.SimpleNamespace(Request=Req)
        sys.modules.setdefault("rammp_arm_interfaces", types.ModuleType("rammp_arm_interfaces"))
        sys.modules["rammp_arm_interfaces.srv"] = srv

        class Fut:
            def __init__(self, req):
                self.n, self.req = 0, req

            def done(self):
                self.n += 1
                return self.n > 3

            def result(self):
                return types.SimpleNamespace(accepted=True, message="", profile=self.req.profile, thresholds=[16.0] * 7)

        class Client:
            def wait_for_service(self, timeout_sec):
                return True

            def call_async(self, req):
                return Fut(req)

        r = Robot.__new__(Robot)
        r._thresholds, r.token = Client(), [0] * 16

        def check():
            raise Cancelled()
        r.check = check
        self.assertEqual(r.set_contact_profile("default", cancellable=False)[0], 0)
        with self.assertRaises(Cancelled):
            r.set_contact_profile("sensitive")


class Bite(unittest.TestCase):
    def test_felt_by_the_driver_estimate(self):
        from rammp_feeding.deliver import bite
        sc, robot, arm, face = at_look()
        t0 = time.time()
        robot.effort_fn = lambda t: np.zeros(7) + RNG.normal(0, 0.3, 7)      # (the joint torques: never read here)
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[0, 0, 3.0, 0, 0, 0] if 0.8 < time.time() - t0 < 1.2
                                                                 else 0)
        with setting({"delivery.bite_source": "ee_state"}):
            self.assertEqual(bite(robot, arm, 4.0), 0)
            self.assertLess(time.time() - t0, 3.0)
            robot.wrench_fn = lambda r: FORK_N + observer_noise()
            self.assertEqual(bite(robot, arm, 1.0), 4)                       # noise alone: no bite
            robot.ee_stale = True
            with self.assertRaisesRegex(MoveError, "REFUSED"):
                bite(robot, arm, 1.0)


class Hold(unittest.TestCase):
    def test_the_payload_offset_carries_the_forks_weight(self):
        """A 60 g fork at its tip: the wrench at the flange the driver reports, and the spring offset that carries it,
        agree with the joint torques the weight puts on the arm."""
        sc, robot, arm, face = at_look()
        q, kin = arm.q(), arm.kin
        F = np.array([0, 0, -0.06 * 9.81])
        T, R = arm.tool(q)
        flange = T + R @ force.flange_in_tool(kin)
        W = np.r_[F, np.cross(arm.tip(q) - flange, F)]                      # the wrench about the flange
        tau = kin.jacobian(q, arm.tip_tool)[:3].T @ F                       # the weight's joint torques
        kq = np.array(cfg.motion.impedance.soft_hold.kq, float)
        np.testing.assert_allclose(force.payload_offset(kin, q, W, kq) * kq, tau, atol=1e-9)

    def test_soft_stiffness_at_the_mouth(self):
        """The soft hold's springs seen at the tines, at the test site's delivery look: tenths of a N per mm at most,
        a few hundredths straight down (the fork's weight sags it ~15-20 mm/N uncompensated)."""
        sc, robot, arm, face = at_look()
        C = force.tool_compliance(arm.kin, arm.q(), cfg.motion.impedance.soft_hold.kq, arm.tip_tool)
        k = 1e-3 / np.linalg.eigvalsh(C)                                     # N/mm along its principal directions
        self.assertTrue(0.02 < k.min() < 0.1 and 0.15 < k.max() < 0.5, k)
        sag_mm_per_n = 1000 * float(C[2, 2])
        self.assertTrue(8.0 < sag_mm_per_n < 25.0, sag_mm_per_n)

    def test_hold_springs_follows_and_stops_past_its_limit(self):
        from rammp_feeding.deliver import take_bite
        sc, robot, arm, face = at_look()
        robot.wrench_fn = lambda r: FORK_N + observer_noise()
        q0 = np.array(arm.q())
        T, R = arm.tool()
        pushed = np.radians(arm.ik(T + np.array([0.0, 0.0, 0.06]), R, list(q0)))
        t0 = time.time()

        def displace(t):                                                    # the user lifts the fork 60 mm at 0.3 s
            if t - t0 > 1.0:
                robot.raw = pushed
            return np.zeros(7)
        robot.effort_fn = displace
        with setting({"delivery.hold.use": True, "delivery.sensitive_contact": True}):
            with self.assertRaisesRegex(MoveError, "pushed or pulled 60 mm"):
                take_bite(robot, arm, 5.0)
        hold, end = robot.goals[-2], robot.goals[-1]
        self.assertEqual(list(hold["impedance"]["kq"]), list(cfg.motion.impedance.soft_hold.kq))
        self.assertIsNone(hold["path_tolerance_rad"])                       # (no path tolerance: the user moves it)
        self.assertIsNone(end["impedance"])                                 # ended: position control where it is
        np.testing.assert_allclose(end["positions"][0], pushed)
        self.assertEqual(robot.contact_profiles, ["sensitive", "default"])  # restored on the stop too

    def test_a_heavy_reading_is_refused(self):
        from rammp_feeding.deliver import take_bite
        sc, robot, arm, face = at_look()
        robot.wrench_fn = lambda r: np.r_[0, 0, -60.0, 0, 0, 0]
        n = len(robot.goals)
        with setting({"delivery.hold.use": True}):
            with self.assertRaisesRegex(MoveError, "REFUSED: carrying"):
                take_bite(robot, arm, 1.0)
        self.assertEqual(len(robot.goals), n)


class Plunge(unittest.TestCase):
    def _over(self):
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        robot.raw = np.radians(scene.overlook_joints(arm))
        H = arm.tip()[2] - sc.table_z
        u = dict(top_z=sc.table_z + 0.03, gap_top=H - 0.03, floor_z=sc.table_z, gap_floor=H, height=0.03)
        end = sc.table_z + float(cfg.bowl.floor_above_table_m) + float(cfg.utensil.punch_floor_margin_m)
        return sc, robot, arm, u, end

    def test_the_floor_met_early_ends_the_plunge_there(self):
        from rammp_feeding.acquire import plunge
        sc, robot, arm, u, end = self._over()
        floor = end + 0.006                                                 # the floor 6 mm higher than read
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[0, 0, 15.0, 0, 0, 0]
                                                                 if arm.tip(r.joints())[2] < floor else 0)
        out = Path(tempfile.mkdtemp(dir=WORK))
        with setting({"force.plunge.use": True}):
            food = plunge(arm, u, out, scoop_after=False)
        self.assertAlmostEqual(arm.tip()[2], floor, delta=0.003)
        self.assertAlmostEqual(food.floor_m - float(cfg.utensil.punch_floor_margin_m), 0.006, delta=0.003)

    def test_force_above_the_food_stops_it(self):
        from rammp_feeding.acquire import plunge
        sc, robot, arm, u, end = self._over()
        top = arm.tip()[2] - 0.02
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[0, 0, 4.0, 0, 0, 0] if arm.tip(r.joints())[2]
                                                                 < top else 0)
        with setting({"force.plunge.use": True}):
            with self.assertRaisesRegex(MoveError, "back against the way it goes.*above the food"):
                plunge(arm, u, Path(tempfile.mkdtemp(dir=WORK)), scoop_after=False)

    def test_piercing_in_the_food_is_allowed_and_noise_changes_nothing(self):
        from rammp_feeding.acquire import plunge
        sc, robot, arm, u, end = self._over()
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[0, 0, 6.0, 0, 0, 0]          # a firm piece
                                                                 if end + 0.012 < arm.tip(r.joints())[2] < sc.table_z + 0.028
                                                                 else 0)
        with setting({"force.plunge.use": True}):
            plunge(arm, u, Path(tempfile.mkdtemp(dir=WORK)), scoop_after=False)
        self.assertAlmostEqual(arm.tip()[2], end, delta=0.002)


class Stand(unittest.TestCase):
    """The fork's stand (the level test site): the fingers into the block, and the fork back onto its seat."""

    def _run(self, fn, put_back: bool = False):
        from rammp_feeding import fork
        sc = Scene()
        robot = FakeRobot(sc, scene.captured("home"))
        fork.save_state(dict(holding=False))
        arm = Arm(robot)
        g = fork.Gripper(robot.gripper, robot.gripper_position)
        robot.wrench_fn = lambda r: FORK_N * put_back + observer_noise() + fn(r, sc)
        with setting({"force.stand.use": True}):
            if put_back:
                robot.wrench_fn = lambda r: observer_noise()
                fork.pick_up(robot, arm, g, out=None)
                robot.wrench_fn = lambda r: FORK_N + observer_noise() + fn(r, sc)
                return robot, fork.put_down(robot, Arm(robot), g)
            return robot, fork.pick_up(robot, arm, g, out=None)

    @staticmethod
    def tips_z(r):
        from rammp_feeding.fork import fingertips_in_tool
        T, R = r.kin.fk(r.joints())
        return float((T + R @ fingertips_in_tool())[2])

    def test_the_fingers_bottom_out_and_the_pick_goes_on(self):
        floor = lambda sc: sc.hole_at[2] - float(cfg.utensil.pick.insert_m) + 0.004   # noqa: E731
        robot, out = self._run(lambda r, sc: np.r_[0, 0, 6.0, 0, 0, 0] if self.tips_z(r) < floor(sc) else 0)
        self.assertTrue(out["holding"])

    def test_a_wall_across_the_way_in_is_a_miss(self):
        rim = lambda sc: sc.hole_at[2] - 0.01                                   # noqa: E731
        with self.assertRaisesRegex(MoveError, "into the opening STOPPED: .* across the way in"):
            self._run(lambda r, sc: np.r_[4.0, 0, 0, 0, 0, 0] if self.tips_z(r) < rim(sc) else 0)

    def test_the_blocks_top_met_high_is_a_miss(self):
        rim = lambda sc: sc.hole_at[2] - 0.005                                  # noqa: E731
        with self.assertRaisesRegex(MoveError, "into the opening STOPPED: .* back up the way in, \\d+ mm above"):
            self._run(lambda r, sc: np.r_[0, 0, 6.0, 0, 0, 0] if self.tips_z(r) < rim(sc) else 0)

    def test_the_fork_seats_on_return(self):
        seat = lambda sc: sc.hole_at[2] - float(cfg.utensil.pick.insert_m) + 0.010   # noqa: E731
        robot, out = self._run(lambda r, sc: np.r_[0, 0, 5.0, 0, 0, 0] if self.tips_z(r) < seat(sc) else 0,
                               put_back=True)
        self.assertTrue(out["put_down"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
