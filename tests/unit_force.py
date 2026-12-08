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
# The fake arm steps per reading, ~10x faster than real time: force.touch.blank_s (real seconds) would blank whole
# moves. Off here; the blanking itself is tested on a fake paced in real time (Touch.test_the_start_of_motion_*).
config._set(cfg, "force.touch.blank_s", 0.0)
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
        for k in ("force.stand.datum", "force.plunge.persist_floor", "utensil.pick.rim_z_from_table"):   # (touch's)
            self.assertFalse(cfg.get(k), k)
        self.assertIsNone(cfg.force.stand.lift_n)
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
        with self.assertRaisesRegex(force.Unsettled, "REFUSED: the force on the tool varies"):
            force.zero(robot, "t", wait_s=0)                           # (0: at once, as before force.zero_wait_s)
        with self.assertRaisesRegex(force.Unsettled, "REFUSED: the force on the tool still varies after 0.3 s"):
            force.zero(robot, "t", wait_s=0.3)

    def test_a_zero_that_spreads_waits_for_it_to_settle(self):
        """Snorlax 2026-12-05: the back-off's zero taken with the fork still in the user's mouth ("varies 1.4 N with the
        arm still (at most 1.0)") refused the move. force.zero_wait_s: the zero waits for the readings to settle."""
        robot = self._robot()
        until = time.time() + 0.6                                      # held for 0.6 s, then let go

        def fn(r):
            return FORK_N + observer_noise() + (np.r_[RNG.normal(0, 1.5, 3), 0, 0, 0] if time.time() < until else 0)
        robot.wrench_fn = fn
        with setting({"force.zero_wait_s": 3.0}), self.assertLogs("rammp", "INFO") as logs:
            z = force.zero(robot, "t")
        self.assertLess(np.linalg.norm(z[:3] - FORK_N[:3]), 0.3)
        self.assertGreater(time.time(), until)
        self.assertTrue(any("waiting up to 3.0 s for it to settle" in m for m in logs.output), logs.output)
        self.assertEqual(float(config.cfg.force.zero_wait_s), 3.0)    # (the default in config/rammp.yaml)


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
        RNG.bit_generator.state = np.random.default_rng(7).bit_generator.state   # (its own draws: whatever ran before)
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
    def contact_at(self, reach_from_mouth=None, out_m=None, **more):
        """The fork meets something reach_from_mouth from the mouth (or out_m along its way in from the look): the
        approach with its guard on, start_at look; (rc, the tip's distance to the mouth at the stop and after the
        back-off, the events recorded)."""
        from rammp_feeding import record
        from rammp_feeding.deliver import deliver
        from unittest import mock
        sc, robot, arm, face = at_look()
        mouth = np.array(sc.mouth)
        reach = (float(np.linalg.norm(arm.tip() - mouth)) - out_m) if reach_from_mouth is None else reach_from_mouth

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
        events = []
        real_event = record.event
        with setting({"delivery.guard_approach": True, **more}), \
                mock.patch.object(record, "event", lambda name, *a, **k: (events.append((name, k)), real_event(name, *a, **k))):
            rc = deliver(robot, arm, face, None, start_at="look", stop_after="approach")
        from rammp_feeding.geometry import max_step
        self.assertLess(max_step(arm.q(), scene.overlook_joints(arm)), 1.0)    # retracted to food_detect_start
        self.assertIsNone(scene.user_mouth())
        return rc, reach, stops, events

    def test_contact_near_the_mouth_is_a_bite_taken_early(self):
        """Snorlax 2026-12-05: the user leaned in and took the food off the moving fork, the approach's guard tripped
        (6.1 N) and the presentation was refused -- the empty fork presented again at every Feed. A contact stop
        within delivery.early_bite_within_m of the mouth (here 130 mm, the fork 50 mm before its stop) is a bite:
        backed off 30 mm, retracted, rc 0. Every approach stop logs its fraction, distance, turn and force per axis."""
        rc, reach, stops, events = self.contact_at(float(cfg.delivery.stop_m) + 0.05)
        self.assertEqual(rc, 0)
        self.assertLess(abs(stops[0] - reach), 0.01)                    # stopped within 10 mm of the contact
        self.assertAlmostEqual(stops[1] - stops[0], float(cfg.delivery.approach_retreat_m), delta=0.004)
        stop = [k for n, k in events if n == "approach_stop"][-1]
        self.assertTrue(stop["early_bite"])
        self.assertLess(abs(stop["mouth_m"] - reach), 0.01)
        self.assertEqual(len(stop["force_n"]), 3)
        for key in ("fraction", "turn_deg", "turn_planned_deg"):
            self.assertIn(key, stop)
        self.assertIn("early_bite", [n for n, _ in events])

    def turn_drift(self, extra=lambda r, R: 0, **more):
        """The approach at the look with the observer's bias drifting as the wrist turns: the 0.8.9 robot's false trips'
        force, (0.5, 2.5, -2.2) N in the base frame, ramped in over the first half of the way (nobody touching), plus
        extra(robot, R). (the approach's stop, or None; the guard's trip kind)."""
        from unittest import mock
        from rammp_feeding.deliver import approach
        sc, robot, arm, face = at_look()
        drift = np.array([0.5, 2.5, -2.2])
        before = robot.traj

        def fn(r):
            T, R = r.kin.fk(r.joints())
            s = 0.0 if r.traj is before else min(1.0, 2.0 * r.traj.k / max(1, r.traj.n))
            return FORK_N + observer_noise() + np.r_[s * drift + extra(r, R), 0, 0, 0]
        robot.wrench_fn = fn
        stops = []
        real_event = force.record.event
        with setting({"delivery.guard_approach": True, **more}), \
                mock.patch.object(force.record, "event", lambda name, *a, **k: (
                    stops.append(k.get("felt")) if name == "force_stop" else None, real_event(name, *a, **k))):
            try:
                approach(arm, np.array(sc.mouth))
                return None, None
            except MoveError as e:
                return e, (stops[-1] or {}).get("kind")

    def test_the_turns_drift_does_not_trip_along_the_fork(self):
        """0.8.9 on the robot, approach_n 2.5: two approaches stopped 55% of the way, 195 mm from the mouth, nobody
        touching -- the observer's bias as the wrist turned, (0.44, 2.13, -1.78) and (0.51, 2.49, -2.22) N: 0.4 N back
        along the fork, ~3 N across. Judged along the fork's own axis (approach_along_n 2.0) and across it
        (approach_across_n 4.0), the same drift goes through; on the magnitude at 2.5 N it stops."""
        e, kind = self.turn_drift()
        self.assertIsNone(e)
        e, kind = self.turn_drift(**{"delivery.approach_along_n": None, "delivery.approach_n": 2.5})
        self.assertIsNotNone(e)
        self.assertEqual(kind, "contact")

    def test_a_push_back_along_the_fork_trips_at_2_5_n(self):
        """The same drift, and 2.5 N pushing the fork back along its axis once it is within 150 mm of where it stops
        (a contact at the mouth): stopped, as along."""
        def push(r, R):
            return 2.5 * -R[:, 2] if r.traj is not None and r.traj.k / max(1, r.traj.n) > 0.7 else 0
        e, kind = self.turn_drift(push)
        self.assertIsNotNone(e)
        self.assertEqual(kind, "along")

    def test_contact_far_out_is_refused_as_before(self):
        """The same contact 30 mm into the way in, the tip far from the mouth and under half the way: refused (8),
        backed off and retracted, as before."""
        rc, reach, stops, events = self.contact_at(out_m=0.03)
        self.assertEqual(rc, 8)
        stop = [k for n, k in events if n == "approach_stop"][-1]
        self.assertFalse(stop["early_bite"])
        self.assertGreater(stop["mouth_m"], float(cfg.delivery.early_bite_within_m))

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
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.5,
                      "delivery.back_off_settle_s": 1.2}):
            with self.assertRaisesRegex(MoveError, "is held .* not let go in 1 s"):
                back_off(arm, Te, Re, 0.2, "back to the delivery look")
        self.assertGreater(np.linalg.norm(arm.tool()[0] - Te), 0.01)

    def test_held_while_chewing_waits_past_back_off_wait_s_and_goes_on(self):
        """Snorlax 2026-12-05 (0.8.6): the user chewing the food off the fork held it 5.5 N past two waits of
        back_off_wait_s, and the back-off STOPPED with the fork at their face. Now the held wait goes on, try after try
        (back_off_wait_s each, the panel told each try), for up to back_off_settle_s, and the back-off resumes once let
        go."""
        from rammp_feeding.deliver import LET_GO, back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        until, before = [None], robot.traj

        def fn(r):                                                     # held 2.5 s once it starts back: 5 tries
            if until[0] is None and r.traj is not before and r.traj.k / r.traj.n > 0.2:
                until[0] = time.time() + 2.5
            held = until[0] is not None and time.time() < until[0]
            return FORK_N + observer_noise() + (np.r_[0, 5.5, 0, 0, 0, 0] if held else 0)
        robot.wrench_fn = fn
        said = []
        with setting({"delivery.guard_back_off": True, "delivery.back_off_n": 5.0, "delivery.back_off_wait_s": 0.5,
                      "delivery.back_off_settle_s": 30.0}):
            back_off(arm, Te, Re, 0.2, "back to the delivery look", said.append)
        self.assertLess(np.linalg.norm(arm.tool()[0] - Te), 0.003)
        self.assertGreaterEqual(said.count(LET_GO), 3)


    def test_the_zero_at_the_mouth_waits_for_the_fork_to_be_let_go(self):
        """The fork still in the user's mouth as the back-off starts: its zero does not settle. It is tried again
        (force.zero_wait_s each), the panel told (say: LET_GO), for up to delivery.back_off_settle_s, and the back-off
        goes on once let go -- not refused at the user's face."""
        from rammp_feeding.deliver import LET_GO, back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        until = time.time() + 1.0

        def fn(r):
            return FORK_N + observer_noise() + (np.r_[RNG.normal(0, 1.5, 3), 0, 0, 0] if time.time() < until else 0)
        robot.wrench_fn = fn
        said = []
        with setting({"delivery.guard_back_off": True, "force.zero_wait_s": 0.3, "delivery.back_off_settle_s": 30.0}):
            back_off(arm, Te, Re, 0.2, "back to the delivery look", said.append)
        self.assertLess(np.linalg.norm(arm.tool()[0] - Te), 0.003)
        self.assertIn(LET_GO, said)

    # Snorlax 2026-12-08 00:40 (meal 20261208_003934, bite_01/deliver): the zero at the mouth read [1.26, 2.08, -0.24];
    # the back-off stopped as it slowed, 261 mm back of 290; with the arm still there the estimate read
    # [0.05, -3.43, 3.24] (the next action's zero at the same place, steady), 6.6 N from the mouth's zero -- never
    # under the let-go's 2.5 N; held 44 s until Stop (delivery.back_off_settle_s 300).
    MOUTH_ZERO = np.array([1.26, 2.08, -0.24, 0.25, -1.17, 0.69])
    STOPPED_AT = np.array([0.05, -3.43, 3.24, 0.12, -1.23, -0.59])

    def _recorded_stop(self, robot, stop_at: float, held_n: float = 0.0):
        """/ee_state as recorded: the mouth's zero until the first back-off reaches stop_at of its way, then the stopped
        pose's reading for good (the bias of where it stands, nobody touching); held_n: a hand on the fork from then on,
        felt as soon as each later attempt moves (pulled harder the further it goes)."""
        before, first, start = robot.traj, [None], [None]

        def fn(r):
            if first[0] is None and r.traj is not before and r.traj.k / max(1, r.traj.n) >= stop_at:
                first[0] = r.traj
            if first[0] is None:
                return self.MOUTH_ZERO + observer_noise()
            w = self.STOPPED_AT + observer_noise()
            if held_n and r.traj is not first[0] and r.traj.k > 2:
                w = w + np.r_[0, held_n, 0, 0, 0, 0]
            return w
        robot.wrench_fn = fn

    def test_the_recorded_stop_far_from_the_mouth_is_zeroed_again_and_goes_on(self):
        from rammp_feeding.deliver import back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        T0 = arm.tool()[0]
        self._recorded_stop(robot, 0.9)
        n = len(robot.moves)
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.3,
                      "delivery.back_off_settle_s": 5.0, "delivery.back_off_rebase_m": 0.10}):
            back_off(arm, Te, Re, 0.2, "back to the delivery look")
        self.assertLess(np.linalg.norm(arm.tool()[0] - Te), 0.003)
        self.assertEqual(len(robot.moves) - n, 2)                      # stopped once, zeroed again, on
        self.assertGreater(np.linalg.norm(Te - T0), 0.12)              # (the stop well past back_off_rebase_m)

    def test_the_recorded_stop_never_lets_go_by_the_mouths_zero(self):
        """Without the re-zero (back_off_rebase_m null, back_off_ask_s null: as before), the same records hold the arm
        until back_off_settle_s -- what the trial did until Stop."""
        from rammp_feeding.deliver import back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        self._recorded_stop(robot, 0.9)
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.3,
                      "delivery.back_off_settle_s": 1.0, "delivery.back_off_rebase_m": None,
                      "delivery.back_off_ask_s": None}):
            with self.assertRaisesRegex(MoveError, "not let go in 1 s"):
                back_off(arm, Te, Re, 0.2, "back to the delivery look")
        self.assertGreater(np.linalg.norm(arm.tool()[0] - Te), 0.01)

    def test_near_the_mouth_it_asks_and_goes_on_slowly_at_fork_is_free(self):
        from rammp_feeding.deliver import FORK_FREE_BUTTON, LET_GO_ASK, back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        self._recorded_stop(robot, 0.05)                               # stopped a few mm back: maybe still in the mouth
        asked, speeds, straight = [], [], arm.straight

        def ask(text, buttons, timeout_s):
            asked.append((text, [b["button_id"] for b in buttons]))
            return FORK_FREE_BUTTON["button_id"]

        def spy(T, R, mps, label, **k):
            speeds.append(mps)
            return straight(T, R, mps, label, **k)
        arm.straight = spy
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.3,
                      "delivery.back_off_settle_s": 10.0, "delivery.back_off_rebase_m": 0.10,
                      "delivery.back_off_ask_s": 0.5}):
            back_off(arm, Te, Re, 0.2, "back to the delivery look", ask=ask)
        self.assertLess(np.linalg.norm(arm.tool()[0] - Te), 0.003)
        self.assertEqual(asked[0], (LET_GO_ASK, ["fork_free"]))
        self.assertEqual(speeds[0], 0.2)
        self.assertAlmostEqual(speeds[-1], min(0.2, float(cfg.delivery.approach_mps)))   # (slow once asked)

    def test_near_the_mouth_unanswered_it_stays_until_back_off_settle_s(self):
        from rammp_feeding.deliver import back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        self._recorded_stop(robot, 0.05)
        asked = []
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.3,
                      "delivery.back_off_settle_s": 1.5, "delivery.back_off_rebase_m": 0.10,
                      "delivery.back_off_ask_s": 0.5}):
            with self.assertRaisesRegex(MoveError, "not let go"):
                back_off(arm, Te, Re, 0.2, "back to the delivery look", ask=lambda *a: asked.append(a))
        self.assertTrue(asked)
        self.assertGreater(np.linalg.norm(arm.tool()[0] - Te), 0.01)

    def test_a_hand_holding_it_far_out_is_zeroed_again_at_most_back_off_rebase_max_times(self):
        """Held on every attempt (a hand on the fork, 7 N more each time it moves): re-zeroed twice, then no more --
        the let-go or the question only, and past back_off_settle_s stopped there."""
        from rammp_feeding.deliver import back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        self._recorded_stop(robot, 0.6, held_n=7.0)
        n = len(robot.moves)
        with setting({"delivery.guard_back_off": True, "delivery.back_off_wait_s": 0.3,
                      "delivery.back_off_settle_s": 2.0, "delivery.back_off_rebase_m": 0.10,
                      "delivery.back_off_rebase_max": 2, "delivery.back_off_ask_s": None}):
            with self.assertRaisesRegex(MoveError, "not let go"):
                back_off(arm, Te, Re, 0.2, "back to the delivery look")
        self.assertEqual(len(robot.moves) - n, 3)                      # the first stop, then two re-zeroed tries

    def test_never_settled_is_refused_after_back_off_settle_s(self):
        from rammp_feeding.deliver import back_off
        sc, robot, arm, (Te, Re) = self._at_mouth()
        robot.wrench_fn = lambda r: FORK_N + np.r_[RNG.normal(0, 1.5, 3), 0, 0, 0]
        q0, said = arm.q(), []
        with setting({"delivery.guard_back_off": True, "force.zero_wait_s": 0.2, "delivery.back_off_settle_s": 0.5}):
            with self.assertRaisesRegex(force.Unsettled, "still varies"):
                back_off(arm, Te, Re, 0.2, "back to the delivery look", said.append)
        self.assertEqual(arm.q(), q0)                                  # (nothing moved)
        self.assertTrue(said)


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


class PlungeCompliant(unittest.TestCase):
    """acquisition.plunge.impedance: off, the plunge's commands as before; on, compliant, a touch across ridden through
    under across_n and off_line_m, past either stopped and backed up. The fake arm follows its setpoints exactly (no
    spring): a deflection is put in by hand (Deflected)."""

    def setUp(self):
        from unittest import mock
        from rammp_feeding import record
        record.event = mock.MagicMock(wraps=record.event)
        self.addCleanup(setattr, record, "event", record.event._mock_wraps)

    def events(self):
        from rammp_feeding import record
        return [c.kwargs for c in record.event.call_args_list if c.args and c.args[0] == "plunge_compliant"]

    def _over(self, robot_cls=FakeRobot):
        sc = Scene()
        site(sc)
        robot = robot_cls(sc, scene.captured("home"))
        arm = Arm(robot)
        robot.raw = np.radians(scene.overlook_joints(arm))
        H = arm.tip()[2] - sc.table_z
        u = dict(top_z=sc.table_z + 0.03, gap_top=H - 0.03, floor_z=sc.table_z, gap_floor=H, height=0.03)
        return sc, robot, arm, u

    def _plunge(self, arm, u, on=True, **more):
        from rammp_feeding.acquire import plunge
        with setting({"acquisition.plunge.impedance.use": on, **more}):
            return plunge(arm, u, Path(tempfile.mkdtemp(dir=WORK)), scoop_after=False)

    def test_off_the_commands_are_as_before(self):
        """Off (the default), its other keys changed: the same goals as with them at their defaults, position control,
        nothing read from /ee_state."""
        self.assertFalse(cfg.acquisition.plunge.impedance.use)
        sent = []
        for more in ({}, {"acquisition.plunge.impedance.gains": "soft_hold", "acquisition.plunge.impedance.across_n": 0.1,
                          "acquisition.plunge.impedance.off_line_m": 1e-4}):
            sc, robot, arm, u = self._over()
            robot.wrench_fn = lambda r: np.full(6, np.nan)                  # (read, it would refuse)
            self._plunge(arm, u, on=False, **more)
            self.assertEqual(robot.ee_reads, 0)
            self.assertEqual(robot.moves, ["position"])
            sent.append(robot.goals[0])
        np.testing.assert_array_equal(sent[0]["positions"], sent[1]["positions"])
        np.testing.assert_array_equal(sent[0]["times"], sent[1]["times"])
        self.assertEqual(self.events(), [])

    def test_a_light_touch_across_is_ridden_through(self):
        sc, robot, arm, u = self._over()
        rim = sc.table_z + sc.rim_height
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[1.5, 0, 0, 0, 0, 0] if arm.tip(r.joints())[2]
                                                                 < rim else 0)
        end = sc.table_z + float(cfg.bowl.floor_above_table_m) + float(cfg.utensil.punch_floor_margin_m)
        self._plunge(arm, u)
        self.assertAlmostEqual(arm.tip()[2], end, delta=0.002)               # pierced to its end
        g = robot.goals[0]
        self.assertEqual(list(g["impedance"]["kq"]), list(cfg.motion.impedance.plunge.kq))
        ev = self.events()[-1]
        self.assertGreater(np.abs(ev["offset_deg"]).max(), 0.01)              # the springs carry the fork's weight
        self.assertEqual(ev["outcome"], "done")
        self.assertTrue(1.0 < ev["peak_across_n"] < 3.0, ev)
        self.assertLess(ev["peak_off_line_m"], 0.002)

    def test_a_hard_touch_across_stops_and_backs_up(self):
        sc, robot, arm, u = self._over()
        T0 = arm.tool()[0]
        rim = sc.table_z + sc.rim_height
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[0, 5.0, 0, 0, 0, 0] if arm.tip(r.joints())[2]
                                                                 < rim else 0)
        with self.assertRaisesRegex(MoveError, "across the way it goes.*backed up to where the plunge started"):
            self._plunge(arm, u)
        np.testing.assert_allclose(arm.tool()[0], T0, atol=0.002)
        self.assertEqual(robot.moves, ["impedance", "impedance"])            # the back-up compliant too
        self.assertIn("across", self.events()[-1]["outcome"])

    def test_pushed_off_its_line_stops_and_backs_up(self):
        test = self

        class Deflected(FakeRobot):
            """The tines' tips pushed 10 mm across (+x) once under the rim, while the plunge runs."""
            def joint_sample(self, wait_s=2.0):
                t, raw, eff = super().joint_sample(wait_s)
                if len(self.goals) == 1 and not self.traj.done():
                    q = np.degrees(raw)
                    if test.arm.tip(q)[2] < test.rim:
                        J = self.kin.jacobian(q, test.arm.tip_tool)[:3]
                        self.raw = raw = raw + np.linalg.pinv(J) @ np.array([0.010, 0.0, 0.0])
                return t, raw.copy(), eff
        sc, robot, self.arm, u = self._over(Deflected)
        self.rim = sc.table_z + sc.rim_height
        T0 = self.arm.tool()[0]
        robot.wrench_fn = lambda r: FORK_N + observer_noise()
        with self.assertRaisesRegex(MoveError, "pushed 1[0-9].[0-9] mm off the plunge's line.*backed up"):
            self._plunge(self.arm, u)
        np.testing.assert_allclose(self.arm.tool()[0], T0, atol=0.002)
        self.assertGreater(self.events()[-1]["peak_off_line_m"], 0.006)

    def test_where_it_cannot_be_compliant_it_runs_as_before(self):
        sc, robot, arm, u = self._over()
        arm.crosses_180 = lambda path: 0
        robot.wrench_fn = lambda r: FORK_N + observer_noise()
        self._plunge(arm, u)
        self.assertEqual(robot.moves, ["position"])
        ev = self.events()[-1]
        self.assertEqual(ev["outcome"], "position control")
        self.assertIn("joint 1 crosses", ev["why"])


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


class RobotTraces(unittest.TestCase):
    """Snorlax 12-03 (image b7f1ab1, force.stand.use): /ee_state as the stand's guard recorded it (tests/data/
    snorlax_20261203: t from the guard's zero, the force from it, the way down), replayed through ForceGuard. The fixed
    zero tripped in free air at the start of motion ("3.1 N across, 70 mm above its depth"; "6.1 N across, 121 mm
    above" with the fork held); the moving baseline (force.moving's rule: the last 3 readings against 0.5-0.2 s before,
    the first 0.4 s blanked) at the force-moving preset's limits (1.5 N along, 3 N across) does not, and still meets
    the floor where the fixed zero did. (At 2 N across, the put-back's free air reaches 2.2: why the preset says 3.)"""
    DATA = Path(__file__).parent / "data" / "snorlax_20261203"

    def replay(self, name, along_n=1.5, across_n=3.0, moving=True):
        z = np.load(self.DATA / (name + ".npz"))
        rows = iter(z["trace"])

        class Robot:
            def ee_wrench(self, max_age_s, wait_s=0.0):
                r = next(rows)
                return float(r[0]), np.r_[r[1:4], 0, 0, 0]
        g = force.ForceGuard(Robot(), "replay", axis=z["axis"], along_n=along_n, across_n=across_n,
                             **(dict(baseline_s=(0.2, 0.5), now_samples=3, blank_s=0.4) if moving else {}))
        g.base, g.t0 = np.zeros(6), 0.0
        for _ in range(len(z["trace"])):
            why = g()
            if why:
                return g.hit["kind"], float(g.hit["t_trip"]), float(z["trace"][-1, 0])
        return None

    def test_the_fixed_zero_tripped_in_free_air_the_moving_baseline_does_not(self):
        for name, lim in (("pick_free_air_3.1N_across", 3.0), ("put_free_air_6.1N_across", 6.0)):
            kind, t, end = self.replay(name, 3.0, lim - 0.05, moving=False)
            self.assertEqual(kind, "across", name)                        # (as the robot did)
            self.assertIsNone(self.replay(name), name)

    def test_the_floor_still_met(self):
        kind, t, end = self.replay("pick_floor_3.7N_along")
        self.assertEqual(kind, "along")
        self.assertLess(end - t, 0.15)                                    # (with the fixed zero's own stop, or before)

    def test_the_held_forks_free_air_needs_3_n_across(self):
        self.assertIsNone(self.replay("put_free_air_2.2N_across_moving"))
        self.assertEqual(self.replay("put_free_air_2.2N_across_moving", 1.0, 2.0)[0], "across")


class StandDatum(unittest.TestCase):
    """force.stand.datum: the fingers onto the opening's floor by touch, backed off, the floor kept; the put-back
    seats the block where the pick held it. force.stand.lift_n: the lift stopped when it drags the stand."""

    def _pick(self, floor_dz, more=None, stop_after="hold"):
        from rammp_feeding import fork
        sc = Scene()
        robot = FakeRobot(sc, scene.captured("home"))
        fork.save_state(dict(holding=False))
        arm = Arm(robot)
        g = fork.Gripper(robot.gripper, robot.gripper_position)
        floor = sc.hole_at[2] - sc.hole_depth + floor_dz
        robot.wrench_fn = lambda r: observer_noise() + (np.r_[0, 0, 6.0, 0, 0, 0] if Stand.tips_z(r) < floor else 0)
        with setting(dict({"force.stand.use": True, "force.stand.datum": True}, **(more or {}))):
            out = fork.pick_up(robot, arm, g, out=None, stop_after=stop_after)
        return sc, robot, arm, g, floor, out

    def test_onto_the_floor_backed_off_and_kept(self):
        from rammp_feeding import fork
        sc, robot, arm, g, floor, out = self._pick(0.004)
        s = fork.state()
        self.assertAlmostEqual(s["socket_floor"]["z"], floor, delta=0.0006)
        self.assertAlmostEqual(Stand.tips_z(robot), s["socket_floor"]["z"] + float(cfg.force.stand.floor_gap_m),
                               delta=0.0006)                       # (the fingers opened clear of the floor)
        self.assertAlmostEqual(s["held_tool_z"], arm.tool()[0][2], delta=1e-4)
        self.assertTrue(s["holding"])

    def test_the_fast_leg_is_recorded_as_meant_to_meet_nothing(self):
        """kit eval touch reads the record: the fast leg (min_travel past its end) says expect "nothing", the floor's
        touch expect "contact"."""
        from unittest import mock
        from rammp_feeding import fork
        with mock.patch.object(fork.record, "event", wraps=fork.record.event) as ev:
            self._pick(0.004)
        touches = {c.kwargs["label"]: c.kwargs for c in ev.call_args_list if c.args[:1] == ("touch",)}
        self.assertIsNone(touches["into the opening"]["met"])
        self.assertEqual(touches["into the opening"]["expect"], "nothing")
        self.assertEqual(touches["onto the opening's floor"]["met"], "along")
        self.assertEqual(touches["onto the opening's floor"]["expect"], "contact")

    def test_the_put_back_seats_the_block_where_it_was_held(self):
        from rammp_feeding import fork
        sc, robot, arm, g, floor, out = self._pick(0.004, stop_after="")
        held = fork.state()["held_tool_z"]
        seat = held + 0.0005                                         # (the block on its seat, the fingers as held)
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[0, 0, 5.0, 0, 0, 0]
                                                                 if r.kin.fk(r.joints())[0][2] < seat else 0)
        from unittest import mock
        with setting({"force.stand.use": True, "force.stand.datum": True}), \
                mock.patch.object(fork.record, "event", wraps=fork.record.event) as ev:
            self.assertTrue(fork.put_down(robot, Arm(robot), g)["put_down"])
        meant = [c.kwargs for c in ev.call_args_list if c.args[:1] == ("stop_meant",)]
        self.assertTrue(any(m.get("label") == "into the stand" for m in meant), meant)   # (kit eval: the move's end)
        lowered = [m for m in robot.goals if m["positions"].shape[0] > 1]
        self.assertTrue(any(abs(robot.kin.fk(np.degrees(m["positions"][-1]))[0][2] - held) < 1e-3 for m in lowered))

    def test_the_blocks_top_met_is_a_miss(self):
        from rammp_feeding import fork
        with self.assertRaisesRegex(MoveError, "into the opening STOPPED: met something .* early|before .*the fingers "
                                               "met the block"):
            self._pick(0.030)                                        # (met 30 mm up a 40 mm opening: past halfway)

    def test_no_floor_is_refused_where_it_stopped(self):
        from rammp_feeding import fork
        with self.assertRaisesRegex(MoveError, "the fingers met no floor 20 mm past where the finder puts it"):
            self._pick(-0.05, stop_after="in")
        self.assertNotIn("socket_floor", fork.state())
        self.assertTrue(fork.state()["in_holder"])                     # (a later pick comes straight back up first)

    def test_no_floor_with_the_fallback_goes_to_the_computed_depth(self):
        from rammp_feeding import fork
        sc, robot, arm, g, floor, out = self._pick(-0.05, {"force.stand.datum_fallback": True}, stop_after="in")
        self.assertNotIn("socket_floor", fork.state())
        h = fork.Hole.from_json(fork.state()["hole"])
        self.assertAlmostEqual(Stand.tips_z(robot), h.centre[2] - float(cfg.utensil.pick.insert_m), delta=0.001)

    def test_one_slow_segment_and_the_depth_check_off(self):
        """datum_fast_mps null: one slow touch from hover. The finder's insert_m + floor_clear_m check (here 36 + 8
        over a 38 mm opening: refused without the datum) is off in datum mode: the floor is the target."""
        from rammp_feeding import fork
        more = {"force.stand.datum_fast_mps": None, "utensil.pick.insert_m": 0.036}
        sc, robot, arm, g, floor, out = self._pick(0.004, more)
        self.assertAlmostEqual(fork.state()["socket_floor"]["z"], floor, delta=0.0006)
        fork.save_state(dict(holding=False))
        robot = FakeRobot(Scene(), scene.captured("home"))
        with setting({"utensil.pick.insert_m": 0.036}):
            with self.assertRaisesRegex(MoveError, "clear of its floor"):
                fork.pick_up(robot, Arm(robot), fork.Gripper(robot.gripper, robot.gripper_position), out=None,
                             stop_after="in")

    def test_the_lift_dragging_the_stand_stops(self):
        from rammp_feeding import fork
        sc, robot, arm, g, floor, out = self._pick(0.004)
        z = arm.tool()[0][2]
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[0, 0, -4.0, 0, 0, 0]
                                                                 if r.kin.fk(r.joints())[0][2] > z + 0.01 else 0)
        with setting({"force.stand.lift_n": 3.0, "utensil.pick.lift_recover.use": False}):
            with self.assertRaisesRegex(MoveError, "lift the fork STOPPED: .* dragging it"):
                fork.pick_up(robot, arm, g, out=None, start_at="lift", stop_after="lift")
        robot.wrench_fn = lambda r: FORK_N + observer_noise()
        with setting({"force.stand.lift_n": 3.0}):
            fork.pick_up(robot, Arm(robot), g, out=None, start_at="lift", stop_after="lift")

    def _dragging_lift(self, up=0.001):
        from rammp_feeding import fork
        sc, robot, arm, g, floor, out = self._pick(0.004)
        z = arm.tool()[0][2]
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[0, 0, -4.0, 0, 0, 0]
                                                                 if r.kin.fk(r.joints())[0][2] > z + up else 0)
        return robot, arm, g, z

    def test_a_lift_stopped_in_the_stand_lets_go_by_itself(self):
        """The twin (6df2ef4): the drag guard stopped the lift 1.1 mm up -- the fingers left in the block, the action
        not recoverable. lift_recover (on): back down to the hold, the put-back's release, out of the opening, and
        LiftRecovered (the engine: recoverable, retry pick_up_fork)."""
        from unittest import mock
        from rammp_feeding import fork
        for up in (0.001, 0.005):                       # (1 mm: within motion.arrived_m, let go there; 5: back down)
            robot, arm, g, z = self._dragging_lift(up)
            n = len(robot.goals)
            with setting({"force.stand.lift_n": 3.0}), \
                    mock.patch.object(fork.record, "event", wraps=fork.record.event) as ev:
                with self.assertRaisesRegex(fork.LiftRecovered, "retry pick_up_fork"):
                    fork.pick_up(robot, arm, g, out=None, start_at="lift")
            s = fork.state()
            self.assertFalse(s["holding"])
            self.assertGreater(robot.gripper_position(), float(fork.P().gripper_open) + float(fork.P().lock_margin))
            self.assertGreater(arm.tool()[0][2], z + 0.02)                   # (out of the opening)
            got = [c.kwargs for c in ev.call_args_list if c.args[:1] == ("lift_recovered",)]
            self.assertTrue(got and got[-1]["ok"], got)
            if up > 0.002:                                                   # (it went back down to the hold first)
                lows = [robot.kin.fk(np.degrees(m["positions"][-1]))[0][2] for m in robot.goals[n:]]
                self.assertLess(min(lows), z + 0.001, lows)

    def test_a_lift_stopped_by_the_torque_guard_lets_go_too(self):
        """Snorlax 12-04, twice: the joint-torque guard stopped the lift (J2 stepped 3.82 and 4.02 N.m after a 5 N
        bottomed entry), no drag guard on."""
        from rammp_feeding import fork
        sc, robot, arm, g, floor, out = self._pick(0.004)
        z = arm.tool()[0][2]
        robot.wrench_fn = lambda r: FORK_N + observer_noise()
        robot.effort_fn = lambda t: np.r_[0, 4.0 if robot.kin.fk(robot.joints())[0][2] > z + 0.001 else 0.0,
                                          0, 0, 0, 0, 0]                    # (J2 steps 4 N.m once 1 mm up)
        with self.assertRaisesRegex(fork.LiftRecovered, "torque"):
            fork.pick_up(robot, arm, g, out=None, start_at="lift")
        self.assertFalse(fork.state()["holding"])

    def test_a_lift_risen_too_far_or_not_let_go_stays_as_before(self):
        from rammp_feeding import fork
        robot, arm, g, z = self._dragging_lift()
        with setting({"force.stand.lift_n": 3.0, "utensil.pick.lift_recover.max_risen_m": 0.0}):
            with self.assertRaisesRegex(MoveError, "lift the fork STOPPED: .* fingers still in the block") as e:
                fork.pick_up(robot, arm, g, out=None, start_at="lift")
        self.assertNotIsInstance(e.exception, fork.LiftRecovered)
        self.assertTrue(fork.state()["holding"])
        robot, arm, g, z = self._dragging_lift()
        held = fork.state()["held_at"]
        g2 = fork.Gripper(lambda *a: None, lambda: held)                    # (closing commanded: they stay where held)
        with setting({"force.stand.lift_n": 3.0}):
            with self.assertRaisesRegex(MoveError, "lift the fork STOPPED: .* fingers still in the block") as e:
                fork.pick_up(robot, arm, g2, out=None, start_at="lift")
        self.assertNotIsInstance(e.exception, fork.LiftRecovered)


class RimFromTable(unittest.TestCase):
    """utensil.pick.rim_z_from_table: the rim's height from the table + a ruler, the finders' x, y and turn kept."""

    def _arm(self):
        from rammp_feeding import fork
        sc = Scene()
        robot = FakeRobot(sc, scene.captured("home"))
        fork.save_state(dict(holding=False))
        arm = Arm(robot, held=fork.AtStand())
        robot.raw = np.radians(scene.captured("fork_look"))
        return sc, robot, arm

    def _on(self, sc, rim_dz, on=True):
        th = float(cfg.workspace.table_height_m)
        return {"utensil.pick.rim_z_from_table": on, "utensil.pick.rim_above_table_m": sc.hole_at[2] - th + rim_dz}

    def test_sam3_lays_its_mask_on_the_tables_height(self):
        from rammp_feeding import fork
        sc, robot, arm = self._arm()
        with setting(self._on(sc, 0.0, on=False)):
            before = fork.find(robot, arm, None)
        for dz in (0.0, 0.010):
            with setting(self._on(sc, dz)):
                h = fork.find(robot, arm, None)
            self.assertAlmostEqual(h.centre[2], sc.hole_at[2] + dz, delta=1e-6)
            self.assertLess(np.linalg.norm(h.centre[:2] - before.centre[:2]), 0.002 + 0.2 * dz)
            self.assertAlmostEqual(abs(float(h.long_axis @ before.long_axis)), 1.0, delta=1e-4)

    def test_blue_moves_its_centre_along_the_cameras_ray(self):
        """The blue finder's answer 15 mm off along the camera's ray (its height wrong, its pixel right): back on it."""
        from rammp_feeding import blue_rim, fork
        sc, robot, arm = self._arm()
        o, Rc = scene.camera_pose(arm, arm.q())
        true = np.asarray(sc.hole_at, float)
        ray = (true - o) / np.linalg.norm(true - o)
        seen = Rc.T @ (true + 0.015 * ray - o)                       # (camera frame, 15 mm too far along the ray)
        found = blue_rim.Found(True, confidence=1.0, centre=seen, long_axis=Rc.T @ np.r_[1.0, 0, 0],
                               y_axis=Rc.T @ np.r_[0, 1.0, 0], normal=Rc.T @ np.r_[0, 0, 1.0], height_m=0.3,
                               height_from="depth")
        real = blue_rim.find_opening
        blue_rim.find_opening = lambda *a, **k: found
        try:
            with setting(dict(self._on(sc, 0.0), **{"utensil.pick.finder": "blue", "utensil.pick.look_offset_m":
                                                    [0.0, 0.0, 0.0], "utensil.pick.blue.look_offset_m": None})):
                h = fork.find(robot, arm, None)
        finally:
            blue_rim.find_opening = real
        self.assertLess(np.linalg.norm(h.centre - true), 1e-6)

    def test_refused_without_the_ruler(self):
        from rammp_feeding import fork
        with setting({"utensil.pick.rim_z_from_table": True, "utensil.pick.rim_above_table_m": None}):
            with self.assertRaisesRegex(MoveError, "rim_z_from_table needs .*rim_above_table_m"):
                fork.rim_from_table()


class PlungeFloorKept(unittest.TestCase):
    def test_the_floor_met_is_kept_and_bounds_the_next_plunge(self):
        from rammp_feeding.acquire import plunge, plunge_depth
        from rammp_feeding.config import read_json
        sc, robot, arm, u, end = Plunge()._over()
        floor = end + 0.006
        robot.wrench_fn = lambda r: FORK_N + observer_noise() + (np.r_[0, 0, 15.0, 0, 0, 0]
                                                                 if arm.tip(r.joints())[2] < floor else 0)
        on = {"force.plunge.use": True, "force.plunge.persist_floor": True}
        with setting(on):
            plunge(arm, u, Path(tempfile.mkdtemp(dir=WORK)), scoop_after=False)
            kept = read_json(state_dir() / "scene_state.json")["bowl_floor_touched"]["z"]
            self.assertAlmostEqual(kept, floor, delta=0.0006)
            tip = float(arm.tip()[2]) + 0.10
            down, _ = plunge_depth(dict(u, gap_floor=0.5, gap_top=0.08, height=0.03), tip)   # (the depth reads it deep)
            self.assertAlmostEqual(tip - down, kept + float(cfg.utensil.punch_floor_margin_m), delta=1e-9)
        site(sc)                                                     # (a new meal's reading: none kept)
        with setting({"force.plunge.use": True}):
            self.assertNotIn("bowl_floor_touched", read_json(state_dir() / "scene_state.json"))


class Touch(unittest.TestCase):
    """force.touch: a straight move that stops on contact and gives where the force first rose (the datum)."""

    def _arm(self, delay=0, lag=0):
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        robot.raw = np.radians(scene.overlook_joints(arm))
        robot.ee_delay, robot.stop_lag_steps = delay, lag
        return robot, arm

    @staticmethod
    def surface(arm, z, f=(0.0, 0.0, 6.0)):
        """A surface at tool z (the tool's origin meets it): f on the tool once under it (pressing down, world pushes up)."""
        return lambda r: FORK_N + observer_noise() + (np.r_[f, 0, 0, 0] if arm.tool(r.joints())[0][2] < z else 0)

    def test_onset_is_the_datum_and_the_stop_comes_after_it(self):
        robot, arm = self._arm(delay=3, lag=6)                   # the observer 3 readings behind, the halt 60 ms long
        z0 = float(arm.tool()[0][2])
        wall = z0 - 0.020
        robot.wrench_fn = self.surface(arm, wall)
        t = force.touch(arm, [0, 0, -1], 0.040, "touch test", inside=("table",))
        self.assertEqual(t.kind, "along")
        self.assertAlmostEqual(t.tool_at[2], wall, delta=0.0006)        # (3 readings at 0.1 mm each, behind it)
        self.assertLess(t.stop_tool[2], t.tool_at[2] - 0.0004)          # on past it: 1 more reading + the halt
        self.assertAlmostEqual(t.overtravel_m, t.tool_at[2] - t.stop_tool[2], delta=1e-6)
        self.assertAlmostEqual(t.travelled_m, z0 - t.tool_at[2], delta=1e-6)
        self.assertAlmostEqual(arm.tip(t.q_onset)[2], t.tip_at[2], delta=1e-9)
        self.assertAlmostEqual(arm.tool()[0][2], t.stop_tool[2], delta=1e-6)   # (no back-off asked)

    def drifting(self, robot, arm, wall=None, n_per_mm=0.1):
        """Snorlax's free-air drift: the estimate's force back up the way down grows 0.1 N per mm of travel; a wall
        (tool z) adds 6 N under it. In real time (the fake's effort_fn paces it at 100 Hz): the baseline's lag is in s."""
        z0 = float(arm.tool()[0][2])
        robot.effort_fn = lambda t: np.zeros(7)
        return lambda r: FORK_N + observer_noise() + np.r_[0, 0, n_per_mm * 1000 * (z0 - arm.tool(r.joints())[0][2]) +
                                                            (6.0 if wall is not None and arm.tool(r.joints())[0][2]
                                                             < wall else 0), 0, 0, 0]

    def test_a_fixed_zero_false_trips_on_the_drift_the_moving_baseline_does_not(self):
        robot, arm = self._arm()
        robot.wrench_fn = self.drifting(robot, arm)
        with setting({"force.touch.baseline_s": None}):
            t = force.touch(arm, [0, 0, -1], 0.030, "touch test", inside=("table",))
        self.assertLess(t.travelled_m, 0.015)                           # 1 N of drift at ~10 mm: a false contact
        robot, arm = self._arm()
        robot.wrench_fn = self.drifting(robot, arm)
        self.assertIsNone(force.touch(arm, [0, 0, -1], 0.030, "touch test", inside=("table",)))   # 3 N over 30 mm

    def test_the_moving_baseline_still_meets_the_wall(self):
        robot, arm = self._arm()
        wall = float(arm.tool()[0][2]) - 0.020
        robot.wrench_fn = self.drifting(robot, arm, wall)
        t = force.touch(arm, [0, 0, -1], 0.030, "touch test", inside=("table",))
        self.assertEqual(t.kind, "along")
        self.assertAlmostEqual(t.tool_at[2], wall, delta=0.0006)

    def test_the_start_of_motion_spike_is_blanked(self):
        """Snorlax: the start of motion reads as a spike (the observer's 25-40 ms lag): here 3 N across for the first
        0.2 s, in real time. Blanked for force.touch.blank_s (0.4 s): not a contact, the wall met; blank 0: a miss."""
        def arm_with_spike():
            robot, arm = self._arm()
            wall = float(arm.tool()[0][2]) - 0.012
            robot.effort_fn = lambda t: np.zeros(7)
            t0 = [None]

            def felt(r):
                t0[0] = t0[0] or time.time()
                spike = np.r_[3.0, 0, 0, 0, 0, 0] if time.time() - t0[0] < 0.2 else 0
                return FORK_N + observer_noise() + spike + (np.r_[0, 0, 6.0, 0, 0, 0]
                                                            if arm.tool(r.joints())[0][2] < wall else 0)
            robot.wrench_fn = felt
            return robot, arm, wall
        robot, arm, wall = arm_with_spike()
        with setting({"force.touch.blank_s": 0.4}):
            t = force.touch(arm, [0, 0, -1], 0.030, "touch test", inside=("table",))
        self.assertAlmostEqual(t.tool_at[2], wall, delta=0.0008)
        robot, arm, wall = arm_with_spike()
        with self.assertRaisesRegex(MoveError, "touch test STOPPED: .* across the way it goes"):
            force.touch(arm, [0, 0, -1], 0.030, "touch test", inside=("table",))

    def test_every_guard_on_the_moving_baseline_with_force_moving(self):
        """force.moving.use: a ForceGuard naming no baseline of its own takes force.moving's; off, the zero as merged."""
        robot, arm = self._arm()
        self.assertIsNone(force.ForceGuard(robot, "x", limit_n=3.0).baseline_s)
        with setting({"force.moving.use": True}):
            g = force.ForceGuard(robot, "x", limit_n=3.0)
        self.assertEqual((g.baseline_s, g.now_samples, g.blank_s), ((0.2, 0.5), 3, 0.4))

    def test_the_torque_guard_first_is_a_contact_at_its_stop(self):
        """Arm.run checks the joint-torque guard before the force: a touch it stops is a contact (kind torque), not a
        miss -- its onset where the arm stopped when the force had not yet passed its limit."""
        robot, arm = self._arm()
        z0 = float(arm.tool()[0][2])
        wall = z0 - 0.012
        robot.wrench_fn = lambda r: FORK_N + observer_noise()                  # (the force never rises)
        robot.effort_fn = lambda t: np.r_[0, 12.0 if arm.tool(robot.joints())[0][2] < wall else 0.0, 0, 0, 0, 0, 0]
        t = force.touch(arm, [0, 0, -1], 0.030, "touch test", back_off_m=0.002, inside=("table",))
        self.assertEqual(t.kind, "torque")
        self.assertAlmostEqual(t.tool_at[2], wall, delta=0.001)
        self.assertAlmostEqual(arm.tool()[0][2], t.tool_at[2] + 0.002, delta=0.0006)

    def test_back_off_from_the_onset(self):
        robot, arm = self._arm(lag=8)
        wall = float(arm.tool()[0][2]) - 0.015
        robot.wrench_fn = self.surface(arm, wall)
        t = force.touch(arm, [0, 0, -1], 0.040, "touch test", back_off_m=0.004, inside=("table",))
        self.assertAlmostEqual(arm.tool()[0][2], t.tool_at[2] + 0.004, delta=0.0005)

    def test_nothing_met_is_none_at_its_end(self):
        robot, arm = self._arm()
        z0 = float(arm.tool()[0][2])
        robot.wrench_fn = lambda r: FORK_N + observer_noise()
        self.assertIsNone(force.touch(arm, [0, 0, -1], 0.030, "touch test", inside=("table",)))
        self.assertAlmostEqual(arm.tool()[0][2], z0 - 0.030, delta=0.001)

    def test_met_early_is_a_miss_backed_off(self):
        robot, arm = self._arm()
        wall = float(arm.tool()[0][2]) - 0.010
        robot.wrench_fn = self.surface(arm, wall)
        with self.assertRaisesRegex(MoveError, "touch test STOPPED: met something 10 mm along, before 25 mm.*backed "
                                               "off 3 mm"):
            force.touch(arm, [0, 0, -1], 0.040, "touch test", min_travel_m=0.025, back_off_m=0.003, inside=("table",))
        self.assertAlmostEqual(arm.tool()[0][2], wall + 0.003, delta=0.0006)

    def test_across_the_way_is_a_miss(self):
        robot, arm = self._arm()
        wall = float(arm.tool()[0][2]) - 0.010
        robot.wrench_fn = self.surface(arm, wall, f=(4.0, 0.0, 0.0))
        with self.assertRaisesRegex(MoveError, "touch test STOPPED: \\d.\\d N across the way it goes"):
            force.touch(arm, [0, 0, -1], 0.040, "touch test", across_n=3.0, inside=("table",))

    def test_touch_table_has_its_own_side_limit(self):
        """rammp touch-table (jog.touch_table): its side limit force.table.across_n (3 N), not force.touch.along_n (1 N,
        as it was): Snorlax's observer drifted 1.9-3.3 N sideways in free air on the way down. A 2 N sideways step 8 mm
        above the table: under 3 N the table is met and recorded; at the old 1 N it stops as a side force, said so --
        never "met" -- and no height recorded."""
        from rammp_feeding import jog, record

        def arm_over_table():
            robot, arm = self._arm()
            z0 = float(arm.tool()[0][2])
            table, side = z0 - 0.020, z0 - 0.012
            robot.wrench_fn = lambda r: (FORK_N + observer_noise()
                                         + (np.r_[2.0, 0, 0, 0, 0, 0] if arm.tool(r.joints())[0][2] < side else 0)
                                         + (np.r_[0, 0, 6.0, 0, 0, 0] if arm.tool(r.joints())[0][2] < table else 0))
            return robot, arm, table

        def touches():
            s = record._dir["session"] / "events.jsonl"
            return [e for e in map(json.loads, s.read_text().splitlines()) if e.get("name") == "touch"]
        self.assertEqual(float(cfg.force.table.across_n), 3.0)
        record.session("touch-table")
        robot, arm, table = arm_over_table()
        jog.touch_table(arm)
        self.assertEqual(len(touches()), 1)
        self.assertAlmostEqual(touches()[-1]["tool"][2], table, delta=0.0006)
        robot, arm, table = arm_over_table()
        with setting({"force.table.across_n": 1.0}), self.assertLogs("rammp", "INFO") as logs, \
                self.assertRaisesRegex(MoveError, r"onto the table STOPPED: \d\.\d N across the way it goes \(at most "
                                                  r"1\.0\): a side force, not a contact.* -- the table NOT touched, "
                                                  r"no height recorded \(the side limit: force\.table\.across_n\)"):
            jog.touch_table(arm)
        said = [m for m in logs.output if "onto the table" in m and "mm along" in m]
        self.assertTrue(said and all("a side force" in m and " met " not in m for m in said), said)
        self.assertEqual(len(touches()), 1)                             # (nothing recorded for the side force)
        self.assertGreater(arm.tool()[0][2], table + 0.004)             # (stopped well above it)

    def test_poorly_observed_refused_before_moving(self):
        robot, arm = self._arm()
        gain, lever = force.observability(arm.kin, arm.q(), [0, 0, -1])
        self.assertGreater(gain, 0.9)                              # (well inside the arm's reach: seen whole)
        self.assertGreater(lever, 0.2)
        robot.wrench_fn = lambda r: FORK_N + observer_noise()
        with setting({"force.touch.min_gain": gain + 0.01}):
            with self.assertRaisesRegex(MoveError, "touch test REFUSED: the arm's force estimate sees a force along the "
                                                   "way poorly here"):
                force.touch(arm, [0, 0, -1], 0.030, "touch test", inside=("table",))
        self.assertEqual(robot.moves, [])
        self.assertEqual(robot.ee_reads, 0)

    def test_observability_shrinks_at_the_stretched_arm(self):
        """Straight out (every joint 0 but the shoulder level): a force along the arm makes no torque -- refused."""
        robot, arm = self._arm()
        q = [0.0, 90.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        T, _ = arm.tool(q)
        radial = np.r_[T[:2], 0.0] / np.linalg.norm(T[:2])
        gain, lever = force.observability(arm.kin, q, radial)
        self.assertLess(lever, float(cfg.force.touch.min_lever_m))

    def test_the_stop_is_recorded_for_kit_eval(self):
        """The trace and the arm's telemetry carry absolute times, the stop's pose: kit eval touch reports latency and
        overtravel from them."""
        from rammp_feeding import kit_eval, record
        robot, arm = self._arm(delay=2, lag=5)
        record.session("test")
        wall = float(arm.tool()[0][2]) - 0.012
        robot.wrench_fn = self.surface(arm, wall)
        t = force.touch(arm, [0, 0, -1], 0.030, "touch eval", inside=("table",))
        run = kit_eval.Run.load(record._dir["session"])
        rows = {x.name: x for x in kit_eval.ev_touch(run, kit_eval.criteria([], run), None)}
        self.assertIn("met along", rows["touch touch eval"].value)
        self.assertIn("latency touch_eval", rows)
        over = rows["overtravel touch_eval"]
        self.assertTrue(over.ok, over.value)                     # (10 mm/s: judged)
        self.assertAlmostEqual(float(over.value.split(" mm")[0]), 1000 * t.overtravel_m, delta=0.15)


class Persist(unittest.TestCase):
    def test_merged_into_the_state_file_the_rest_kept(self):
        from rammp_feeding.config import persist, read_json
        f = state_dir() / "persist_test.json"
        f.write_text(json.dumps(dict(a=1, b=dict(c=2))))
        got = persist("persist_test.json", b=dict(d=3), e=[1.5])
        self.assertEqual(got, dict(a=1, b=dict(d=3), e=[1.5]))
        self.assertEqual(read_json(f), got)
        f.unlink()
        self.assertEqual(persist("persist_test.json", x=1), dict(x=1))
        f.write_text("{not json")
        with self.assertRaises(config.Unreadable):
            persist("persist_test.json", x=2)
        self.assertEqual(f.read_text(), "{not json")              # (never overwritten)
        f.unlink()


class Settled(unittest.TestCase):
    def test_waits_for_the_swing_to_die_and_times_out_on_a_slide(self):
        robot = FakeRobot(Scene(), scene.captured("deliver"))
        t0 = time.time()
        robot.wrench_fn = lambda r: np.r_[0, 0, -4.0 + 2.0 * np.exp(-(time.time() - t0) / 0.15)    # swinging, dying out
                                          * np.sin(40 * (time.time() - t0)), 0, 0, 0] + observer_noise()
        w = force.settled(robot, "t", 0.5, 0.6, 5.0)
        self.assertGreater(time.time() - t0, 0.5)
        self.assertAlmostEqual(w[2], -4.0, delta=0.2)
        robot.wrench_fn = lambda r: np.r_[0, 0, -4.0 + 9.0 * (time.time() - t0), 0, 0, 0]          # sliding: never
        with self.assertRaisesRegex(MoveError, "t: the force on the tool did not settle in 0.8 s"):
            force.settled(robot, "t", 0.3, 0.6, 0.8)


if __name__ == "__main__":
    unittest.main(verbosity=1)
