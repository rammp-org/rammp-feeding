"""The fork's pick after the fingers bottomed out on the holder's floor (fork._off_the_floor, utensil.pick.bottomed_rise_m),
and the lift's recovery seated by the joint torques (fork._lift_back), from the joint torques recorded on Snorlax
(tests/data/lift_preload.npz: joint torques and tool heights only, no images). (python3 tests/unit_fork_floor.py)

2026-12-07 20:38 and 20:39 (the holder at 0.618, -0.077): the insert stopped on joint 2's torque step at its depth,
the pick went on (utensil.pick.torque_bottomed_within_m), and the lift stopped 4-5 mm up on the same guard both times:
the stop left the arm pressed on the floor, and the lift let that go as a step. 12-04 06:43 the same after a stop on
the force guard. Lifts that started free never stepped."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from fixture import WORK  # noqa: E402,F401  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402

from rammp_feeding import config, fork  # noqa: E402
from rammp_feeding.arm import MoveError, TorqueGuard  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402

DATA = np.load(Path(__file__).resolve().parent / "data" / "lift_preload.npz")
PRESSED = ("p20261207_203830_lift_after_torque_bottom", "p20261207_203925_lift_after_torque_bottom",
           "p20261204_064305_lift_after_force_bottom")
FREE = ("p20261207_204026_lift_free_insert", "p20261204_062058_lift_insert_032", "p20261204_062853_lift_insert_032",
        "p20261204_063341_lift_insert_032")


def first_step(tau, limit=3.0):
    g = TorqueGuard(limit)
    for k, x in enumerate(tau):
        hit = g.update(x)
        if hit:
            return k, hit
    return None, None


class Recorded(unittest.TestCase):
    def test_a_lift_from_the_pressed_floor_steps_and_a_free_one_does_not(self):
        """The guard (guards.torque_step_nm.fork 3.0, the arm's own TorqueGuard) over the recorded lifts: each lift
        that started pressed on the floor (joint 2 at -14.1..-14.7 N.m) stops on joint 2 within 9 readings; the free
        ones (-16.4..-17.4) run their whole way (120-170 readings) under it."""
        for k in PRESSED:
            tau = DATA[k + "__tau"]
            at, hit = first_step(tau)
            self.assertIsNotNone(hit, k)
            self.assertEqual(hit[0], 1, k)                      # (joint 2)
            self.assertLess(at, 10, k)
            self.assertGreater(tau[0, 1], -15.0, k)
        for k in FREE:
            tau = DATA[k + "__tau"]
            self.assertIsNone(first_step(tau)[1], k)
            self.assertGreater(len(tau), 100, k)
            self.assertLess(tau[0, 1], -16.0, k)

    def test_the_rise_clears_where_the_floor_was_first_felt(self):
        """20:38's insert: joint 2 held -18.0..-18.3 N.m over its last 10 mm, then unloaded to -14.8 at the stop. The
        floor was first felt (joint 2 up 1 N.m from that level) 1.0 mm above where the arm's reading stopped (1.6
        from the reading before): the
        default rise (bottomed_rise_m) clears it with the CAD's 2 mm floor gap to spare, less 1 mm."""
        tau, z = DATA["p20261207_203828_into_the_opening__tau"][:, 1], DATA["p20261207_203828_into_the_opening__z"]
        free = float(np.median(tau[-12:-4]))           # (its level just before: it changes with the pose)
        felt = next(k for k in range(len(tau)) if tau[k] > free + 1.0 and all(tau[k:] > free + 1.0))
        past = float(z[felt] - z[-1])
        self.assertGreater(past, 0.0008)
        self.assertLess(past, 0.0025)
        self.assertGreaterEqual(fork.BOTTOMED_RISE_M, past + 0.001)


class _Arm:
    def __init__(self, at):
        self.at = np.asarray(at, float)
        self.held = None

    def tool(self, q=None):
        return self.at, np.eye(3)

    def hold(self, what):
        self.held = what


class _Hole:
    centre = np.array([0.618, -0.077, 0.277])


class _Run:
    def __init__(self, at):
        self.arm, self.h, self.R = _Arm(at), _Hole(), np.eye(3)

    def save(self, **kw):
        pass


class Patched:
    """fork's moves and steps replaced by recorders for one test."""

    def __init__(self, **swap):
        self.swap, self.old, self.calls = swap, {}, []

    def __enter__(self):
        for k, v in self.swap.items():
            self.old[k] = getattr(fork, k)
            setattr(fork, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self.old.items():
            setattr(fork, k, v)


class OffTheFloor(unittest.TestCase):
    T = np.array([0.618, -0.077, 0.2862])

    def setUp(self):
        self.keys = {k: cfg.get(k, None) for k in ("utensil.pick.bottomed_rise_m", "force.stand.datum",
                                                  "utensil.pick.torque_bottomed_within_m")}
        config._set(cfg, "force.stand.datum", False)
        config._set(cfg, "utensil.pick.torque_bottomed_within_m", 0.008)

    def tearDown(self):
        for k, v in self.keys.items():
            config._set(cfg, k, v)

    def in_step(self, into, at, rise=KeyError):
        if rise is KeyError:
            from rammp_feeding import guard_replay
            guard_replay._unset(cfg, "utensil.pick.bottomed_rise_m")
        else:
            config._set(cfg, "utensil.pick.bottomed_rise_m", rise)
        moves = []
        with Patched(_into=into, tool_at=lambda h, R, dz: self.T,
                     _straight=lambda arm, T, R, mps, label, check, away=False, **k: moves.append((T, label, away))):
            fork.in_step(_Run(at))
        return moves

    def torque_stop(self, *a, **k):
        raise MoveError("into the opening STOPPED: joint 2 torque stepped -18.22 -> -14.81 N.m -- something is in "
                        "contact")

    def test_after_a_torque_stop_at_the_floor_it_rises_unguarded_before_the_fingers_open(self):
        at = self.T + [0.0, 0.0, 0.0006]                 # (20:38: 0.1 mm above its depth -- the arm's own reading)
        moves = self.in_step(self.torque_stop, at)
        self.assertEqual(len(moves), 1)
        T, label, away = moves[0]
        self.assertTrue(away)                            # (the torque guard off: backing off a contact)
        self.assertAlmostEqual(T[2] - at[2], fork.BOTTOMED_RISE_M, places=6)
        self.assertTrue(np.allclose(T[:2], at[:2]))

    def test_after_a_force_stop_at_the_floor_too(self):
        moves = self.in_step(lambda *a, **k: True, self.T + [0.0, 0.0, 0.001], rise=0.0035)
        self.assertEqual([(round(m[0][2] - self.T[2], 4), m[2]) for m in moves], [(0.0045, True)])

    def test_run_to_its_depth_or_off_it_does_not_rise(self):
        self.assertEqual(self.in_step(lambda *a, **k: False, self.T), [])        # (20:40: no floor met)
        self.assertEqual(self.in_step(self.torque_stop, self.T, rise=0.0), [])  # (0: as before)
        with self.assertRaises(MoveError):                                       # (higher up: a miss, no rise)
            self.in_step(self.torque_stop, self.T + [0.0, 0.0, 0.02])


class LiftRecovery(unittest.TestCase):
    """The lift's recovery back down onto the seat stopped by the joint torques at the hold (20:38: 0.4 mm above it)
    is seated, as the put-back's lower_step counts it: the fingers let go and out, a pick may retry."""

    def setUp(self):
        self.keys = {k: cfg.get(k, None) for k in ("utensil.pick.lift_recover", "utensil.pick.seat_tol_m")}
        config._set(cfg, "utensil.pick.lift_recover", {"use": True, "max_risen_m": 0.010})
        config._set(cfg, "utensil.pick.seat_tol_m", 0.02)

    def tearDown(self):
        for k, v in self.keys.items():
            config._set(cfg, k, v)

    def back(self, stop_above):
        T_hold = np.array([0.618, -0.077, 0.2863])
        r = _Run(T_hold + [0.0, 0.0, 0.0046])
        steps = []

        def into(arm, T, *a, **k):
            r.arm.at = np.asarray(T, float) + [0.0, 0.0, stop_above]
            raise MoveError("back onto the seat STOPPED: joint 2 torque stepped -18.40 -> -15.04 N.m -- something is "
                            "in contact")
        with Patched(_into=into, _fork=lambda arm, at: None, release_step=lambda r: steps.append("release"),
                     up_step=lambda r: steps.append("up")):
            why = MoveError("lift the fork STOPPED: joint 2 torque stepped -16.22 -> -20.38 N.m -- something is in "
                            "contact")
            try:
                fork._lift_back(r, T_hold, why)
            except fork.LiftRecovered:
                return steps, True
        return steps, False

    def test_a_torque_stop_at_the_hold_is_seated_and_let_go(self):
        self.assertEqual(self.back(0.0004), (["release", "up"], True))

    def test_a_torque_stop_well_above_the_hold_stays_stopped(self):
        self.assertEqual(self.back(0.03), ([], False))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1] + sys.argv[1:])
