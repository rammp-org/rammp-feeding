"""The guards replayed on records from Snorlax (rammp_feeding.guard_replay; tests/data/guard_records: the numeric traces
of nine guarded moves of 2026-12-06/07, copied from the robot's run folders with their config.yaml and move events,
no images), and the two guard changes of 0.8.39: a torque stop at the opening's floor is the fingers bottomed out
(utensil.pick.torque_bottomed_within_m), and a guard on a moving baseline takes its zero at once
(force.moving.settle_zero) -- the approach and the back-off still wait. (python3 tests/unit_guard_replay.py)"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from fixture import WORK  # noqa: E402,F401  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from rammp_feeding import config, force, fork, guard_replay as G  # noqa: E402
from rammp_feeding.arm import MoveError  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402

RECORDS = Path(__file__).resolve().parent / "data" / "guard_records"
TODAY = RECORDS / "20261207_062812_drink_sip"           # (the robot's guard settings on 2026-12-07)


def rows(**keys):
    conf = yaml.safe_load((TODAY / "config.yaml").read_text())
    for k, v in keys.items():
        G._unset(conf, k) if v is KeyError else config._set(conf, k, v)
    return {r["key"].split("@")[0] + "@" + r["key"].split("@")[1][:16]: r
            for r in G.evaluate([RECORDS], G.Settings(conf))}


def one(R, run, label):
    got = [r for k, r in R.items() if k.startswith("%s/%s@" % (run, label))]
    assert len(got) >= 1, (run, label, list(R))
    return got


class Replay(unittest.TestCase):
    def test_every_recorded_stop_comes_back_at_the_same_reading(self):
        """With the settings each record was made with, the engine's ForceGuard stops each of these moves on the
        reading it stopped on at the robot, and lets the others run (the replay is the guard itself)."""
        n = 0
        for run in G.run_dirs([RECORDS]):
            for m in G.moves(run):
                if m.f is None or m.family == "other":
                    continue
                r = G.replay_force(m, as_recorded=True)
                rec = float(m.f["trip_t"]) - m.t0
                if np.isfinite(rec):
                    self.assertIsNotNone(r.t_stop, m.key)
                    self.assertAlmostEqual(r.t_stop, rec, places=6, msg=m.key)
                else:
                    self.assertIsNone(r.stop, m.key)
                n += 1
        self.assertGreaterEqual(n, 10)

    def test_the_approach_guard_stops_every_contact_and_is_not_loosened(self):
        """Today's approach guard (2.0 N back along the fork, 4.0 N across, moving baseline): the hand on the fork,
        the early bite and the touch across all stop; the sip's joint-corner trip (nobody touching, PR #77's
        steering fix removes the corner) still stops too -- the guard is not loosened to pass it."""
        R = rows()
        for run in ("20261206_194805_meal", "20261207_034918_meal", "20261206_224934_meal"):
            got = [r for r in one(R, run, "approach") if r["stop"]]
            self.assertTrue(got and all(r["verdict"] == "contact" for r in got), run)
        sip = one(R, "20261207_062812_drink_sip", "approach")[0]
        self.assertEqual(sip["verdict"], "false")
        free = [r for r in one(R, "20261206_200158_meal", "approach")]
        self.assertTrue(all(r["stop"] is None for r in free))
        self.assertLess(max(r["free_along"] for r in free), 2.0)

    def test_a_torque_stop_at_the_openings_floor_is_bottomed(self):
        """15:30 on 12-07: both picks stopped by joint 4's torque step 1.3-1.5 mm above insert_m (the floor):
        intended with utensil.pick.torque_bottomed_within_m, a failed pick without it (as before 0.8.39). The lift
        held by the block in the stand (05:54) stays a stop."""
        new = one(rows(), "20261207_153013_pick_fork", "into_the_opening")
        tq = [r for r in new if r["family"] == "torque_fork" and r["stop"]]
        self.assertEqual(len(tq), 2)
        self.assertTrue(all(r["verdict"] == "intended" and r["to_end_mm"] < 8.0 for r in tq))
        old = one(rows(**{"utensil.pick.torque_bottomed_within_m": None}), "20261207_153013_pick_fork",
                  "into_the_opening")
        self.assertTrue(all(r["verdict"] != "intended" for r in old if r["family"] == "torque_fork" and r["stop"]))
        lift = one(rows(), "20261207_055326_pick_fork", "lift_the_fork")[0]
        self.assertEqual(lift["verdict"], "contact")

    def test_the_stands_ripple_stays_under_its_limits(self):
        """The put-back at 05:55 swung up to 4.9 N across in free air (the joints' gear ripple, about 1.1 s a cycle
        at 20 mm/s), under force.stand.across_n 5.0 on two readings in a row: no stop."""
        r = [r for r in one(rows(), "20261207_055519_meal", "into_the_stand") if r["family"] == "stand"][0]
        self.assertIsNone(r["stop"])
        self.assertGreater(r["free_across"], 4.0)
        self.assertLess(r["free_across"], 5.0)


class _Readings:
    """ee_wrench: readings that spread `spread` N (the arm's shake after a move), a new one per call."""

    def __init__(self, spread):
        self.k, self.spread = 0, spread

    def ee_wrench(self, max_age_s, wait_s=0.0):
        self.k += 1
        return float(self.k), np.array([self.spread * (self.k % 2), 0.0, 0.0, 0.0, 0.0, 0.0])


class SettleZero(unittest.TestCase):
    def setUp(self):
        self.old = {k: cfg.get(k, None) for k in ("force.zero_wait_s", "force.moving.settle_zero")}
        config._set(cfg, "force.zero_wait_s", 0.0)

    def tearDown(self):
        for k, v in self.old.items():
            config._set(cfg, k, v)

    def test_a_moving_baseline_guard_starts_on_shaking_readings(self):
        g = force.ForceGuard(_Readings(4.0), "into the handle", axis=[1, 0, 0], along_n=2.5, across_n=2.5,
                             baseline_s=(0.2, 0.5), now_samples=3, blank_s=0.4).start()
        self.assertIsNotNone(g.base)

    def test_settle_zero_true_waits_as_before(self):
        config._set(cfg, "force.moving.settle_zero", True)
        with self.assertRaises(force.Unsettled):
            force.ForceGuard(_Readings(4.0), "into the handle", axis=[1, 0, 0], along_n=2.5,
                             baseline_s=(0.2, 0.5)).start()

    def test_the_approach_and_the_back_off_still_wait(self):
        """settle=True (deliver.approach_guard, the back-off) and a guard on its zero (no baseline: the sip's hold)."""
        with self.assertRaises(force.Unsettled):
            force.ForceGuard(_Readings(4.0), "approach", axis=[1, 0, 0], along_n=2.0, baseline_s=(0.2, 0.5),
                             settle=True).start()
        with self.assertRaises(force.Unsettled):
            force.ForceGuard(_Readings(4.0), "the sip", axis=[1, 0, 0], along_n=2.0).start()

    def test_a_guard_not_known_to_be_table_side_waits(self):
        """Any guard built with settle None (this package's or rammp-drinking's) waits unless its label is a known
        table-side one: the sip's approach, the hold at the mouth, both back-offs, a guard nobody listed."""
        for label in ("approach", "the sip", "back to drink_deliver", "back to the delivery look", "lift the fork",
                      "a guard added later"):
            g = force.ForceGuard(_Readings(4.0), label, axis=[1, 0, 0], along_n=2.0, baseline_s=(0.2, 0.5))
            self.assertTrue(g.settles(), label)
            with self.assertRaises(force.Unsettled, msg=label):
                g.start()
        self.assertFalse(force.ForceGuard(_Readings(4.0), "approach", axis=[1, 0, 0], along_n=2.0,
                                          baseline_s=(0.2, 0.5), settle=False).settles())   # (said outright only)

    def test_the_table_side_lists_name_no_move_at_a_person(self):
        """force.moving.no_settle_labels (the config's and the code's): table-side moves only."""
        conf = yaml.safe_load((Path(force.__file__).resolve().parents[1] / "config" / "rammp.yaml").read_text())
        for labels in (force.NO_SETTLE_LABELS, conf["force"]["moving"]["no_settle_labels"]):
            self.assertTrue(labels)
            for label in labels:
                self.assertFalse(any(w in label for w in ("approach", "sip", "back", "mouth", "user", "face", "deliver",
                                                          "bite", "hold")), label)

    def test_only_table_side_moves_opt_out_in_the_source(self):
        """settle=False appears only in the table-side guards' functions; the approach and the back-off say
        settle=True."""
        import ast
        allowed = {("fork.py", "_into"), ("poke.py", "_guard"), ("force.py", "touch")}
        found = set()
        for src in Path(force.__file__).resolve().parent.glob("*.py"):
            tree = ast.parse(src.read_text())
            for fn in ast.walk(tree):
                if not isinstance(fn, ast.FunctionDef):
                    continue
                for node in ast.walk(fn):
                    if isinstance(node, ast.keyword) and node.arg == "settle" and \
                            isinstance(node.value, ast.Constant) and node.value.value is False:
                        found.add((src.name, fn.name))
        self.assertEqual(found, allowed)
        from rammp_feeding import deliver
        import inspect
        for f in (deliver.approach_guard, deliver._back_off_zero):
            self.assertIn("settle=True", inspect.getsource(f), f.__name__)

    def test_stale_readings_still_refuse(self):
        class Stale:
            def ee_wrench(self, max_age_s, wait_s=0.0):
                return 1.0, np.zeros(6)
        with self.assertRaises(MoveError):
            force.ForceGuard(Stale(), "into the handle", axis=[1, 0, 0], along_n=2.5, baseline_s=(0.2, 0.5)).start()


class _Arm:
    def __init__(self, at):
        self.at = np.asarray(at, float)

    def tool(self, q=None):
        return self.at, np.eye(3)


class BottomedByTorque(unittest.TestCase):
    """fork.in_step: the joint-torque stop this close above the depth goes on as bottomed; higher, a failed pick."""

    def run_in_step(self, short_m, within=KeyError, why="into the opening STOPPED: joint 4 torque stepped 8.43 -> "
                                                        "4.78 N.m -- something is in contact"):
        T = np.array([0.57, 0.146, 0.30])

        class R:
            arm = _Arm(T + np.array([0.0, 0.0, short_m]))
            h, R_ = None, np.eye(3)

            def save(self, **kw):
                pass
        r = R()
        r.R = np.eye(3)
        old = (fork._into, fork.tool_at, cfg.get("utensil.pick.torque_bottomed_within_m", None),
               cfg.get("force.stand.datum", False), fork._straight)

        def into(*a, **k):
            raise MoveError(why)
        fork._into, fork.tool_at = into, lambda h, R, dz: T
        fork._straight = lambda *a, **k: None          # (the rise off the floor: tests/unit_fork_floor.py)
        config._set(cfg, "force.stand.datum", False)
        if within is KeyError:
            G._unset(cfg, "utensil.pick.torque_bottomed_within_m")
        else:
            config._set(cfg, "utensil.pick.torque_bottomed_within_m", within)
        try:
            fork.in_step(r)
        finally:
            fork._into, fork.tool_at, fork._straight = old[0], old[1], old[4]
            config._set(cfg, "utensil.pick.torque_bottomed_within_m", old[2])
            config._set(cfg, "force.stand.datum", old[3])

    def test_at_the_floor_it_goes_on(self):
        self.run_in_step(0.0013, 0.008)
        self.run_in_step(0.0013)                  # (an older config file without the key: the code's 0.008)

    def test_higher_up_null_or_not_torque_it_fails(self):
        with self.assertRaises(MoveError):
            self.run_in_step(0.020, 0.008)
        with self.assertRaises(MoveError):
            self.run_in_step(0.0013, None)
        with self.assertRaises(MoveError):
            self.run_in_step(0.0013, 0.008, why="into the opening: the arm rejected the trajectory goal")


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1] + sys.argv[1:])
