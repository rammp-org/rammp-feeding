"""What the gripper holds (rammp_feeding/held_state.py), offline: the orchestrator's world state (a fake get_world_state
service, its writes applied to its own world) against the fingers (a fake gripper reading), through the decision table,
and through the feeding engine's gates -- the case recorded on Snorlax 2026-12-07 (the fork taken out by hand: the
fingers at 1.00 against the hold's 0.60, the orchestrator still saying the fork held, utensil_state.json still saying
holding) and the orchestrator restarted under a held fork (it says nothing, the fingers at 0.60).
(python3 tests/unit_held_state.py)"""

from __future__ import annotations

import json
import sys
import types
import unittest
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)


class _Error(Exception):
    def __init__(self, code="", message="", recoverable=False):
        super().__init__(message)
        self.code = self.error_code = code
        self.recoverable = recoverable


for name, attrs in (("capability_engine", dict(Action=lambda *a, **k: types.SimpleNamespace(action_id=a[0]),
                                                 Cancelled=type("Cancelled", (Exception,), {}),
                                                 CapabilityEngine=object, EngineError=_Error, run=None)),
                    ("capability_ui", dict(RunUI=None, cancel_own_run=None)),
                    ("rammp_orchestrator_interfaces", {}),
                    ("rammp_orchestrator_interfaces.msg", dict(ActionAvailability=None))):
    sys.modules.setdefault(name, types.ModuleType(name)).__dict__.update(attrs)

from rammp_feeding import engine, fork, held_state as H, selection  # noqa: E402


class FakeOrchestrator:
    """get_world_state's world (fetch: its JSON, None while slow) and the engine's writes applied to it, as the
    orchestrator's WorldStateStore does (update_object: upsert; write_world_state: merged per top-level key)."""

    def __init__(self, holding=None, cls=None, slow=False):
        self.world = {"gripper": {"holding": holding}, "objects": {}, "version": 0}
        if holding and cls:
            self.world["objects"][holding] = {"instance_id": holding, "perception_class": cls}
        self.slow, self.calls = slow, []

    def fetch(self, timeout_s=None):
        return None if self.slow else json.dumps(self.world)

    def update_object(self, instance_id, **fields):
        self.calls.append(("object", instance_id, fields))
        rec = self.world["objects"].setdefault(instance_id, {"instance_id": instance_id, "perception_class": ""})
        rec.update(fields)
        return True

    def write_world_state(self, **updates):
        self.calls.append(("write", updates))
        for k, v in updates.items():
            self.world[k] = dict(self.world.get(k) or {}, **v)
        return True

    def holds(self):
        return self.world["gripper"]["holding"]

    def held_class(self):
        return (self.world["objects"].get(self.holds()) or {}).get("perception_class")


def said(o: FakeOrchestrator) -> H.Said:
    return H.said(o.fetch)


class Fingers(unittest.TestCase):
    def test_the_readings(self):
        ref = 0.5965                                         # (Snorlax's hold, 8 picks)
        self.assertEqual(H.fingers(None, ref), "unread")
        for at in (1.0, 0.9, 0.86, 0.0, 0.03):
            self.assertEqual(H.fingers(at, ref), "empty", at)
        self.assertEqual(H.fingers(0.5965, ref), H.FORK)
        self.assertEqual(H.fingers(0.62, ref), H.FORK)
        self.assertEqual(H.fingers(0.53, ref), H.CUP)        # (every seated cup pick on 2026-12-07)
        self.assertEqual(H.fingers(0.47, ref), H.CUP)        # (a carried cup crept open)
        self.assertEqual(H.fingers(0.55, ref), "either")
        self.assertEqual(H.fingers(0.70, ref), "unclear")
        self.assertEqual(H.fingers(0.30, ref), "unclear")

    def test_the_forks_stop_from_its_last_hold_else_the_default(self):
        fork.set_held(False)
        fork.save_state(dict(holding=False))
        self.assertEqual(H.fork_ref(), 0.60)
        fork.save_state(dict(holding=False, held_at=0.66))
        self.assertEqual(H.fork_ref(), 0.66)
        fork.save_state(dict(holding=False, held_at=0.66, held_meal_at=0.64))
        self.assertEqual(H.fork_ref(), 0.64)
        fork.save_state(dict(holding=False))


class TheOrchestratorsWord(unittest.TestCase):
    def test_get_world_state_then_the_activate_snapshot_then_unknown(self):
        o = FakeOrchestrator("fork_1", "fork")
        self.assertEqual((said(o).kind, said(o).instance_id, said(o).source), (H.FORK, "fork_1", "get_world_state"))
        o.slow = True
        snap = {"gripper": {"holding": "drink_cup_7"}, "objects": {"drink_cup_7": {"perception_class": "drink cup"}}}
        got = H.said(o.fetch, snap)
        self.assertEqual((got.kind, got.instance_id, got.source), (H.CUP, "drink_cup_7", "activate snapshot"))
        self.assertEqual(H.said(o.fetch, {}).kind, H.UNKNOWN)
        self.assertEqual(H.said(None, None).kind, H.UNKNOWN)
        self.assertEqual(H.said(lambda: 1 / 0, None).kind, H.UNKNOWN)     # (a call that raises: not a guess either)

    def test_a_held_id_without_its_record_is_another_object(self):
        self.assertEqual(H.parse({"gripper": {"holding": "box_1:lid"}}, "x").kind, H.OTHER)
        self.assertEqual(H.parse({"gripper": {"holding": None}}, "x").kind, H.NOTHING)
        self.assertEqual(H.parse({"gripper": {}}, "x").kind, H.NOTHING)


class Table(unittest.TestCase):
    """decide(), every row: (the orchestrator says, the fingers at) -> (kind, writes, told, refused)."""

    REF = 0.60

    def run_row(self, holding, cls, at, believed=None):
        o = FakeOrchestrator(holding, cls)
        v = H.decide(said(o), at, self.REF, believed)
        H.apply(v, o)
        return v, o

    def test_fingers_closed_on_nothing_clears_whatever_was_said_and_tells(self):
        for holding, cls, what in (("fork_1", "fork", "fork"), ("cup_1", "drink cup", "cup"),
                                   ("box_1:lid", None, "said to be holding")):
            for at in (1.0, 0.0):
                v, o = self.run_row(holding, cls, at)
                self.assertEqual(v.kind, H.NOTHING)
                self.assertIsNone(o.holds())
                self.assertEqual(o.calls, [("write", {"gripper": {"holding": None}})])
                self.assertIn(what, v.tell)
                self.assertFalse(v.refuse)

    def test_fingers_empty_and_the_orchestrator_agrees_writes_nothing(self):
        v, o = self.run_row(None, None, 0.9)
        self.assertEqual((v.kind, o.calls, v.tell), (H.NOTHING, [], ""))
        v, o = self.run_row(None, None, 0.9, believed=H.FORK)     # (only the engine thought so: still told)
        self.assertIn("fork", v.tell)

    def test_agreement_proceeds_with_no_write(self):
        for holding, cls, at, kind in (("fork_1", "fork", 0.60, H.FORK), ("cup_1", "drink cup", 0.53, H.CUP),
                                       ("fork_1", "fork", 0.55, H.FORK), ("cup_1", "mug", 0.55, H.CUP)):
            v, o = self.run_row(holding, cls, at)
            self.assertEqual((v.kind, v.instance_id, o.calls, v.refuse), (kind, holding, [], ""))

    def test_after_an_orchestrator_restart_the_hold_is_re_reported_with_its_record(self):
        for at, kind, cls in ((0.60, H.FORK, "fork"), (0.53, H.CUP, "drink cup")):
            v, o = self.run_row(None, None, at)
            self.assertEqual(v.kind, kind)
            self.assertEqual(o.holds(), v.instance_id)
            self.assertEqual(o.held_class(), cls)                 # (the ObjectRecord too: the held-object panel)
            self.assertEqual([c[0] for c in o.calls], ["object", "write"])
            self.assertFalse(v.refuse)

    def test_the_orchestrator_unreachable_and_the_fingers_at_a_stop_re_report_it(self):
        o = FakeOrchestrator(slow=True)
        v = H.decide(H.said(o.fetch, {}), 0.60, self.REF)
        self.assertEqual((v.kind, [w[0] for w in v.writes]), (H.FORK, ["object", "holding"]))

    def test_which_one_cannot_be_told_is_refused_never_guessed(self):
        for at in (0.55, 0.70, 0.30):
            v, o = self.run_row(None, None, at)
            self.assertTrue(v.refuse, at)
            self.assertEqual((v.kind, o.calls), (H.UNKNOWN, []))
            self.assertIn("%.2f" % at, v.refuse)

    def test_the_orchestrator_and_the_fingers_disagree_refused(self):
        for holding, cls, at in (("cup_1", "drink cup", 0.62), ("fork_1", "fork", 0.48), ("fork_1", "fork", 0.70)):
            v, o = self.run_row(holding, cls, at)
            self.assertTrue(v.refuse)
            self.assertEqual(o.calls, [])
            self.assertIn(holding, v.refuse)

    def test_another_engines_object_with_the_fingers_closed_on_it_is_kept(self):
        v, o = self.run_row("box_1:lid", None, 0.70)
        self.assertEqual((v.kind, v.instance_id, o.calls, v.refuse), (H.OTHER, "box_1:lid", [], ""))

    def test_the_fingers_not_read_take_the_orchestrators_word(self):
        v, o = self.run_row("fork_1", "fork", None)
        self.assertEqual((v.kind, v.instance_id, o.calls), (H.FORK, "fork_1", []))
        v = H.decide(H.Said(H.UNKNOWN), None)
        self.assertEqual((v.kind, v.writes, v.refuse), (H.UNKNOWN, [], ""))

    def test_a_write_that_raises_is_logged_never_raised(self):
        v = H.decide(H.Said(H.FORK, "fork_1"), 1.0, self.REF)
        bad = types.SimpleNamespace(write_world_state=mock.Mock(side_effect=RuntimeError("gone")))
        with self.assertLogs("rammp", "WARNING"):
            self.assertFalse(H.apply(v, bad))


class FeedingGates(unittest.TestCase):
    """The engine's checks before an action (Feeding._held_gate: get_world_state, else the activate's snapshot, against
    self.arm's fingers, written through the action's ctx), and at activate (availability) and registration."""

    def setUp(self):
        self.e = engine.Feeding.__new__(engine.Feeding)
        self.e._fork_id, self.e._held_seen, self.e._told = None, None, ""
        self.at = [None]
        self.e._gripper = lambda: fork.Gripper(lambda *a: None, lambda: self.at[0])
        selection.forget()
        self.addCleanup(selection.forget)
        fork.set_held(False)
        fork.save_state(dict(holding=False))

    def gate(self, o, at, action_id):
        self.e._held_orch, self.at[0] = o, at
        return self.e._held_gate(o, action_id)

    def test_recorded_fork_taken_out_by_hand_then_a_meal_from_the_touchscreen(self):
        """2026-12-07 20:46: finish_feeding read the fingers at 1.00 against held_at 0.60, utensil_state.json kept
        holding: true and the orchestrator kept the fork held. Now: the fork is not held anywhere, the user is told to
        put it in its holder, and start_meal goes on (the pick looks for it there) with no terminal step."""
        fork.set_held(True)
        fork.save_state(dict(holding=True, held_at=0.5965))   # (the breadcrumb as it was left)
        o = FakeOrchestrator("fork_ab12", "fork")
        self.e._fork_id = "fork_ab12"
        v = self.gate(o, 1.0, "finish_feeding")
        self.assertEqual(v.kind, H.NOTHING)
        self.assertIsNone(o.holds())
        self.assertFalse(fork.holding())
        self.assertIs(fork.state()["holding"], False)          # (the breadcrumb follows; it is never read)
        with mock.patch.object(engine.Feeding, "_fork", side_effect=AssertionError("moved")):
            got = self.e._finish_feeding(None, None, o, mock.Mock())
        self.assertEqual(got, {"put_down": False, "not_in_gripper": True})
        from rammp_feeding import ui_text
        self.assertIn("Put it back in its holder", ui_text.done("finish_feeding", got))
        v = self.gate(o, 0.9, "start_meal")                    # (the fingers closed, nothing in them)
        self.assertEqual((v.kind, v.refuse), (H.NOTHING, ""))
        self.assertFalse(fork.holding())                        # (fork.pick_up's "already holds the fork": not said)

    def test_start_meal_right_after_the_fork_was_taken_tells_and_goes_on(self):
        fork.set_held(True)
        o = FakeOrchestrator("fork_ab12", "fork")
        v = self.gate(o, 1.0, "start_meal")
        self.assertEqual(v.kind, H.NOTHING)
        self.assertIn("looking for it in its holder", self.e._told)
        self.assertIsNone(o.holds())

    def test_the_file_is_never_read(self):
        fork.set_held(False)
        fork.save_state(dict(holding=True))                    # (a stale breadcrumb, written by hand)
        fork.set_held(False)
        self.assertFalse(fork.holding())
        o = FakeOrchestrator()
        self.assertEqual(self.gate(o, 0.9, "start_meal").kind, H.NOTHING)

    def test_orchestrator_restart_under_a_held_fork(self):
        """The orchestrator restarted (its world state empty), the fork in the fingers at 0.60: re-reported with its
        record, and the meal refused (the fork already held: Put the fork back first); finish_feeding then puts it
        back under that id."""
        o = FakeOrchestrator()
        with self.assertRaises(_Error) as got:
            self.gate(o, 0.60, "start_meal")
        self.assertEqual(got.exception.error_code, "fork_held")
        self.assertEqual(o.held_class(), "fork")
        self.assertTrue(fork.holding())
        self.assertEqual(self.e._fork_id, o.holds())
        n = len(o.calls)
        v = self.gate(o, 0.60, "finish_feeding")
        self.assertEqual((v.kind, v.instance_id, len(o.calls)), (H.FORK, o.holds(), n))   # (no second object: #17)

    def test_the_cup_or_anything_unclear_refuses_the_meal(self):
        for o, at, code in ((FakeOrchestrator("cup_1", "drink cup"), 0.53, "cup_held"),
                            (FakeOrchestrator(), 0.53, "cup_held"),
                            (FakeOrchestrator(), 0.55, "gripper_unclear"),
                            (FakeOrchestrator("box_1:lid"), 0.7, "gripper_holds"),
                            (FakeOrchestrator("cup_1", "drink cup"), 0.62, "gripper_unclear")):
            with self.assertRaises(_Error) as got:
                self.gate(o, at, "start_meal")
            self.assertEqual(got.exception.error_code, code, (o.world, at))
            self.assertIn("REFUSED, nothing moved", str(got.exception))

    def test_slow_service_falls_back_to_the_activate_snapshot(self):
        selection.keep("bowl_1", {"gripper": {"holding": "fork_9"}, "objects": {"fork_9": {"perception_class": "fork"}}})
        o = FakeOrchestrator(slow=True)
        v = self.gate(o, 0.60, "finish_feeding")
        self.assertEqual((v.kind, v.instance_id, v.said.source), (H.FORK, "fork_9", "activate snapshot"))

    def test_held_state_off_is_as_before(self):
        from rammp_feeding.config import _set, cfg
        _set(cfg, "held_state.use", False)
        self.addCleanup(_set, cfg, "held_state.use", True)
        self.assertIsNone(self.gate(FakeOrchestrator("fork_1", "fork"), 1.0, "finish_feeding"))

    def test_at_registration_only_a_fork_the_orchestrator_does_not_know_is_written(self):
        o = FakeOrchestrator()
        self.e._held_orch = o
        self.e._held_fingers = types.SimpleNamespace(read=lambda: 0.60)
        self.e._held_registered(o.fetch())
        self.assertEqual(o.held_class(), "fork")
        self.assertEqual(self.e._fork_id, o.holds())
        for world, at in ((FakeOrchestrator("fork_1", "fork"), 1.0), (FakeOrchestrator(), 0.53),
                          (FakeOrchestrator(), 0.55)):
            self.e._held_orch = world
            self.e._held_fingers = types.SimpleNamespace(read=lambda: at)
            self.e._held_registered(world.fetch())
            self.assertEqual(world.calls, [], (world.world, at))   # (nothing cleared unseen; the cup is drinking's)
        self.e._held_registered(None)                               # (no answer: nothing)


class FeedingActivate(unittest.TestCase):
    """availability(): the activate's snapshot checked against the fingers -- start_meal offered once they read empty
    though the snapshot says the fork; a fork the orchestrator does not know re-reported and the put-back offered."""

    def setUp(self):
        self.e = engine.Feeding.__new__(engine.Feeding)
        self.at = [None]
        self.o = FakeOrchestrator()
        self.e._held_orch = self.o
        self.e._held_fingers = types.SimpleNamespace(read=lambda: self.at[0])
        fork.save_state(dict(holding=False))

    def got(self, world, at):
        self.at[0] = at
        world = dict(world, world_state_checking_bypass=False)

        class Avail:
            def __init__(self, action_id, available, reason=""):
                self.action_id, self.available, self.reason = action_id, available, reason
        with mock.patch.object(engine, "ActionAvailability", Avail), \
                mock.patch("rammp_feeding.fork.used", return_value=True):
            return {a.action_id: a for a in self.e.availability("bowl_1", world)}

    def test_the_fork_said_held_the_fingers_empty(self):
        got = self.got({"gripper": {"holding": "fork_1"}, "objects": {"fork_1": {"perception_class": "fork"}}}, 1.0)
        self.assertTrue(got["start_meal"].available)
        self.assertFalse(got["finish_feeding"].available)
        self.assertEqual(self.o.calls, [])                    # (cleared only by an action, which says so on the screen)

    def test_after_a_restart_the_fork_is_re_reported(self):
        got = self.got({"gripper": {"holding": None}, "objects": {}}, 0.60)
        self.assertFalse(got["start_meal"].available)
        self.assertTrue(got["finish_feeding"].available)
        self.assertEqual(self.o.held_class(), "fork")

    def test_unclear_refuses_the_meal_with_why(self):
        got = self.got({"gripper": {"holding": None}}, 0.55)
        self.assertFalse(got["start_meal"].available)
        self.assertIn("cannot be told", got["start_meal"].reason)

    def test_no_fingers_read_is_the_snapshot_as_before(self):
        got = self.got({"gripper": {"holding": "fork_1"}, "objects": {"fork_1": {"perception_class": "fork"}}}, None)
        self.assertFalse(got["start_meal"].available)
        self.assertTrue(got["finish_feeding"].available)


class CliFromTheFingers(unittest.TestCase):
    """The CLI (no orchestrator): the fork held where the fingers are at its stop; pick-fork and put-fork refuse what
    cannot be told."""

    def test_the_fingers_decide(self):
        fork.save_state(dict(holding=True))                    # (the breadcrumb, never read)
        fork.held_from_fingers(lambda: 0.9)
        self.assertFalse(fork.holding())
        fork.held_from_fingers(lambda: 0.60)
        self.assertTrue(fork.holding())
        fork.held_from_fingers(lambda: None)                   # (none served: left as decided)
        self.assertTrue(fork.holding())
        with self.assertRaisesRegex(RuntimeError, "cannot be told"):
            fork.held_from_fingers(lambda: 0.55, strict=True)
        with self.assertRaisesRegex(RuntimeError, "the cup's stop"):
            fork.held_from_fingers(lambda: 0.50, strict=True)
        fork.set_held(False)


if __name__ == "__main__":
    unittest.main()
