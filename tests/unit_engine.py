"""The engine's action results, offline: Feeding.execute logs one line (and the event action_result) as each action's
result goes back to the engine library, on success and on failure, with how long it took -- nothing else changed; and
the fingers the pre-check's arm_links reads, through the engine's feed, by the engine's own reader. The
engine library, its UI and the orchestrator's messages are stubbed (the image has them: tests/test_ros.sh).
(python3 tests/unit_engine.py)"""

from __future__ import annotations

import ast
import math
import re
import sys
import time
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path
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

from rammp_feeding import engine, record  # noqa: E402


class ActionResult(unittest.TestCase):
    def setUp(self):
        self.e = engine.Feeding.__new__(engine.Feeding)
        record.event = mock.MagicMock(wraps=record.event)
        self.addCleanup(setattr, record, "event", record.event._mock_wraps)

    def results(self):
        return [c.kwargs for c in record.event.call_args_list if c.args and c.args[0] == "action_result"]

    def test_a_result_is_logged_as_it_is_returned(self):
        with mock.patch.object(engine.Feeding, "_execute", return_value={"bite_taken": True}), \
                self.assertLogs("rammp", "INFO") as logs:
            self.assertEqual(self.e.execute("feed", {}, None), {"bite_taken": True})
        self.assertTrue(any("[feed] result to the engine library after" in m and "bite_taken" in m for m in logs.output))
        got = self.results()[-1]
        self.assertEqual(got["action"], "feed")
        self.assertIn("returned", got["outcome"])
        self.assertGreaterEqual(got["seconds"], 0.0)

    def test_a_failure_is_logged_and_raised_unchanged(self):
        err = _Error("pickup_failed", "acquire REFUSED before the plunge starts")
        with mock.patch.object(engine.Feeding, "_execute", side_effect=err), self.assertLogs("rammp", "INFO") as logs:
            with self.assertRaises(_Error) as e:
                self.e.execute("feed", {}, None)
        self.assertIs(e.exception, err)
        self.assertTrue(any("[feed] result" in m and "raised _Error" in m for m in logs.output))
        self.assertIn("REFUSED", self.results()[-1]["outcome"])

    def test_a_record_that_fails_never_hides_the_result(self):
        with mock.patch.object(engine.Feeding, "_execute", return_value={"home": True}), \
                mock.patch.object(record, "event", side_effect=OSError("disk full")):
            self.assertEqual(self.e.execute("finish_meal", {}, None), {"home": True})


class SessionToken(unittest.TestCase):
    """Orchestrated with an all-zero token in the goal (the library's _assigned_token left unset): refused at once,
    no_session_token (recoverable), before the robot is touched; with the token, or standalone with none, the action
    goes on (here to the next check, a state file that cannot be read: not_set_up). 2026-12-07 01:33: a meal ran with
    every panel skipped."""

    def run_action(self, orchestrated, token):
        e = engine.Feeding.__new__(engine.Feeding)
        e.mock, e.orchestrated, e._assigned_token = False, orchestrated, token
        e._robot = mock.MagicMock(side_effect=AssertionError("the robot touched"))
        with mock.patch.object(engine.config, "UNREADABLE", ["kit.yaml"]), self.assertRaises(_Error) as err:
            e.execute("start_meal", {}, None)
        e._robot.assert_not_called()
        return err.exception

    def test_orchestrated_without_a_token_is_refused_before_anything_moves(self):
        with self.assertLogs("rammp", "ERROR") as logs:
            err = self.run_action(True, bytes(16))
        self.assertEqual(err.error_code, "no_session_token")
        self.assertTrue(err.recoverable)
        self.assertIn("press Start again", str(err))
        self.assertTrue(any("no session token in the goal" in m for m in logs.output))

    def test_orchestrated_with_a_token_goes_on(self):
        self.assertEqual(self.run_action(True, bytes(range(1, 17))).error_code, "not_set_up")

    def test_standalone_without_a_token_goes_on(self):
        self.assertEqual(self.run_action(False, bytes(16)).error_code, "not_set_up")


class Refusal(unittest.TestCase):
    """2026-12-08: start_meal refused while drink_state.json said the cup was held -- nothing was shown on the screen.
    From 0.8.54 a "not started" panel with the five lines (the held-object record, since when), the raw message whole
    in the log with its source, the result's payload {source, stage, detail}."""

    def test_the_cup_held_refusal_is_shown_and_logged_whole(self):
        shown = {}

        class UI:
            def __init__(self, *a, **k):
                pass

            def refuse(self, text):
                shown["refuse"] = text
        e = engine.Feeding.__new__(engine.Feeding)
        e.mock, e.orchestrated = False, False
        e._robot = mock.MagicMock(side_effect=AssertionError("the robot touched"))
        ctx = types.SimpleNamespace(progress=lambda *a, **k: None)
        with mock.patch.object(engine.config, "UNREADABLE", []), mock.patch.object(engine, "cup_held", lambda: True), \
                mock.patch.object(engine, "cup_held_since", lambda: ", since 21:04:10"), \
                mock.patch.object(engine, "RunUI", UI), \
                mock.patch.object(engine.Feeding, "_label", lambda self_, a: "Start the meal"), \
                self.assertLogs("rammp", "ERROR") as logs, self.assertRaises(_Error) as got:
            e.execute("start_meal", {}, ctx)
        e._robot.assert_not_called()
        self.assertEqual(got.exception.error_code, "cup_held")
        raw = str(got.exception)
        self.assertIn("drink_state.json, since 21:04:10", raw)
        self.assertTrue(any("(source: held_record)" in m and raw in m for m in logs.output), logs.output)
        self.assertEqual(got.exception.payload["source"], "held_record")
        self.assertEqual(got.exception.payload["detail"], raw)
        lines = shown["refuse"].split("\n")
        self.assertEqual(len(lines), 5, shown)
        self.assertEqual(lines[1], "Source: held-object record")
        self.assertIn("Nothing moved.", lines[2])
        self.assertIn("held since 21:04:10", lines[3])


class ErrorCode(unittest.TestCase):
    def test_a_lift_let_go_by_the_engine_is_recoverable(self):
        """fork.LiftRecovered (utensil.pick.lift_recover): the fork back on its stand -- recoverable, retry; any other
        failure in the grasp as before (not recoverable)."""
        from rammp_feeding.arm import MoveError
        from rammp_feeding.fork import LiftRecovered
        self.assertEqual(engine.error_code("grasp", LiftRecovered("retry pick_up_fork")), ("fork_pickup_failed", True))
        self.assertEqual(engine.error_code("grasp", MoveError("lift the fork STOPPED")), ("fork_pickup_failed", False))
        self.assertEqual(engine.error_code("place", MoveError("x")), ("fork_putdown_failed", False))
        self.assertEqual(engine.error_code("grasp", FileNotFoundError("x")), ("not_set_up", False))


ENGINE_PY = Path(__file__).resolve().parents[1] / "rammp_feeding" / "engine.py"


@dataclass
class _Action:
    action_id: str
    label: str
    params_schema: dict = field(default_factory=dict)
    sticky_followup: bool = False
    perception_classes: list = field(default_factory=list)


class _ActionAvailability:
    def __init__(self, action_id, available, reason=""):
        self.action_id, self.available, self.reason = action_id, available, reason


def _load_feeding():
    """Feeding's availability()/_write_fork_holding() (and the FORK_PERCEPTION_CLASS constant they use), with only
    the actions class-level assign, loaded through `ast` (engine.py imports capability_engine/capability_ui/
    rammp_orchestrator_interfaces at module level -- ROS packages not installed in this offline-CI environment)."""
    import uuid
    tree = ast.parse(ENGINE_PY.read_text())
    consts = [n for n in tree.body if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", "") in ("FORK_PERCEPTION_CLASS", "FOOD_CLASSES", "DRINK_CLASSES")]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Feeding")
    cls.bases = []
    methods = {"availability", "_write_fork_holding"}
    keep_assigns = {"actions", "display_name", "required_resources", "perception_classes"}
    cls.body = [n for n in cls.body
                if (isinstance(n, ast.FunctionDef) and n.name in methods)
                or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in keep_assigns)]
    scope = {"Action": _Action, "ActionAvailability": _ActionAvailability, "uuid": uuid,
             "cup_held": lambda: False}                      # (drinking's drink_state.json: no cup, unless a test says)
    exec(compile(ast.fix_missing_locations(ast.Module(body=consts + [cls], type_ignores=[])), str(ENGINE_PY), "exec"),
        scope)
    return scope["Feeding"]


class Availability(unittest.TestCase):
    """rammp-feeding#8: start_meal needs the gripper empty, finish_feeding needs it holding this engine's own fork
    (perception_class "fork") -- gated behind world_state_checking_bypass (default True). Both also need the fork
    stand (fork.used()), unconditionally, same as before the two-action redesign."""

    def setUp(self):
        cls = _load_feeding()
        self.node = cls.__new__(cls)

    def test_bypass_defaults_true_and_reports_everything_available_with_a_stand(self):
        with mock.patch("rammp_feeding.fork.used", return_value=True):
            got = self.node.availability("x", {})
        self.assertEqual({a.action_id for a in got}, {"start_meal", "finish_feeding", "meal_mode"})
        self.assertTrue(all(a.available for a in got))

    def test_a_tapped_drink_is_offered_meal_mode_alone(self):
        """A drink's own actions are the drinking engine's: on a cup this engine offers the meal and nothing else;
        on a food container, its own two and the meal."""
        cls = type(self.node)
        self.assertTrue({"food container", "drink cup", "cup", "mug", "can", "soda can", "drink can"}
                        <= set(cls.perception_classes))
        by_id = {a.action_id: a for a in cls.actions}
        self.assertEqual(by_id["meal_mode"].perception_classes, [])              # (every class of the engine's)
        self.assertNotIn("drink cup", by_id["start_meal"].perception_classes)
        self.assertNotIn("soda can", by_id["start_meal"].perception_classes)
        for bypass in (True, False):
            world = {"world_state_checking_bypass": bypass, "gripper": {},
                     "objects": {"cup_1": {"perception_class": "drink cup"},
                                 "can_1": {"perception_class": "soda can"},
                                 "bowl_1": {"perception_class": "food container"}}}
            with mock.patch("rammp_feeding.fork.used", return_value=True):
                cup = self.node.availability("cup_1", world)
                can = self.node.availability("can_1", world)
                bowl = self.node.availability("bowl_1", world)
            self.assertEqual([(a.action_id, a.available) for a in cup], [("meal_mode", True)])
            self.assertEqual([(a.action_id, a.available) for a in can], [("meal_mode", True)])
            self.assertEqual({a.action_id for a in bowl}, {"start_meal", "finish_feeding", "meal_mode"})

    def test_meal_mode_goes_on_with_the_fork_or_a_drink_held_and_refuses_another_engines_object(self):
        # (None: an id the world has no record of -- the cup a meal's drink picked, if drinking's state says so;
        # else something of another engine's whose track was dropped)
        for held, cup, ok in (("fork", False, True), ("drink cup", False, True), ("plate", False, False),
                              (None, True, True), (None, False, False)):
            world = {"gripper": {"holding": "h_1"}, "objects": {"h_1": {"perception_class": held},
                                                                "bowl_1": {"perception_class": "food container"}}}
            if held is None:
                del world["objects"]["h_1"]
            with mock.patch("rammp_feeding.fork.used", return_value=True), \
                    mock.patch.dict(type(self.node).availability.__globals__, {"cup_held": lambda cup=cup: cup}):
                got = {a.action_id: a for a in self.node.availability("bowl_1", world)}
            self.assertEqual(got["meal_mode"].available, ok, held)
            if not ok:
                self.assertIn("empty it", got["meal_mode"].reason)

    def test_no_stand_refuses_both_regardless_of_bypass(self):
        with mock.patch("rammp_feeding.fork.used", return_value=False):
            world_state = {"world_state_checking_bypass": False, "gripper": {}}
            got = {a.action_id: a for a in self.node.availability("x", world_state)}
        self.assertFalse(got["start_meal"].available)
        self.assertFalse(got["finish_feeding"].available)
        self.assertIn("stand", got["start_meal"].reason)

    def test_an_empty_gripper_allows_start_meal_and_refuses_finish_feeding(self):
        with mock.patch("rammp_feeding.fork.used", return_value=True):
            world_state = {"world_state_checking_bypass": False, "gripper": {}}
            got = {a.action_id: a for a in self.node.availability("x", world_state)}
        self.assertTrue(got["start_meal"].available)
        self.assertFalse(got["finish_feeding"].available)

    def test_holding_the_fork_allows_finish_feeding_and_refuses_start_meal(self):
        with mock.patch("rammp_feeding.fork.used", return_value=True):
            world_state = {"world_state_checking_bypass": False, "gripper": {"holding": "fork_1"},
                           "objects": {"fork_1": {"perception_class": "fork"}}}
            got = {a.action_id: a for a in self.node.availability("x", world_state)}
        self.assertFalse(got["start_meal"].available)
        self.assertTrue(got["finish_feeding"].available)

    def test_holding_something_else_refuses_both_fork_specific_actions(self):
        with mock.patch("rammp_feeding.fork.used", return_value=True):
            world_state = {"world_state_checking_bypass": False, "gripper": {"holding": "plate_1"},
                           "objects": {"plate_1": {"perception_class": "plate"}}}
            got = {a.action_id: a for a in self.node.availability("x", world_state)}
        self.assertFalse(got["start_meal"].available)
        self.assertFalse(got["finish_feeding"].available)
        self.assertIn("something else", got["finish_feeding"].reason)


class WorldStateWrites(unittest.TestCase):
    """rammp-feeding#8: picking the fork up creates its world-state object (a fresh instance_id, perception_class
    "fork") and sets the gripper to hold it -- the one engine that creates its own object, rather than one
    Perception already reports."""

    def setUp(self):
        cls = _load_feeding()
        self.node = cls.__new__(cls)
        self.updates = []
        self.writes = []
        self.ctx = types.SimpleNamespace(update_object=lambda iid, **kw: self.updates.append((iid, kw)),
                                         write_world_state=lambda **kw: self.writes.append(kw))

    def test_write_fork_holding_creates_the_object_and_sets_the_gripper(self):
        fork_id = self.node._write_fork_holding(self.ctx)
        self.assertTrue(fork_id.startswith("fork_"), fork_id)
        self.assertEqual(self.updates, [(fork_id, {"perception_class": "fork"})])
        self.assertEqual(self.writes, [{"gripper": {"holding": fork_id}}])

    def test_each_call_mints_a_distinct_instance_id(self):
        a = self.node._write_fork_holding(self.ctx)
        b = self.node._write_fork_holding(self.ctx)
        self.assertNotEqual(a, b)

class GripperHeldGate(unittest.TestCase):
    """start_meal never offered with something in the gripper, whatever world_state_checking_bypass says (a meal
    would take it to the fork's stand; box opening's open_box is gated the same way); finish_feeding still offered
    under the bypass (the escape hatch). The gripper among the resources the action locks."""

    def setUp(self):
        cls = _load_feeding()
        self.cls, self.node = cls, cls.__new__(cls)

    def got(self, world_state):
        with mock.patch("rammp_feeding.fork.used", return_value=True):
            return {a.action_id: a for a in self.node.availability("x", world_state)}

    def test_the_fork_held_under_the_bypass_offers_only_the_put_back(self):
        got = self.got({"gripper": {"holding": "fork_1"}, "objects": {"fork_1": {"perception_class": "fork"}}})
        self.assertFalse(got["start_meal"].available)
        self.assertIn("fork_1", got["start_meal"].reason)
        self.assertTrue(got["finish_feeding"].available)
        self.assertEqual(self.node._held_seen, "fork")

    def test_another_engines_object_held_under_the_bypass_refuses_a_meal(self):
        got = self.got({"world_state_checking_bypass": True, "gripper": {"holding": "box_1:lid"}})
        self.assertFalse(got["start_meal"].available)
        self.assertIsNone(self.node._held_seen)

    def test_an_empty_gripper_under_the_bypass_offers_both(self):
        got = self.got({"gripper": {"holding": None}})
        self.assertTrue(got["start_meal"].available and got["finish_feeding"].available)

    def test_the_gripper_is_a_required_resource(self):
        self.assertEqual(self.cls.required_resources, ["arm", "gripper"])


class ForkWorldStateSync(unittest.TestCase):
    """gripper.holding written as the fork's own state (fork.holding()) changes, once each way, between steps: a fresh
    fork object as the fingers take it, cleared as they let it go; finish_feeding with the fork already on its stand
    moves nothing and clears a fork still said held."""

    def setUp(self):
        self.e = engine.Feeding.__new__(engine.Feeding)
        self.e._fork_id, self.e._held_seen = None, None
        self.calls = []
        self.ctx = types.SimpleNamespace(
            update_object=lambda iid, **kw: self.calls.append(("object", iid, kw)) or True,
            write_world_state=lambda **kw: self.calls.append(("write", kw)) or True,
            cancelled=lambda: False)

    def sync(self, held):
        with mock.patch("rammp_feeding.fork.holding", return_value=held):
            self.e._sync_fork(self.ctx)

    def test_written_once_as_it_changes(self):
        self.sync(False)
        self.assertEqual(self.calls, [])                               # (nothing held, nothing said: no write)
        self.sync(True)
        self.sync(True)
        fork_id = self.e._fork_id
        self.assertTrue(fork_id.startswith("fork_"))
        self.assertEqual(self.calls, [("object", fork_id, {"perception_class": "fork"}),
                                      ("write", {"gripper": {"holding": fork_id}})])
        self.sync(False)
        self.sync(False)
        self.assertEqual(self.calls[2:], [("write", {"gripper": {"holding": None}})])
        self.assertIsNone(self.e._fork_id)

    def test_a_failure_says_where_the_fork_is_but_not_after_a_cancel(self):
        with mock.patch("rammp_feeding.fork.holding", return_value=True):
            self.ctx.cancelled = lambda: True
            self.e._sync_fork_after(self.ctx)
            self.assertEqual(self.calls, [])
            self.ctx.cancelled = lambda: False
            self.e._sync_fork_after(self.ctx)
        self.assertEqual(self.calls[-1], ("write", {"gripper": {"holding": self.e._fork_id}}))

    def test_a_write_that_raises_never_hides_the_failure(self):
        self.ctx.update_object = mock.Mock(side_effect=RuntimeError("orchestrator gone"))
        with mock.patch("rammp_feeding.fork.holding", return_value=True), self.assertLogs("rammp", "WARNING"):
            self.e._sync_fork_after(self.ctx)

    def test_finish_feeding_with_the_fork_on_its_stand_moves_nothing(self):
        step = mock.Mock()
        self.e._held_seen = "fork"                                     # (said held by an earlier process)
        with mock.patch("rammp_feeding.fork.holding", return_value=False), \
                mock.patch.object(engine.Feeding, "_fork", side_effect=AssertionError("moved")):
            got = self.e._finish_feeding(None, None, self.ctx, step)
        self.assertEqual(got, {"put_down": True, "already_on_stand": True})
        step.assert_not_called()
        self.assertEqual(self.calls, [("write", {"gripper": {"holding": None}})])

    def test_finish_feeding_on_the_stand_leaves_another_object_alone(self):
        self.e._held_seen = None                                       # (nothing, or not a fork, held)
        with mock.patch("rammp_feeding.fork.holding", return_value=False):
            self.e._finish_feeding(None, None, self.ctx, mock.Mock())
        self.assertEqual(self.calls, [])


class MealLoop(unittest.TestCase):
    """start_meal's bites: one per Feed a bite, until Done eating or the bowl is empty; a bite that ends no_bite,
    presentation_refused or no_pickable_piece is said in the next question and the meal goes on; any other failure
    ends the meal; a question that could not be sent is not asked again at once."""

    def run_loop(self, taps, feeds, connected=True):
        e = engine.Feeding.__new__(engine.Feeding)
        asked, progress = [], []
        taps = list(taps)

        def ask(message, buttons, timeout_s):
            asked.append(message)
            return taps.pop(0) if taps else "finish"
        ui = types.SimpleNamespace(ask=ask, connected=connected)
        ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: progress.append(a))
        with mock.patch.object(engine.Feeding, "_feed", side_effect=list(feeds)), \
                mock.patch.object(engine.time, "sleep") as sleep:
            got = e._feed_loop(None, None, ctx, lambda *a: None, ui)
        return got, asked, progress, sleep

    def test_bites_until_done_eating(self):
        got, asked, progress, _ = self.run_loop(["feed", "new", "finish"], [{"bite_taken": True}] * 2)
        self.assertEqual(got, {"bites": 2})
        self.assertEqual(len(asked), 3)
        self.assertEqual(len(progress), 3)                              # (a heartbeat before every question)

    def test_the_bowl_empty_ends_the_meal(self):
        got, _, _, _ = self.run_loop(["feed", "new"], [{"bite_taken": True}, {"bite_taken": False,
                                                                               "bowl_empty": True}])
        self.assertEqual(got, {"bites": 1, "bowl_empty": True})

    def test_a_missed_bite_is_said_and_the_meal_goes_on(self):
        got, asked, _, _ = self.run_loop(
            ["feed", "same", "same", "finish"],
            [_Error("no_bite", "no bite was felt; the food is still on the fork"), {"bite_taken": False,
             "declined": True, "food_on_fork": True}, {"bite_taken": True}])
        self.assertEqual(got, {"bites": 1})
        self.assertTrue(asked[1].startswith("No bite was felt."), asked[1])
        self.assertIn("No open mouth", asked[2])
        self.assertTrue(asked[3].startswith("Bite taken."), asked[3])

    def choose(self, rc, tap, early=False, seen=None):
        """The real bite loop (_feed_loop) and the real end of a delivery (_after_delivery, the food check answering
        seen): the meal's first Feed a bite ends rc, then `tap` on the question after it. (the buttons and default
        offered, the fork's state the next _feed starts from, the bite_choice events)."""
        from rammp_feeding import food_check, record as rec
        from unit_motion import setting
        e = engine.Feeding.__new__(engine.Feeding)
        e._holding = False
        offered, starts, events = [], [], []
        taps = ["feed", tap, "finish"]

        def feed(robot, arm, step):
            starts.append(e._holding)
            if len(starts) == 1:
                e._holding = True                               # (a piece picked up)
                return e._after_delivery(None, None, rc, {"early_bite": early})
            e._holding = False
            return e._after_delivery(None, None, 0, {})

        def ask(message, buttons, timeout_s):
            offered.append(([b["button_id"] for b in buttons], [b["button_id"] for b in buttons if b.get("default")],
                            message))
            return taps.pop(0)
        ui = types.SimpleNamespace(ask=ask, connected=True)
        ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: None)
        real = rec.event
        with setting({"food_check.use": seen is not None}), \
                mock.patch.object(food_check, "food_on_fork", lambda robot, arm, after: seen), \
                mock.patch.object(food_check, "note_phase", lambda *a, **k: None), \
                mock.patch.object(engine.Feeding, "_feed", side_effect=feed), \
                mock.patch.object(rec, "event", lambda name, *a, **k: (events.append((name, k)), real(name, *a, **k))):
            try:
                e._feed_loop(None, None, ctx, lambda *a: None, ui)
            except _Error as err:
                self.fail("the loop ended on %s" % err.error_code)
        return offered, starts, [k for n, k in events if n == "bite_choice"]

    def test_every_choice_from_every_belief(self):
        """Between bites always New bite, Same bite again, Done eating (the meal's first question: Feed a bite, Done
        eating); the engine's belief picks the sentence and the default only. New bite: the next _feed picks a piece
        (holding False); Same bite again: brings the fork as it is (holding True). Every press recorded with the
        belief."""
        beliefs = {                                       # (rc, early, food check) -> the default after it
            "bite felt": ((0, False, None), "new", "Bite taken."),
            "no bite": ((4, False, None), "same", "No bite was felt."),
            "no bite, food seen": ((4, False, True), "same", "No bite was felt. The food looks"),
            "no bite, fork empty": ((4, False, False), "new", "Bite taken."),
            "not now": ((5, False, None), "same", "OK, not now."),
            "declined": ((7, False, None), "same", "No open mouth"),
            "refused": ((8, False, None), "same", "I couldn't bring"),
            "refused, fork empty": ((8, False, False), "new", "I couldn't bring"),
        }
        for name, ((rc, early, seen), default, says) in beliefs.items():
            for tap, holding in (("new", False), ("same", True)):
                offered, starts, presses = self.choose(rc, tap, early, seen)
                self.assertEqual(offered[0][:2], (["feed", "rescan_bowl", "finish"], ["feed"]), name)
                self.assertEqual(offered[1][:2], (["new", "same", "rescan_bowl", "finish"], [default]), name)
                self.assertTrue(offered[1][2].startswith(says), (name, offered[1][2]))
                self.assertEqual(starts[1], holding, (name, tap))
                self.assertEqual(offered[2][0], ["new", "same", "rescan_bowl", "finish"], name)
                self.assertEqual([p["button"] for p in presses], ["feed", tap, "finish"], name)
                self.assertEqual(presses[1]["default"], default, name)
            offered, starts, presses = self.choose(rc, "finish", early, seen)
            self.assertEqual(len(starts), 1, name)                 # (Done eating: no more bites)
            self.assertEqual(presses[-1]["button"], "finish", name)

    def test_the_panel_at_the_mouth(self):
        """While the bite is waited for: Got it and Not now beside Stop (the Stop watcher quieted, the events polled
        here); Got it ends the wait as a bite (0), Not now as 5 (back with the food: not_now, Same bite again the
        default); no press: the felt bite as before; Stop cancels."""
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import deliver as dv, scene
        from rammp_feeding.arm import Arm
        sent, quiet = [], []
        for press, want in (("got", 0), ("not_now", 5)):
            events = [None, {"type": "button", "button_id": "feed"}, {"type": "button", "button_id": press}]
            ui = types.SimpleNamespace(quiet=lambda: quiet.append(1), send=lambda m, b: sent.append((m, b)))
            ctx = types.SimpleNamespace(cancelled=lambda: False, poll_ui_event=lambda: events.pop(0) if events else None)
            arm = Arm(FakeRobot(Scene(), scene.captured("deliver")))
            arm.bite_press = engine._BitePress(ui, ctx, {"ended": "waiting_for_bite"})
            got = dv.bite(arm.robot, arm, 5.0)
            self.assertEqual(got, want)
            self.assertEqual([b["button_id"] for b in sent[-1][1]], ["got", "not_now", "stop"])
        self.assertTrue(quiet)
        e = engine.Feeding.__new__(engine.Feeding)
        e._holding = True
        self.assertEqual(e._after_delivery(None, None, 5, {}), {"bite_taken": False, "not_now": True,
                                                                "food_on_fork": True})
        self.assertEqual((e._holding, e._belief["ended"]), (True, "not_now"))
        stop = types.SimpleNamespace(cancelled=lambda: False,
                                     poll_ui_event=lambda: {"type": "button", "button_id": "stop"})
        stopped = []
        ui = types.SimpleNamespace(quiet=lambda: None, send=lambda m, b: None, _stop=lambda: stopped.append(1))
        p = engine._BitePress(ui, stop, {})
        with self.assertRaises(engine.Cancelled):
            p()
        self.assertEqual(stopped, [1])

    def label_meal(self, deliveries, taps, label=True):
        """A meal in the labelling mode through the real loop: each Feed's delivery ends as `deliveries` says ((rc,
        early, food check, Got it pressed)), `taps` answer every panel in turn (None: the panel timed out). (the
        panels asked [(text, button ids)], the bite_label events)."""
        from rammp_feeding import food_check, record as rec
        from unit_motion import setting
        e = engine.Feeding.__new__(engine.Feeding)
        e._holding = False
        asked, events, ends = [], [], list(deliveries)
        taps = list(taps)

        def feed(robot, arm, step):
            rc, early, seen, got = ends.pop(0)
            e._holding = True
            e._press = types.SimpleNamespace(pressed="got" if got else None)
            return e._after_delivery(None, None, rc, {"early_bite": early})

        def ask(message, buttons, timeout_s):
            asked.append((message, [b["button_id"] for b in buttons], timeout_s))
            return taps.pop(0) if taps else "finish"
        ui = types.SimpleNamespace(ask=ask, connected=True)
        ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: None)
        real = rec.event
        with setting({"delivery.label.use": label, "food_check.use": True}), \
                mock.patch.object(food_check, "food_on_fork", lambda robot, arm, after: ends_seen.pop(0)), \
                mock.patch.object(food_check, "note_phase", lambda *a, **k: None), \
                mock.patch.object(engine.Feeding, "_feed", side_effect=feed), \
                mock.patch.object(rec, "event", lambda name, *a, **k: (events.append((name, k)), real(name, *a, **k))):
            ends_seen = [d[2] for d in deliveries if d[0] in (4, 8) or d[1]]
            try:
                e._feed_loop(None, None, ctx, lambda *a: None, ui)
            except _Error as err:
                if err.error_code not in ("no_bite", "presentation_refused"):
                    raise
        return asked, [k for n, k in events if n == "bite_label"]

    def test_a_meal_in_label_mode(self):
        """delivery.label.use: after each delivery one panel by what the engine believed, then the fork's state where
        the answer does not settle it; a panel with no press (timed out) records "unlabelled" and the meal goes on;
        Got it is the person's own label (nothing asked). Off: no label panel at all."""
        deliveries = [(0, False, None, False),      # a felt bite: real
                      (0, False, None, False),      # a felt bite: false, food still on
                      (4, False, None, False),      # no bite: the label panel times out
                      (8, False, None, False),      # a refused presentation: nothing touched; food on
                      (0, False, None, True)]       # Got it pressed: no panel
        taps = ["feed", "real_bite", "new",
                "false_bite", "food_on", "same",
                None, "same",
                "nothing_touched", "food_on", "same"]          # (then Done eating)
        asked, labels = self.label_meal(deliveries, taps)
        got = [(l["bite"], l["ended"], l["how"], l["what"], l["fork"]) for l in labels]
        self.assertEqual(got, [(1, "bite", "felt", "real_bite", "fork_empty"),
                               (2, "bite", "felt", "false_bite", "food_on"),
                               (3, "no_bite", None, "unlabelled", None),
                               (4, "presentation_refused", None, "nothing_touched", "food_on"),
                               (5, "bite", "got_it", "got_it", "fork_empty")])
        texts = [a[0] for a in asked]
        self.assertIn("Was that a real bite?", texts)
        self.assertIn("No bite was counted. What happened?", texts)
        self.assertIn("The arm stopped on the way in. What happened?", texts)
        self.assertEqual([a[1] for a in asked if a[0] == "Is there food on the fork?"][0], ["food_on", "fork_empty"])
        self.assertTrue(all(a[2] == 10.0 for a in asked if "?" in a[0] and "Tap" not in a[0]))
        for l in labels:
            for key in ("t_asked", "t_answered", "delivery", "food_check_last", "food_check"):
                self.assertIn(key, l)
        asked, labels = self.label_meal(deliveries[:1], ["feed"], label=False)
        self.assertEqual(labels, [])
        self.assertEqual(len(asked), 2)                                  # (the two questions, no label panel)

    def test_label_mode_keeps_the_force_through_the_bite(self):
        """In the labelling mode the bite's wait keeps /ee_state as it reads it (bite_ee: [t, wrench]), where a force
        switch already reads it; with the mode off, not."""
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import deliver as dv, record as rec, scene
        from rammp_feeding.arm import Arm
        from unit_motion import setting
        for on in (True, False):
            saved = {}
            arm = Arm(FakeRobot(Scene(), scene.captured("deliver")))
            calls = [0]

            def press():
                calls[0] += 1
                return "got" if calls[0] > 20 else None
            arm.bite_press = press
            with setting({"delivery.label.use": on, "delivery.guard_approach": True}), \
                    mock.patch.object(rec, "save_arrays", lambda name, **k: saved.update({name: k})):
                self.assertEqual(dv.bite(arm.robot, arm, 5.0), 0)
            self.assertEqual("bite_ee" in saved, on)
            if on:
                self.assertEqual(saved["bite_ee"]["wrench"].shape[1], 7)
                self.assertEqual(dv.LAST["bite_end"], "got_it")

    def failing_meal(self, fail, taps, back=True):
        """The real bite loop and _feed, the arm and the sensing stood in: every Feed fails as `fail` says ("acquire":
        the pre-check refused; "plunge": a guard stopped it; "swing": the swing's plan refused, start in collision;
        "lost": the fork slid off), the way back over the bowl going (back) or not. (asked [(text, ids)], the
        bite_failed events, _feed's raise)."""
        from rammp_feeding import cli, deliver as dv, fork, record as rec, scene, sensing
        from rammp_feeding.arm import MoveError, PlanError
        e = engine.Feeding.__new__(engine.Feeding)
        e._meal, e._holding = True, False
        asked, events, backs = [], [], []
        taps = list(taps)
        why = {"acquire": MoveError("acquire REFUSED before the plunge starts: the arm's arm_robotiq_85_base_link 8 mm "
                                    "into fork_stand -- nothing moved"),
               "plunge": MoveError("plunge STOPPED: 9.1 N on the tool (at most 8.0)"),
               "swing": PlanError("swing to the user: cuRobo found no collision-free path: "
                                  "INVALID_START_STATE_WORLD_COLLISION [start collides with fork_stand (5 mm)]"),
               "lost": fork.ForkLost("the fingers at 0.20 before the swing")}[fail]

        def acquire(*a, **k):
            if fail in ("acquire", "plunge", "lost"):
                raise why

        def deliver_(self_, *a, **k):
            if fail == "swing":
                raise why
            return 0

        def ask(message, buttons, timeout_s):
            asked.append((message, [b["button_id"] for b in buttons]))
            return taps.pop(0) if taps else "finish"
        ui = types.SimpleNamespace(ask=ask, connected=True)
        ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: None)
        real = rec.event
        raised = None
        with mock.patch.object(scene, "is_at_food_detect_start", lambda arm: True), \
                mock.patch.object(cli, "perceive_target", lambda robot, arm: (0, {"xy": [0, 0]})), \
                mock.patch("rammp_feeding.acquire.acquire", acquire), \
                mock.patch.object(engine.Feeding, "_deliver", deliver_), \
                mock.patch.object(engine.Feeding, "_back_over_bowl", lambda self_, r, a: backs.append(1) or back), \
                mock.patch.object(engine.Feeding, "_recover", lambda *a, **k: None), \
                mock.patch.object(engine.Feeding, "_gripper", lambda self_: types.SimpleNamespace(position=None)), \
                mock.patch.object(rec, "stage", lambda name: None), \
                mock.patch.object(rec, "event", lambda name, *a, **k: (events.append((name, k)), real(name, *a, **k))):
            try:
                e._feed_loop(None, types.SimpleNamespace(fingers_unfit=lambda: None), ctx, lambda *a: None, ui)
            except Exception as err:  # noqa: BLE001
                raised = err
        return asked, [k for n, k in events if n == "bite_failed"], raised, backs

    def test_a_failed_pickup_or_swing_plan_goes_back_to_the_question(self):
        """Snorlax 2026-12-06: a shallow stab, then the swing's plan refused (start in the planner's padded stand), and
        the meal ended with only Put the fork back left. A failure with the arm safe near the bowl -- the pre-check's
        refusal, a guard's stop in the plunge, the swing's plan refused -- brings the arm back over the bowl and the
        question back, with what failed and the same three buttons, nothing said about the fork; bite_failed with its
        stage. Three in a row at the same stage: said, the buttons kept, never a loop without a press."""
        for fail, says, default in (("acquire", "I couldn't pick that piece up.", "new"),
                                    ("plunge", "I couldn't pick that piece up.", "new"),
                                    ("swing", "I couldn't find a way to bring the food to you.", "same")):
            asked, failed, raised, backs = self.failing_meal(fail, ["feed", "new", "new", "new"])
            self.assertIsNone(raised, fail)
            self.assertEqual(len(asked), 5, fail)                     # (four tries, each answered; then Done eating)
            for text, ids in asked[1:]:
                self.assertTrue(text.startswith(says), (fail, text))
                self.assertEqual(ids, ["new", "same", "rescan_bowl", "finish"], fail)
                self.assertNotIn("on the fork", text)
                self.assertNotIn("empty", text)
            self.assertNotIn("failed 2 times", asked[2][0])
            self.assertIn("That has failed 3 times: the bowl may need moving.", asked[3][0])
            self.assertIn("failed 4 times", asked[4][0])
            stage = {"acquire": "acquire", "plunge": "acquire", "swing": "swing"}[fail]
            self.assertEqual([(f["code"], f["stage"]) for f in failed],
                             [("pickup_retry" if fail != "swing" else "delivery_retry", stage)] * 4)
            self.assertEqual(len(backs), 4)

    def test_back_over_the_bowl_after_a_failed_stab(self):
        """_back_over_bowl on the fake arm: from the plunge's depth, out of the bowl and back to food_detect_start; where
        the planned move is refused too, False (the meal then ends as before)."""
        import json
        import time
        import numpy as np
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import acquire as acq, cli, scene
        from rammp_feeding.arm import Arm, PlanError
        from rammp_feeding.config import state_dir
        sc = Scene()
        (state_dir() / "scene_state.json").write_text(json.dumps(dict(
            bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height,
            rim_radius_m=sc.bowl_radius, t=time.time())))
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        arm.travel(scene.overlook_joints(arm), "to food_detect_start")
        T, R = arm.tool()
        arm.straight(T - np.array([0.0, 0.0, 0.08]), R, 0.05, "down into the bowl", inside=("bowl",))
        e = engine.Feeding.__new__(engine.Feeding)
        self.assertTrue(e._back_over_bowl(robot, arm))
        self.assertTrue(scene.is_at_food_detect_start(arm))
        arm.straight(T + np.array([0.03, 0.0, -0.02]), R, 0.05, "off to the side", inside=("bowl",))
        with mock.patch.object(acq, "back_over", lambda arm_: False), \
                mock.patch.object(Arm, "travel", side_effect=PlanError("INVALID_START_STATE_WORLD_COLLISION")):
            self.assertFalse(e._back_over_bowl(robot, arm))

    def test_no_way_back_over_the_bowl_ends_the_meal_as_before(self):
        from rammp_feeding.arm import MoveError
        from rammp_feeding.fork import ForkLost
        asked, failed, raised, backs = self.failing_meal("swing", ["feed"], back=False)
        self.assertIsInstance(raised, MoveError)
        self.assertIn("INVALID_START_STATE_WORLD_COLLISION", str(raised))
        asked, failed, raised, backs = self.failing_meal("lost", ["feed"])
        self.assertIsInstance(raised, ForkLost)                       # (the fork not in the fingers: ends, as before)
        self.assertEqual(backs, [])

    def feed_after(self, rc, early=False, seen=None, use=True):
        """_feed with the food on the fork (presented again), deliver ending rc (early: a bite taken early), and the
        food check (food_check.use) answering seen: (_feed's result or its EngineError's code, _holding after, the
        checks asked)."""
        from rammp_feeding import deliver as dv, food_check, sensing
        from unit_motion import setting
        e = engine.Feeding.__new__(engine.Feeding)
        e._meal, e._holding = True, True
        asked = []

        def deliver(*a, info=None, **k):
            if early:
                info["early_bite"] = True
            return rc

        def check(robot, arm, after):
            asked.append(after)
            return seen
        with setting({"food_check.use": use}), mock.patch.object(dv, "deliver", deliver), \
                mock.patch.object(food_check, "food_on_fork", check), \
                mock.patch.object(engine.Feeding, "_recover", lambda *a, **k: None), mock.patch.object(record, "stage", lambda name: None), \
                mock.patch.object(engine.Feeding, "_gripper", lambda self_: types.SimpleNamespace(position=None)), \
                mock.patch.object(sensing, "now", lambda: types.SimpleNamespace(face=lambda arm: None)):
            try:
                got = e._feed(None, types.SimpleNamespace(), lambda *a: None)
            except _Error as err:
                got = err.error_code
        return got, e._holding, asked

    def test_the_food_check_hook_after_each_uncertain_end(self):
        """food_check.food_on_fork, called once after a refused presentation and no bite; off or unsure (None): as before."""
        self.assertEqual(self.feed_after(8), ("presentation_refused", None, ["presentation_refused"]))
        self.assertEqual(self.feed_after(8, seen=True), ("presentation_refused", True, ["presentation_refused"]))
        self.assertEqual(self.feed_after(8, seen=False), ("presentation_refused", False, ["presentation_refused"]))
        self.assertEqual(self.feed_after(4), ("no_bite", True, ["no_bite"]))
        self.assertEqual(self.feed_after(4, seen=False), ({"bite_taken": True}, False, ["no_bite"]))
        self.assertEqual(self.feed_after(0), ({"bite_taken": True}, False, []))          # (a bite felt: not asked)

    def test_any_other_failure_ends_the_meal(self):
        with self.assertRaises(_Error):
            self.run_loop(["feed"], [_Error("pickup_failed", "acquire STOPPED")])

    def test_no_ui_ends_at_once_and_a_question_not_sent_waits(self):
        got, asked, _, _ = self.run_loop([None], [], connected=False)
        self.assertEqual((got, len(asked)), ({"bites": 0}, 1))
        got, asked, _, sleep = self.run_loop([None, "finish"], [], connected=True)
        self.assertEqual(len(asked), 2)
        sleep.assert_called_once_with(1.0)


class NoFoodButton(unittest.TestCase):
    """No food on the delivery's one panel (delivery.no_food), through the real _feed and delivery on the fake arm."""

    def carry_meal(self, when, holding=False):
        import json
        import numpy as np
        from fake_robot import FakeFace, FakeRobot, Scene
        from rammp_feeding import cli, deliver as dv, perception, record as rec, scene, sensing
        from rammp_feeding.arm import Arm
        from rammp_feeding.config import cfg, state_dir
        from rammp_feeding.geometry import rot
        from unit_test import site
        sc = Scene()
        site(sc)
        (state_dir() / "scene_state.json").write_text(json.dumps(dict(
            bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height,
            rim_radius_m=sc.bowl_radius, t=time.time())))
        robot = FakeRobot(sc, scene.captured("home"))
        arm = Arm(robot)
        oj = scene.overlook_joints(arm)
        T1, R1 = arm.tool(oj)
        level = arm.ik(T1, rot("x", float(cfg.acquisition.scoop.turn_deg)) @ R1, oj)
        robot.raw = np.radians(level)
        e = engine.Feeding.__new__(engine.Feeding)
        e._meal, e._holding = True, holding
        e._last_target = {"piece": {"xy": [0.60, -0.15]}}
        sent, stabs, events, trajs, taps = [], [], [], [], []
        pieces = [[0.60, -0.15], [0.63, -0.15], [0.60, -0.12], [0.57, -0.15]]
        base = {}

        def poll():
            p = getattr(e, "_press", None)
            if p is None or not p.active and not p.shown:
                return None
            n = len(robot.moves) - base.setdefault(id(p), len(robot.moves))
            if len(taps) < when.get("presses", 1) and when["at"](robot, n, p):
                taps.append("no_food")
                return {"type": "button", "button_id": "no_food"}
            if p.shown and p.pressed is None and not p.no_food.is_set() and len(taps) >= when.get("presses", 1):
                return {"type": "button", "button_id": "got"}
            return None
        ctx = types.SimpleNamespace(cancelled=lambda: False, poll_ui_event=poll)
        ui = types.SimpleNamespace(quiet=lambda: None, _stop=lambda: None,
                                   send=lambda m, b: sent.append((m, [x["button_id"] for x in b])),
                                   moving=lambda m, pct=None, name="": sent.append((m, ["stop"])))
        e._run_ui = (ui, ctx)
        sample = robot.joint_sample

        def joint_sample(*a, **k):
            carry = getattr(e, "_carry", None)
            if carry is not None:
                carry.raise_if_no_food()
            if len(taps) < when.get("presses", 1):
                time.sleep(0.001)
            return sample(*a, **k)
        robot.joint_sample = joint_sample
        execute = robot.execute

        def run(*a, **k):
            t = execute(*a, **k)
            trajs.append(t)
            return t
        robot.execute = run

        def target(robot_, arm_):
            ranked = perception._kept_clear([dict(g=dict(xy=xy), score=10.0 - i, wall_m=0.03, why="")
                                             for i, xy in enumerate(pieces)])
            return 0, {"piece": {"xy": ranked[0]["g"]["xy"]}, "tool_goal": [0, 0, 0]}

        def acquire(robot_, arm_, tgt, *a, **k):
            stabs.append(tgt["piece"]["xy"])
            robot_.raw = np.radians(level)
        face = FakeFace(robot)
        real = rec.event
        perception.avoid_clear()
        got = None
        with mock.patch.object(cli, "perceive_target", target), \
                mock.patch("rammp_feeding.acquire.acquire", acquire), \
                mock.patch.object(sensing, "now", lambda: types.SimpleNamespace(face=lambda arm_: face,
                                                                                bite=dv.bite)), \
                mock.patch.object(engine.Feeding, "_recover", lambda *a, **k: None), \
                mock.patch.object(engine.Feeding, "_gripper", lambda self_: types.SimpleNamespace(position=None)), \
                mock.patch.object(rec, "event", lambda name, *a, **k: (events.append((name, k)), real(name, *a, **k))):
            rec.session("meal")
            rec.bite()
            try:
                got = e._feed(robot, arm, lambda name, pct, text: e._show_step(ui, text, pct, name))
            except _Error as err:
                got = err.error_code
        moves = [k["label"] for n, k in events if n == "move"]
        return dict(got=got, stabs=stabs, sent=sent, trajs=trajs, moves=moves, e=e, taps=taps,
                    choices=[k for n, k in events if n == "bite_choice"], events=[n for n, _ in events])

    def assert_halted_then_again(self, r, during):
        self.assertEqual(r["got"], {"bite_taken": True})
        halted = [t for t in r["trajs"] if t.cancelled]
        self.assertEqual(len(halted), 1 if during else 0)
        if during:
            self.assertLess(halted[0].k, halted[0].n)
        self.assertIn("back to food_detect_start", r["moves"])
        self.assertEqual(len(r["stabs"]), 2)
        self.assertNotEqual(r["stabs"][0], r["stabs"][1])
        self.assertEqual([c["button"] for c in r["choices"]], ["no_food", "got"])

    def test_pressed_mid_swing(self):
        r = self.carry_meal({"at": lambda robot, n, p: n == 1 and robot.traj.k > 0.3 * robot.traj.n})
        self.assert_halted_then_again(r, during=True)
        self.assertEqual(r["choices"][0]["at"], "carry")

    def test_pressed_at_the_mouth_before_any_bite(self):
        r = self.carry_meal({"at": lambda robot, n, p: p.shown})
        self.assert_halted_then_again(r, during=False)
        self.assertEqual(r["choices"][0]["at"], "mouth")
        self.assertIn("back to the delivery look", r["moves"])

    def test_counted_against_max_tries(self):
        r = self.carry_meal({"at": lambda robot, n, p: p.shown, "presses": 3})
        self.assertEqual(r["got"], "pickup_empty")
        self.assertEqual(len(r["stabs"]), 3)
        self.assertEqual(r["e"]._belief["message"], "Couldn't pick a piece up after 3 tries.")
        self.assertFalse(r["e"]._holding)


class FreshBowlAtStart(unittest.TestCase):
    """start_meal's first look: the bowl as this meal's own fork pick saw it from fork_look (perception.fork_look_bowl)
    goes to the meal's locate, never another meal's (tests/unit_fresh_bowl.py: the reading and its fallback)."""

    def test_the_picks_reading_reaches_locate(self):
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, seen, got = "fork-1", {"bowl_xy": [0.7, -0.2], "t": 1.0}, {}
        picks = iter([{"holding": True, "bowl": seen}, {"holding": False}])
        arm = types.SimpleNamespace(hold=lambda held: None)

        def locate(robot, out, fresh=None):
            got["fresh"] = fresh
            return {"bowl_xy": [0.7, -0.2]}
        from rammp_feeding import cli, scene_camera
        with mock.patch.object(engine.Feeding, "_fork", lambda self, *a: next(picks)), \
                mock.patch.object(engine.Feeding, "_sync_fork", lambda self, ctx: None), \
                mock.patch.object(engine.Feeding, "_feed_loop", lambda self, *a: {"bites": 0}), \
                mock.patch.object(scene_camera, "locate", locate), mock.patch.object(cli, "detect"):
            res = e._start_meal(None, arm, None, lambda *a: None, None)
        self.assertIs(got["fresh"], seen)
        self.assertEqual(res["bowl_xy_m"], [0.7, -0.2])


class LineUp(unittest.TestCase):
    """The bowl out of reach between detect's two moves: the engine hands detect its line-up (reach.line_up, on the
    action's own panel), and a line-up that ends without the user in place ends the action not_lined_up, recoverable,
    with what they were last told."""

    def setUp(self):
        self.e = engine.Feeding.__new__(engine.Feeding)
        self.ctx = mock.MagicMock()
        self.e._run_ui = (mock.MagicMock(), self.ctx)

    def test_find_bowl_hands_detect_the_line_up(self):
        got = {}
        with mock.patch("rammp_feeding.scene_camera.locate", return_value={"bowl_xy": [0.6, -0.2]}), \
                mock.patch("rammp_feeding.cli.detect", side_effect=lambda r, a, line_up=None, **k: got.update(f=line_up)), \
                mock.patch.object(engine.Feeding, "_line_up") as lined:
            self.e._find_bowl("robot", "arm", lambda *a: None, (0.2, 0.4))
            got["f"]("short")
        lined.assert_called_once_with("robot", "arm", "short", 0.4)

    def test_out_of_time_ends_the_action_not_lined_up(self):
        from rammp_feeding import reach, ui_text
        err = reach.OutOfReach("not in reach within 300 s (last told: Move closer, about 5 cm)", "Move closer, about 5 cm")
        with mock.patch.object(reach, "line_up", side_effect=err):
            with self.assertRaises(_Error) as e:
                self.e._line_up("robot", "arm", "short", 0.4)
        self.assertEqual(e.exception.code, "not_lined_up")
        self.assertTrue(e.exception.recoverable)
        self.assertTrue(str(e.exception).endswith(ui_text.TOLD + "Move closer, about 5 cm"), str(e.exception))

    def test_in_place_the_panel_with_stop_comes_back(self):
        from rammp_feeding import reach
        with mock.patch.object(reach, "line_up") as lined:
            self.e._line_up("robot", "arm", "short", 0.4)
        short, look, ui, progress = lined.call_args.args
        self.assertEqual(short, "short")
        progress("Move closer, about 5 cm")
        self.ctx.progress.assert_called_with("line_up", 0.4, "Move closer, about 5 cm", pausable=False)
        self.e._run_ui[0].moving.assert_called_once()


class MealPickThenBowl(unittest.TestCase):
    """start_meal's own code on the fake arm (the level site's stand beside the bowl): the pick, the bowl found, a
    bite's perceive and acquire, the put-back. utensil.pick.then_home (on by default) home first; off, from over the holder
    straight to food_detect_start, planned as the move home is (the pick's AtStand), no way home kept (retrace_put_back
    on: the put-back plans), and the put-back still goes through. Either way the bite runs as the meal's fork
    (arm.hold(None)): kept as the pick's AtStand, the scoop was refused under its floor."""

    def meal(self, then_home, **more):
        import json
        import time
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import cli, fork, scene, scene_camera
        from rammp_feeding.acquire import acquire
        from rammp_feeding.arm import Arm
        from rammp_feeding.config import state_dir
        from unit_motion import setting
        sc = Scene()
        robot = FakeRobot(sc, scene.captured("home"))
        fork.save_state(dict(holding=False))
        travels, bite = [], {}
        real_travel = Arm.travel

        def travel(arm_, goal, label, *a, **k):
            travels.append((label, list(arm_.q()), k.get("tilt_cap"), arm_.held, arm_.tip()))
            return real_travel(arm_, goal, label, *a, **k)

        def located(robot_, out, fresh=None):
            self.assertIsNone(fresh)                                    # (a scene camera here: no look from fork_look)
            st = dict(bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height,
                      rim_radius_m=sc.bowl_radius, t=time.time())
            (state_dir() / "scene_state.json").write_text(json.dumps(st))
            return st

        def feed_loop(robot_, arm_, ctx_, step_, ui_):
            bite["held"] = arm_.held
            self.assertEqual(cli.perceive(robot_, arm_), 0)
            acquire(robot_, arm_, cli._target(), record.stage("acquire"))
            return {"bites": 1}
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen, e._meal = None, None, False
        ctx = types.SimpleNamespace(update_object=lambda *a, **k: True, write_world_state=lambda **k: True,
                                    cancelled=lambda: False)
        steps = []
        arm = Arm(robot)
        with setting({"utensil.pick.then_home": then_home, **more}), \
                mock.patch.object(engine.Feeding, "_gripper", lambda self_: fork.Gripper(robot.gripper,
                                                                                      robot.gripper_position)), \
                mock.patch.object(engine.Feeding, "_feed_loop", side_effect=feed_loop), \
                mock.patch.object(scene_camera, "locate", side_effect=located), \
                mock.patch.object(Arm, "travel", autospec=True, side_effect=travel):
            got = e._start_meal(robot, arm, ctx, lambda *a: steps.append(a[:3]), None)
        return got, travels, steps, bite

    def test_home_first_by_default(self):
        got, travels, steps, bite = self.meal(True)
        labels = [t[0] for t in travels]
        self.assertLess(labels.index("to feeding_start"), labels.index("to look at the bowl"))
        self.assertIn(("home", 0.8, "Going home with the fork"), steps)
        self.assertIn(("detect", 0.4, "Looking at the bowl"), steps)
        self.assertIsNone(bite["held"])                                # (the bite as the meal's fork)
        self.assertTrue(got["put_down"] and got["bites"] == 1, got)

    def test_off_straight_from_over_the_holder_to_the_bowl(self):
        from rammp_feeding import cli, fork, scene
        from rammp_feeding.geometry import max_step
        from unit_motion import setting
        got, travels, steps, bite = self.meal(False, **{"motion.home_max_tilt_deg": 135.0})
        labels = [t[0] for t in travels]
        i = labels.index("to look at the bowl")
        self.assertNotIn("to feeding_start", labels[:i])               # (holder -> bowl: never home on the way)
        self.assertFalse(any(s[0] == "home" for s in steps[:steps.index(("put_down_fork", 0.9, "Putting the fork "
                                                                          "back"))]), steps)
        self.assertIn(("detect", 0.4, "Taking the fork over the bowl"), steps)
        label, start, cap, held, _ = travels[i]
        self.assertIsInstance(held, fork.AtStand)                      # (planned away from the holder as home is)
        self.assertTrue(held.fork)
        self.assertGreater(max_step(start, scene.captured("home")), 5.0)
        self.assertIsNone(cap)                                         # (neither end at feeding_start: no home cap)
        with setting({"motion.home_max_tilt_deg": 135.0}):
            self.assertIsNone(cli.home_tilt_cap(start))
        self.assertIsNone(bite["held"])
        self.assertTrue(got["put_down"] and got["bites"] == 1, got)
        self.assertNotIn("way_home", fork.state())

    def test_off_a_top_holder_from_where_the_lift_ended(self):
        """A top holder: the pick ends where the lift (and home_rise_m) left it over the opening; the first planned move
        starts there, the fork's tip in the stand's column."""
        import math
        from rammp_feeding.config import cfg
        got, travels, _, bite = self.meal(False, **{"utensil.pick.holder": "top", "utensil.pick.open_side": None,
                                                    "utensil.pick.home_rise_m": 0.03})
        labels = [t[0] for t in travels]
        i = labels.index("to look at the bowl")
        self.assertEqual(labels[:i], ["to fork_look", "over the fork"])   # (nothing planned after the lift)
        _, _, cap, held, tip = travels[i]
        self.assertIsNone(cap)
        self.assertTrue(held.fork)                                      # (the fork's tip in the stand's column:
        self.assertLess(math.hypot(tip[0] - held.at[0], tip[1] - held.at[1]),   # AtStand's floor lets it start there)
                        float(cfg.utensil.pick.stand_radius_m))
        self.assertIsNone(bite["held"])
        self.assertTrue(got["put_down"], got)

    def test_finish_feeding_after_a_stop_over_the_holder(self):
        """then_home off and the meal stopped before it moved on (the bowl not found): finish_feeding puts the fork back
        from over the holder (lifted, never moved on: straight back down)."""
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import fork, scene
        from rammp_feeding.arm import Arm
        from unit_motion import setting
        robot = FakeRobot(Scene(), scene.captured("home"))
        fork.save_state(dict(holding=False))
        g = fork.Gripper(robot.gripper, robot.gripper_position)
        with setting({"utensil.pick.then_home": False}):
            out = fork.pick_up(robot, Arm(robot), g, home=fork.then_home())
        self.assertFalse(out["home"])
        self.assertTrue(fork.holding())
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen = "fork_1", "fork"
        ctx = types.SimpleNamespace(update_object=lambda *a, **k: True, write_world_state=lambda **k: True,
                                    cancelled=lambda: False)
        with mock.patch.object(engine.Feeding, "_gripper", lambda self_: g):
            got = e._finish_feeding(robot, Arm(robot), ctx, lambda *a: None)
        self.assertTrue(got["put_down"])
        self.assertFalse(fork.holding())


class FromTheUser(unittest.TestCase):
    """Snorlax 2026-12-05, after a bite whose back-off was refused at the mouth: finish_feeding planned from the user's
    face straight to the holder (the long way round), and the user's boxes, kept from that delivery, then made home
    unreachable ("goal collides with user_torso"). Now: a put-back from at the user first retracts over the bowl (the
    bite loop's retract), the user's boxes are dropped once there, and a new action never starts with them unless the
    arm is still at the user."""

    def at_the_mouth(self):
        import json
        import time
        import numpy as np
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import fork, scene
        from rammp_feeding.arm import Arm
        from rammp_feeding.config import state_dir
        from rammp_feeding.deliver import approach
        sc = Scene()
        robot = FakeRobot(sc, scene.captured("home"))
        fork.save_state(dict(holding=False))
        g = fork.Gripper(robot.gripper, robot.gripper_position)
        fork.pick_up(robot, Arm(robot), g)                              # (the fork held, its stand known)
        (state_dir() / "scene_state.json").write_text(json.dumps(dict(
            bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height,
            rim_radius_m=sc.bowl_radius, t=time.time())))
        robot.raw = np.radians(scene.captured("deliver"))               # (at the delivery look, as after the swing)
        arm = Arm(robot)
        scene.measured_mouth(sc.mouth, [-1.0, 0.0, 0.0])
        approach(arm, np.array(sc.mouth))
        return robot, arm, g

    def test_finish_feeding_from_the_mouth_goes_back_over_the_bowl_first(self):
        from rammp_feeding import fork, scene
        from rammp_feeding.arm import Arm
        from rammp_feeding.deliver import at_user
        robot, arm, g = self.at_the_mouth()
        self.assertTrue(at_user(arm))
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen = "fork_1", "fork"
        ctx = types.SimpleNamespace(update_object=lambda *a, **k: True, write_world_state=lambda **k: True,
                                    cancelled=lambda: False)
        travels, steps, mouths = [], [], []
        real = Arm.travel

        def travel(arm_, goal, label, *a, **k):
            travels.append(label)
            mouths.append(scene.user_mouth() is not None)
            return real(arm_, goal, label, *a, **k)
        with mock.patch.object(engine.Feeding, "_gripper", lambda self_: g), \
                mock.patch.object(Arm, "travel", autospec=True, side_effect=travel):
            engine.Feeding._user_boxes(arm)                             # (at the user: kept for the way back)
            self.assertIsNotNone(scene.user_mouth())
            got = e._finish_feeding(robot, arm, ctx, lambda *a: steps.append(a[:3]))
        self.assertTrue(got["put_down"])
        self.assertFalse(fork.holding())
        self.assertEqual(travels[0], "back to food_detect_start", travels)
        self.assertTrue(mouths[0])                                      # (the way back planned with the user in it)
        self.assertFalse(any(mouths[1:]), list(zip(travels, mouths)))   # (the put-back and home: never)
        self.assertIn(("retract", 0.3, "Moving back over the bowl"), steps)
        self.assertLess(steps.index(("retract", 0.3, "Moving back over the bowl")),
                        steps.index(("put_down_fork", 0.5, "Putting the fork back")))
        self.assertIsNone(scene.user_mouth())

    def test_a_failure_at_the_user_with_the_fork_held_through_the_real_execute(self):
        """Snorlax 2026-12-05 (0.8.6): start_meal failed at the mouth with the fork held and the failure path raised
        AttributeError ('Feeding' object has no attribute '_fork_held': #42 had dropped the method). Feeding._execute's
        own failure path, run here with the arm at the mouth and the fork held: the action's EngineError comes back
        (move_failed), the panel says the fork is near the user and what Put the fork back does, and the Stop note's
        callback (stopped_note) works too."""
        from rammp_feeding import fork, ui_text
        from rammp_feeding.arm import MoveError
        robot, arm, g = self.at_the_mouth()
        self.assertTrue(fork.holding())
        panel = {}

        class UI:
            user_stopped = False

            def __init__(self, *a, **k):
                pass

            def motion(self, message, work, stopped_note=None):
                panel["stopped_note"] = stopped_note()
                return work()

            def moving(self, *a, **k):
                pass

            def error(self, text):
                panel["error"] = text

            def done(self, *a, **k):
                panel["done"] = True
        e = engine.Feeding.__new__(engine.Feeding)
        e.mock, e._holding, e._fork_id, e._held_seen, e._run_ui, e._meal = False, False, "fork_1", "fork", None, True
        ctx = types.SimpleNamespace(update_object=lambda *a, **k: True, write_world_state=lambda **k: True,
                                    cancelled=lambda: False, checkpoint=lambda: None, progress=lambda *a, **k: None)
        held = ui_text.tag(MoveError("back to the delivery look STOPPED: the utensil is held (5.5 N) and was not let go "
                                     "-- the arm stays here"), "force_guard")
        wording = types.ModuleType("capability_ui.wording")           # (the image's; a stand-in keeping its contract)
        wording.explain = lambda raw: (str(raw), None)
        wording.failure_text = lambda *parts: " ".join(p for p in parts if p)
        with mock.patch.object(engine, "RunUI", UI), \
                mock.patch.dict(sys.modules, {"capability_ui.wording": wording}), \
                mock.patch.object(sys.modules["capability_ui"], "wording", wording, create=True), \
                mock.patch.object(engine.Feeding, "_label", lambda self_, a: "Start the meal"), \
                mock.patch.object(engine.Feeding, "_robot", lambda self_, roles, check: robot), \
                mock.patch.object(engine.Feeding, "_start_meal", side_effect=held), \
                self.assertLogs("rammp", "WARNING") as logs:
            with self.assertRaises(_Error) as got:
                e._execute("start_meal", {}, ctx)
        self.assertEqual(got.exception.error_code, "move_failed")
        lines = panel["error"].split("\n")                       # (0.8.54: the five lines)
        self.assertEqual(len(lines), 5, panel["error"])
        self.assertEqual(lines[1], "Source: force guard (/ee_state observer)")     # (its tag, where it was raised)
        self.assertIn("The arm is near you.", lines[2])
        self.assertIn(ui_text.FORK_STILL, lines[2])
        self.assertIn("force 5.5 N on the fork", lines[3])
        self.assertEqual(lines[4], ui_text.FORK_HELD_NEAR)
        # the raw message whole in the log, with its source and stage; and in the result's payload
        self.assertTrue(any("failed at setup (source: force_guard): move_failed: " + str(held) in m
                            for m in logs.output), logs.output)
        self.assertEqual(got.exception.payload, {"source": "force_guard", "stage": "setup", "detail": str(held)})
        self.assertIn("Put the fork back", panel["stopped_note"])
        self.assertIn("Source: Stop button", panel["stopped_note"])
        self.assertNotIn("done", panel)

    def test_every_feeding_method_the_engine_calls_is_defined(self):
        """Every self._name / Feeding._name engine.py uses is a method of Feeding or an attribute it sets (but the
        engine library's own: _group, _assigned_token, _ui_update_panel) -- #42 called a _fork_held it had deleted."""
        import re
        src = ENGINE_PY.read_text()
        cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "Feeding")
        have = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
        have |= set(re.findall(r"self\.(_[a-z_]+)\s*=", src)) | {"_group", "_assigned_token", "_ui_update_panel"}
        used = set(re.findall(r"(?:self|Feeding)\.(_[a-z_]+)", src))
        self.assertEqual(sorted(used - have), [])

    def test_a_new_action_away_from_the_user_drops_their_boxes(self):
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import scene
        from rammp_feeding.arm import Arm
        from rammp_feeding.deliver import at_user
        sc = Scene()
        for pose in ("home", "overlook"):
            arm = Arm(FakeRobot(sc, scene.captured(pose)))
            self.assertFalse(at_user(arm), pose)
            scene.measured_mouth(sc.mouth, [-1.0, 0.0, 0.0])
            engine.Feeding._user_boxes(arm)
            self.assertIsNone(scene.user_mouth(), pose)
            self.assertFalse(any(o["name"].startswith("user_") for o in scene.world()["obstacles"]))
        arm = Arm(FakeRobot(sc, scene.captured("deliver")))           # (at the delivery look: kept)
        self.assertTrue(at_user(arm))
        scene.measured_mouth(sc.mouth, [-1.0, 0.0, 0.0])
        engine.Feeding._user_boxes(arm)
        self.assertIsNotNone(scene.user_mouth())
        scene.measured_mouth(None)

    def test_the_bowl_found_and_the_move_over_it_refused_is_bowl_out_of_reach(self):
        from rammp_feeding.arm import MoveError
        from rammp_feeding.reach import NoWayOver
        self.assertEqual(engine.error_code("detect", NoWayOver("the move over the bowl refused (GOAL_IN_LIMIT_MARGIN)",
                                                               "Move closer, about 5 cm")),
                         ("bowl_out_of_reach", True))
        self.assertEqual(engine.error_code("detect", MoveError("no bowl in view")), ("bowl_not_found", True))


class ReachBeforePick(unittest.TestCase):
    """The tapped bowl judged before the fork is picked (Feeding._reach_before_pick), nothing held. No chair move brings
    it in: refused, nothing moved. Else (reach.before_pick_look, on by default) the empty arm looks at it as the meal does
    after the pick -- cli.detect with the engine's line-up -- so the user is told to move the chair, and lined up, before
    the fork is in the gripper (2026-12-08 02:25: the tracker's bowl passed, the wrist camera's after the pick did not).
    before_pick_look off: the tracker's reading alone, as before (refused past reach.before_pick_tolerance_m)."""

    def run_with(self, judged, tracked=None, look=True):
        from rammp_feeding import reach, scene_camera
        from unit_motion import setting
        e = engine.Feeding.__new__(engine.Feeding)
        tracked = tracked or dict(bowl_xy=[0.606, -0.252], rim_radius_m=0.055, table_z=0.164, bowl_top_z=0.22, t=0.0,
                                  selected={"instance_id": "c1"})
        judge = mock.MagicMock(return_value=judged)
        self.detected = []
        with setting({"reach.before_pick_look": look}), \
                mock.patch.object(scene_camera, "selection_on", return_value=True), \
                mock.patch.object(scene_camera, "from_selection", return_value=tracked), \
                mock.patch.object(scene_camera, "site_bowl"), mock.patch.object(reach, "on", return_value=True), \
                mock.patch.object(reach, "judge", judge), \
                mock.patch("rammp_feeding.cli.detect", lambda r, a, line_up=None, **k: self.detected.append(line_up)):
            e._reach_before_pick(None, None)
        return judge

    def short(self, to_zone):
        from rammp_feeding import reach
        return reach.Short((0.606, -0.252), "food_detect_start takes joint 6 to -116.9 deg", to_zone, "Move closer, "
                           "about 5 cm", "x")

    def test_no_move_brings_it_in_refused_before_the_pick(self):
        from rammp_feeding import reach
        with self.assertRaisesRegex(reach.NoWayOver, "REFUSED before the fork was picked, nothing moved") as got:
            self.run_with(reach.Short((0.9, -0.4), "IK fails", None, reach.NO_ZONE))
        self.assertEqual(got.exception.told, reach.NO_ZONE)
        self.assertEqual(engine.error_code("setup", got.exception), ("bowl_out_of_reach", True))
        self.assertEqual(self.detected, [])

    def test_out_of_reach_or_in_reach_the_empty_arm_looks_and_lines_up(self):
        for judged in (self.short((-0.10, 0.0)), self.short((-0.05, 0.0)), None):
            self.run_with(judged)
            self.assertEqual(len(self.detected), 1, judged)            # (cli.detect, with the engine's line-up)
            self.assertTrue(callable(self.detected[0]))

    def test_no_tapped_bowl_goes_on_untouched(self):
        self.assertFalse(self.run_with(None, tracked={"none": "no fresh track"}).called)
        self.assertEqual(self.detected, [])


CHAIR_MOVE = re.compile(r"\b(move|drive)\b[^.]*\bchair\b|\bmove (closer|back|left|right|a little|nearer)\b|"
                        r"\bturn (left|right)\b", re.I)


class NoChairMoveWithTheForkHeld(unittest.TestCase):
    """2026-12-08 02:24-02:34, Snorlax (0.8.53): the tracker's bowl read in reach, the fork was picked, the wrist camera
    then read the bowl 84 mm off and out of reach, and the line-up told the user "Move closer, about 5 cm" with the fork
    in the gripper. They moved the chair; the put-back went to where the pick had been in the arm's base frame and met
    the stand twice; the fork was let go by hand. Now: nothing on the screen asks for a chair move while the fork is
    held; out of reach after the pick, the fork goes back first and the move is said after; a put-back the chair has
    moved from is refused (the base's odometry) or, met on the way in, ends on a panel with Release the fork."""

    def setUp(self):
        from rammp_feeding import fork
        fork.save_state(dict(holding=False))
        self.addCleanup(fork.save_state, dict(holding=False))

    # ---- the texts
    def test_no_panel_text_asks_for_a_chair_move_while_the_fork_is_held(self):
        from rammp_feeding import reach, ui_text
        codes = set(ui_text.WORDS) | set(ui_text.CODE_SOURCES) | {"chair_moved", "fork_putdown_failed",
                                                                  "move_failed", "exception"}
        told = ["Move closer, about 5 cm", "Move left a little", "Move back, about 10 cm", reach.MOVE_A_LITTLE,
                reach.NO_ZONE, reach.UNSEEN]
        raws = ["into the stand STOPPED: joint 2 torque stepped -14.71 -> -17.90 N.m -- something is in contact -- "
                "the block met the stand: off its place? check the stand; nothing else moved",
                "the move over the bowl refused (GOAL_IN_LIMIT_MARGIN)", "the chair has moved 52 mm",
                "where the fork was picked from is not known -- put it back by hand (rammp gripper close)"]
        raws += ["the bowl out of reach -- %s%s" % (ui_text.TOLD, t) for t in told]
        raws += ["x -- %s -- %s%s" % (ui_text.FORK_BACK_FIRST, ui_text.TOLD, t) for t in told]
        n = 0
        for code in sorted(codes):
            for raw in raws:
                for near in (None, True, False):
                    for release in (False, True):
                        for stage in ("detect", "lineup", "place", "put_down_fork", "deliver", "starting"):
                            text = ui_text.failure(code, raw, fork_held=True, near_user=near, stage=stage,
                                                   release=release)
                            n += 1
                            self.assertIsNone(CHAIR_MOVE.search(text), (code, raw, near, release, text))
        for ended in (None, "bite", "no_bite", "declined", "not_now", "presentation_refused",
                      "no_pickable_piece", "pickup_retry", "delivery_retry", "pickup_empty", "other"):
            for repeat in (0, ui_text.REPEAT_AT):
                for food in (True, False, None):
                    text = ui_text.bite_choice(ended, food, "msg", repeat, stage="acquire", detail="d")[0]
                    self.assertIsNone(CHAIR_MOVE.search(text), (ended, text))   # (between bites: always held)
        for near in (None, True, False):
            self.assertIsNone(CHAIR_MOVE.search(ui_text.stopped_note(True, True, "detect", near)))
        held_texts = [ui_text.PUT_BACK_FIRST, ui_text.RELEASE_TODO, ui_text.AT_MOUTH, ui_text.UNSURE_CARRY,
                      ui_text.FORK_HELD, ui_text.FORK_HELD_NEAR, ui_text.FORK_HELD_AWAY, *engine.CARRY_WORDS.values()]
        held_texts += [q for q, _ in ui_text.LABEL_ASK.values()] + [ui_text.LABEL_FORK[0]]
        for text in held_texts:
            self.assertIsNone(CHAIR_MOVE.search(text), text)
        self.assertGreater(n, 1000)
        # ... and the move is said once the fork is back (the same raw message, the fork not held)
        back = ui_text.failure("bowl_out_of_reach", "x -- %s -- %sMove closer, about 5 cm" % (
            ui_text.FORK_BACK_FIRST, ui_text.TOLD), fork_held=False, stage="lineup")
        lines = back.split("\n")
        self.assertEqual(len(lines), 5, back)
        self.assertEqual(lines[4], "Move closer, about 5 cm, then start the meal again.")
        self.assertIn(ui_text.FORK_BACK, lines[2])
        self.assertNotIn(ui_text.FORK_STILL, back)

    def test_the_line_up_never_runs_with_the_fork_held(self):
        from rammp_feeding import fork, reach
        fork.save_state(dict(holding=True))
        e = engine.Feeding.__new__(engine.Feeding)
        ui = mock.MagicMock()
        e._run_ui = (ui, mock.MagicMock())
        short = reach.Short((0.53, -0.281), "joint 6", (-0.05, 0.0), "Move closer, about 5 cm", "x")
        with mock.patch.object(reach, "line_up") as lined, self.assertRaises(reach.OutOfReach) as got:
            e._line_up("robot", "arm", short, 0.4)
        lined.assert_not_called()
        ui.ask.assert_not_called()
        self.assertEqual(got.exception.told, "Move closer, about 5 cm")

    # ---- tonight's sequence on the fake arm
    def meal(self, before_pick_judge=None, after_pick_short=None, selection=True):
        """start_meal's own code on the fake arm: the tapped bowl (from_selection, the tracker's) judged before the pick
        (before_pick_judge: reach.judge's answer there), the empty arm's look (cli.detect: its line-up called with
        before_line_up when given), the real pick, then the look after the pick finding the bowl out of reach
        (after_pick_short: handed to the line-up as cli.detect does). -> (the raised error or the result, what
        happened, in order)."""
        import json
        import time
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import cli, fork, reach, scene, scene_camera
        from rammp_feeding.arm import Arm
        from rammp_feeding.config import state_dir
        sc = Scene()
        robot = self.robot = FakeRobot(sc, scene.captured("home"))
        log = self.log = []
        ui = self.ui = mock.MagicMock()
        ui.ask.side_effect = lambda text, buttons, **k: log.append(("ask", text, fork.holding())) or "start"
        ui.connected = True

        def located(robot_, out, fresh=None):
            st = dict(bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height,
                      rim_radius_m=sc.bowl_radius, t=time.time(), source="selection")
            (state_dir() / "scene_state.json").write_text(json.dumps(st))
            return st
        looks = []

        def detect(robot_, arm_, plan=False, line_up=None, reuse=False):
            held = fork.holding()
            looks.append(held)
            log.append(("detect", held))
            if not held and self.before_short is not None:
                line_up(self.before_short)                  # (the wrist camera's reading out of reach, the arm empty)
            if held and after_pick_short is not None:
                line_up(after_pick_short)                   # (tonight: the reading after the pick out of reach)

        def lined(short, look, ui_, progress=None, rejected=None):
            log.append(("line_up", short.message, fork.holding()))
            ui_.ask(short.message, [])
        self.before_short = getattr(self, "before_short", None)
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen, e._meal, e._holding, e._chair_at_pick = None, None, False, False, None
        e._run_ui = (ui, None)
        writes = self.writes = []
        ctx = types.SimpleNamespace(update_object=lambda *a, **k: True,
                                    write_world_state=lambda **k: writes.append(k) or True, cancelled=lambda: False,
                                    checkpoint=lambda: None, progress=lambda *a, **k: None)
        e._run_ui = (ui, ctx)
        real_fork = engine.Feeding._fork

        def fork_(self_, robot_, arm_, action_id, ctx_, step_):
            log.append((action_id, fork.holding()))
            return real_fork(self_, robot_, arm_, action_id, ctx_, step_)
        g = fork.Gripper(robot.gripper, robot.gripper_position)
        tracked = dict(bowl_xy=list(sc.bowl_xy), rim_radius_m=sc.bowl_radius, table_z=sc.table_z,
                       bowl_top_z=sc.table_z + sc.rim_height, t=time.time(), selected={"instance_id": "c1"})
        with mock.patch.object(engine.Feeding, "_gripper", lambda self_: g), \
                mock.patch.object(engine.Feeding, "_fork", fork_), \
                mock.patch.object(engine.Feeding, "_feed_loop", return_value={"bites": 0}), \
                mock.patch("rammp_feeding.sensing.warm_face", lambda: None), \
                mock.patch.object(scene_camera, "locate", side_effect=located), \
                mock.patch.object(scene_camera, "selection_on", return_value=selection), \
                mock.patch.object(scene_camera, "from_selection", return_value=tracked), \
                mock.patch.object(scene_camera, "site_bowl"), \
                mock.patch.object(reach, "on", return_value=True), \
                mock.patch.object(reach, "judge", return_value=before_pick_judge), \
                mock.patch.object(reach, "line_up", side_effect=lined), \
                mock.patch.object(cli, "detect", side_effect=detect):
            try:
                got = e._start_meal(robot, Arm(robot), ctx, lambda name, pct, msg: log.append(("step", name, msg)),
                                    ui)
            except Exception as err:  # noqa: BLE001
                got = err
        return got

    def test_tonight_out_of_reach_after_the_pick_puts_the_fork_back_before_any_chair_move(self):
        from rammp_feeding import fork, reach, ui_text
        short = reach.Short((0.530, -0.281), "food_detect_start takes joint 6 to -114.2 deg, 5.58 deg from its limit",
                            (-0.05, 0.0), "Move closer, about 5 cm", "x")
        got = self.meal(after_pick_short=short)
        self.assertIsInstance(got, _Error, got)
        self.assertEqual(got.code, "bowl_out_of_reach")
        self.assertTrue(got.recoverable)
        self.assertFalse(fork.holding())                                 # (the fork back in its stand)
        self.assertEqual(self.writes[-1], {"gripper": {"holding": None}})
        steps = [x for x in self.log if x[0] == "step"]
        i_pick = self.log.index(("pick_up_fork", False))
        i_back = self.log.index(("step", "put_down_fork", ui_text.PUT_BACK_FIRST))
        self.assertLess(i_pick, i_back)
        self.assertIn(("put_down_fork", True), self.log[i_back:])        # (the normal put-back, the fork held)
        self.assertIn(("step", "lineup", ui_text.FORK_BACK), steps)
        for x in self.log:                                               # (no line-up, no question, with it held)
            self.assertFalse(x[0] in ("ask", "line_up") and x[-1], x)
        panel = ui_text.failure(got.code, str(got), fork_held=fork.holding(), stage="lineup")
        self.assertEqual(panel.split("\n")[4], "Move closer, about 5 cm, then start the meal again.")
        self.assertTrue(str(got).endswith(ui_text.TOLD + "Move closer, about 5 cm"), str(got))

    def test_before_the_pick_the_line_up_runs_with_nothing_held_then_the_pick(self):
        from rammp_feeding import fork, reach
        from unit_motion import setting
        self.before_short = reach.Short((0.530, -0.281), "joint 6", (-0.05, 0.0), "Move closer, about 5 cm", "x")
        with setting({"reach.before_pick_look": True}):
            got = self.meal(before_pick_judge=None)
        self.before_short = None
        self.assertTrue(got.get("put_down"), got)
        order = [x[:2] for x in self.log if x[0] in ("detect", "line_up", "pick_up_fork", "ask")]
        self.assertEqual(order[:4], [("detect", False), ("line_up", "Move closer, about 5 cm"),
                                     ("ask", "Move closer, about 5 cm"), ("pick_up_fork", False)], order)
        self.assertIn(("detect", True), self.log)                       # (and the look after the pick, as before)
        for x in self.log:
            self.assertFalse(x[0] in ("ask", "line_up") and x[-1], x)
        self.assertFalse(fork.holding())

    def test_the_empty_arms_look_before_the_pick_on_the_fake_arm(self):
        """The real cli.detect before the pick (the level site's fake arm, its planner and wrist camera): the empty arm to
        look at the tapped bowl and to food_detect_start, the wrist camera's reading, the chain in reach; then the pick
        from there, the look after it, the put-back. Nothing held until the pick."""
        import json
        import time
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import fork, reach, scene, scene_camera
        from rammp_feeding.arm import Arm
        from rammp_feeding.config import state_dir
        from unit_motion import setting
        sc = Scene()
        robot = FakeRobot(sc, scene.captured("home"))
        g = fork.Gripper(robot.gripper, robot.gripper_position)
        travels = []
        real_travel = Arm.travel

        def travel(arm_, goal, label, *a, **k):
            travels.append((label, fork.holding()))
            return real_travel(arm_, goal, label, *a, **k)

        def site(out, fresh=None, tracked=None):
            st = dict(bowl_xy=[sc.bowl_xy[0] + 0.01, sc.bowl_xy[1] - 0.01], table_z=sc.table_z,
                      bowl_top_z=sc.table_z + sc.rim_height, rim_radius_m=sc.bowl_radius, t=time.time(),
                      source="selection")
            (state_dir() / "scene_state.json").write_text(json.dumps(st))
            return st
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen, e._meal, e._holding, e._chair_at_pick = None, None, False, False, None
        ui = mock.MagicMock()
        ctx = types.SimpleNamespace(update_object=lambda *a, **k: True, write_world_state=lambda **k: True,
                                    cancelled=lambda: False, checkpoint=lambda: None, progress=lambda *a, **k: None)
        e._run_ui = (ui, ctx)
        tracked = dict(bowl_xy=list(sc.bowl_xy), selected={"instance_id": "c1"})
        refines, real_refine = [], scene_camera.refine
        with setting({"reach.before_pick_look": True}), \
                mock.patch.object(engine.Feeding, "_gripper", lambda self_: g), \
                mock.patch.object(engine.Feeding, "_feed_loop", return_value={"bites": 0}), \
                mock.patch("rammp_feeding.sensing.warm_face", lambda: None), \
                mock.patch.object(scene_camera, "selection_on", return_value=True), \
                mock.patch.object(scene_camera, "from_selection", return_value=tracked), \
                mock.patch.object(scene_camera, "site_bowl", side_effect=site), \
                mock.patch.object(scene_camera, "locate", side_effect=lambda r, out, fresh=None: site(out)), \
                mock.patch.object(reach, "on", return_value=True), \
                mock.patch.object(Arm, "travel", autospec=True, side_effect=travel), \
                mock.patch.object(scene_camera, "refine", side_effect=lambda r, a: (
                    refines.append(fork.holding()), real_refine(r, a))[1]):
            got = e._start_meal(robot, Arm(robot), ctx, lambda *a: None, ui)
        labels = [t for t in travels]
        self.assertEqual(labels[:2], [("to look at the bowl", False), ("to food_detect_start", False)], labels)
        self.assertIn(("to fork_look", False), labels)
        self.assertLess(labels.index(("to food_detect_start", False)), labels.index(("to fork_look", False)))
        self.assertIn(("to look at the bowl", True), labels)             # (the meal's own look, after the pick)
        self.assertTrue(got["put_down"], got)
        self.assertFalse(fork.holding())
        ui.ask.assert_not_called()                                       # (in reach: no line-up)
        self.assertEqual(refines, [False])                               # (one wrist look, before the pick: reused)

    def test_no_tapped_bowl_the_meal_as_before_and_still_no_chair_move_held(self):
        from rammp_feeding import fork, reach
        short = reach.Short((0.53, -0.28), "joint 6", (-0.05, 0.0), "Move closer, about 5 cm", "x")
        got = self.meal(after_pick_short=short, selection=False)
        self.assertEqual(got.code, "bowl_out_of_reach")
        self.assertFalse(fork.holding())
        self.assertNotIn(("detect", False), self.log)                   # (nothing to look at before the pick)

    # ---- the put-back the chair has moved from, through the real execute
    def put_back(self, since_pick=(), met_the_stand=False, tap=None):
        """finish_feeding through Feeding._execute on the fake arm with the fork held: the MIB's ground speed since
        the pick (since_pick: (m/s, seconds) runs, fed at its 2 Hz into the engine's fork.DriveWatch), or the put-back's
        way in stopped as tonight (met_the_stand). tap: the button the failure panel's question returns. -> the error
        raised, or the result."""
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import fork, scene
        from rammp_feeding.arm import Arm, MoveError
        sc = Scene()
        robot = FakeRobot(sc, scene.captured("home"))
        g = fork.Gripper(robot.gripper, robot.gripper_position)
        fork.pick_up(robot, Arm(robot), g)
        self.assertTrue(fork.holding())
        e = engine.Feeding.__new__(engine.Feeding)
        e.mock, e._holding, e._fork_id, e._held_seen, e._run_ui, e._meal = False, False, "fork_1", "fork", None, False
        e._chair = watch = fork.DriveWatch(0.03, 0.5)
        feed(watch, ((0.0, 1.0),) + tuple(since_pick), pick_after_s=1.0, at_pick=lambda t: setattr(
            e, "_chair_at_pick", watch.total(now=t)))
        panel = self.panel = {"asked": []}
        tapped = tap

        class UI:
            user_stopped = False

            def __init__(self, *a, **k):
                pass

            def motion(self, message, work, stopped_note=None):
                return work()

            def moving(self, *a, **k):
                pass

            def ask(self, text, buttons, **k):
                panel["asked"].append((text, [b["button_id"] for b in buttons], fork.holding()))
                return tapped

            def error(self, text, **k):
                panel["error"] = text

            def notice(self, text, **k):
                panel["notice"] = text

            def done(self, *a, **k):
                panel["done"] = True
        writes = self.writes = []
        ctx = types.SimpleNamespace(update_object=lambda *a, **k: True,
                                    write_world_state=lambda **k: writes.append(k) or True, cancelled=lambda: False,
                                    checkpoint=lambda: None, progress=lambda *a, **k: None)
        stopped = MoveError("into the stand STOPPED: joint 2 torque stepped -14.71 -> -17.90 N.m -- something is in "
                            "contact -- the block met the stand: off its place? check the stand; nothing else moved")
        from rammp_feeding import ui_text                                # (fork._straight's re-raise: the arm's own
        stopped.__context__ = ui_text.tag(MoveError("into the stand STOPPED: joint 2 torque stepped -14.71 -> -17.90 "
                                                    "N.m -- something is in contact"), "torque_guard")   # stop, tagged)
        real_put_down = fork.put_down
        self.moves_before = None

        def put_down(*a, **k):
            if met_the_stand:
                raise stopped
            return real_put_down(*a, **k)
        n0 = len(robot.goals)
        with mock.patch.object(engine, "RunUI", UI), \
                mock.patch.object(engine.Feeding, "_label", lambda self_, a: "Put the fork back"), \
                mock.patch.object(engine.Feeding, "_robot", lambda self_, roles, check: robot), \
                mock.patch.object(engine.Feeding, "_gripper", lambda self_: g), \
                mock.patch.object(fork, "put_down", side_effect=put_down), \
                self.assertLogs("rammp", "WARNING"):
            try:
                got = e._execute("finish_feeding", {}, ctx)
            except _Error as err:
                got = err
            if met_the_stand or since_pick:                              # (the assertLogs: one line at least)
                engine.log.warning("the put-back's test done")
        self.goals_during = robot.goals[n0:]
        self.robot = robot
        return got

    def test_the_put_back_meeting_a_moved_stand_ends_on_a_panel_with_release(self):
        from rammp_feeding import fork, ui_text
        got = self.put_back(met_the_stand=True, tap=engine.RELEASE_FORK_BUTTON["button_id"])
        self.assertIn(got.code, ("move_failed", "fork_putdown_failed"))
        text, buttons, held = self.panel["asked"][0]
        self.assertEqual(buttons, ["release_fork"])                     # (this panel's own button, beside Stop)
        self.assertTrue(held)
        lines = text.split("\n")
        self.assertEqual(len(lines), 5, text)
        self.assertIn("the chair may have moved", lines[0])
        self.assertEqual(lines[1], "Source: contact guard (joint torques)")
        self.assertIn(ui_text.FORK_STILL, lines[2])
        self.assertIn("joint 2 torque jumped -14.71 to -17.90 N.m", lines[3])
        self.assertEqual(lines[4], ui_text.RELEASE_TODO)
        self.assertIsNone(CHAIR_MOVE.search(text), text)
        self.assertNotIn("error", self.panel)
        # the release: the fingers to the closed position at the stand's low force, nothing else, the held state cleared
        self.assertEqual(self.panel["notice"], ui_text.RELEASED)
        self.assertFalse(fork.holding())
        self.assertEqual(self.writes[-1], {"gripper": {"holding": None}})
        self.assertEqual(self.robot.grips[-1][0], fork.closed())
        self.assertEqual(self.robot.grip_settings[-1][1], float(fork.P().gripper_force))
        self.assertLess(float(fork.P().gripper_force), 0.5)              # (never max force)
        self.assertEqual(self.goals_during, [])                          # (no arm motion: the stop was the put-back's)

    def test_not_tapped_the_fork_stays_held_and_said(self):
        from rammp_feeding import fork
        self.put_back(met_the_stand=True, tap=None)
        self.assertTrue(fork.holding())
        self.assertNotIn("notice", self.panel)
        self.assertNotIn({"gripper": {"holding": None}}, self.writes)

    def test_the_chair_driven_since_the_pick_refuses_the_put_back_before_it_moves(self):
        from rammp_feeding import fork, ui_text
        got = self.put_back(since_pick=((0.0, 60.0), (0.25, 2.0), (0.0, 30.0)), tap=None)   # (driven 0.5 m)
        self.assertEqual(got.code, "chair_moved")
        self.assertTrue(got.recoverable)
        self.assertEqual(self.goals_during, [])                          # (refused before anything moved)
        self.assertTrue(fork.holding())
        text, buttons, _ = self.panel["asked"][0]
        self.assertEqual(buttons, ["release_fork"])
        lines = text.split("\n")
        self.assertEqual(lines[0], ui_text.WORDS["chair_moved"][0])
        self.assertEqual(lines[1], "Source: feeding engine check")
        self.assertIn("The put-back was refused before it moved.", lines[2])
        self.assertEqual(lines[4], ui_text.RELEASE_TODO)
        self.assertIsNone(CHAIR_MOVE.search(text), text)

    def test_parked_for_five_minutes_with_tonights_odometry_drift_the_put_back_goes(self):
        """2026-12-08 ~03:00, Snorlax parked (MIB IDLE, its speed 0.0000 at every status): /base/odom read x -1.9195 ->
        -1.9242 -> -1.9257 m, y 5.3938 -> 5.3969 -> 5.3984 m, yaw -26.0 -> -24.9 -> -24.3 deg in 40 s (twist 5-9 mm/s);
        over a minute it wandered 2 cm and 2.5 deg and back. Two poses' difference would have refused this put-back;
        the MIB's speed says parked."""
        from rammp_feeding import fork
        odom = [(-1.9195, 5.3938, -25.999), (-1.9242, 5.3969, -24.864), (-1.9257, 5.3984, -24.344)]
        moved = math.hypot(odom[2][0] - odom[0][0], odom[2][1] - odom[0][1])
        self.assertGreater(moved, 0.007)                                 # (the poses' drift: past the old 1 cm / 1 deg
        self.assertGreater(abs(odom[2][2] - odom[0][2]), 1.0)            # within a minute)
        got = self.put_back(since_pick=((0.0, 300.0),))
        self.assertIsInstance(got, dict, got)
        self.assertTrue(got["put_down"])
        self.assertFalse(fork.holding())
        self.assertNotIn("asked", [k for k, v in self.panel.items() if v])

    def test_a_short_blip_of_speed_is_not_a_drive_but_a_real_drive_is(self):
        from rammp_feeding import fork
        w = fork.DriveWatch(0.03, 0.5)
        feed(w, ((0.0, 2.0), (0.05, 0.5), (0.0, 120.0), (0.2, 0.5), (0.0, 5.0)))   # (one status over each time)
        self.assertEqual(w.total(), 0.0)
        feed(w, ((0.2, 1.5), (0.0, 2.0)))                                # (a drive: 1.5 s at 0.2 m/s)
        self.assertAlmostEqual(w.total(), 0.3, places=3)
        self.assertIsNotNone(fork.driven_why(0.0, w.total()))
        self.assertIsNone(fork.driven_why(0.0, 0.02))                    # (max_m 0.02: at most)
        self.assertIsNone(fork.driven_why(None, 1.0))                    # (not known: as before)

    def test_no_status_or_a_stale_one_is_not_known_and_the_put_back_goes(self):
        from rammp_feeding import fork
        w = fork.DriveWatch(0.03, 0.5, stale_s=3.0)
        self.assertIsNone(w.total())
        w.feed(0.0, time.monotonic() - 10.0)
        self.assertIsNone(w.total())                                     # (the MIB silent 10 s: not known)
        e = engine.Feeding.__new__(engine.Feeding)
        e._chair, e._chair_at_pick = w, 0.0
        e._check_base(None)                                              # (no refusal)
        e._chair = None
        e._check_base(None)

    def test_the_before_pick_reading_reused_once_when_fresh(self):
        from rammp_feeding import fork
        from unit_motion import setting
        e = engine.Feeding.__new__(engine.Feeding)
        e._chair = w = fork.DriveWatch(0.03, 0.5)
        feed(w, ((0.0, 1.0),))
        e._bowl_looked = (time.time() - 20.0, w.total())
        self.assertTrue(e._looked_fresh())
        self.assertFalse(e._looked_fresh())                              # (once)
        e._bowl_looked = (time.time() - 20.0, w.total())
        feed(w, ((0.3, 1.0),))                                           # (driven since: looked at again)
        self.assertFalse(e._looked_fresh())
        with setting({"perception.fork_look_bowl.max_age_s": 10.0}):
            e._bowl_looked = (time.time() - 20.0, w.total())             # (older than fork_look's rule)
            self.assertFalse(e._looked_fresh())


def feed(watch, runs, pick_after_s=None, at_pick=None):
    """The MIB's status at 2 Hz into a fork.DriveWatch: runs of (speed m/s, seconds), ending now (or on from the last
    status fed); at_pick(t) called
    once pick_after_s have been fed."""
    total = sum(d for _, d in runs)
    t = time.monotonic() - total
    if watch._last is not None:                                         # (a second call: on from the last status)
        t = max(t, watch._last)
    fed = 0.0
    for speed, d in runs:
        for _ in range(int(round(d * 2))):
            t += 0.5
            fed += 0.5
            watch.feed(speed, t)
            if at_pick is not None and pick_after_s is not None and abs(fed - pick_after_s) < 1e-9:
                at_pick(t)
    return None


class CupHeld(unittest.TestCase):
    """One gripper for both engines: start_meal is refused, nothing moved, while drinking's session holds the cup."""

    def test_the_drinks_session_is_read(self):
        from rammp_feeding.config import state_dir
        f = state_dir() / "drink_state.json"
        self.addCleanup(f.unlink, missing_ok=True)
        f.unlink(missing_ok=True)
        self.assertFalse(engine.cup_held())
        f.write_text('{"holding": true}')
        self.assertTrue(engine.cup_held())
        f.write_text('{"holding": false}')
        self.assertFalse(engine.cup_held())
        f.write_text("not json")
        self.assertFalse(engine.cup_held())

    def test_cup_really_held_uses_can_bounds_for_can_vessel(self):
        import json
        from rammp_feeding.config import state_dir
        f = state_dir() / "drink_state.json"
        self.addCleanup(f.unlink, missing_ok=True)
        e = engine.Feeding.__new__(engine.Feeding)

        # Soda can: closed past can (0.55) clears stale holding=True; gripping can (0.28) stays held.
        f.write_text(json.dumps({"holding": True, "vessel": "can"}))
        e._gripper = lambda: types.SimpleNamespace(position=lambda: 0.28)
        self.assertTrue(e._cup_really_held("meal_mode"))
        e._gripper = lambda: types.SimpleNamespace(position=lambda: 0.55)
        self.assertFalse(e._cup_really_held("meal_mode"))
        self.assertFalse(json.loads(f.read_text())["holding"])

        # Mug: 0.55 is still inside mug handle bounds (0.15..0.88), so stays held; 0.93 clears it.
        f.write_text(json.dumps({"holding": True, "vessel": "mug"}))
        e._gripper = lambda: types.SimpleNamespace(position=lambda: 0.55)
        self.assertTrue(e._cup_really_held("meal_mode"))
        e._gripper = lambda: types.SimpleNamespace(position=lambda: 0.93)
        self.assertFalse(e._cup_really_held("meal_mode"))
        self.assertFalse(json.loads(f.read_text())["holding"])


class MealDirectMoves(unittest.TestCase):
    """meal_mode (meal.direct_moves, meal.pick_direct): the pick gets the look's holder (fork.pick_up near=) and neither
    the pick nor the put-back goes home; outside a meal, or with the keys off, as before."""

    def call(self, action, in_meal=True, holder=(0.59, -0.016, 0.278), keys=None):
        from rammp_feeding import fork
        from unit_motion import setting
        e = engine.Feeding.__new__(engine.Feeding)
        e._in_meal, e._meal_holder = in_meal, list(holder) if holder else None
        e._gripper = lambda: None
        got = {}
        with setting(dict({"meal.direct_moves": True, "utensil.pick.then_home": True}, **(keys or {}))), \
                mock.patch.object(fork, "pick_up", lambda *a, **k: got.update(k) or {}), \
                mock.patch.object(fork, "put_down", lambda *a, **k: got.update(k) or {}), \
                mock.patch.object(fork, "record_dir", lambda n: None):
            e._fork(None, None, action, None, None)
        return got

    def test_the_meals_pick_aims_at_the_looks_holder_and_skips_home(self):
        got = self.call("pick_up_fork")
        self.assertEqual((got["near"], got["home"]), ([0.59, -0.016, 0.278], False))
        self.assertIs(self.call("put_down_fork")["home"], False)

    def test_outside_a_meal_or_off_as_before(self):
        got = self.call("pick_up_fork", in_meal=False)
        self.assertEqual((got["near"], got["home"]), (None, True))
        self.assertIs(self.call("put_down_fork", in_meal=False)["home"], True)
        got = self.call("pick_up_fork", keys={"meal.direct_moves": False})
        self.assertIs(got["home"], True)
        self.assertIs(self.call("put_down_fork", keys={"meal.direct_moves": False})["home"], True)
        self.assertIsNone(self.call("pick_up_fork", holder=None)["near"])


class EatLegRecovery(unittest.TestCase):
    """The eat leg's recovery paths (meal-states/eat.json notes 1-5, 24-26): a put-back that fails with the gripper
    empty goes to the meal's menu; outside it, or with the fork lost, only Release the fork is offered; every way out
    of a failure that leaves the fingers in the holder's block takes them straight up first (fork.recover); a pick
    that failed with the fork held offers only Next; _put_back_first's failure gets the put-back's panel."""

    def run_meal(self, pick=None, put=None, find=None, held=lambda: True, taps=(), in_meal=True, state=None,
                 resuming=False, feeds=None):
        from rammp_feeding import fork, sensing
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen, e._meal, e._in_meal = None, None, False, in_meal
        e._run_ui = (None, None)
        log, asked, taps = [], [], list(taps)

        def ask(text, buttons, **k):
            asked.append((text, [b["button_id"] for b in buttons], k.get("title")))
            return taps.pop(0) if taps else None
        ui = types.SimpleNamespace(connected=True, ask=ask, moving=lambda *a: None)

        def fork_fn(robot, arm, action_id, ctx, step, **k):
            log.append(action_id)
            f = pick if action_id == "pick_up_fork" else put
            if isinstance(f, Exception):
                raise f
            return f() if callable(f) else (f or {"holding": True, "home": False})

        def find_bowl(*a, **k):
            log.append(("find_bowl", k.get("over"), bool(k.get("remeasure"))))
            if find:
                f = find.pop(0) if isinstance(find, list) else find
                if isinstance(f, Exception):
                    raise f
            return {"bowl_xy": [0.5, -0.2]}
        holds = []
        arm = types.SimpleNamespace(hold=lambda h: holds.append(h) or log.append(("hold", h)))
        st = dict(state or {})
        feeds = list(feeds or [{"bites": 1}])
        import contextlib
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(fork, "holding", return_value=resuming))
            stack.enter_context(mock.patch.object(fork, "used", return_value=True))
            stack.enter_context(mock.patch.object(fork, "state", lambda: st))
            stack.enter_context(mock.patch.object(fork, "check_held", lambda *a, **k: None))
            stack.enter_context(mock.patch.object(fork, "recover", lambda *a: log.append("recover")))
            stack.enter_context(mock.patch.object(fork, "release_by_hand", lambda g: log.append("release")))
            stack.enter_context(mock.patch.object(fork, "driven_why", lambda *a: None))
            stack.enter_context(mock.patch.object(sensing, "warm_face", lambda: None))
            stack.enter_context(mock.patch.object(engine.Feeding, "_align_before_pick", lambda *a, **k: None))
            stack.enter_context(mock.patch.object(engine.Feeding, "_fork", side_effect=fork_fn))
            stack.enter_context(mock.patch.object(engine.Feeding, "_sync_fork", lambda *a, **k: None))
            stack.enter_context(mock.patch.object(engine.Feeding, "_gripper",
                                                  lambda *a: types.SimpleNamespace(position=lambda: 0.5)))
            stack.enter_context(mock.patch.object(engine.Feeding, "_chair_total", lambda *a: None))
            stack.enter_context(mock.patch.object(engine.Feeding, "_find_bowl", side_effect=find_bowl))
            stack.enter_context(mock.patch.object(engine.Feeding, "_resume_bowl",
                                                  lambda *a, **k: log.append("resume_bowl") or {}))
            stack.enter_context(mock.patch.object(engine.Feeding, "_feed_loop",
                                                  lambda *a, **k: dict(feeds.pop(0)) if feeds else {}))
            stack.enter_context(mock.patch.object(engine.Feeding, "_away_from_user", lambda *a, **k: None))
            stack.enter_context(mock.patch.object(engine.Feeding, "_out_of_bowl", staticmethod(lambda arm: None)))
            stack.enter_context(mock.patch.object(engine.Feeding, "_fork_held", staticmethod(held)))
            try:
                got = e._start_meal(None, arm, None, lambda *a: None, ui)
            except Exception as exc:  # noqa: BLE001
                got = exc
        return got, asked, log, e

    def test_a_put_back_failing_with_the_gripper_empty_goes_to_the_menu_in_a_meal(self):
        err = engine.EngineError("put_down_failed", "out of the opening STOPPED")
        got, asked, _, _ = self.run_meal(put=err, held=lambda: False)
        self.assertIs(got, err)
        self.assertEqual(asked, [])                                    # (no 60 s panel; Meal.run: the menu)

    def test_outside_a_meal_the_empty_gripper_is_offered_only_release(self):
        err = engine.EngineError("put_down_failed", "out of the opening STOPPED")
        got, asked, log, _ = self.run_meal(put=err, held=lambda: False, in_meal=False, taps=["release_fork"])
        self.assertEqual(asked[0][1], ["release_fork"])
        self.assertTrue(got["released_by_hand"])

    def test_a_lost_fork_is_offered_only_release(self):
        from rammp_feeding import fork
        got, asked, _, _ = self.run_meal(put=fork.ForkLost("the fingers closed"), taps=["release_fork"])
        self.assertEqual(asked[0][1], ["release_fork"])
        self.assertNotIn("Retry", asked[0][0])

    def test_back_to_bowl_from_a_failed_put_back_lifts_out_of_the_block_first(self):
        puts = [engine.EngineError("put_down_failed", "lowering STOPPED"), {"put_down": True}]

        def put():
            r = puts.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        got, asked, log, _ = self.run_meal(put=put, taps=["back_bowl"])
        self.assertEqual(asked[0][1], ["retry_put", "back_bowl", "release_fork"])
        i = log.index("recover", log.index("put_down_fork"))
        self.assertLess(i, log.index("resume_bowl"))
        self.assertTrue(got["put_down"])

    def test_a_pick_failed_with_the_fork_held_offers_only_next_and_lifts_out_first(self):
        err = engine.EngineError("pickup_failed", "lift the fork STOPPED")
        got, asked, log, e = self.run_meal(pick=err, taps=["skip_fork"], state={"in_holder": True})
        self.assertEqual(asked[0][1], ["skip_fork"])                   # (Retry fork: "already holds the fork")
        self.assertNotIn("Retry", asked[0][0])
        self.assertLess(log.index("recover"), log.index(("find_bowl", True, False)))   # (over the holder: over)
        self.assertTrue(e._meal_picked)

    def test_a_pick_failed_with_the_fork_not_held_keeps_its_panel(self):
        err = engine.EngineError("pickup_failed", "no opening")
        held = iter([False, False])
        got, asked, _, _ = self.run_meal(pick=err, held=lambda: next(held, False), in_meal=False)
        self.assertEqual(asked[0][1], ["retry_fork", "back_align", "skip_fork"])

    def test_put_back_first_failing_shows_the_put_back_panel_not_find_bowl(self):
        err = engine.EngineError("put_down_failed", "lowering STOPPED")
        err.put_back_failed = True
        got, asked, _, _ = self.run_meal(find=[err], taps=["release_fork"])
        self.assertEqual(asked[0][2], "Put fork back: failed")
        self.assertEqual(asked[0][1], ["retry_put", "back_bowl", "release_fork"])

    def test_a_resume_lifted_out_of_the_holder_keeps_its_hold_until_over_the_bowl(self):
        got, _, log, _ = self.run_meal(resuming=True, state={"in_holder": True})
        self.assertLess(log.index("recover"), log.index("resume_bowl"))
        self.assertNotIn(("hold", None), log[:log.index("resume_bowl")])
        self.assertIn(("hold", None), log[log.index("resume_bowl"):])
        got, _, log, _ = self.run_meal(resuming=True, state={})          # (not in the holder: as before)
        self.assertLess(log.index(("hold", None)), log.index("resume_bowl"))

    def test_a_fresh_leg_starts_with_no_piece_believed_on_the_fork(self):
        with mock.patch.object(engine.Feeding, "_holding", True, create=True):
            got, _, _, e = self.run_meal()
        self.assertIs(e._holding, False)                               # (note 16: an earlier leg's loaded fork)


class BiteRecovery(unittest.TestCase):
    """eat.json notes 6, 8, 9: a bite failure with the arm verified back at food_detect_start and the fork held is the
    question again (delivery_retry); anywhere else the meal ends as before."""

    def engine(self):
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen, e._meal, e._in_meal = None, None, True, True
        return e

    def retry(self, err, there=True, held=True):
        from rammp_feeding import scene
        e = self.engine()
        with mock.patch.object(scene, "is_at_food_detect_start", lambda arm: there), \
                mock.patch.object(engine.Feeding, "_fork_held", staticmethod(lambda: held)):
            try:
                e._retry_if_over_bowl("delivery_retry", "bite", err, None)
            except Exception as exc:  # noqa: BLE001
                return exc, e

    def test_a_bite_stop_after_the_retract_is_the_question_again(self):
        from rammp_feeding.arm import MoveError
        err = MoveError("the hold's limit: 30 s")
        got, e = self.retry(err)
        self.assertEqual(got.code, "delivery_retry")
        from rammp_feeding import ui_text
        self.assertIn("delivery_retry", ui_text.BITE_RETRY_CODES)
        self.assertEqual((e._belief["stage"], e._holding), ("bite", None))

    def test_not_back_over_the_bowl_or_the_fork_lost_ends_as_before(self):
        from rammp_feeding import fork
        from rammp_feeding.arm import MoveError
        err = MoveError("STOPPED at the user")
        self.assertIs(self.retry(err, there=False)[0], err)
        self.assertIs(self.retry(err, held=False)[0], err)
        lost = fork.ForkLost("the fingers closed")
        self.assertIs(self.retry(lost)[0], lost)

    def test_feed_turns_a_deliver_move_error_into_the_retry(self):
        from rammp_feeding import scene
        from rammp_feeding.arm import MoveError, PlanError
        e = self.engine()
        e._holding, e._run_ui = True, None
        for err, stage in ((MoveError("the force estimate gone"), "bite"),
                           (PlanError("retract's travel refused"), "retract")):
            def deliver(*a, err=err, stage=stage):
                a[5]["stage"] = stage                                  # (_deliver's info: the stage it reached)
                raise err
            with mock.patch.object(engine.Feeding, "_recover", lambda *a, **k: None), \
                    mock.patch.object(engine.Feeding, "_fell_back", side_effect=AssertionError("moved")), \
                    mock.patch.object(engine.Feeding, "_deliver", side_effect=deliver), \
                    mock.patch.object(scene, "is_at_food_detect_start", lambda arm: True), \
                    mock.patch.object(engine.Feeding, "_fork_held", staticmethod(lambda: True)), \
                    mock.patch("rammp_feeding.record.stage", lambda n: None):
                e._holding = True
                with self.assertRaises(engine.EngineError) as got:
                    e._feed(None, types.SimpleNamespace(bite_press=None), lambda *a: None)
            self.assertEqual(got.exception.code, "delivery_retry")
            self.assertEqual(e._belief["stage"], stage)

    def test_no_foods_retract_failure_is_caught_where_safe(self):
        from rammp_feeding import deliver, scene
        from rammp_feeding.arm import MoveError
        e = self.engine()
        tries = engine._NoFoodTries()
        for there, want in ((True, engine.EngineError), (False, MoveError)):
            with mock.patch.object(deliver, "retract", side_effect=MoveError("halted")), \
                    mock.patch.object(scene, "is_at_food_detect_start", lambda arm: there), \
                    mock.patch.object(engine.Feeding, "_fork_held", staticmethod(lambda: True)):
                with self.assertRaises(want):
                    e._no_food(None, None, lambda *a: None, tries, {"stage": "bite"})

    def test_an_empty_pick_is_never_retried_from_off_the_bowl(self):
        from rammp_feeding.arm import MoveError
        e = self.engine()
        with mock.patch.object(engine.Feeding, "_back_over_bowl", lambda *a: False), \
                self.assertRaisesRegex(MoveError, "could not get back over the bowl"):
            e._over_bowl_or_end(None, None)
        with mock.patch.object(engine.Feeding, "_back_over_bowl", lambda *a: True):
            e._over_bowl_or_end(None, None)


class RescanBowl(unittest.TestCase):
    """eat.json note 14: Re-scan bowl measures the bowl again (the wrist camera's look), never the same trusted
    reading."""

    def test_rescan_bowl_measures_it_again(self):
        got, _, log, _ = EatLegRecovery().run_meal(feeds=[{"bites": 0, "rescan_bowl": True}, {"bites": 1}])
        finds = [x for x in log if isinstance(x, tuple) and x[0] == "find_bowl"]
        self.assertEqual([f[2] for f in finds], [False, True])


class BiteQuestionWords(unittest.TestCase):
    """eat.json notes 17, 18, 21: a piece kept on the fork is neither forgotten by Different piece nor left unsaid
    (Same bite again the default); the resume question's words match its buttons."""

    def engine(self):
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen, e._meal, e._in_meal = None, None, True, True
        return e

    def run_loop(self, taps, holding=None, first=True, prep=None):
        e = self.engine()
        e._holding = holding
        asked = []
        taps = list(taps)

        def ask(message, buttons, timeout_s):
            asked.append((message, [b["button_id"] for b in buttons if b.get("default")]))
            return taps.pop(0) if taps else "finish"
        ui = types.SimpleNamespace(ask=ask, connected=True)
        ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=lambda *a, **k: None)
        e._prep = None

        def prepare(self_, robot, arm):
            if prep is not None and not self_._holding:
                self_._prep = prep
        with mock.patch.object(engine.Feeding, "_prepare", prepare), \
                mock.patch.object(engine.Feeding, "_unprepare", lambda *a: None), \
                mock.patch.object(engine.time, "sleep"):
            e._feed_loop(None, None, ctx, lambda *a: None, ui, first=first)
        return asked, e

    def test_different_piece_keeps_a_piece_kept_on_the_fork(self):
        prep = types.SimpleNamespace(next_piece=lambda: (2, 3))
        asked, e = self.run_loop(["other_piece", "finish"], holding=True, first=False, prep=prep)
        self.assertIs(e._holding, True)                                # (note 18: not forgotten)
        from rammp_feeding import ui_text
        self.assertTrue(asked[1][0].startswith(ui_text.FOOD_ON_FORK), asked[1][0])
        self.assertEqual(asked[1][1], ["same"])                        # (note 17: said, Same the default)

    def test_the_resume_question_matches_its_buttons(self):
        asked, _ = self.run_loop(["finish"], holding=None, first=False)
        self.assertTrue(asked[0][0].startswith("Resuming the meal with the fork in the gripper."), asked[0][0])
        self.assertNotIn("Feed a bite", asked[0][0])


class MealReachOnce(unittest.TestCase):
    """eat.json note 29: the leg's align check is not repeated after the meal's menu found the food in reach."""

    def engine(self):
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen, e._meal, e._in_meal = None, None, True, True
        return e

    def test_align_check_not_repeated_after_the_menus_green(self):
        from rammp_feeding import align
        e = self.engine()
        e._meal_reach_ok = True
        with mock.patch.object(align, "get_reach_map", side_effect=AssertionError("checked again")):
            e._align_before_pick(None, None, None, None, None)
        e._meal_reach_ok = False
        called = []
        with mock.patch.object(align, "get_reach_map", lambda arm: called.append(1)):
            e._align_before_pick(None, None, None, None, None)
        self.assertEqual(called, [1])


class MealLegToMenu(unittest.TestCase):
    """meal_mode (meal.leg_fail_to_menu, on): an eat leg whose state fails with the gripper empty -- the bowl out of
    reach after the fork was put back first (Snorlax 2026-12-10 16:29: 60 s on "Find bowl: failed" with the fork in its
    holder), the bowl not found, the pick failed -- raises straight back to the meal's menu, no recovery panel; with
    the fork held, or outside meal_mode, or the key off, the panel as before."""

    def run_meal(self, in_meal=True, held=False, fail_at="find_bowl", key=True):
        from rammp_feeding import fork, sensing
        from unit_motion import setting
        e = engine.Feeding.__new__(engine.Feeding)
        e._fork_id, e._held_seen, e._meal, e._in_meal = None, None, False, in_meal
        asked = []
        ui = types.SimpleNamespace(connected=True, ask=lambda text, buttons, **k: asked.append(text) or None,
                                   moving=lambda *a: None)
        err = _Error("bowl_out_of_reach" if fail_at == "find_bowl" else "pickup_failed", "the move refused",
                     recoverable=True)

        def pick(*a, **k):
            if fail_at == "pick_fork":
                raise err
            return {"holding": True, "home": False}

        def find_bowl(*a, **k):
            raise err
        with setting({"meal.leg_fail_to_menu": key}), \
                mock.patch.object(fork, "holding", return_value=False), \
                mock.patch.object(sensing, "warm_face", lambda: None), \
                mock.patch.object(engine.Feeding, "_align_before_pick", lambda *a, **k: None), \
                mock.patch.object(engine.Feeding, "_fork", side_effect=pick), \
                mock.patch.object(engine.Feeding, "_sync_fork", lambda *a, **k: None), \
                mock.patch.object(engine.Feeding, "_chair_total", lambda *a: None), \
                mock.patch.object(engine.Feeding, "_find_bowl", side_effect=find_bowl), \
                mock.patch.object(engine.Feeding, "_fork_held", staticmethod(lambda: held)):
            with self.assertRaises(_Error) as got:
                e._start_meal(None, types.SimpleNamespace(hold=lambda h: None), None, lambda *a: None, ui)
        return got.exception, asked

    def test_out_of_reach_after_the_put_back_goes_straight_to_the_menu(self):
        with self.assertLogs("rammp", "INFO") as logs:
            exc, asked = self.run_meal()
        self.assertEqual(exc.code, "bowl_out_of_reach")
        self.assertEqual(asked, [])                                    # (no 60 s panel)
        self.assertTrue(any("back to the meal's menu" in m for m in logs.output))

    def test_a_failed_pick_in_a_meal_goes_straight_to_the_menu(self):
        exc, asked = self.run_meal(fail_at="pick_fork")
        self.assertEqual(asked, [])

    def test_the_fork_held_still_asks(self):
        _, asked = self.run_meal(held=True)
        self.assertEqual(len(asked), 1)
        self.assertIn("Couldn't find or reach the bowl", asked[0])

    def test_start_meal_unchanged(self):
        _, asked = self.run_meal(in_meal=False)
        self.assertEqual(len(asked), 1)
        _, asked = self.run_meal(in_meal=False, fail_at="pick_fork")
        self.assertEqual(len(asked), 1)

    def test_the_key_off_asks(self):
        _, asked = self.run_meal(key=False)
        self.assertEqual(len(asked), 1)


if __name__ == "__main__":
    unittest.main()
