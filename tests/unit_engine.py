"""The engine's action results, offline: Feeding.execute logs one line (and the event action_result) as each action's
result goes back to the engine library, on success and on failure, with how long it took -- nothing else changed; and
the fingers the pre-check's arm_links reads, through the engine's feed, by the engine's own reader. The
engine library, its UI and the orchestrator's messages are stubbed (the image has them: tests/test_ros.sh).
(python3 tests/unit_engine.py)"""

from __future__ import annotations

import ast
import sys
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)


class _Error(Exception):
    def __init__(self, code="", message="", recoverable=False):
        super().__init__(message)
        self.code = code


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
    const = next(n for n in tree.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "FORK_PERCEPTION_CLASS")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Feeding")
    cls.bases = []
    methods = {"availability", "_write_fork_holding"}
    keep_assigns = {"actions", "display_name", "required_resources"}
    cls.body = [n for n in cls.body
                if (isinstance(n, ast.FunctionDef) and n.name in methods)
                or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in keep_assigns)]
    scope = {"Action": _Action, "ActionAvailability": _ActionAvailability, "uuid": uuid}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[const, cls], type_ignores=[])), str(ENGINE_PY), "exec"),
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
        self.assertEqual({a.action_id for a in got}, {"start_meal", "finish_feeding"})
        self.assertTrue(all(a.available for a in got))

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

class _Reached(Exception):
    """OVER done: the bite stopped there (measure: the wrist camera's reading, not this test's)."""


class FingersInFeed(unittest.TestCase):
    """acquisition.precheck.arm_links' finger check (planner.arm_spheres_fingers) through the engine's own feed: the
    fingers read by the engine's reader (its self.arm's /gripper_state, as held_check reads them), not the Robot's
    (under the engine it serves none). OVER checked with arm_links: 0.60 clear, 0.20 refused naming the position."""

    def feed(self, position):
        import numpy as np
        from fake_robot import FakeRobot, Scene
        from rammp_feeding import acquire as acq, scene
        from rammp_feeding.arm import Arm
        from unit_motion import setting
        from unit_test import site
        sc = Scene()
        site(sc)
        robot = FakeRobot(sc, scene.captured("home"))
        robot.fingers = None                              # (the ROS Robot under the engine: no position of its own)
        arm = Arm(robot)
        robot.raw = np.radians(scene.overlook_joints(arm))
        e = engine.Feeding.__new__(engine.Feeding)
        e._meal, e._holding = True, False
        reads = []

        def state():
            reads.append(position)
            return types.SimpleNamespace(position=position, present=True)
        e.arm = types.SimpleNamespace(gripper_state=state)
        T = arm.tool()[0]

        def target(robot_, arm_):
            record.bite()
            return 0, dict(tool_goal=[float(T[0]) + 0.03, float(T[1]), float(T[2])])
        with setting({"acquisition.precheck.arm_links": True}), \
                mock.patch("rammp_feeding.cli.perceive_target", target), \
                mock.patch.object(acq, "measure", side_effect=_Reached), \
                mock.patch("rammp_feeding.deliver.deliver", return_value=0):
            try:
                e._feed(robot, arm, lambda *a: None)
            except _Reached:
                pass
        self.assertTrue(reads, "the engine's reader never read")
        return robot

    def test_held_at_060_checked_and_clear(self):
        with self.assertLogs("rammp", "INFO") as logs:
            robot = self.feed(0.60)
        self.assertGreater(len(robot.moves), 0)                         # (OVER ran)
        self.assertFalse(any("no position served" in m for m in logs.output))

    def test_at_020_refused_with_the_position(self):
        from rammp_feeding.arm import MoveError
        with self.assertRaisesRegex(MoveError, r"OVER REFUSED: the fingers at 0.20, outside 0.50..1.00"):
            self.feed(0.20)


if __name__ == "__main__":
    unittest.main()
