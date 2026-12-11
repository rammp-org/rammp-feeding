"""Unit tests for reset_meal action and simplified meal_mode-first availability."""
from __future__ import annotations

import json
import sys
import types
import unittest
from unittest import mock

import fixture  # noqa: F401


class _Error(Exception):
    def __init__(self, code="", message="", recoverable=False):
        super().__init__(message)
        self.code = self.error_code = code
        self.recoverable = recoverable


for _name, _attrs in (
    ("capability_engine", dict(Action=lambda *a, **k: types.SimpleNamespace(action_id=a[0], label=a[1] if len(a) > 1 else a[0]),
                               Cancelled=type("Cancelled", (Exception,), {}),
                               CapabilityEngine=object, EngineError=_Error, run=None)),
    ("capability_ui", dict(RunUI=lambda *a, **k: types.SimpleNamespace(done=lambda *x, **y: None),
                           cancel_own_run=None)),
    ("rammp_orchestrator_interfaces", {}),
    ("rammp_orchestrator_interfaces.msg", dict(
        ActionAvailability=lambda action_id, available, reason="": types.SimpleNamespace(
            action_id=action_id, available=available, reason=reason))),
):
    sys.modules.setdefault(_name, types.ModuleType(_name)).__dict__.update(_attrs)

from rammp_feeding import config, engine, fork  # noqa: E402


class TestResetMealAndCleanAvailability(unittest.TestCase):
    def setUp(self):
        self.e = engine.Feeding.__new__(engine.Feeding)
        self.e.mock = False
        self.e._meal = True
        self.e._holding = True
        self.e._fork_id = "fork_1"
        self.e._chair_at_pick = 1.0
        self.sdir = config.state_dir()
        for f in ("drink_state.json", "last_mouth.json", "utensil_state.json"):
            p = self.sdir / f
            if p.exists():
                p.unlink()

    def tearDown(self):
        for f in ("drink_state.json", "last_mouth.json", "utensil_state.json"):
            p = self.sdir / f
            if p.exists():
                p.unlink()

    def test_reset_meal_clears_drink_mouth_fork_and_preserves_stand(self):
        (self.sdir / "drink_state.json").write_text(json.dumps({"holding": True, "vessel": "can"}))
        (self.sdir / "last_mouth.json").write_text(json.dumps({"mouth": [-0.3, -0.2, 0.8], "t": 1.0}))
        stand = {"centre": [0.48, -0.03, 0.28], "long_axis": [0.0, 1.0, 0.0]}
        fork.save_state({"holding": True, "in_holder": True, "stand": stand})

        writes = []
        ctx = types.SimpleNamespace(
            write_world_state=lambda **kw: writes.append(kw),
            progress=lambda *a, **k: None,
        )
        out = self.e._execute("reset_meal", {}, ctx)
        self.assertTrue(out["reset"])
        self.assertFalse((self.sdir / "drink_state.json").exists())
        self.assertFalse((self.sdir / "last_mouth.json").exists())
        st = fork.state()
        self.assertFalse(st["holding"])
        self.assertFalse(st["in_holder"])
        self.assertEqual(st["stand"], stand)
        self.assertEqual(writes, [{"gripper": {"holding": None}}])
        self.assertFalse(self.e._meal)
        self.assertIsNone(self.e._holding)
        self.assertIsNone(self.e._fork_id)

    def test_availability_puts_meal_mode_and_reset_meal_first_and_hides_unused_actions(self):
        with mock.patch.object(fork, "used", return_value=True):
            # Empty gripper on food container -> only meal_mode & reset_meal available
            ws_food = {
                "gripper": {"holding": None},
                "objects": {"bowl_1": {"perception_class": "food container"}},
            }
            got = self.e.availability("bowl_1", ws_food)
            avail = [(a.action_id, a.available) for a in got]
            self.assertEqual(avail, [
                ("meal_mode", True),
                ("reset_meal", True),
                ("finish_feeding", False),
                ("start_meal", False),
            ])

            # Fork held -> finish_feeding also available
            fork.save_state({"holding": True})
            got_held = self.e.availability("bowl_1", ws_food)
            self.assertEqual([(a.action_id, a.available) for a in got_held], [
                ("meal_mode", True),
                ("reset_meal", True),
                ("finish_feeding", True),
                ("start_meal", False),
            ])

            # Drink cup -> meal_mode & reset_meal
            ws_drink = {
                "gripper": {"holding": None},
                "objects": {"cup_1": {"perception_class": "drink cup"}},
            }
            got_drink = self.e.availability("cup_1", ws_drink)
            self.assertEqual([(a.action_id, a.available) for a in got_drink], [
                ("meal_mode", True),
                ("reset_meal", True),
            ])


if __name__ == "__main__":
    unittest.main()
