"""meal_mode's look on Snorlax's arm model, poses and wrist mount (RAMMP_TEST_SITE=snorlax), tests/fake_robot.py's wrist
camera rendering the food's container from fork_look (rammp_feeding/meal_look.py look() and joints(), Meal.look()):
  - meal_look not captured: the look is from fork_look, said in the log; captured: from it
  - the container is found where it stands, from the depth on its rim, as the food; a drink SAM3 finds with no depth
    on it (the fake renders none) is placed by its foot on the table; the look's record (the picture, the depth, the
    event meal_look)
  - Meal.look() takes the empty gripper there as the fork's own look does (the fingers closed, fork.AtStand) and keeps
    the items; the world written from them aims feeding's own bowl-from-selection at the container
(RAMMP_TEST_SITE=snorlax python3 tests/unit_meal_look.py)"""

from __future__ import annotations

import json
import os
import sys
import types
import unittest
from unittest import mock

assert os.environ.get("RAMMP_TEST_SITE") == "snorlax", "RAMMP_TEST_SITE=snorlax python3 tests/unit_meal_look.py"
import fixture  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402


class _Error(Exception):
    def __init__(self, code="", message="", recoverable=False):
        super().__init__(message)
        self.error_code, self.recoverable = code, recoverable


for name, attrs in (("capability_engine", dict(Action=lambda *a, **k: types.SimpleNamespace(action_id=a[0]),
                                                 Cancelled=type("Cancelled", (BaseException,), {}),
                                                 CapabilityEngine=object, EngineError=_Error, run=None)),
                    ("capability_ui", dict(RunUI=None, cancel_own_run=None)),
                    ("rammp_orchestrator_interfaces", {}),
                    ("rammp_orchestrator_interfaces.msg", dict(ActionAvailability=None))):
    sys.modules.setdefault(name, types.ModuleType(name)).__dict__.update(attrs)

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import meal, meal_look, record, scene, scene_camera, selection  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402
from rammp_feeding.config import cfg, state_dir  # noqa: E402
from rammp_feeding.ros import Detection  # noqa: E402
from unit_motion import setting  # noqa: E402

TABLE = 0.145
BOWL = (0.70, -0.20)
CAN = (0.80, -0.05)                          # (clear of the fork stand in the image)
DAY = {"workspace.bowl_centre_m": [0.60, -0.20], "bowl.rim_radius_m": 0.053, "bowl.height_m": 0.056}


def at_fork_look():
    robot = FakeRobot(Scene(table_z=TABLE, bowl_xy=BOWL, bowl_radius=0.053, rim_height=0.056, piece_xy=BOWL),
                      scene.captured("fork_look"))
    return robot, Arm(robot)


def with_a_can(robot):
    """SAM3 finding a soda can too (its silhouette: the discs of its height, projected), the depth not seeing it."""
    plain = robot.detect

    def detect(role, prompts, threshold):
        out = plain(role, prompts, threshold)
        if "soda can" in prompts:
            m = np.zeros_like(robot._disc(CAN, 0.033, TABLE))
            for z in np.linspace(TABLE, TABLE + 0.12, 13):
                m |= robot._disc(CAN, 0.033, z)
            if m.any():
                v, u = np.nonzero(m)
                out.append(Detection("soda can", 0.7, [float(u.min()), float(v.min()), float(u.max()), float(v.max())], m))
        return out
    robot.detect = detect
    return robot


class Look(unittest.TestCase):
    def setUp(self):
        self._day = setting(DAY)
        self._day.__enter__()
        self.addCleanup(self._day.__exit__, None, None, None)
        self.addCleanup(lambda: (state_dir() / "meal_look.json").unlink(missing_ok=True))

    def test_not_captured_it_is_fork_look_and_captured_it_is_its_own(self):
        q, name = meal_look.joints()
        self.assertEqual((name, q), ("fork_look", scene.captured("fork_look")))
        (state_dir() / "meal_look.json").write_text(json.dumps(dict(joints_deg=[1, 2, 3, 4, 5, 6, 7])))
        self.assertEqual(meal_look.joints(), ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "meal_look"))

    def test_the_container_from_its_rims_depth_and_a_can_with_no_depth_by_its_foot(self):
        robot, arm = at_fork_look()
        with_a_can(robot)
        events = []
        with mock.patch.object(record, "event", lambda kind, **d: events.append((kind, d))), \
                self.assertLogs("rammp", "INFO") as logs:
            got = meal_look.look(robot, arm, None, food_xy=[0.60, -0.20])
        by_role = {i.role: i for i in got["items"]}
        self.assertEqual(set(by_role), {"food", "drink"}, got["dropped"])
        food, drink = by_role["food"], by_role["drink"]
        self.assertEqual(food.how, "depth")
        self.assertLess(np.linalg.norm(np.subtract(food.xyz[:2], BOWL)), 0.006, food.xyz)
        self.assertAlmostEqual(food.height_m, 0.056, delta=0.006)
        self.assertAlmostEqual(food.radius_m, 0.053, delta=0.008)
        self.assertEqual(drink.how, "foot")
        self.assertLess(np.linalg.norm(np.subtract(drink.xyz[:2], CAN)), 0.015, drink.xyz)
        self.assertAlmostEqual(got["table_z"], TABLE)
        self.assertTrue(any("placed by its foot" in m for m in logs.output))
        kind, data = next(e for e in events if e[0] == "meal_look")
        self.assertEqual([i["role"] for i in data["items"]], ["food", "drink"])

    def test_meal_look_goes_there_as_the_forks_own_look_does_and_the_bowl_is_aimed_from_it(self):
        robot, arm = at_fork_look()
        with_a_can(robot)
        grips = []
        engine = types.SimpleNamespace(
            _meal_world=None, _live_tracked_xy=lambda *a, **k: None,
            _world_now=lambda ctx, timeout_s=1.0: None,
            _gripper=lambda: types.SimpleNamespace(move=lambda p, s, f: grips.append(p), position=lambda: 1.0))
        steps = []
        m = meal.Meal(engine, types.SimpleNamespace(), lambda *a: steps.append(a[0]), None, lambda: (robot, arm),
                      None, None)
        went = []
        with mock.patch.object(arm, "travel", lambda q, label, **kw: went.append((list(q), label))):
            m.look()
        self.assertEqual(went, [(scene.captured("fork_look"), "to fork_look")])
        self.assertEqual(arm.held_name, "the gripper")       # (fork.AtStand: the empty gripper over the table)
        self.assertEqual(steps, ["meal_look"])
        self.assertEqual(len(grips), 1)                      # the fingers closed once, as fork.look_step closes them
        self.assertEqual({i.role for i in m.items}, {"food", "drink"})
        w = m._world(float(cfg.get("perception.bowl_from_selection.front_bias_frac", 0.5)))
        selection.keep("meal_food_1", w)
        self.addCleanup(selection.forget)
        robot.transform = lambda target, source, wait_s=3.0: np.eye(4)
        fit = scene_camera.from_selection(robot)
        self.assertNotIn("none", fit, fit)
        self.assertLess(np.linalg.norm(np.subtract(fit["bowl_xy"], BOWL)), 0.006)


if __name__ == "__main__":
    unittest.main()
