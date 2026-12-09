"""Unit tests (using rammp's FakeRobot + Arm + fixture harness) for:
1. 3-obstacle RAMMP-CuRobo world (food container bowl_*, fork_stand, AND drink_cup) in rammp_feeding.scene
2. No-scoop vertical stab -> straight vertical retract -> direct cuRobo deliver mode (acquisition.scoop.use: false)
3. Sim-mined TeacherSeedBank loader (rammp_feeding.seeds) with world->arm_mount conversion & k-NN ranking.
"""
from __future__ import annotations

import json
import types
import unittest

from fixture import WORK  # noqa: F401,E402  (must precede rammp_feeding imports)
import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import acquire, fork, scene, scene_camera, seeds, selection  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402
from rammp_feeding.config import cfg, state_dir  # noqa: E402
from unit_motion import setting  # noqa: E402
from unit_test import site  # noqa: E402


class TestThreeObstacleWorldAndNoScoop(unittest.TestCase):
    def setUp(self):
        self.sc = Scene()
        site(self.sc)
        self.robot = FakeRobot(self.sc, scene.captured("home"))
        self.arm = Arm(self.robot)
        # Clean optional state files between tests
        for name in ("drink_state.json", "last_cup.json", "teacher_seeds.json"):
            p = state_dir() / name
            if p.exists():
                p.unlink()
        seeds._CACHE.clear()

    def tearDown(self):
        for name in ("drink_state.json", "last_cup.json", "teacher_seeds.json"):
            p = state_dir() / name
            if p.exists():
                p.unlink()
        seeds._CACHE.clear()

    def test_cup_box_from_scene_state_and_world_contains_three_obstacles(self):
        st_path = state_dir() / "scene_state.json"
        st = json.loads(st_path.read_text())
        st["cup_xy"] = [0.585, 0.010]
        st_path.write_text(json.dumps(st))

        w = scene.world(stand=False, raise_table=True, cup=True)
        names = {o["name"] for o in w["obstacles"]}
        self.assertIn("bowl_floor", names)
        self.assertIn("bowl_wall_0", names)
        self.assertIn("drink_cup", names)
        cup = next(o for o in w["obstacles"] if o["name"] == "drink_cup")
        self.assertAlmostEqual(cup["position"][0], 0.585, places=4)
        self.assertAlmostEqual(cup["position"][1], 0.010, places=4)
        self.assertGreater(cup["dims"][2], 0.22)

    def test_cup_box_skips_when_held_in_drink_state(self):
        st_path = state_dir() / "scene_state.json"
        st = json.loads(st_path.read_text())
        st.pop("cup_xy", None)
        st_path.write_text(json.dumps(st))

        (state_dir() / "drink_state.json").write_text(json.dumps({
            "holding": True,
            "cup_xy": [0.585, 0.010],
        }))
        self.assertIsNone(scene.cup_box())

        # Once resting on table (holding=False), drink_cup appears as 3rd table obstacle!
        (state_dir() / "drink_state.json").write_text(json.dumps({
            "holding": False,
            "cup_xy": [0.585, 0.010],
        }))
        box = scene.cup_box()
        self.assertIsNotNone(box)
        self.assertEqual(box["name"], "drink_cup")

        # Even after drink_state.json is cleared on put_down, last_cup.json keeps drink_cup in cuRobo's world!
        (state_dir() / "drink_state.json").unlink()
        (state_dir() / "last_cup.json").write_text(json.dumps({
            "holding": False,
            "cup_xy": [0.590, 0.220],
        }))
        box2 = scene.cup_box()
        self.assertIsNotNone(box2)
        self.assertAlmostEqual(box2["position"][0], 0.590, places=4)
        self.assertAlmostEqual(box2["position"][1], 0.220, places=4)

    def test_cup_exemption_and_start_in_world(self):
        _, skip = scene.exempt(("bowl", "cup"))
        self.assertIn("drink_cup", skip)
        self.assertTrue(
            acquire.start_in_world(RuntimeError("INVALID_START_STATE_WORLD_COLLISION: feeding_drink_cup (4 mm)"))
        )

    def test_no_scoop_vertical_retract_and_deliver_joints_real_arm(self):
        with setting({"acquisition.scoop.use": False}):
            self.assertFalse(acquire.scoop_on())
            # deliver_joints returns captured deliver joints directly
            q_raw = scene.captured("deliver")
            self.assertAlmostEqual(scene.deliver_joints()[6], q_raw[6], places=3)

            # Use real Kinova kinematics from FakeRobot/Arm over the test bowl!
            ws = scene.workspace()
            q_over = scene.overlook_joints(self.arm)
            T0, R0 = self.arm.tool(q_over)
            # Simulate tines plunged near bowl floor
            floor_z = ws["table_z"] + float(cfg.bowl.floor_above_table_m) + 0.008
            dz_down = float((T0 + R0 @ self.arm.tip_tool)[2]) - floor_z
            plunge_path, why = self.arm.homotopy(
                q_over, lambda s: (T0 - np.array([0.0, 0.0, dz_down * s]), R0), 12
            )
            self.assertIsNotNone(plunge_path, why)
            q_plunge = plunge_path[-1]
            T_plunge, R_plunge = self.arm.tool(q_plunge)

            food = acquire.Food(height=0.022, floor_m=0.008)
            brk, plan = acquire.after_plunge(self.arm, q_plunge, T_plunge, R_plunge, food, with_break=False)
            self.assertIsNone(brk)
            self.assertTrue(plan.get("vertical_only"))
            self.assertGreater(len(plan["path"]), 3)
            # Verify food pivot retracted strictly vertically (zero horizontal scoop sweep!)
            xy_drift = np.max(np.linalg.norm(plan["plan"][:, :2] - plan["piv0"][:2], axis=1))
            self.assertLess(xy_drift, 1e-6)
            # End orientation stays vertical (no 90 deg pitch turn!)
            _, R_end = self.arm.tool(plan["path"][-1])
            self.assertGreater(float(np.dot(R_end[:, 2], R_plunge[:, 2])), 0.999)
            # Full after_parts + precheck works seamlessly!
            parts = acquire.after_parts(self.arm, brk, plan)
            self.assertEqual([n for n, _ in parts], ["scoop", "lift"])

    def test_teacher_seed_bank_world_to_arm_mount_lookup(self):
        bank_path = state_dir() / "teacher_seeds.json"
        bank = {
            "schema_version": 1,
            "frame": "world_m_and_joints_deg",
            "arm_mount_world_m": [0.0, 0.215, 0.590],
            "feeding_bowl_seeds": [
                {"xy": [0.505, -0.215], "yaw_deg": 90.0, "margin_deg": 24.0,
                 "seeds": {"bowl_over": [10.0, -20.0, 170.0, -80.0, 0.0, -75.0, 90.0]}},
                {"xy": [0.565, -0.155], "yaw_deg": 90.0, "margin_deg": 19.0,
                 "seeds": {"bowl_over": [18.0, -25.0, 165.0, -85.0, 5.0, -70.0, 88.0]}},
            ],
        }
        bank_path.write_text(json.dumps(bank))
        with setting({"planner.teacher_seeds_file": str(bank_path)}):
            # Query in arm_mount frame: world [0.505, -0.215] - [0.0, 0.215] = [0.505, -0.430]
            got = seeds.nearest_seeds("feeding_bowl_seeds", "bowl_over", [0.508, -0.428], yaw_deg=90.0, k=2)
            self.assertEqual(len(got), 2)
            self.assertEqual(got[0], [10.0, -20.0, 170.0, -80.0, 0.0, -75.0, 90.0])

        # Verify fork._seeds(arm, hole=...) prepends sim-mined fjork_holder_seeds right after arm.q()!
        bank["fjork_holder_seeds"] = [
            {"xy": [0.585, 0.205], "yaw_deg": 90.0, "margin_deg": 28.0,
             "seeds": {"fjork_hover": [5.0, -15.0, 180.0, -85.0, 0.0, -75.0, 95.0]}},
        ]
        bank_path.write_text(json.dumps(bank))
        seeds._CACHE.clear()
        with setting({"planner.teacher_seeds_file": str(bank_path)}):
            hole = fork.Hole(np.array([0.585, -0.010, 0.22]), np.array([0.0, 1.0, 0.0]), (0.024, 0.058))
            sd_list = fork._seeds(self.arm, hole=hole)
            self.assertEqual(sd_list[3], [5.0, -15.0, 180.0, -85.0, 0.0, -75.0, 95.0])

    def test_cup_from_selection_populates_scene_state_and_curobo_world(self):
        class _DummyTF:
            def transform(self, base_frame, frame_id):
                return np.eye(4)

        now = 1796777000.0
        selection.keep("food_container_1", {
            "objects": {
                "food_container_1": {
                    "perception_class": "food container",
                    "pose_frame_id": "arm_mount",
                    "last_pose": {"x": 0.50, "y": -0.21, "z": 0.20},
                    "last_size": {"x": 0.14, "y": 0.14, "z": 0.06},
                    "last_seen": now,
                },
                "drink_cup_99": {
                    "perception_class": "drink cup",
                    "pose_frame_id": "arm_mount",
                    "last_pose": {"x": 0.58, "y": 0.22, "z": 0.26},
                    "last_size": {"x": 0.09, "y": 0.09, "z": 0.19},
                    "last_seen": now,
                },
            }
        })
        # Override snapshot timestamp to match now so age_s == 0
        with selection._LOCK:
            selection._KEPT["t"] = now
        try:
            got = scene_camera.cup_from_selection(_DummyTF(), bowl_xy=[0.50, -0.21])
            self.assertIsNotNone(got)
            self.assertEqual(got["instance_id"], "drink_cup_99")
            # Persisted by site_bowl -> scene.world() automatically includes drink_cup!
            with setting({"bowl.height_m": 0.056, "bowl.rim_radius_m": 0.055}):
                scene_camera.site_bowl(None, tracked_cup=got)
            w = scene.world(stand=False, raise_table=True, cup=True)
            names = {o["name"] for o in w["obstacles"]}
            self.assertIn("drink_cup", names)
        finally:
            selection.forget()

    def test_overlook_joints_uses_teacher_seeds_and_goal_limit_falls_back_to_pose(self):
        from unittest import mock
        # 1. Verify GOAL_IN_LIMIT_MARGIN on arm.travel falls back to plan_pose seamlessly
        asked = []
        real_pose = self.robot.plan_pose

        def fail_joints(*a, **k):
            asked.append("joints")
            raise RuntimeError("cuRobo found no collision-free path: GOAL_IN_LIMIT_MARGIN")

        def ok_pose(*a, **k):
            asked.append("pose")
            return real_pose(*a, **k)

        goal = scene.overlook_joints(self.arm)
        with mock.patch.object(self.robot, "plan_joints", fail_joints), \
                mock.patch.object(self.robot, "plan_pose", ok_pose):
            self.arm.travel(goal, "to food_detect_start")
        self.assertEqual(asked, ["joints", "pose"])

        # 2. Verify min_from_holder_m (0.08 m) is enforced unconditionally even when tapped=True,
        #    and refine() excludes SAM3 candidates sitting on the fork holder
        fit = dict(bowl_xy=[0.50, -0.20], rim_radius_m=0.055, table_z=self.sc.table_z,
                   bowl_top_z=self.sc.table_z + self.sc.rim_height)
        with setting({"workspace.table_height_m": self.sc.table_z, "bowl.height_m": self.sc.rim_height}):
            self.assertIsNotNone(scene_camera.not_the_bowl(fit, holder_xy=[0.554, -0.20], tapped=True))
            self.assertIsNotNone(scene_camera.not_the_bowl(fit, holder_xy=[0.564, -0.20], tapped=True))
            self.assertIsNone(scene_camera.not_the_bowl(fit, holder_xy=[0.590, -0.20], tapped=True))

        # Test refine() rejects a fork-holder candidate (12 mm from holder) and picks the real bowl
        st_path = state_dir() / "scene_state.json"
        st_path.write_text(json.dumps({
            "bowl_xy": [0.474, -0.074], "table_z": self.sc.table_z,
            "bowl_top_z": self.sc.table_z + self.sc.rim_height, "rim_radius_m": 0.055,
            "source": "selection",
        }))
        fake_det = types.SimpleNamespace(mask=np.ones((40, 40), bool), box=[0, 0, 40, 40], label="bowl", score=0.9)
        holder_fit = dict(bowl_xy=[0.514, -0.065], rim_radius_m=0.044, table_z=self.sc.table_z,
                          bowl_top_z=self.sc.table_z + self.sc.rim_height, box=[0, 0, 40, 40])
        real_fit = dict(bowl_xy=[0.496, -0.236], rim_radius_m=0.055, table_z=self.sc.table_z,
                        bowl_top_z=self.sc.table_z + self.sc.rim_height, box=[0, 0, 40, 40])
        with mock.patch.object(scene_camera, "_holder_xy", return_value=[0.527, -0.062]), \
                mock.patch.object(self.robot, "detect", return_value=[fake_det, fake_det]), \
                mock.patch.object(scene_camera, "bowl_at", side_effect=[holder_fit, real_fit]):
            refined = scene_camera.refine(self.robot, self.arm)
        self.assertEqual(refined["bowl_xy"], [0.496, -0.236])

        # 3. Verify fjork_holder_seeds treats holder yaw mod 180 deg
        bank_path = state_dir() / "teacher_seeds.json"
        bank = {
            "schema_version": 1,
            "frame": "arm_mount_m_and_joints_deg",
            "fjork_holder_seeds": [
                {"xy": [0.58, 0.0], "yaw_deg": 90.0, "margin_deg": 25.0,
                 "seeds": {"fjork_hover": [1.0, -20.0, 170.0, -80.0, 0.0, -70.0, 90.0]}},
                {"xy": [0.58, 0.0], "yaw_deg": 0.0, "margin_deg": 25.0,
                 "seeds": {"fjork_hover": [2.0, -20.0, 170.0, -80.0, 0.0, -70.0, 0.0]}},
            ],
        }
        bank_path.write_text(json.dumps(bank))
        seeds._CACHE.clear()
        with setting({"planner.teacher_seeds_file": str(bank_path)}):
            # -90 deg is 180 deg equivalent to +90 deg!
            got = seeds.nearest_seeds("fjork_holder_seeds", "fjork_hover", [0.58, 0.0], yaw_deg=-90.0, k=1)
            self.assertEqual(got[0], [1.0, -20.0, 170.0, -80.0, 0.0, -70.0, 90.0])


if __name__ == "__main__":
    unittest.main()
