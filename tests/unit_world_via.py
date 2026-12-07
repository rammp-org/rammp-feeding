"""planner.world_via, offline: our boxes into the planner by the world file (file, the default) or over its UpdateScene
(update_scene, rammp-deployments #271). The cases: the default writes the very file it wrote before the key existed and
never touches UpdateScene; for the same scene (the meal's world: the table, the bowl, the person's head and torso, the
fork's stand, the pedestal; and the stand routine's) every box reaches the planner's world the same way by either
path (names, positions, rotations, dims and the padding the planner gives each, through RAMMP-CuRobo 2.1's own
conversions, copied below); a planned move pushes the whole list each time and the command's end resets it; the
person's boxes and the stand dropped by the next push when the world drops them; a refused push still reset at the end;
a bad box sent to be refused, not dropped; an unknown world_via refused.
(python3 tests/unit_world_via.py)"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from fixture import WORK  # noqa: F401,E402  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import fork, scene  # noqa: E402
from rammp_feeding.arm import Arm  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402
from rammp_feeding.ros import RobotError  # noqa: E402
from unit_motion import setting  # noqa: E402
from unit_test import site  # noqa: E402

UPDATE = {"planner.world_via": "update_scene"}
NO_PAD = frozenset({"pedestal"})        # RAMMP-CuRobo 2.1 config.py PLANNER_DEFAULTS planner.no_pad_names
PAD = 0.02                              # its world_padding (Snorlax's planner.yaml: the default)


# RAMMP-CuRobo v2.1.0 core/rammp_curobo/geometry.py, as the planner has them
def euler_deg_to_quat_xyzw(rpy_deg):
    r, p, y = (math.radians(float(a)) for a in rpy_deg)
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def quat_xyzw_to_euler_deg(q):
    n = math.sqrt(sum(float(v) ** 2 for v in q))
    assert math.isfinite(n) and abs(n - 1.0) <= 1e-3, q
    x, y, z, w = (float(v) / n for v in q)
    sp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    if abs(sp) > 1 - 1e-9:
        return [math.degrees(2 * math.atan2(x, w)), math.copysign(90.0, sp), 0.0]
    return [math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))), math.degrees(math.asin(sp)),
            math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))]


def cuboid(o):
    """RAMMP-CuRobo v2.1.0 world.py world_cuboids, one box: (dims padded unless its name is exempt, [x y z qw qx qy qz])."""
    x, y, z, w = euler_deg_to_quat_xyzw(o.get("rpy_deg", [0.0, 0.0, 0.0]))
    p = 0.0 if o["name"] in NO_PAD else 2.0 * PAD
    return [d + p for d in o["dims"]], [*o["position"], w, x, y, z]


def from_file(world: dict) -> dict:
    """The planner's boxes from our world file (its loader: rpy_deg as written)."""
    return {o["name"]: cuboid(o) for o in world["obstacles"]}


def from_update_scene(boxes: list[dict]) -> dict:
    """The planner's boxes from our UpdateScene request: Robot.set_obstacles turns rpy into a quaternion
    (scene.rpy_quat), the node back into rpy (conversions.obstacles_from_msg), the planner pads it as any box."""
    out = {}
    for b in boxes:
        rpy = quat_xyzw_to_euler_deg(scene.rpy_quat(b.get("rpy_deg", [0.0, 0.0, 0.0])))
        out[b["name"]] = cuboid(dict(name=b["name"], position=list(b["position"]), dims=list(b["dims"]), rpy_deg=rpy))
    return out


def rotation(pose):
    w, x, y, z = pose[3:]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Rec:
    """A robot that records what reaches the planner: set_world's file (as the planner reads it), set_obstacles' boxes."""

    def __init__(self, refuse=None):
        self.files, self.texts, self.paths, self.sent, self.refuse = [], [], [], [], refuse

    def set_world(self, path):
        self.paths.append(path)
        p = Path(str(cfg.planner.world_file)).expanduser()
        self.texts.append(p.read_text())
        self.files.append(yaml.safe_load(self.texts[-1]))

    def set_obstacles(self, boxes):
        if self.refuse:
            raise RobotError("the planner refused the obstacles: %s" % self.refuse)
        self.sent.append([dict(b) for b in boxes])

    def reset_world(self):
        self.sent.append("reset")


class WorldVia(unittest.TestCase):
    def setUp(self):
        self.sc = Scene()
        site(self.sc)
        self.robot = FakeRobot(self.sc, scene.captured("home"))
        self.arm = Arm(self.robot)
        a = math.radians(37.0)                          # the stand turned: its box's rotation carried both ways
        at = np.array([0.42, 0.24, float(cfg.workspace.table_height_m) + 0.07])
        self.stand = fork.Hole(at, np.array([math.cos(a), math.sin(a), 0.0]), (0.024, 0.058)).to_json()
        self.kept = fork.state()

    def tearDown(self):
        fork.save_state(self.kept)
        scene.measured_mouth(None)

    def meal(self):
        """The meal's world at the mouth: the table, the bowl, the person (turned 20 deg), the stand, the pedestal."""
        fork.save_state(dict(holding=True, stand=self.stand))
        scene.measured_mouth(np.array([0.30, 0.55, 0.62]), np.array([math.sin(math.radians(20)), -1.0, 0.0]))
        return scene.world()

    def test_the_default_is_the_file_as_before(self):
        self.assertEqual(scene.world_via(), "file")
        with setting({"utensil.pick.use": True}):
            w = self.meal()
            rec = Rec()
            scene.write_world(rec, w)
        layers = [str(v) for v in (cfg.planner.get("base_layers", None) or [])]
        want = yaml.safe_dump(dict(w, layers=layers) if layers else w)   # (write_world before planner.world_via)
        self.assertEqual(rec.texts, [want])
        self.assertEqual(rec.paths, [str(cfg.planner.world_file_in_planner or Path(str(cfg.planner.world_file)))])
        self.assertEqual(rec.sent, [])                  # (no UpdateScene, no client made)

    def test_the_meal_reaches_the_planner_the_same_either_way(self):
        with setting({"utensil.pick.use": True}):
            w = self.meal()
            names = [o["name"] for o in w["obstacles"]]
            for k in ("pedestal", "table", "bowl_floor", "bowl_wall_11", "user_head", "user_torso", "fork_stand"):
                self.assertIn(k, names)
            for world in (w, fork.stand_world()):       # the meal's, and the stand routine's (no stand, the table low)
                rec = Rec()
                scene.write_world(rec, world)
                with setting(UPDATE):
                    scene.write_world(rec, world)
                f, u = from_file(rec.files[0]), from_update_scene(rec.sent[0])
                self.assertEqual(sorted(u), sorted(n if n == "pedestal" else "feeding_" + n for n in f))
                for n, (dims, pose) in f.items():
                    d2, p2 = u[n if n == "pedestal" else "feeding_" + n]
                    self.assertEqual(dims, d2, n)       # (the same padding: the pedestal's none, every other 2 x 0.02)
                    self.assertEqual(pose[:3], p2[:3], n)
                    np.testing.assert_allclose(rotation(pose), rotation(p2), atol=1e-12, err_msg=n)
                self.assertEqual(rec.files[0]["base_frame"], "arm_mount")
                self.assertEqual(rec.files[0].get("layers"), list(cfg.planner.base_layers))   # (update_scene: the
                # planner's boot world keeps these: Snorlax's world.yaml is that floor layer and no box of its own)
        self.assertEqual(f["pedestal"][0], [0.14, 0.14, 0.04])   # unpadded both ways
        self.assertAlmostEqual(f["table"][0][2], 0.05 + 2 * PAD)

    def test_a_planned_move_pushes_the_whole_list_and_the_command_resets_it(self):
        with setting(UPDATE):
            self.arm.travel(scene.overlook_joints(self.arm), "to food_detect_start")
            self.assertTrue(self.robot.world_pushed)
            last = self.robot.worlds[-1]
            self.assertEqual(last["via"], "update_scene")
            self.assertEqual([b["name"] for b in last["obstacles"]],
                             [b["name"] for b in scene.planner_boxes(scene.world()["obstacles"])])
            scene.restore_world(self.robot)             # the command's end: /reset clears the planner's added boxes
            self.assertEqual((self.robot.worlds[-1], self.robot.world_pushed), ("reset", False))

    def test_the_persons_boxes_and_the_stand_go_with_the_next_push(self):
        with setting({"utensil.pick.use": True, **UPDATE}):
            rec = Rec()
            scene.write_world(rec, self.meal())
            scene.measured_mouth(None)                  # (after the retract: the person's boxes dropped, #42)
            scene.write_world(rec, scene.world())
            scene.write_world(rec, fork.stand_world())  # (the stand routine: no stand box)
        first, after, stand = ([b["name"] for b in s] for s in rec.sent)
        self.assertIn("feeding_user_head", first)
        self.assertNotIn("feeding_user_head", after)
        self.assertNotIn("feeding_user_torso", after)
        self.assertIn("feeding_fork_stand", after)
        self.assertNotIn("feeding_fork_stand", stand)

    def test_a_refused_push_is_still_reset_at_the_end(self):
        with setting(UPDATE):
            rec = Rec(refuse="box 'feeding_table': 'dims' must be greater than 0")
            rec.world_pushed = False
            with self.assertRaises(RobotError):
                scene.write_world(rec, scene.world())
            self.assertTrue(rec.world_pushed)           # (the engine's and the CLI's finally: restore_world)
            scene.restore_world(rec)
            self.assertEqual((rec.sent, rec.world_pushed), (["reset"], False))

    def test_a_bad_box_is_sent_to_be_refused_not_dropped(self):
        boxes = scene.planner_boxes([dict(name="table", position=[0.5, 0, 0.1], dims=[0.0, 1.0, 0.05])])
        self.assertEqual(boxes, [dict(name="feeding_table", position=[0.5, 0, 0.1], dims=[0.0, 1.0, 0.05])])

    def test_names_prefix_and_own_names_from_config(self):
        obs = [dict(name="pedestal", position=[0, 0, 0], dims=[1, 1, 1]), dict(name="table", position=[0, 0, 0],
                                                                                dims=[1, 1, 1])]
        self.assertEqual([b["name"] for b in scene.planner_boxes(obs)], ["pedestal", "feeding_table"])
        with setting({"planner.update_scene.own_names": [], "planner.update_scene.prefix": "f_"}):
            self.assertEqual([b["name"] for b in scene.planner_boxes(obs)], ["f_pedestal", "f_table"])

    def test_an_unknown_world_via_is_refused_before_anything_is_sent(self):
        rec = Rec()
        with setting({"planner.world_via": "set_world"}):
            with self.assertRaises(ValueError):
                scene.write_world(rec, scene.world())
        self.assertEqual((rec.files, rec.sent), ([], []))


if __name__ == "__main__":
    unittest.main()
