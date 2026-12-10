"""meal_mode offline (rammp_feeding/meal_look.py, rammp_feeding/meal.py): no ROS, no arm, no SAM3.

  the look   an object measured from the depth inside its mask (its centre from its top band, not its near side); one
             with no depth placed by its foot on the table; several words on one object merged, the role the best score's
             whose size fits; whatever stands where the last pick found the holder is the holder; one food container;
             the items written as the tracker's records come back out of selection.point() where they were measured,
             and selection.locate() takes one as the tapped object (how the bowl and the drink are aimed)
  the menu   Eat always; a drink's button only with a drink seen and a drinking engine up; two drinks: a button each;
             the default the other leg's; a tap on an item makes its button the default; the picture's tap mapping
  the meal   eat, drink, eat again in one run; Have a drink between bites goes to the drink without the menu; a leg
             that fails with the gripper empty comes back to the menu and says so, one that fails holding the fork
             raises; a drink that ends holding the cup is put down before anything else, and raises if it stays held;
             Stop on the drinking engine's panel stops the meal; meal_mode started holding the fork or the cup goes on
             from there; no screen: the look, then done
(python3 tests/unit_meal.py)"""

from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)
import numpy as np


class _Error(Exception):
    def __init__(self, code="", message="", recoverable=False):
        super().__init__(message)
        self.code = self.error_code = code
        self.recoverable = recoverable
        self.payload = None


class _Cancelled(BaseException):
    pass


for name, attrs in (("capability_engine", dict(Action=lambda *a, **k: types.SimpleNamespace(action_id=a[0]),
                                                 Cancelled=_Cancelled, CapabilityEngine=object, EngineError=_Error,
                                                 run=None)),
                    ("capability_ui", dict(RunUI=None, cancel_own_run=lambda engine: engine.cancel())),
                    ("rammp_orchestrator_interfaces", {}),
                    ("rammp_orchestrator_interfaces.msg", dict(ActionAvailability=None))):
    sys.modules.setdefault(name, types.ModuleType(name)).__dict__.update(attrs)

from rammp_feeding import meal, meal_look, selection  # noqa: E402
from unit_motion import setting  # noqa: E402

P = meal_look.L()
TZ = 0.145


def det(label, score, box=(0, 0, 10, 10), mask=None):
    return types.SimpleNamespace(label=label, score=score, box=list(box), mask=mask)


def cylinder(xy, radius, height, camera_xy=(0.0, 0.0), n=4000, seed=0):
    """What a camera high on camera_xy's side sees of an upright cylinder: its whole top and the side facing it."""
    rng = np.random.default_rng(seed)
    r, a = radius * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    top = np.stack([xy[0] + r * np.cos(a), xy[1] + r * np.sin(a), np.full(n, TZ + height)], 1)
    to_cam = np.arctan2(camera_xy[1] - xy[1], camera_xy[0] - xy[0])
    a = to_cam + (rng.random(n) - 0.5) * np.pi
    side = np.stack([xy[0] + radius * np.cos(a), xy[1] + radius * np.sin(a), TZ + height * rng.random(n)], 1)
    return np.vstack([top, side])


def m_of(xy, radius, height, points=500):
    return dict(xy=list(xy), top_z=TZ + height, radius_m=radius, height_m=height, points=points)


class Measure(unittest.TestCase):
    def test_the_centre_is_the_tops_not_the_side_the_camera_sees(self):
        pts = cylinder((0.60, -0.20), 0.033, 0.12)
        got = meal_look.measure(pts, TZ, P)
        self.assertLess(np.linalg.norm(np.subtract(got["xy"], (0.60, -0.20))), 0.004)
        self.assertAlmostEqual(got["height_m"], 0.12, delta=0.005)
        self.assertAlmostEqual(got["radius_m"], 0.033, delta=0.006)
        whole = np.median(pts[:, :2], 0)                    # (every point's median sits toward the camera)
        self.assertGreater(np.linalg.norm(whole - (0.60, -0.20)), np.linalg.norm(np.subtract(got["xy"], (0.60, -0.20))))

    def test_the_table_under_it_is_not_the_object(self):
        table = np.stack([np.random.default_rng(1).random(5000) * 0.3 + 0.5, np.zeros(5000), np.full(5000, TZ)], 1)
        self.assertIn("points over the table", meal_look.measure(table, TZ, P))

    def test_the_tables_height_from_the_look_when_the_site_has_none(self):
        rng = np.random.default_rng(2)
        table = np.stack([rng.random(20000), rng.random(20000), TZ + rng.normal(0, 0.002, 20000)], 1)
        W = np.vstack([table, cylinder((0.6, 0.2), 0.04, 0.10)])
        self.assertAlmostEqual(meal_look.table_height(W, None), TZ, delta=0.004)
        self.assertEqual(meal_look.table_height(W, 0.2), 0.2)

    def test_no_depth_on_it_is_placed_by_its_foot_whichever_way_up_the_image_is(self):
        """A can's silhouette from a camera to one side and above, at four rolls of the camera about its axis."""
        can, r, h = np.array([0.60, 0.10]), 0.033, 0.12
        o = np.array([0.25, 0.10, 0.75])
        z = np.array([can[0], can[1], TZ + 0.06]) - o
        z /= np.linalg.norm(z)
        x0 = np.cross(z, [0.0, 0.0, 1.0])
        x0 /= np.linalg.norm(x0)
        cam = types.SimpleNamespace(ray=lambda u, v, d: np.array([(u - 320) * d / 600.0, (v - 240) * d / 600.0,
                                                                   d * np.ones_like(np.asarray(u, float))]))
        for roll in (0.0, 90.0, 180.0, 270.0):
            c, s_ = np.cos(np.radians(roll)), np.sin(np.radians(roll))
            x = c * x0 + s_ * np.cross(z, x0)
            Rc = np.stack([x, np.cross(z, x), z], 1)
            a = np.linspace(0, 2 * np.pi, 180, endpoint=False)
            ring = np.stack([can[0] + r * np.cos(a), can[1] + r * np.sin(a)], 1)
            pts = np.vstack([np.column_stack([ring, np.full(len(a), zz)]) for zz in np.linspace(TZ, TZ + h, 25)])
            pc = (pts - o) @ Rc
            u, v = 600.0 * pc[:, 0] / pc[:, 2] + 320, 600.0 * pc[:, 1] / pc[:, 2] + 240
            mask = np.zeros((480, 640), bool)
            import cv2
            hull = cv2.convexHull(np.stack([u, v], 1).astype(np.float32)).astype(np.int32)
            m8 = np.zeros((480, 640), np.uint8)
            cv2.fillConvexPoly(m8, hull, 1)
            mask = m8.astype(bool)
            got = meal_look.by_foot(mask, o, Rc, cam, TZ, 0.035)
            self.assertEqual(got["points"], 0)
            self.assertLess(np.linalg.norm(np.subtract(got["xy"], can)), 0.012, "roll %.0f: %s" % (roll, got["xy"]))


class Items(unittest.TestCase):
    def test_three_in_a_line_each_its_role(self):
        got, dropped = meal_look.items([(det("bowl", 0.8), m_of((0.60, -0.15), 0.05, 0.08)),
                                        (det("fork holder", 0.5), m_of((0.60, 0.00), 0.04, 0.19)),
                                        (det("soda can", 0.7), m_of((0.60, 0.15), 0.033, 0.12))], P)
        self.assertEqual([(i.role, i.instance_id) for i in got],
                         [("food", "meal_food_1"), ("fork", "meal_fork_1"), ("drink", "meal_drink_1")])
        self.assertEqual(dropped, [])

    def test_cup_firing_on_the_food_cup_is_the_same_object_the_best_score_whose_size_fits(self):
        got, _ = meal_look.items([(det("cup", 0.9), m_of((0.60, -0.15), 0.10, 0.04)),       # too wide, too low: no drink
                                  (det("bowl", 0.6), m_of((0.61, -0.14), 0.10, 0.04))], P)
        self.assertEqual([(i.role, i.label) for i in got], [("food", "bowl")])

    def test_what_stands_where_the_last_pick_found_the_holder_is_the_holder(self):
        got, _ = meal_look.items([(det("cup", 0.9), m_of((0.60, 0.00), 0.04, 0.19))], P, holder_xy=[0.61, 0.01])
        self.assertEqual([i.role for i in got], ["fork"])
        got, _ = meal_look.items([(det("cup", 0.9), m_of((0.60, 0.00), 0.04, 0.19))], P, holder_xy=[0.90, 0.30])
        self.assertEqual([i.role for i in got], ["drink"])

    def test_one_food_container_the_one_nearest_the_tapped_bowl(self):
        two = [(det("bowl", 0.9), m_of((0.60, 0.30), 0.05, 0.08)), (det("dish", 0.5), m_of((0.60, -0.15), 0.05, 0.08))]
        got, dropped = meal_look.items(two, P, food_xy=[0.62, -0.13])
        self.assertEqual([i.label for i in got if i.role == "food"], ["dish"])
        self.assertTrue(any("second food container" in d for d in dropped))
        got, _ = meal_look.items(two, P)                    # (no bowl known: the best score)
        self.assertEqual([i.label for i in got if i.role == "food"], ["bowl"])

    def test_two_drinks_are_both_kept_and_a_size_no_role_has_is_dropped_with_why(self):
        got, dropped = meal_look.items([(det("mug", 0.8), m_of((0.5, 0.2), 0.04, 0.10)),
                                        (det("soda can", 0.7), m_of((0.5, 0.4), 0.033, 0.12)),
                                        (det("cup", 0.9), m_of((0.9, 0.0), 0.30, 0.50))], P)
        self.assertEqual([i.instance_id for i in got], ["meal_drink_1", "meal_drink_2"])
        self.assertTrue(any("is not a drink's" in d for d in dropped), dropped)

    def test_a_depth_reading_is_taken_before_a_foots(self):
        foot = dict(xy=[0.60, 0.15], top_z=float("nan"), radius_m=0.035, height_m=float("nan"), points=0)
        got, _ = meal_look.items([(det("cup", 0.9), foot), (det("soda can", 0.4), m_of((0.61, 0.15), 0.033, 0.12))], P)
        self.assertEqual([(i.label, i.how) for i in got], [("soda can", "depth")])
        got, _ = meal_look.items([(det("cup", 0.9), foot)], P)
        self.assertEqual([(i.role, i.how) for i in got], [("drink", "foot")])


class World(unittest.TestCase):
    def setUp(self):
        self.items, _ = meal_look.items([(det("bowl", 0.8), m_of((0.60, -0.15), 0.05, 0.08)),
                                         (det("soda can", 0.7), m_of((0.55, 0.20), 0.033, 0.12))], P)
        self.robot = types.SimpleNamespace(transform=lambda target, source: np.eye(4))

    def test_selection_reads_each_item_back_where_it_was_measured(self):
        for frac in (0.0, 0.5, 1.0):
            w = meal_look.world(self.items, "arm_mount", tz=TZ, front_bias_frac=frac)
            for i in self.items:
                rec = w["objects"][i.instance_id]
                self.assertEqual(rec["pose_frame_id"], "arm_mount")
                got = selection.point(rec, np.eye(4), frac)
                np.testing.assert_allclose(got["xy"], i.xyz[:2], atol=1e-9)
                self.assertAlmostEqual(got["radius_m"], i.radius_m, places=9)
                self.assertAlmostEqual(got["raw_xyz"][2], TZ + 0.5 * i.height_m, places=9)

    def test_the_bowl_and_the_drink_are_located_as_tapped_objects_and_the_live_world_is_kept(self):
        live = {"world_state_checking_bypass": True, "gripper": {"holding": None},
                "objects": {"table_1": {"perception_class": "table"}}}
        w = meal_look.world(self.items, "arm_mount", live=live, tz=TZ)
        self.assertIn("table_1", w["objects"])
        self.assertTrue(w["world_state_checking_bypass"])
        self.assertNotIn("meal_food_1", live["objects"])      # (the live snapshot itself untouched)
        for iid, classes, xy in (("meal_food_1", ["food container"], (0.60, -0.15)),
                                 ("meal_drink_1", ["drink cup", "cup", "mug"], (0.55, 0.20))):
            selection.keep(iid, w)
            got = selection.locate(self.robot, "arm_mount", classes)
            self.assertNotIn("none", got, got)
            np.testing.assert_allclose(got["xy"], xy, atol=1e-9)
        selection.keep("meal_drink_1", w)                    # (a drink is never the bowl)
        self.assertIn("none", selection.locate(self.robot, "arm_mount", ["food container"]))
        selection.forget()

    def test_an_item_placed_by_its_foot_still_has_a_record(self):
        foot = dict(xy=[0.60, 0.15], top_z=float("nan"), radius_m=0.035, height_m=float("nan"), points=0)
        items, _ = meal_look.items([(det("cup", 0.9), foot)], P)
        rec = meal_look.world(items, "arm_mount", tz=TZ)["objects"]["meal_drink_1"]
        self.assertTrue(all(np.isfinite(list(rec["last_pose"].values()))))
        self.assertAlmostEqual(rec["last_pose"]["z"] - 0.5 * rec["last_size"]["z"], TZ)      # (its box on the table,
        self.assertAlmostEqual(rec["last_size"]["z"], P["size_m"]["drink"]["nominal_height"])  # the role's height)
        np.testing.assert_allclose(selection.point(rec, np.eye(4), 0.5)["xy"], [0.60, 0.15], atol=1e-9)


class Picture(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((480, 640, 3), 100, np.uint8)
        mask = np.zeros((480, 640), bool)
        mask[100:200, 100:200] = True
        self.items, _ = meal_look.items([(det("bowl", 0.8, (100, 100, 200, 200), mask), m_of((0.6, -0.15), 0.05, 0.08)),
                                         (det("soda can", 0.7, (400, 150, 460, 300)), m_of((0.55, 0.2), 0.033, 0.12))], P)

    def test_the_items_tinted_the_chosen_ringed_no_words_800_by_500(self):
        img, mp = meal_look.frame(self.rgb, self.items, "meal_drink_1")
        self.assertEqual(img.shape, (500, 800, 3))
        s, (ox, oy) = mp["scale"], mp["offset"]
        inside = img[int(oy + 150 * s), int(ox + 150 * s)]
        np.testing.assert_allclose(inside, 0.55 * 100 + 0.45 * meal_look.GREEN, atol=2)
        self.assertTrue((img == np.array(meal_look.RING)).all(-1).any())
        plain, _ = meal_look.frame(self.rgb, self.items, "")
        self.assertFalse((plain == np.array(meal_look.RING)).all(-1).any())

    def test_a_tap_on_the_picture_finds_its_item_whatever_size_the_screen_shows_it_at(self):
        _, mp = meal_look.frame(self.rgb, self.items, "")
        s, (ox, oy) = mp["scale"], mp["offset"]
        for shown in ((800, 500), (1600, 1000), (400, 250)):
            k = shown[0] / 800.0
            tap = [(ox + 430 * s) * k, (oy + 200 * s) * k]
            self.assertEqual(meal_look.item_at(tap, shown, mp, self.items).instance_id, "meal_drink_1")
            self.assertEqual(meal_look.item_at([(ox + 150 * s) * k, (oy + 150 * s) * k], shown, mp,
                                               self.items).instance_id, "meal_food_1")
            self.assertIsNone(meal_look.item_at([(ox + 600 * s) * k, (oy + 20 * s) * k], shown, mp, self.items))


class Menu(unittest.TestCase):
    def setUp(self):
        self.all, _ = meal_look.items([(det("bowl", 0.8), m_of((0.60, -0.15), 0.05, 0.08)),
                                       (det("fork holder", 0.5), m_of((0.60, 0.00), 0.04, 0.19)),
                                       (det("soda can", 0.7), m_of((0.60, 0.15), 0.033, 0.12))], P)

    @staticmethod
    def ids(buttons):
        return [b["button_id"] for b in buttons]

    @staticmethod
    def default(buttons):
        return [b["button_id"] for b in buttons if b.get("default")]

    def test_eat_a_drink_look_again_done(self):
        text, buttons = meal.menu(self.all, "", "eat")
        self.assertEqual(self.ids(buttons), ["eat", "drink:meal_drink_1", "look", "done_meal"])
        self.assertEqual(self.default(buttons), ["eat"])
        self.assertIn("I can see the food, the fork and a drink.", text)
        self.assertEqual(self.default(meal.menu(self.all, "", "drink")[1]), ["drink:meal_drink_1"])
        self.assertEqual(meal.ringed(self.all, meal.menu(self.all, "", "drink")[1]), "meal_drink_1")
        self.assertEqual(meal.ringed(self.all, buttons), "meal_food_1")

    def test_no_drink_button_without_a_drink_or_without_the_drinking_engine(self):
        text, buttons = meal.menu(self.all[:2], "", "drink")
        self.assertEqual(self.ids(buttons), ["eat", "look", "done_meal"])
        self.assertEqual(self.default(buttons), ["eat"])
        self.assertIn("I can't see a drink", text)
        self.assertIn("Look again", text)
        text, buttons = meal.menu(self.all, "the drinking engine is not running", "drink")
        self.assertEqual(self.ids(buttons), ["eat", "look", "done_meal"])
        self.assertIn("the drinking engine is not running", text)

    def test_two_drinks_a_button_each_named_by_what_sam3_called_it(self):
        two, _ = meal_look.items([(det("mug", 0.8), m_of((0.5, 0.2), 0.04, 0.10)),
                                  (det("soda can", 0.7), m_of((0.5, 0.4), 0.033, 0.12))], P)
        _, buttons = meal.menu(two, "", "eat")
        self.assertEqual([b["label"] for b in buttons[1:3]], ["Drink: the mug", "Drink: the soda can"])

    def test_a_tapped_item_makes_its_button_the_default_and_the_last_leg_is_said_first(self):
        text, buttons = meal.menu(self.all, "", "eat", note="The drink ended early (cup_not_found).",
                                  chosen="meal_drink_1")
        self.assertEqual(self.default(buttons), ["drink:meal_drink_1"])
        self.assertTrue(text.startswith("The drink ended early"))
        self.assertEqual(self.default(meal.menu(self.all, "", "drink", chosen="meal_fork_1")[1]), ["eat"])


class FakeUI:
    def __init__(self, answers, connected=True):
        self.answers, self.connected, self.asked, self.sent = list(answers), connected, [], []

    def ask(self, text, buttons, timeout_s=0, title=None, on_image_tap=None, **kw):
        self.asked.append((text, [b["button_id"] for b in buttons]))
        if self.connected is False:
            return None
        return self.answers.pop(0)

    def send(self, *a, **k):
        self.sent.append(a)
        return True

    def quiet(self):
        pass

    def publish_overlay_image(self, msg):
        return False

    def show_overlay(self):
        return True

    def hide_overlay(self):
        return True


class Table(unittest.TestCase):
    """Snorlax, 2026-12-10, the first look from meal_look: the meal's own bowl, holder and two cans at 0.57-0.76 m, and
    three more drinks and a second bowl across the table at 1.15-1.28 m."""

    def found(self):
        def at(label, score, xy, r, h, u):
            d = det(label, score)
            d.box = [u - 20.0, 100.0, u + 20.0, 200.0]
            return d, m_of(xy, r, h)
        return meal_look.items([at("bowl", 0.95, (0.565, -0.233), 0.072, 0.094, 560),
                                at("utensil holder", 0.40, (0.594, -0.015), 0.039, 0.126, 400),
                                at("soda can", 0.96, (0.662, 0.363), 0.026, 0.169, 95),
                                at("soda can", 0.96, (0.555, 0.152), 0.027, 0.137, 250),
                                at("cup", 0.94, (1.233, 0.331), 0.027, 0.090, 220),
                                at("soda can", 0.82, (1.144, 0.144), 0.028, 0.111, 300),
                                at("bowl", 0.90, (1.145, 0.029), 0.070, 0.080, 365)], P)

    def test_what_stands_beyond_the_arms_reach_is_not_the_meals(self):
        items, dropped = self.found()
        self.assertEqual([(i.role, i.instance_id) for i in items],
                         [("food", "meal_food_1"), ("fork", "meal_fork_1"), ("drink", "meal_drink_1"), ("drink", "meal_drink_2")])
        self.assertEqual(sum("beyond its reach" in d for d in dropped), 3)
        np.testing.assert_allclose(items[0].xyz[:2], [0.565, -0.233])        # (the near bowl, with no second one left)

    def test_two_drinks_are_named_left_and_right_as_in_the_picture(self):
        items, _ = self.found()
        np.testing.assert_allclose([i.xyz[1] for i in items if i.role == "drink"], [0.363, 0.152])   # (left, then right)
        _, buttons = meal.menu(items, "", "eat")
        self.assertEqual([(b["button_id"], b["label"]) for b in buttons if b["button_id"].startswith("drink")],
                         [("drink:meal_drink_1", "Drink: the left soda can"), ("drink:meal_drink_2", "Drink: the right soda can")])


class Reach(unittest.TestCase):
    """The food's reach is said on the menu, before anything is picked: the chair is moved then, or not at all."""

    def setUp(self):
        self.items, _ = meal_look.items([(det("bowl", 0.8), m_of((0.60, -0.15), 0.05, 0.08)),
                                         (det("soda can", 0.7), m_of((0.60, 0.15), 0.033, 0.12))], P)

    def test_out_of_reach_there_is_no_eat_button_and_the_way_to_move_is_said(self):
        text, buttons = meal.menu(self.items, "", "eat", eat_why="Move closer, about 5 cm")
        self.assertEqual([b["button_id"] for b in buttons], ["drink:meal_drink_1", "look", "done_meal"])
        self.assertEqual([b["button_id"] for b in buttons if b.get("default")], ["drink:meal_drink_1"])
        self.assertIn("The food is out of the arm's reach from here. Move closer, about 5 cm, then tap Look again.", text)
        self.assertTrue(text.endswith("Drink, or done?"))
        text, buttons = meal.menu([i for i in self.items if i.role == "food"], "", "eat", eat_why="x", began=True)
        self.assertEqual([b["button_id"] for b in buttons if b.get("default")], ["look"])
        self.assertIn("Move the food nearer the arm, then tap Look again.", text)
        self.assertTrue(text.endswith("Look again, or done?"))

    def test_the_looks_food_is_checked_against_start_meals_reach_map(self):
        import rammp_feeding
        told = "Move closer, about 5 cm"
        for status, want in (("green", ""), ("amber", ""), ("red", told)):
            rmap = types.SimpleNamespace(check_point=lambda xy, status=status: (status, 3.0),
                                         direction_for=lambda xy: (told, None, None))
            fake = types.SimpleNamespace(get_reach_map=lambda arm, rmap=rmap: rmap)
            m = meal.Meal(None, None, None, None, None, None, None)
            m.items = self.items
            with mock.patch.dict(sys.modules, {"rammp_feeding.align": fake}), \
                    mock.patch.object(rammp_feeding, "align", fake, create=True), \
                    mock.patch("rammp_feeding.record.event") as ev:
                self.assertEqual(m._food_reach("arm"), want, status)
            self.assertEqual(m.food_reach_ok, status != "red")       # (eat.json note 29: the leg's own check skipped)
            self.assertEqual(ev.call_args.kwargs["status"], status)
            np.testing.assert_allclose(ev.call_args.kwargs["xy"], [0.60, -0.15], atol=1e-3)
        m.items = [i for i in self.items if i.role != "food"]                # (no food in the look: nothing to check)
        self.assertEqual(m._food_reach("arm"), "")
        self.assertFalse(m.food_reach_ok)                    # (not checked here: the leg checks, as before)

    def test_in_reach_the_menu_is_as_ever(self):
        text, buttons = meal.menu(self.items, "", "eat")
        self.assertEqual([b["button_id"] for b in buttons], ["eat", "drink:meal_drink_1", "look", "done_meal"])
        self.assertTrue(text.endswith("Eat or drink, or done?"))

    def test_no_line_up_opens_inside_a_meal_and_start_meal_is_as_before(self):
        from rammp_feeding import engine
        engine.Feeding._meal_stays_put(types.SimpleNamespace(_in_meal=False), (0.9, 0.1), "Move closer, about 5 cm")
        with self.assertRaises(_Error) as e:
            engine.Feeding._meal_stays_put(types.SimpleNamespace(_in_meal=True), (0.9, 0.1), "Move closer, about 5 cm")
        self.assertEqual((e.exception.code, e.exception.recoverable, e.exception.told),
                         ("bowl_out_of_reach", True, "Move closer, about 5 cm"))
        with self.assertRaises(_Error):                      # (the live line-up overlay itself: never in a meal)
            engine.Feeding._guide_align(types.SimpleNamespace(
                _in_meal=True, _meal_stays_put=lambda xy, told: engine.Feeding._meal_stays_put(
                    types.SimpleNamespace(_in_meal=True), xy, told)), None, None, None, None, None)


class FakeDrinks:
    engine_id = "drinking"

    def __init__(self, results=(), why=""):
        self.results, self.why, self.calls = list(results), why, []

    def why_not(self):
        return self.why

    def run(self, action_id, instance_id, world, token, ctx, on_progress=None, params=None, **kw):
        self.calls.append(dict(action=action_id, instance_id=instance_id, world=world, token=token, params=params))
        r = self.results.pop(0) if self.results else dict(status=0, error_code="", recoverable=False,
                                                          payload={"sip_given": True, "put_down": True, "sips": 2})
        if isinstance(r, Exception):
            raise r
        return r


def ok(**payload):
    return dict(status=meal.SUCCESS, error_code="", recoverable=False, payload=payload)


class Run(unittest.TestCase):
    """Meal.run with the look, the eat leg's state machine and the drinking engine faked."""

    def setUp(self):
        self.items, _ = meal_look.items([(det("bowl", 0.8), m_of((0.60, -0.15), 0.05, 0.08)),
                                         (det("fork holder", 0.5), m_of((0.60, 0.00), 0.04, 0.19)),
                                         (det("soda can", 0.7), m_of((0.60, 0.15), 0.033, 0.12))], P)
        self.log = []
        self.fork_held = False
        self.cup = [False]
        self.cancelled = False
        self.eats = []
        outer = self

        class Engine:
            _assigned_token = bytes(range(16))
            _meal_world = None
            _in_meal = False
            _meal_drink = False
            chair = None

            def _chair_total(self):
                return self.chair

            def _start_meal(self, robot, arm, ctx, step, ui):
                outer.log.append("eat")
                outer.reach_ok_seen = getattr(self, "_meal_reach_ok", None)
                outer.in_meal_seen = self._in_meal
                outer.drink_offered = self._meal_drink
                outer.world_seen = self._meal_world
                outer.kept = selection.kept()
                r = outer.eats.pop(0) if outer.eats else {"bites": 2, "put_down": True}
                if isinstance(r, Exception):
                    raise r
                return r

            def _fork_held(self):
                return outer.fork_held

            def _world_now(self, ctx, timeout_s=1.0):
                return {"objects": {"table_1": {"perception_class": "table"}}}

            def _live_tracked_xy(self, *a, **k):
                return None

            def cancel(self):
                outer.cancelled = True
        self.engine = Engine()

        def checkpoint():
            if self.cancelled:
                raise _Cancelled()
        self.ctx = types.SimpleNamespace(checkpoint=checkpoint, cancelled=lambda: self.cancelled,
                                         progress=lambda *a, **k: None)
        self.reopens = []
        def look(m):                                         # Meal.look's stand-in: the look's items, nothing moved
            self.log.append("look")
            m.items, m.rgb, m.table_z, m.looked_at = list(self.items), None, TZ, 1.0
        patches = [mock.patch.object(meal.Meal, "look", look),
                   mock.patch.object(meal.Meal, "back_to_look", lambda m: self.log.append("back")),
                   mock.patch.object(meal, "release_panel", lambda engine: self.log.append("panel released")),
                   mock.patch("rammp_feeding.engine.cup_held", lambda: self.cup[0]),
                   mock.patch("rammp_feeding.fork._home", lambda robot, arm: self.log.append("home")),
                   mock.patch("rammp_feeding.food_check.crops", types.SimpleNamespace(stop=lambda: None))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(selection.forget)

    def meal(self, answers, drinks=None, connected=True):
        self.ui = FakeUI(answers, connected)
        self.drinks = FakeDrinks() if drinks is None else drinks
        return meal.Meal(self.engine, self.ctx, lambda *a: self.log.append("step %s" % a[0]), self.ui,
                         lambda: ("robot", "arm"), lambda close_only=False: self.reopens.append(close_only),
                         self.drinks)

    def test_eat_then_drink_then_eat_again_in_one_action(self):
        with setting({"meal.look_after_leg": False, "meal.direct_moves": False}):
            out = self.meal(["eat", "drink:meal_drink_1", "eat", "done_meal"]).run()
        self.assertEqual([x for x in self.log if x in ("look", "eat")], ["look", "eat", "eat"])    # (one look a meal)
        self.assertEqual(out, dict(bites=4, drinks=1, sips=2, rounds=3, bowl_empty=False, home=True, put_down=True))
        self.assertEqual(self.log[-1], "home")               # (Done: the arm home, off the table)
        self.assertTrue(self.in_meal_seen)                   # (the chair stays put: no line-up in the eat leg)
        self.assertIs(self.reach_ok_seen, False)             # (the stand-in look checks no reach: the leg's own runs)
        self.assertFalse(self.engine._meal_reach_ok)
        self.assertTrue(self.drink_offered)                  # (Have a drink is on the bite question)
        self.assertFalse(self.engine._in_meal or self.engine._meal_drink)
        self.assertIsNone(self.engine._meal_world)
        self.assertEqual(len(self.ui.asked), 4)

    def test_the_bowl_is_aimed_from_the_look_and_the_drink_activated_with_it_under_our_token(self):
        self.meal(["eat", "drink:meal_drink_1", "done_meal"]).run()
        self.assertEqual(self.kept["instance_id"], "meal_food_1")
        got = selection.locate(types.SimpleNamespace(transform=lambda t, s: np.eye(4)), "arm_mount",
                               ["food container"], snapshot=self.kept)
        np.testing.assert_allclose(got["xy"], [0.60, -0.15], atol=1e-9)
        self.assertIn("meal_drink_1", self.world_seen["objects"])
        self.assertIn("table_1", self.world_seen["objects"])  # (the live world's own objects stay)
        call = self.drinks.calls[0]
        self.assertEqual((call["action"], call["instance_id"], call["token"]), ("drink", "meal_drink_1", bytes(range(16))))
        self.assertEqual(call["world"]["objects"]["meal_drink_1"]["perception_class"], "drink cup")
        self.assertTrue(call["params"]["meal"])
        d = call["params"]["drink"]                          # (the look's measure: the drinking engine goes straight to it)
        self.assertEqual((d["frame"], d["instance_id"], len(d["xyz"])), ("arm_mount", "meal_drink_1", 3))
        self.assertEqual(d["t"], 1.0)
        self.assertEqual(self.reopens, [True, False])         # our Robot closed for the drink, made again after
        self.assertIn("panel released", self.log)

    def test_have_a_drink_between_bites_goes_to_the_drink_without_the_menu(self):
        self.eats = [{"bites": 1, "put_down": True, "drink": True}]
        out = self.meal(["eat", "done_meal"]).run()
        self.assertEqual(len(self.drinks.calls), 1)
        self.assertEqual(len(self.ui.asked), 2)               # (the first menu, and the one after the drink)
        self.assertEqual((out["bites"], out["drinks"]), (1, 1))

    def test_the_default_is_the_other_leg(self):
        with mock.patch.object(meal, "menu", wraps=meal.menu) as m:
            self.meal(["eat", "drink:meal_drink_1", "done_meal"]).run()
        self.assertEqual([c.args[2] for c in m.call_args_list], ["eat", "drink", "eat"])

    def test_a_leg_that_fails_with_the_gripper_empty_comes_back_to_the_menu_and_looks_again(self):
        self.eats = [_Error("fork_not_found", "no holder in the look")]
        out = self.meal(["eat", "done_meal"]).run()
        self.assertEqual([x for x in self.log if x in ("look", "eat")], ["look", "eat", "look"])
        self.assertIn("The eating part ended early: no holder in the look", self.ui.asked[1][0])
        self.assertEqual(out["bites"], 0)

    def test_a_leg_that_fails_holding_the_fork_is_start_meals_failure(self):
        self.eats = [_Error("delivery_failed", "the swing was refused")]
        self.fork_held = True
        with self.assertRaises(_Error) as cm:
            self.meal(["eat", "done_meal"]).run()
        self.assertEqual(cm.exception.error_code, "delivery_failed")

    def test_a_failed_drink_with_the_cup_on_the_table_comes_back_to_the_menu(self):
        drinks = FakeDrinks([dict(status=meal.FAILED, error_code="cup_not_found", recoverable=True, payload={})])
        out = self.meal(["drink:meal_drink_1", "done_meal"], drinks).run()
        self.assertIn("The drink ended early (cup_not_found).", self.ui.asked[1][0])
        self.assertEqual(out["drinks"], 0)
        self.assertEqual(self.log.count("look"), 2)

    def test_a_drink_refused_before_it_started_is_said_and_nothing_else_changes(self):
        out = self.meal(["drink:meal_drink_1", "done_meal"], FakeDrinks([meal.DrinkRefused("busy")])).run()
        self.assertIn("No drink: busy.", self.ui.asked[1][0])
        self.assertEqual(out["drinks"], 0)

    def test_a_drink_that_ends_holding_the_cup_is_put_down_before_anything_else(self):
        drinks = FakeDrinks([ok(sip_given=True), ok(put_down=True)])
        self.cup[0] = True
        real = drinks.run

        def run(action_id, *a, **k):
            r = real(action_id, *a, **k)
            if action_id == "put_down_drink":
                self.cup[0] = False
            return r
        drinks.run = run
        self.meal(["drink:meal_drink_1", "done_meal"], drinks).run()
        self.assertEqual([c["action"] for c in drinks.calls], ["drink", "put_down_drink"])

    def test_a_drink_that_fails_holding_the_cup_ends_the_action(self):
        drinks = FakeDrinks([dict(status=meal.FAILED, error_code="delivery_failed", recoverable=False,
                                  payload={"detail": "the swing was refused"})])
        self.cup[0] = True
        with self.assertRaises(_Error) as cm:
            self.meal(["drink:meal_drink_1"], drinks).run()
        self.assertEqual(cm.exception.error_code, "delivery_failed")
        self.assertIn("holding the cup", str(cm.exception))

    def test_stop_on_the_drinking_engines_panel_stops_the_meal(self):
        drinks = FakeDrinks([dict(status=meal.CANCELLED, error_code="", recoverable=False, payload={})])
        with self.assertRaises(_Cancelled):
            self.meal(["drink:meal_drink_1", "eat"], drinks).run()
        self.assertTrue(self.cancelled)
        self.assertNotIn("eat", self.log)

    def test_started_holding_the_fork_the_bites_come_first_and_holding_the_cup_its_sips(self):
        self.meal(["done_meal"]).run("eat")
        self.assertEqual([x for x in self.log if x in ("look", "eat")], ["eat", "look"])
        self.setUp()
        self.meal(["done_meal"]).run("drink")
        self.assertEqual([(c["action"], c["instance_id"]) for c in self.drinks.calls], [("give_sip", "")])

    def test_holding_the_cup_with_no_drinking_engine_to_put_it_down_the_meal_ends_before_the_fingers_move(self):
        """One gripper: the look closes the fingers and the fork's pick opens them, so neither runs on a held cup."""
        for drinks in (FakeDrinks([meal.DrinkRefused("the drinking engine is not running")]), None):
            self.setUp()
            self.cup[0] = True
            self.ui = FakeUI(["eat", "done_meal"], True)
            m = meal.Meal(self.engine, self.ctx, lambda *a: None, self.ui, lambda: ("robot", "arm"),
                          lambda close_only=False: None, drinks)
            with self.assertRaises(_Error) as e:
                m.run("drink")
            self.assertEqual(e.exception.code, "cup_held")
            self.assertTrue(e.exception.recoverable)
            self.assertEqual([x for x in self.log if x in ("look", "eat")], [])
            self.assertEqual(self.ui.asked, [])
        with self.assertRaises(_Error):                      # (and the eat leg itself, however it was reached)
            m.eat()

    def test_have_a_drink_is_on_the_bite_question_only_with_a_drink_to_give(self):
        self.meal(["eat", "done_meal"], FakeDrinks(why="the drinking engine is not running")).run()
        self.assertEqual((self.in_meal_seen, self.drink_offered), (True, False))
        self.setUp()
        self.items = [i for i in self.items if i.role != "drink"]
        self.meal(["eat", "done_meal"]).run()
        self.assertEqual((self.in_meal_seen, self.drink_offered), (True, False))

    def test_the_bowl_out_of_reach_once_the_fork_was_picked_is_said_on_the_menu_and_it_is_the_food_that_moves(self):
        """The chair does not move once the meal has begun: no line-up, the eat leg ends and the menu says so."""
        e = _Error("bowl_out_of_reach", "the food at (0.900, 0.100) is out of the arm's reach from here", True)
        e.told = "Move closer, about 5 cm"
        self.eats = [e]
        m = self.meal(["eat", "done_meal"])
        eat = m.eat

        def picked_then_fails():                             # (the fork picked, put back first, then the refusal)
            self.engine._meal_picked = True
            return eat()
        m.eat = picked_then_fails
        m.run()
        said = self.ui.asked[1][0]
        self.assertIn("The food is out of the arm's reach from here. Move the food nearer the arm, then tap Look again.", said)
        self.assertNotIn("chair", said)
        self.assertNotIn("closer", said)
        self.assertTrue(m.began)

    def test_the_bowl_out_of_reach_before_anything_was_picked_leaves_the_chair_free_to_move(self):
        """Nothing picked up yet: the meal has not begun, so the user is told how to move closer (as on the first
        menu) and the menu does not take the joystick."""
        e = _Error("bowl_out_of_reach", "the food at (0.900, 0.100) is out of the arm's reach from here", True)
        e.told = "Move closer, about 5 cm"
        self.eats = [e]
        m = self.meal(["eat", "done_meal"])
        m.run()
        self.assertIn("Move closer, about 5 cm, then tap Look again.", self.ui.asked[1][0])
        self.assertFalse(m.began)

    def test_the_chair_driven_since_the_look_means_a_new_look_before_anything_is_picked(self):
        m = self.meal(["eat", "eat", "done_meal"])
        look = meal.Meal.look

        def looked(mm):                                      # (the patched look, with the real one's chair reading)
            look(mm)
            mm.chair_at_look = mm._chair_total()
        self.engine.chair = 1.00
        with mock.patch.object(meal.Meal, "look", looked), self.assertLogs("rammp", "WARNING"):
            orig = m.choose

            def choose(default, note):
                got = orig(default, note)
                if len(self.ui.asked) == 1:
                    self.engine.chair = 1.30                 # (driven 30 cm while the first menu was up)
                return got
            m.choose = choose
            with setting({"meal.look_after_leg": False, "meal.direct_moves": False}):
                m.run()
        self.assertEqual([x for x in self.log if x in ("look", "eat")], ["look", "look", "eat"])
        self.assertIn("The chair moved, so I looked at the table again.", self.ui.asked[1][0])

    def test_after_a_leg_that_went_well_the_arm_goes_back_to_the_pose_and_the_scene_is_remembered(self):
        # the chair has not moved, the fork is back, the drink was set down where it stood: no SAM3 again -- the arm
        # back at meal_look before the menu, the last look's items kept; meal.look_after_leg: the look again
        self.meal(["eat", "drink:meal_drink_1", "done_meal"]).run()
        self.assertEqual([x for x in self.log if x in ("look", "eat", "back")], ["look", "eat", "back", "back"])
        self.log.clear()
        with setting({"meal.look_after_leg": True}):
            self.meal(["eat", "drink:meal_drink_1", "done_meal"]).run()
        self.assertEqual([x for x in self.log if x in ("look", "eat", "back")], ["look", "eat", "look", "look"])

    def test_have_a_drink_between_bites_goes_from_the_holder_straight_to_the_remembered_drink(self):
        self.eats = [{"bites": 1, "put_down": True, "drink": True}]
        self.meal(["eat", "done_meal"]).run()
        self.assertEqual([x for x in self.log if x in ("look", "eat", "back")], ["look", "eat", "back"])   # (back: after
        self.assertEqual(self.drinks.calls[0]["params"]["drink"]["instance_id"], "meal_drink_1")       # the drink)
        self.log.clear()
        self.setUp()
        self.eats = [{"bites": 1, "put_down": True, "drink": True}]
        with setting({"meal.look_after_leg": True}):          # (the look first, then the drink measured there)
            self.meal(["eat", "done_meal"]).run()
        self.assertEqual([x for x in self.log if x in ("look", "eat", "back")], ["look", "eat", "look", "look"])

    def test_the_activates_selection_is_back_after_the_eat_leg(self):
        selection.keep("bowl_7", {"objects": {"bowl_7": {"perception_class": "food container"}}})
        before = selection.kept()
        self.meal(["eat", "done_meal"]).run()
        self.assertEqual(self.kept["instance_id"], "meal_food_1")
        self.assertEqual(selection.kept(), before)

    def test_no_screen_the_look_then_done(self):
        out = self.meal([], connected=False).run()
        self.assertEqual(self.log, ["look", "step home", "home"])   # (no screen: the look, then Done -- the arm home)
        self.assertEqual((out["bites"], out["drinks"], out["put_down"]), (0, 0, True))

    def test_look_again_looks_again(self):
        self.meal(["look", "done_meal"]).run()
        self.assertEqual(self.log.count("look"), 2)


class _Future:
    def __init__(self, value=None, done=True):
        self._value, self._done, self.callbacks = value, done, []

    def done(self):
        return self._done

    def result(self):
        return self._value

    def cancelled(self):
        return False

    def exception(self):
        return None

    def add_done_callback(self, cb):
        self.callbacks.append(cb)

    def finish(self, value):
        self._value, self._done = value, True
        for cb in self.callbacks:
            cb(self)


class Client(unittest.TestCase):
    """DrinkEngine.run against a fake action client: a goal that went out is never left to run unwatched."""

    def setUp(self):
        arm = types.ModuleType("capability_engine.arm")
        arm.wait_until = lambda fn, timeout, ctx: bool(fn())
        p = mock.patch.dict(sys.modules, {"capability_engine.arm": arm})
        p.start()
        self.addCleanup(p.stop)
        self.cancels = []
        self.handle = types.SimpleNamespace(accepted=True, cancel_goal_async=lambda: self.cancels.append("cancel"))
        self.d = object.__new__(meal.DrinkEngine)
        self.d.engine_id = "drinking"
        self.d._Goal = lambda **k: types.SimpleNamespace(**k)
        self.d._Activate = lambda **k: types.SimpleNamespace(**k)
        self.d._activate = types.SimpleNamespace(service_is_ready=lambda: True, call_async=lambda r: _Future())
        self.ctx = types.SimpleNamespace(checkpoint=lambda: None, cancelled=lambda: False)

    def test_a_goal_not_answered_in_time_is_refused_and_cancelled_if_it_is_accepted_later(self):
        sent = _Future(done=False)
        self.d._action = types.SimpleNamespace(server_is_ready=lambda: True, send_goal_async=lambda g, **k: sent)
        with self.assertRaises(meal.DrinkRefused):
            self.d.run("drink", "meal_drink_1", {}, bytes(16), self.ctx, accept_s=0.05)
        self.assertEqual(self.cancels, [])
        with self.assertLogs("rammp", "ERROR"):
            sent.finish(self.handle)                         # (accepted after we gave up: cancelled before it moves)
        self.assertEqual(self.cancels, ["cancel"])

    def test_the_goal_carries_our_token_and_the_meal_param_and_its_result_is_unwrapped(self):
        goals = []
        r = types.SimpleNamespace(status=0, error_code="", recoverable=False, payload_json='{"sips": 2}')
        self.handle.get_result_async = lambda: _Future(types.SimpleNamespace(result=types.SimpleNamespace(result=r)))
        self.d._action = types.SimpleNamespace(
            server_is_ready=lambda: True,
            send_goal_async=lambda g, **k: goals.append(g) or _Future(self.handle))
        got = self.d.run("drink", "meal_drink_1", {}, bytes(range(16)), self.ctx, params={"meal": True})
        self.assertEqual(got, dict(status=0, error_code="", recoverable=False, payload={"sips": 2}))
        self.assertEqual((goals[0].token, goals[0].params_json, goals[0].action_id),
                         (list(range(16)), '{"meal": true}', "drink"))
        self.assertEqual(self.cancels, [])


if __name__ == "__main__":
    unittest.main()
