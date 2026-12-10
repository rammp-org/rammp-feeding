"""meal_mode's close looks, offline (no ROS, no arm): the bowl and the fork's holder are measured again before they are
touched, from a look aimed at the place the meal's look gave them, and the look is checked -- the place in the picture
before a frame is taken, the find near that place, and whole in the picture (rammp_feeding/aimed_look.py, cli.detect's
aimed, scene_camera.refine's max_off_m, fork._near_find / _wider_look). (python3 tests/unit_aimed_look.py)"""

from __future__ import annotations

import json
import types
import unittest
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)
import numpy as np

from rammp_feeding import aimed_look, cli, fork, scene, scene_camera
from rammp_feeding.camera import Intrinsics
from rammp_feeding.config import state_dir
from unit_motion import setting

CAM = Intrinsics(600.0, 600.0, 320.0, 240.0, 640, 480)
DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])   # base <- optical: looking straight down
HOLE = fork.Hole(np.array([0.61, -0.016, 0.281]), np.array([0.062, 0.998, 0.0]), (0.031, 0.057), 0.046)


def camera_at(x, y, z):
    return mock.patch.object(scene, "camera_pose", lambda arm, q=None: (np.array([x, y, z], float), DOWN))


class InView(unittest.TestCase):
    def test_a_place_under_the_camera_is_whole_and_centred(self):
        with camera_at(0.5, -0.2, 0.60):
            v = aimed_look.in_view(None, CAM, [0.5, -0.2, 0.20], 0.06)
        self.assertTrue(v["centre_in"] and v["whole"])
        self.assertEqual(v["frac"], 1.0)
        self.assertLess(v["off_px"], 1.0)

    def test_a_place_at_the_pictures_edge_is_in_but_not_whole(self):
        with camera_at(0.5, -0.2, 0.60):                       # (0.4 m down: 240 px is 0.16 m; the rim reaches 0.19)
            v = aimed_look.in_view(None, CAM, [0.5, -0.07, 0.20], 0.06)
        self.assertTrue(v["centre_in"])
        self.assertFalse(v["whole"])
        self.assertLess(v["frac"], 1.0)

    def test_a_place_the_camera_does_not_face_is_out(self):
        with camera_at(0.5, -0.2, 0.60):
            v = aimed_look.in_view(None, CAM, [0.5, 0.25, 0.20], 0.06)       # (0.45 m to the side)
        self.assertFalse(v["centre_in"] or v["whole"])
        with camera_at(0.5, -0.2, 0.10):
            v = aimed_look.in_view(None, CAM, [0.5, -0.2, 0.20], 0.06)       # (above the camera: behind it)
        self.assertFalse(v["centre_in"])
        self.assertIsNone(v["centre_px"])

    def test_clipped_and_off(self):
        self.assertFalse(aimed_look.clipped([100, 100, 300, 300], (480, 640)))
        self.assertTrue(aimed_look.clipped([2, 100, 300, 300], (480, 640)))
        self.assertTrue(aimed_look.clipped([100, 100, 300, 477], (480, 640)))
        self.assertAlmostEqual(aimed_look.off_m([0.53, -0.16], [0.50, -0.20]), 0.05)


class AimedBowl(unittest.TestCase):
    """cli.detect(aimed=True): the bowl measured again from over the look's place, the look checked."""

    def detect(self, refined: list, view=None, trusted="meal_look (wrist look skipped)", aimed=True,
               source="meal_look", remeasure=False, **keys):
        travels, calls = [], []
        it = iter(refined)

        def refine(robot, arm, **kw):
            calls.append(kw)
            got = next(it)
            if isinstance(got, Exception):
                raise got
            return got
        arm = types.SimpleNamespace(travel=lambda q, l, **k: travels.append(l), q=lambda: [0.0] * 7)
        robot = types.SimpleNamespace(camera_model=lambda role: types.SimpleNamespace(colour=CAM))
        view = dict(centre_in=True, whole=True, frac=1.0, centre_px=[320, 240], off_px=0.0) if view is None else view
        with setting(dict({"meal.remeasure.max_off_m": 0.10, "meal.remeasure.recentre_m": 0.03}, **keys)), \
                mock.patch.object(cli.scene, "workspace", lambda: dict(
                    bowl_xy=[0.5, -0.2], table_z=0.155, bowl_top_z=0.235, bowl_radius=0.045, source=source,
                    when="now")), \
                mock.patch.object(cli.scene, "overlook_joints", lambda arm: [0.0] * 7), \
                mock.patch.object(cli, "home_tilt_cap", lambda *a: None), \
                mock.patch.object(aimed_look, "in_view", lambda *a, **k: view), \
                mock.patch("rammp_feeding.record.event", lambda *a, **k: None), \
                mock.patch.object(scene_camera, "skip_wrist_look", lambda: trusted), \
                mock.patch.object(scene_camera, "refine", refine):
            cli.detect(robot, arm, aimed=aimed, remeasure=remeasure)
        return travels, calls

    def test_a_guessed_place_or_a_rescan_takes_the_nearest_bowl_however_far(self):
        far = [dict(refine_moved_mm=111.0, refine_clipped=False), dict(refine_moved_mm=111.0, refine_clipped=False)]
        for kw in (dict(source="site"), dict(source="scene_fallback"), dict(remeasure=True),
                   {"meal.remeasure.max_off_m": 0.0}):
            travels, calls = self.detect(list(far), trusted=None, **kw)
            self.assertEqual([c["max_off_m"] for c in calls], [None, None], kw)        # (no limit: as before)
            self.assertEqual(travels, ["to look at the bowl", "re-centring over the bowl", "to food_detect_start"], kw)
        _, calls = self.detect(list(far), source="fork_look")                          # (a look measured it: held)
        self.assertEqual(calls[0]["max_off_m"], 0.10)

    def test_measured_again_though_the_reading_is_trusted(self):
        travels, calls = self.detect([dict(refine_moved_mm=4.0, refine_clipped=False)])
        self.assertEqual(travels, ["to look at the bowl", "to food_detect_start"])
        self.assertEqual(calls, [dict(max_off_m=0.10, edge_px=6.0)])           # (another bowl is never taken)

    def test_not_aimed_a_trusted_reading_is_one_move_as_before(self):
        travels, calls = self.detect([], aimed=False)
        self.assertEqual((travels, calls), (["to look at the bowl"], []))

    def test_found_off_the_looks_place_recentred_and_measured_again(self):
        travels, calls = self.detect([dict(refine_moved_mm=52.0, refine_clipped=False),
                                      dict(refine_moved_mm=53.0, refine_clipped=False)])
        self.assertEqual(travels, ["to look at the bowl", "re-centring over the bowl", "to food_detect_start"])
        self.assertEqual(len(calls), 2)

    def test_cut_by_the_edge_recentred_and_whole_the_second_time(self):
        travels, calls = self.detect([dict(refine_moved_mm=8.0, refine_clipped=True),
                                      dict(refine_moved_mm=9.0, refine_clipped=False)])
        self.assertEqual(travels, ["to look at the bowl", "re-centring over the bowl", "to food_detect_start"])

    def test_still_cut_after_recentring_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "only part of the bowl"):
            self.detect([dict(refine_moved_mm=8.0, refine_clipped=True), dict(refine_moved_mm=9.0, refine_clipped=True)])

    def test_the_camera_not_over_the_place_is_refused_before_a_frame(self):
        refined = [dict(refine_moved_mm=0.0, refine_clipped=False)]
        with self.assertRaisesRegex(RuntimeError, "not over the bowl's place"):
            self.detect(refined, view=dict(centre_in=False, whole=False, frac=0.0, centre_px=None, off_px=None))
        self.assertEqual(len(refined), 1)                                     # (refine never asked)

    def test_no_bowl_near_the_place_is_refines_refusal(self):
        miss = RuntimeError("the wrist camera sees no bowl (1 candidates: 180 mm from where the first look placed it)")
        with mock.patch.object(cli, "_refine_or_shift", side_effect=miss):
            with self.assertRaisesRegex(RuntimeError, "sees no bowl"):
                self.detect([])


class RefineNearThePlace(unittest.TestCase):
    """scene_camera.refine(max_off_m): of the bowls the wrist camera sees, one further than max_off_m from the first
    look's place is not taken; the one taken says whether the picture's edge cuts it."""

    def setUp(self):
        self.f = state_dir() / "scene_state.json"
        self.keep = self.f.read_text() if self.f.exists() else None
        self.addCleanup(lambda: self.f.write_text(self.keep) if self.keep is not None else self.f.unlink(missing_ok=True))
        self.f.write_text(json.dumps(dict(bowl_xy=[0.5, -0.2], table_z=0.155, bowl_top_z=0.235, rim_radius_m=0.045,
                                          source="meal_look", t=0.0)))

    def refine(self, bowls: list, **kw):
        """bowls: (xy, box) per detection, in order."""
        dets = [types.SimpleNamespace(mask=np.zeros((480, 640), bool), box=list(box)) for _, box in bowls]
        fits = {tuple(box): dict(box=list(box), bowl_xy=list(xy), table_z=0.155, bowl_top_z=0.235, rim_radius_m=0.045)
                for xy, box in bowls}
        cam = types.SimpleNamespace(frame=lambda after=None: (0.0, np.zeros((480, 640, 3), np.uint8)),
                                    depth_median=lambda *a, **k: np.zeros((480, 640)))
        model = types.SimpleNamespace(depth_points=lambda D: np.array([[0.0, 0.0, 1.0]]),
                                      pixel=lambda p: (np.array([320.0]), np.array([240.0])))
        robot = types.SimpleNamespace(cameras={"camera": cam}, camera_model=lambda role: model)
        with mock.patch.object(scene, "camera_pose", lambda arm, q=None: (np.zeros(3), np.eye(3))), \
                mock.patch.object(scene_camera, "_detect_bowls", lambda *a: dets), \
                mock.patch.object(scene_camera, "bowl_at", lambda mask, box, *a, **k: dict(fits[tuple(box)])), \
                mock.patch.object(scene_camera, "_holder_xy", lambda: None), \
                mock.patch.object(scene_camera.record, "save_image", lambda *a, **k: None), \
                mock.patch.object(scene_camera.record, "event", lambda *a, **k: None):
            return scene_camera.refine(robot, None, **kw)

    def test_the_bowl_near_the_place_is_taken_and_whole(self):
        st = self.refine([((0.52, -0.21), (200, 150, 420, 370))], max_off_m=0.10)
        self.assertEqual(st["bowl_xy"], [0.52, -0.21])
        self.assertFalse(st["refine_clipped"])

    def test_a_bowl_far_from_the_place_is_another_thing(self):
        with self.assertRaisesRegex(RuntimeError, "sees no bowl .*180 mm from where the first look placed the bowl"):
            self.refine([((0.68, -0.20), (200, 150, 420, 370))], max_off_m=0.10)
        st = self.refine([((0.68, -0.20), (200, 150, 420, 370))])              # (no limit: taken, as before)
        self.assertEqual(st["bowl_xy"], [0.68, -0.20])

    def test_of_two_the_one_at_the_place(self):
        st = self.refine([((0.75, -0.20), (10, 150, 120, 370)), ((0.51, -0.20), (200, 150, 420, 370))], max_off_m=0.10)
        self.assertEqual(st["bowl_xy"], [0.51, -0.20])

    def test_a_bowl_cut_by_the_pictures_edge_says_so(self):
        st = self.refine([((0.52, -0.21), (2, 150, 220, 370))], max_off_m=0.10)
        self.assertTrue(st["refine_clipped"])


class Holder(unittest.TestCase):
    """The fork's pick in a meal: an opening found from the close look must be near the place the look aims at; not
    found there, a wider look aimed at the same place comes before the captured fork_look."""

    def near_find(self, found, aim):
        r = types.SimpleNamespace(arm=types.SimpleNamespace(tool=lambda: (np.zeros(3), np.eye(3))), robot=None,
                                  out=None, h=None, near_aim=aim)
        with mock.patch.object(fork.sensing, "now", lambda: types.SimpleNamespace(opening=lambda *a: found)), \
                mock.patch.object(fork.record, "event", lambda *a, **k: None):
            return fork._near_find(r), r

    def test_an_opening_at_the_aim_is_taken(self):
        ok, r = self.near_find(HOLE, np.array([0.59, -0.016, 0.278]))          # (20 mm: the look's outline's middle)
        self.assertTrue(ok)
        self.assertIs(r.h, HOLE)

    def test_an_opening_far_from_the_aim_is_not_the_holder(self):
        ok, r = self.near_find(HOLE, np.array([0.45, 0.10, 0.278]))            # (198 mm away)
        self.assertFalse(ok)
        self.assertIsNone(r.h)

    def test_no_aim_known_as_before(self):
        ok, r = self.near_find(HOLE, None)
        self.assertTrue(ok)

    def wider(self, found=True, step_ok=True, **keys):
        asked = []

        def step(r, above_m=None, label=""):
            asked.append((round(float(above_m), 3), label))
            return step_ok
        r = types.SimpleNamespace(arm=None, near=np.array([0.59, -0.016, 0.278]), near_ok=True, h=None)
        with setting(dict({"utensil.pick.near_look.camera_above_rim_m": 0.30,
                           "utensil.pick.near_look.wider_above_rim_m": 0.45}, **keys)), \
                mock.patch.object(fork, "near_look_step", step), \
                mock.patch.object(fork, "_near_find", lambda r_: found), \
                mock.patch.object(fork.record, "event", lambda *a, **k: None):
            return fork._wider_look(r), asked

    def test_the_wider_look_is_higher_over_the_same_place(self):
        ok, asked = self.wider()
        self.assertTrue(ok)
        self.assertEqual(asked, [(0.45, "to a wider look over the fork's holder")])

    def test_no_wider_look_where_it_is_no_higher_or_off(self):
        self.assertEqual(self.wider(**{"utensil.pick.near_look.wider_above_rim_m": 0.32}), (False, []))
        self.assertEqual(self.wider(**{"utensil.pick.near_look.wider_above_rim_m": 0.0}), (False, []))

    def test_the_wider_look_refused_or_empty_is_not_found(self):
        self.assertFalse(self.wider(step_ok=False)[0])
        self.assertFalse(self.wider(found=False)[0])


if __name__ == "__main__":
    unittest.main()
