"""Feeding's panel texts (rammp_feeding/ui_text.py), offline and in the image: from 0.8.54 every failure, refusal,
Stop and retry question in five lines (what happened, Source from the fixed list, During with the fork held and near
the user said, Details with the key numbers, what to do) for every code the engine can return; the question between
bites, the Done notices. (capability_ui.wording is no longer used for the failure panel; the stand-in below is kept
for an image without it.) The raw message whole in the log and the result: tests/unit_engine.py.
(python3 tests/unit_ui_text.py)"""

from __future__ import annotations

import sys
import types
import unittest

try:
    from capability_ui import wording  # noqa: F401  (the image)
    REAL = True
except ImportError:
    REAL = False

    def _sentence(t):
        t = " ".join(str(t or "").split())
        return t if not t or t.endswith((".", "!", "?")) else t + "."

    stub = types.ModuleType("capability_ui.wording")
    stub.explain = lambda raw: (_sentence(str(raw)[:1].upper() + str(raw)[1:]), None)
    stub.failure_text = lambda r, s=None, t=None: " ".join(_sentence(p) for p in (r, s, t) if p)
    pkg = sys.modules.setdefault("capability_ui", types.ModuleType("capability_ui"))
    pkg.wording = stub
    sys.modules["capability_ui.wording"] = stub

try:                                           # (the image: the installed package; here: this checkout's)
    import rammp_feeding  # noqa: F401
except ImportError:
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from rammp_feeding import ui_text  # noqa: E402

# Every code the engine can return (engine.error_code, the engine's own EngineErrors, the bite's retry codes, and
# "exception": a bug), with a raw message as the engine writes it (from the 2026-12-07/08 robot runs where there is one).
SAMPLES = {
    "not_set_up": "unreadable: kit.yaml",
    "contact_stop": "the bite: the arm driver stopped the arm on contact (joint 6, |r| 4.3 N.m over its 4.0 N.m threshold) -- it floats, NOT holding its position (it can sink slowly), latched until /clear_faults",
    "no_session_token": "no session token in the goal: the screen would not show this meal; press Start again",
    "cup_held": "REFUSED, nothing moved: the gripper holds the drink's cup (drink_state.json, since 21:04:10) -- put "
                "it down first",
    "robot_unavailable": "no fresh /joint_states in 2.0 s -- is the arm node running?",
    "bowl_not_found": "SAM3 found no bowl",
    "perception_failed": "no food mask in 3 frames",
    "pickup_retry": "acquire: plunge STOPPED: 9.4 N back against the way it goes (at most 8.0), in the food",
    "pickup_empty": "the fork came up empty 3 time(s) (wiggle: empty)",
    "delivery_retry": "swing: to the delivery look: cuRobo found no collision-free path: IK_FAIL",
    "no_pickable_piece": "food is left in the bowl but no piece can be picked up",
    "pickup_failed": "acquire REFUSED before the plunge starts (precheck: joint_6 3.1 deg from its limit)",
    "delivery_failed": "back off STOPPED: the fork is held (6.0 N) and was not let go in 300 s "
                       "(delivery.back_off_settle_s) -- the arm stays here",
    "no_bite": "no bite was felt; the food is still on the fork",
    "presentation_refused": "the arm could not present the food at the mouth; whether the food is still on the fork is "
                            "not known",
    "fork_not_found": "the blue finder found no opening: no candidate: no dark opening inside the blue",
    "fork_pickup_failed": "into the opening STOPPED: joint 2 torque stepped -17.77 -> -20.90 N.m -- something is in "
                          "contact -- the fingers met the block: off its opening? check the stand and the opening's "
                          "centre (find-fork); nothing else moved",
    "fork_putdown_failed": "into the stand: the arm driver ended it (-11 CONTACT_STOP) -- its own contact stop tripped",
    "move_failed": "back to the delivery look REFUSED: the force on the tool still varies after 300.0 s",
    "chair_moved": "the chair has moved 52 mm and turned 0.4 deg since the fork was picked (the base's odometry; at "
                   "most 10 mm, 1.0 deg: utensil.pick.base_moved) -- its holder is not where the put-back would go; the "
                   "put-back refused before it moved",
    "not_lined_up": "not in reach within 300 s (last told: Move closer, about 5 cm) -- %sMove closer, about 5 cm"
                    % ui_text.TOLD,
    "bowl_out_of_reach": "the move over the bowl refused (to look at the bowl: cuRobo found no collision-free path: "
                         "GOAL_IN_LIMIT_MARGIN: goal: arm_joint_6 is 0.031 rad from its position limit [-2.090, 2.090], "
                         "inside joint_limit_margin_rad 0.100): the bowl at (0.638, -0.212) is out of the arm's reach "
                         "(food_detect_start takes joint 6 to -118.0 deg, 1.77 deg from its limit: inside the planner's "
                         "joint-limit margin (5.73 deg, planner.joint_limit_margin_rad)): Move closer, about 5 cm -- "
                         "%sMove closer, about 5 cm" % ui_text.TOLD,
    "fork_out_of_reach": "REFUSED, nothing moved toward the fork: its holder at (0.750, 0.190) is out of the arm's "
                         "reach (no way in from the arm's or home's arm shape with its ends 5.8 deg from every joint's "
                         "limit (the planner's joint-limit margin)): The arm cannot reach the bowl from here -- "
                         "%sThe arm cannot reach the bowl from here" % ui_text.TOLD,
    "exception": "'NoneType' object has no attribute 'xyz'",
}
STAGES = {"bowl_not_found": "locate", "fork_not_found": "find", "fork_out_of_reach": "find", "pickup_retry": "acquire",
          "bowl_out_of_reach": "detect", "delivery_failed": "deliver", "fork_pickup_failed": "grasp"}
LABELS = set(ui_text.SOURCES.values())


def parts(text):
    lines = text.split("\n")
    return lines


class Failure(unittest.TestCase):
    def check(self, code, text, held=False, near=False):
        lines = parts(text)
        self.assertEqual(len(lines), 5, (code, text))
        happened, source, during, details, todo = lines
        self.assertTrue(happened.endswith((".", "?")) and len(happened) > 5, (code, happened))
        self.assertTrue(source.startswith("Source: "), (code, source))
        self.assertIn(source[len("Source: "):], LABELS, (code, source))
        self.assertTrue(during.startswith("During: "), (code, during))
        self.assertTrue(details.startswith("Details: ") and len(details) > len("Details: "), (code, details))
        self.assertTrue(todo.endswith((".", "?")) and len(todo) > 5, (code, todo))
        if held:
            self.assertIn(ui_text.FORK_STILL, during, code)                 # (safety: always said)
            self.assertIn(ui_text.PUT_BACK, todo, code)
        if near:
            self.assertIn("near you", during, code)
        self.assertNotIn("REFUSED", happened + todo)                       # (the raw message: the team's lines only)
        self.assertNotIn(" -- ", details, code)

    def test_every_code_has_the_five_lines(self):
        self.assertEqual(set(SAMPLES) - {"exception"}, set(ui_text.WORDS), "a code without words, or a sample")
        for code, raw in SAMPLES.items():
            error = AttributeError(raw) if code == "exception" else None
            for held, near in ((False, None), (True, True), (True, False), (True, None)):
                text = ui_text.failure(code, raw, fork_held=held, food_on_fork=held, near_user=near,
                                       stage=STAGES.get(code, "acquire"), error=error)
                self.check(code, text, held=held, near=bool(near) and held)

    def test_the_source_comes_from_where_it_was_raised_not_the_words(self):
        PlanError = type("PlanError", (RuntimeError,), {})
        LiftRecovered = type("LiftRecovered", (RuntimeError,), {})
        self.assertEqual(ui_text.source_of("move_failed", PlanError("anything at all")), "planner")
        self.assertEqual(ui_text.source_of("fork_pickup_failed", LiftRecovered("x")), "torque_guard")
        self.assertEqual(ui_text.source_of("move_failed", ui_text.tag(RuntimeError("cuRobo IK_FAIL"), "force_guard")),
                         "force_guard")                                    # (its own tag first, whatever it says)
        try:                                                               # (the cause's tag, through an EngineError)
            try:
                raise ui_text.tag(RuntimeError("x"), "arm_driver")
            except RuntimeError as e:
                raise ValueError("wrapped") from e
        except ValueError as wrapped:
            self.assertEqual(ui_text.source_of("move_failed", wrapped), "arm_driver")
        self.assertEqual(ui_text.source_of("cup_held"), "held_record")
        self.assertEqual(ui_text.source_of("move_failed", RuntimeError("cuRobo GOAL_IN_LIMIT_MARGIN")), "unknown")
        self.assertEqual(ui_text.source_of("move_failed", None, "perceive"), "camera")
        for code in SAMPLES:
            self.assertIn(ui_text.source_of(code), ui_text.SOURCES)

    def test_the_details_keep_the_numbers_that_matter(self):
        text = ui_text.failure("bowl_out_of_reach", SAMPLES["bowl_out_of_reach"], stage="detect")
        details = parts(text)[3]
        self.assertIn("GOAL_IN_LIMIT_MARGIN", details)
        self.assertIn("joint 6 would be 1.77 deg from its limit (needs 5.73 deg, planner.joint_limit_margin_rad)",
                      details)
        self.assertIn("code bowl_out_of_reach", details)
        self.assertEqual(parts(text)[4], "Move closer, about 5 cm, then start the meal again.")
        details = parts(ui_text.failure("delivery_failed", SAMPLES["delivery_failed"]))[3]
        self.assertIn("force 6.0 N", details)
        self.assertIn("waited 300 s (delivery.back_off_settle_s)", details)
        self.assertEqual(details.count("delivery.back_off_settle_s"), 1)
        details = parts(ui_text.failure("fork_pickup_failed", SAMPLES["fork_pickup_failed"]))[3]
        self.assertIn("joint 2 torque jumped -17.77 to -20.90 N.m", details)

    def test_the_cup_held_refusal(self):
        """2026-12-08: start_meal refused with the cup's record saying held: nothing moved, the held-object record
        with when, Put the drink down (no reset action exists on the screen: the team clears the record)."""
        text = ui_text.failure("cup_held", SAMPLES["cup_held"], stage="starting")
        happened, source, during, details, todo = parts(text)
        self.assertEqual(source, "Source: held-object record")
        self.assertIn("Nothing moved.", during)
        self.assertIn("drink_state.json, held since 21:04:10", details)
        self.assertIn("Put the drink down", todo)

    def test_an_unmapped_error_names_its_type_and_the_unknown_source(self):
        text = ui_text.failure("exception", "boom", stage="acquire", error=KeyError("boom"))
        happened, source, during, details, todo = parts(text)
        self.assertEqual(happened, ui_text.GENERIC)
        self.assertEqual(source, "Source: unknown (see the node log)")
        self.assertEqual(during, "During: picking up food.")
        self.assertIn("KeyError", details)

    def test_a_known_message_says_more_than_its_code(self):
        text = ui_text.failure("robot_unavailable", "the planner refused the world /feeding/planner_world.yaml: "
                                                    "no such file")
        self.assertIn("couldn't load the feeding area's obstacles", text)
        text = ui_text.failure("fork_pickup_failed", "lift held in the stand: let go -- retry pick_up_fork")
        self.assertIn("The fork is back in its holder. Try again.", text)

    def test_stopped_note(self):
        note = ui_text.stopped_note(True, True, stage="deliver", near_user=True)
        lines = parts(("Stopped. The arm is holding still where it was. " + note).strip())   # (RunUI.motion)
        self.assertEqual(len(lines), 5, lines)
        self.assertEqual(lines[1], "Source: " + ui_text.SOURCES["user"])
        self.assertIn("near you", lines[2])
        self.assertIn(ui_text.FORK_STILL, lines[2])
        self.assertIn(ui_text.FOOD_ON_FORK, lines[2])
        self.assertIn(ui_text.PUT_BACK, lines[4])
        lines = parts("Stopped. " + ui_text.stopped_note(False, False, stage="find"))
        self.assertEqual(len(lines), 5, lines)
        self.assertNotIn(ui_text.FORK_STILL, lines[2])


class MealTexts(unittest.TestCase):
    def test_the_question_between_bites(self):
        """Between bites the three choices are always the same; what the engine believes changes the sentence and
        the default only. The meal's first question keeps Feed a bite / Done eating."""
        self.assertEqual(ui_text.bite_choice(), ("Ready for the next bite? Tap Feed a bite or Done eating.", "feed"))
        tail = " The arm is back over the bowl. Tap New bite, Same bite again or Done eating."
        cases = {
            ("bite", None): ("Bite taken. Ready for the next one?", "new"),
            ("no_bite", None): ("No bite was felt. The food may still be on the fork.", "same"),
            ("no_bite", True): ("No bite was felt. The food looks to be still on the fork.", "same"),
            ("declined", None): ("No open mouth was seen. The food is still on the fork.", "same"),
            ("not_now", None): ("OK, not now. The food is still on the fork.", "same"),
            ("early_food", True): ("The arm stopped near your mouth. The food looks to be still on the fork.", "same"),
        }
        for (ended, food), (said, default) in cases.items():
            self.assertEqual(ui_text.bite_choice(ended, food), (said + tail, default), (ended, food))
        self.assertTrue(ui_text.bite_question({"declined": True}).startswith("No open mouth"))
        for ended in ("presentation_refused", "no_pickable_piece", "pickup_retry", "delivery_retry", "pickup_empty",
                      "something_new"):                                  # (a bite that failed: the five lines)
            for food in (None, True, False):
                text, default = ui_text.bite_choice(ended, food, SAMPLES.get(ended, "x"), 3, stage="acquire")
                lines = parts(text)
                self.assertEqual(len(lines), 5, (ended, text))
                self.assertIn(lines[1][len("Source: "):], LABELS)
                self.assertIn(ui_text.OVER_BOWL, lines[2])
                self.assertEqual(lines[4], ui_text.CHOICES)
        text, default = ui_text.bite_choice("presentation_refused", False)
        self.assertEqual(default, "new")
        self.assertIn("The fork looks empty.", text)
        self.assertIn("3 times", ui_text.bite_choice("pickup_retry", None, "x", 3)[0])
        self.assertLess(len(ui_text.AT_MOUTH), 90, ui_text.AT_MOUTH)

    def test_done(self):
        self.assertEqual(ui_text.done("start_meal", {"bites": 3, "put_down": True}),
                         "The meal is finished (3 bites). The fork is back in its holder.")
        self.assertIn("The bowl is empty.", ui_text.done("start_meal", {"bites": 1, "bowl_empty": True,
                                                                       "put_down": True}))
        self.assertIn("wasn't picked up", ui_text.done("start_meal", {"stopped_after": "hover"}))
        self.assertIn("already", ui_text.done("finish_feeding", {"put_down": True, "already_on_stand": True}))


if __name__ == "__main__":
    unittest.main()
