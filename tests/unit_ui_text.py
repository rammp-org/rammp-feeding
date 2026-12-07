"""Feeding's panel texts (rammp_feeding/ui_text.py), offline and in the image: each error code in plain words with
where the fork is and what to do, the raw message never shown for a known code, the question between bites, the
Done notices. In the image (CI) with the engine library's own capability_ui.wording; offline with a stand-in that
keeps its contract (explain: (what happened, what to do); failure_text: the sentences joined).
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

CODES = ("not_set_up", "robot_unavailable", "bowl_not_found", "perception_failed", "no_pickable_piece",
         "pickup_failed", "delivery_failed", "no_bite", "presentation_refused", "move_failed", "fork_not_found",
         "fork_pickup_failed", "fork_putdown_failed", "not_lined_up", "bowl_out_of_reach", "fork_out_of_reach",
         "pickup_retry", "delivery_retry")


class Failure(unittest.TestCase):
    def test_every_code_the_engine_raises_has_words_or_the_shared_rules(self):
        raw = "acquire REFUSED before the plunge starts (precheck: joint_6 3.1 deg from its limit)"
        for code in CODES:
            text = ui_text.failure(code, raw)
            self.assertTrue(text and text.endswith("."), (code, text))
            if code in ui_text.WORDS:
                self.assertNotIn("REFUSED", text, code)          # (the raw message: the log's, not the panel's)

    def test_the_fork_held_says_the_put_back_and_not_try_again(self):
        text = ui_text.failure("delivery_failed", "swing STOPPED", fork_held=True, food_on_fork=True)
        self.assertIn("couldn't bring the food", text)
        self.assertIn("The food is still on the fork.", text)
        self.assertIn("tap Put the fork back", text)
        self.assertNotIn("Check where the arm is", text)

    def test_a_known_message_says_more_than_its_code(self):
        text = ui_text.failure("robot_unavailable", "the planner refused the world /feeding/planner_world.yaml: "
                                                    "no such file")
        self.assertIn("couldn't load the feeding area's obstacles", text)
        text = ui_text.failure("fork_pickup_failed", "lift held in the stand: let go -- retry pick_up_fork")
        self.assertIn("The fork is back in its holder. Try again.", text)

    def test_an_unknown_code_falls_back_on_the_shared_rules(self):
        text = ui_text.failure("move_failed", "something odd happened")
        self.assertTrue(text.endswith("Check where the arm is before the next try."), text)   # (no rule: ours)
        if REAL:                                                       # a rule's own next step, where it has one
            text = ui_text.failure("move_failed", "the arm is e-stopped")
            self.assertEqual(text, "The emergency stop is pressed, so the arm can't move. Release the emergency stop, "
                                   "then try again.")

    def test_not_lined_up_says_which_way_to_move_the_chair(self):
        """The line-up out of time (rammp_feeding/reach.py, engine._line_up): what the user was last told, then the
        put-back (the fork is held through a meal's line-up)."""
        raw = ("not in reach within 300 s (last told: Move closer, about 5 cm) -- %sMove closer, about 5 cm"
               % ui_text.TOLD)
        text = ui_text.failure("not_lined_up", raw, fork_held=True)
        self.assertEqual(text, "The bowl is out of the arm's reach from where the chair is. Move closer, about 5 cm. "
                               "The fork is still in the gripper. When the arm is clear, tap Put the fork back.")
        self.assertNotIn("300 s", text)
        text = ui_text.failure("not_lined_up", raw)
        self.assertTrue(text.endswith("Move closer, about 5 cm. Then start the meal again."), text)

    def test_the_fork_held_says_where_the_arm_is_and_what_the_put_back_does(self):
        """Snorlax 2026-12-05: after a failed bite the user did not know what Put the fork back would do. The panel says
        where the arm is and what the button does from there (engine._away_from_user: from near the user, back over
        the bowl first)."""
        raw = "back to the delivery look REFUSED: the force on the tool still varies after 300.0 s"
        text = ui_text.failure("move_failed", raw, fork_held=True, food_on_fork=False, near_user=True)
        self.assertTrue(text.endswith("The fork is still in the gripper, near you. Put the fork back: the arm moves "
                                      "back over the bowl, then returns the fork to its holder."), text)
        text = ui_text.failure("delivery_failed", "swing STOPPED", fork_held=True, food_on_fork=True, near_user=False)
        self.assertEqual(text, "The arm couldn't bring the food to you. The food is still on the fork. The fork is "
                               "still in the gripper. Put the fork back: the arm returns the fork to its holder.")
        self.assertNotIn("near you", ui_text.failure("delivery_failed", "x", fork_held=False, near_user=True))

    def test_the_bowl_found_but_out_of_reach_is_not_bowl_not_found(self):
        raw = ("the move over the bowl refused (to food_detect_start: cuRobo found no collision-free path: "
               "GOAL_IN_LIMIT_MARGIN) -- %sMove closer, about 5 cm" % ui_text.TOLD)
        text = ui_text.failure("bowl_out_of_reach", raw, fork_held=True, near_user=False)
        self.assertEqual(text, "The bowl was found, but the arm can't get over it from where the chair is. Move "
                               "closer, about 5 cm. The fork is still in the gripper. Put the fork back: the arm "
                               "returns the fork to its holder.")
        self.assertNotIn("wasn't found", text)

    def test_the_holder_too_far_says_the_chairs_move(self):
        raw = ("REFUSED, nothing moved toward the fork: its holder at (0.678, 0.021) is out of the arm's reach (no way "
               "in from the arm's or home's arm shape): Move closer, about 5 cm -- %sMove closer, about 5 cm" % ui_text.TOLD)
        text = ui_text.failure("fork_out_of_reach", raw)
        self.assertEqual(text, "The fork's holder is too far for the arm from where the chair is. Move closer, about 5 "
                               "cm. Then start the meal again.")

    def test_stopped_note(self):
        self.assertIsNone(ui_text.stopped_note(False, False))
        self.assertIn("Put the fork back", ui_text.stopped_note(True, False))
        self.assertTrue(ui_text.stopped_note(True, True).startswith("The food is still on the fork."))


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
            ("presentation_refused", None): ("The arm couldn't bring the food close enough to your mouth. The arm "
                                             "can't tell whether the food is still on the fork.", "same"),
            ("presentation_refused", False): ("The arm couldn't bring the food close enough to your mouth. The fork "
                                              "looks empty.", "new"),
            ("declined", None): ("No open mouth was seen. The food is still on the fork.", "same"),
            ("not_now", None): ("OK, not now. The food is still on the fork.", "same"),
            ("early_food", True): ("The arm stopped near your mouth. The food looks to be still on the fork.", "same"),
            ("no_pickable_piece", None): ("There is food in the bowl, but no piece the fork can pick up.", "new"),
        }
        for (ended, food), (said, default) in cases.items():
            self.assertEqual(ui_text.bite_choice(ended, food), (said + tail, default), (ended, food))
        self.assertTrue(ui_text.bite_question({"declined": True}).startswith("No open mouth"))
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
