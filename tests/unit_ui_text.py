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
         "fork_pickup_failed", "fork_putdown_failed", "not_lined_up")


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

    def test_stopped_note(self):
        self.assertIsNone(ui_text.stopped_note(False, False))
        self.assertIn("Put the fork back", ui_text.stopped_note(True, False))
        self.assertTrue(ui_text.stopped_note(True, True).startswith("The food is still on the fork."))


class MealTexts(unittest.TestCase):
    def test_the_question_between_bites(self):
        self.assertEqual(ui_text.bite_question(), "Ready for the next bite? Tap Feed a bite or Done eating.")
        self.assertIn("No open mouth", ui_text.bite_question({"declined": True}))
        q = ui_text.bite_question(("no_bite", "no bite was felt; the food is still on the fork"))
        self.assertTrue(q.startswith("No bite was felt. The food is still on the fork."), q)
        self.assertTrue(q.endswith("Tap Feed a bite to try again, or Done eating."), q)

    def test_done(self):
        self.assertEqual(ui_text.done("start_meal", {"bites": 3, "put_down": True}),
                         "The meal is finished (3 bites). The fork is back in its holder.")
        self.assertIn("The bowl is empty.", ui_text.done("start_meal", {"bites": 1, "bowl_empty": True,
                                                                       "put_down": True}))
        self.assertIn("wasn't picked up", ui_text.done("start_meal", {"stopped_after": "hover"}))
        self.assertIn("already", ui_text.done("finish_feeding", {"put_down": True, "already_on_stand": True}))


if __name__ == "__main__":
    unittest.main()
