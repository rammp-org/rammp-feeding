"""What feeding's panels on the UI say: Done, Stopped, what went wrong, and the meal's question between bites, in
plain words, with the state the fork and the food are left in and what to do next. The log and the run record keep
the raw message (engine.py logs it, and its action_result event records it); the panel never shows stage names,
parameter names or the raw text of a known error.

Box opening's ui_text.py is the pattern: (what happened, the state left in, what to do) per error code, the shared
wording (capability_ui.wording: the arm driver's and the planner's own failures in plain words) for the rest.

Text only: nothing here decides anything. No ROS imports; capability_ui is imported when a text is made (the image
has it; the offline tests stand one in).
"""

from __future__ import annotations

PUT_BACK = "Put the fork back"            # finish_feeding's label
FEED = "Feed a bite"                      # the meal's two buttons (engine.FEED_BUTTON, FINISH_BUTTON)
FINISH = "Done eating"

FORK_HELD = f"The fork is still in the gripper. When the arm is clear, tap {PUT_BACK}."
# the same with where the arm is (failure's near_user): what the put-back will do from there (engine._away_from_user)
FORK_HELD_NEAR = (f"The fork is still in the gripper, near you. {PUT_BACK}: the arm moves back over the bowl, then "
                  "returns the fork to its holder.")
FORK_HELD_AWAY = f"The fork is still in the gripper. {PUT_BACK}: the arm returns the fork to its holder."
FOOD_ON_FORK = "The food is still on the fork."
FOOD_UNKNOWN = "The arm can't tell whether the food is still on the fork."    # (presentation_refused: stopped on the
                                                                              # way in, the food maybe taken)
AGAIN = "Try again"                       # ... then the meal's three buttons (engine.AGAIN_BUTTON, NEW_BUTTON)
NEW = "New bite"
CHECK_ARM = "Check where the arm is before the next try."

# error_code (engine.error_code and the engine's own EngineErrors) -> (what happened, the state left in, what to do).
# None: not said. Where the fork is comes from the fork's own state (failure's `fork_held`), never from here.
WORDS = {
    "not_set_up": ("Feeding isn't set up on this robot yet: a calibration or a setting is missing.", None,
                   "Ask the team to finish the setup."),
    "robot_unavailable": ("Part of the robot's software didn't respond: the arm, the planner or a camera.", None,
                          "Check they are running, then try again."),
    "bowl_not_found": ("The bowl wasn't found.", None,
                       "Make sure the bowl is on the table in view of the camera, then try again."),
    "perception_failed": ("The camera couldn't make out the food.", None, "Try again."),
    "no_pickable_piece": ("There is food in the bowl, but no piece the fork can pick up.", None,
                          "Move the food toward the middle of the bowl, then try again."),
    "pickup_failed": ("The fork couldn't pick up a piece of food.", None, CHECK_ARM),
    "delivery_failed": ("The arm couldn't bring the food to you.", None, CHECK_ARM),
    "no_bite": ("No bite was felt.", FOOD_ON_FORK, None),
    "presentation_refused": ("The arm couldn't bring the food close enough to your mouth.", FOOD_UNKNOWN, None),
    "fork_not_found": ("The fork's holder wasn't found.", "Nothing was picked up.",
                       "Check the fork is in its holder in view of the camera, then try again."),
    "fork_pickup_failed": ("The fork couldn't be picked up.", None, CHECK_ARM),
    "fork_putdown_failed": ("The fork couldn't be put back in its holder.", None, CHECK_ARM),
    # the line-up ran out, or had no UI to guide anyone (rammp_feeding/reach.py): what the user was last told is said
    # too (failure: after TOLD in the raw message)
    "not_lined_up": ("The bowl is out of the arm's reach from where the chair is.", None,
                     "Then start the meal again."),
    # the bowl found, then the move over it refused (cli.detect): the chair's move as the line-up words it
    "bowl_out_of_reach": ("The bowl was found, but the arm can't get over it from where the chair is.", None,
                          "Then start the meal again."),
}
TOLD = "the user was told: "              # (engine._line_up's raw message: what the line-up said last, after this)

# A raw message that says more than its code: (pattern, what happened, what to do). The first match wins.
SAYS = (
    # the planner could not read our world (rammp-deployments #228: the task_worlds folder and RAMMP_SET)
    ("the planner refused the world", "The planner couldn't load the feeding area's obstacles.",
     "Check the planner can read feeding's world file (docs/ui_runbook.md), then try again."),
    # fork.LiftRecovered: the pick let the fork go back into its holder by itself
    ("retry pick_up_fork", "The fork stuck in its holder, so the arm let go of it.",
     "The fork is back in its holder. Try again."),
    ("the gripper already holds the fork", "The fork is already in the gripper.", f"Tap {PUT_BACK} first."),
    ("the fork is not in the gripper", "The fork isn't in the gripper.", None),
    ("the fingers read as not holding", "The fingers don't seem to be holding the fork.",
     "Check the fork, then try again."),
)

# Within a meal: a bite that ended one of these ways leaves the arm where the next bite starts from, so the meal goes
# on (the next Feed a bite presents the food still on the fork, or looks again); any other failure ends the meal.
BITE_RETRY_CODES = ("no_bite", "presentation_refused", "no_pickable_piece")

QUESTION = "Ready for the next bite?"
# after a bite that did not end with a bite taken: what each button does next (bite_question)
AGAIN_FOOD = "the arm brings the same food to you again"
AGAIN_LOOK = "the arm looks for a piece in the bowl again"
DONE_NEXT = "the arm puts the fork back in its holder"


def _words():
    from capability_ui import wording
    return wording


def failure(error_code, message, fork_held=False, food_on_fork=False, near_user=None):
    """The failed notice for an EngineError (`error_code`, its raw `message`): the code's own words, a known message's
    own, else the shared rules' plain words for the raw message (an e-stop, a planner failure); then where the fork
    and the food are, and what to do. near_user (the fork held): True, the arm at the user's side of a delivery; False,
    away from them; None, not known -- what Put the fork back will do from there."""
    W = _words()
    reason, state, todo = WORDS.get(error_code, (None, None, None))
    text = str(message or "")
    for pattern, said, own_todo in SAYS:
        if pattern in text:
            reason, todo = said, own_todo
            break
    if reason is None:
        reason, rule_todo = W.explain(text)
        todo = todo or rule_todo or CHECK_ARM
    if error_code in ("not_lined_up", "bowl_out_of_reach") and TOLD in text:   # which way to move the chair, as
                                                                               # the line-up words it
        state = text.split(TOLD, 1)[1].strip()
    if fork_held:
        # the meal is over and a new one is not offered while the fork is held: the one next step is the put-back
        if food_on_fork and state != FOOD_ON_FORK:
            state = " ".join(p for p in (state, FOOD_ON_FORK) if p)
        todo = FORK_HELD if near_user is None else FORK_HELD_NEAR if near_user else FORK_HELD_AWAY
    elif state in (FOOD_ON_FORK, FOOD_UNKNOWN):
        state = None                                   # (the fork, and the food on it, are back in the holder)
    return W.failure_text(reason, state, todo)


def stopped_note(fork_held=False, food_on_fork=False):
    """What RunUI's "Stopped. The arm is holding still where it was." adds: the fork and the food."""
    parts = [FOOD_ON_FORK] if food_on_fork and fork_held else []
    if fork_held:
        parts.append(FORK_HELD)
    return " ".join(parts) or None


def bite_question(last=None):
    """The question between bites; `last` says how the last bite went when it did not end with a bite taken: a result
    dict (declined: no open mouth) or an EngineError code and message (BITE_RETRY_CODES)."""
    if last is None:
        return f"{QUESTION} Tap {FEED} or {FINISH}."
    if isinstance(last, dict):
        said, again = "No open mouth was seen. The food is still on the fork.", AGAIN_FOOD
    else:
        code, message = last
        reason, state, _ = WORDS.get(code, (str(message), None, None))
        said = " ".join(p for p in (reason, state) if p)
        if state == FOOD_UNKNOWN:
            return (f"{said} The arm is back over the bowl. Tap {AGAIN} (the arm brings the fork to you again as it "
                    f"is), {NEW} (the arm picks up another piece first), or {FINISH} ({DONE_NEXT}).")
        again = AGAIN_FOOD if state == FOOD_ON_FORK else AGAIN_LOOK
    return f"{said} The arm is back over the bowl. Tap {FEED} to try again ({again}), or {FINISH} ({DONE_NEXT})."


def done(action_id, result):
    """The Done notice for an action's `result`."""
    result = result or {}
    if action_id == "finish_feeding":
        if result.get("already_on_stand"):
            return "The fork was already back in its holder. Nothing moved."
        return "The fork is back in its holder."
    if action_id == "start_meal":
        if not result.get("put_down"):
            return "The meal ended before it started: the fork wasn't picked up."
        n = int(result.get("bites", 0))
        bites = "no bites" if n == 0 else "1 bite" if n == 1 else f"{n} bites"
        empty = "The bowl is empty. " if result.get("bowl_empty") else ""
        return f"{empty}The meal is finished ({bites}). The fork is back in its holder."
    return "Done."
