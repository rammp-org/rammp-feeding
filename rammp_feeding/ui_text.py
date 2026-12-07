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

from rammp_feeding.held_state import TELL as _HELD_TELL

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
CHECK_ARM = "Check where the arm is before the next try."

# error_code (engine.error_code and the engine's own EngineErrors) -> (what happened, the state left in, what to do).
# None: not said. Where the fork is comes from the fork's own state (failure's `fork_held`), never from here.
WORDS = {
    "not_set_up": ("Feeding isn't set up on this robot yet: a calibration or a setting is missing.", None,
                   "Ask the team to finish the setup."),
    "no_session_token": ("The screen wasn't linked to this action, so nothing moved.", None, "Try again."),
    "robot_unavailable": ("Part of the robot's software didn't respond: the arm, the planner or a camera.", None,
                          "Check they are running, then try again."),
    "bowl_not_found": ("The bowl wasn't found.", None,
                       "Make sure the bowl is on the table in view of the camera, then try again."),
    "perception_failed": ("The camera couldn't make out the food.", None, "Try again."),
    "pickup_retry": ("Couldn't pick that piece up.", None, None),
    "pickup_empty": ("Couldn't pick a piece up.", None, None),        # (the wiggle's tries ran out: its count said)
    "delivery_retry": ("Couldn't find a way to bring it to you from there.", None, None),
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
    # what is in the gripper (rammp_feeding/held_state.py: the orchestrator's, checked against the fingers): the meal
    # refused before anything moved
    "cup_held": ("The arm is holding the cup.", "Nothing moved.", "Put the cup down first, then start the meal."),
    "fork_held": ("The fork is already in the gripper.", "Nothing moved.", f"Tap {PUT_BACK} first."),
    "gripper_holds": ("The gripper is holding something else.", "Nothing moved.",
                      "Empty the gripper first, then start the meal."),
    "gripper_unclear": ("Something may be in the gripper.", "Nothing moved.",
                        "Take out whatever is in the gripper, then try again."),
    "no_held_record": ("There is no record of the arm holding the fork.", "Nothing moved.",
                       "Take out whatever is in the gripper by hand, then try again."),
    # the fork's holder found, too far to pick the fork from (fork.holder_reach): the chair's move, nothing moved
    "fork_out_of_reach": ("The fork's holder is too far for the arm from where the chair is.", "Nothing was picked up.",
                          "Then start the meal again."),
}
TOLD = "the user was told: "              # (engine._line_up's raw message: what the line-up said last, after this)

# A raw message that says more than its code: (pattern, what happened, what to do). The first match wins.
SAYS = (
    # the planner could not read our world (rammp-deployments #228: the task_worlds folder and RAMMP_SET)
    ("the planner refused the world", "The planner couldn't load the feeding area's obstacles.",
     "Check the planner can read feeding's world file (docs/ui_runbook.md), then try again."),
    # the planner refused our boxes over update_scene (planner.world_via update_scene)
    ("the planner refused the obstacles", "The planner couldn't load the feeding area's obstacles.",
     "Check the planner's log for why (docs/ui_runbook.md), then try again."),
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
BITE_RETRY_CODES = ("no_bite", "presentation_refused", "no_pickable_piece", "pickup_retry", "delivery_retry",
                    "pickup_empty")
# a bite that failed with the arm safe near the bowl, then back over it (engine._fell_back): the question says what
# failed, nothing about the fork; the same failure at the same stage REPEAT_AT times in a row says so too
REPEAT_AT = 3
REPEATED = "That has failed %d times: the bowl or fork holder may need moving."

QUESTION = "Ready for the next bite?"
# the fingers closed on nothing where the fork was said held (held_state.py): finish_feeding's Done, start_meal's first
# words (it looks for the fork in its holder)
FORK_NOT_HELD = _HELD_TELL["fork"]
FORK_NOT_HELD_START = "The fork was not in the gripper: looking for it in its holder."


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
    if error_code in ("not_lined_up", "bowl_out_of_reach", "fork_out_of_reach") and TOLD in text:   # which way to
        state = text.split(TOLD, 1)[1].strip()                     # move the chair, as the line-up words it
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


# The meal's buttons (engine.*_BUTTON): between bites always these three, in this order, whatever the engine believes
# (the first question of a meal: Feed a bite or Done eating); at the mouth, while the bite is waited for, two beside
# Stop. What the engine believes only changes the sentence above them and which one is marked the default.
NEW_BITE = "New bite"                     # a new piece picked up, then brought
SAME_BITE = "Same bite again"             # the fork brought back as it is, no stab
GOT_IT = "Got it"                         # at the mouth: the bite taken (counted), back over the bowl
NOT_NOW = "Not now"                       # at the mouth: back over the bowl with the food, no bite counted
AT_MOUTH = f"Take the bite when you're ready. Tap {GOT_IT} if you took it, or {NOT_NOW}."
NO_FOOD = "No food"                       # the carry and the mouth: the fork is empty (back to the bowl, another piece)
UNSURE_CARRY = f"Not sure that came up. Bringing it to you: tap {NO_FOOD} if the fork is empty."
CHOICES = f"Tap {NEW_BITE}, {SAME_BITE} or {FINISH}."
OVER_BOWL = "The arm is back over the bowl."
STILL_ON = "The food looks to be still on the fork."
MAYBE_ON = "The food may still be on the fork."


def bite_choice(ended=None, food=None, code_message=None, repeat=0):
    """The question between bites: (its text, the default button: "feed" for the meal's first, else "new" or
    "same"). ended: how the last bite ended -- None (the meal's first question), "bite" (felt, Got it, taken early,
    or no bite felt and the fork seen empty), "no_bite", "presentation_refused", "declined" (no open mouth),
    "not_now", "early_food" (stopped near the mouth, the food seen still on), "no_pickable_piece", "pickup_retry",
    "delivery_retry"; food: the food check's verdict (True / False / None: not known or off); repeat: how many times
    in a row the same failure came (REPEAT_AT or more: said)."""
    if ended is None:
        return f"{QUESTION} Tap {FEED} or {FINISH}.", "feed"
    if ended == "bite":
        said, default = "Bite taken. Ready for the next one?", "new"
    elif ended == "no_bite":
        said, default = "No bite was felt. " + (STILL_ON if food else MAYBE_ON), "same"
    elif ended == "presentation_refused":
        on = STILL_ON if food else "The fork looks empty." if food is False else FOOD_UNKNOWN
        said, default = WORDS["presentation_refused"][0] + " " + on, "new" if food is False else "same"
    elif ended == "declined":
        said, default = "No open mouth was seen. " + FOOD_ON_FORK, "same"
    elif ended == "not_now":
        said, default = "OK, not now. " + FOOD_ON_FORK, "same"
    elif ended == "early_food":
        said, default = "The arm stopped near your mouth. " + STILL_ON, "same"
    else:
        reason = (code_message or WORDS["pickup_empty"][0]) if ended == "pickup_empty" else \
            WORDS.get(ended, (str(code_message or ""), None, None))[0]
        said, default = reason, "same" if ended == "delivery_retry" else "new"
        if ended in ("pickup_retry", "delivery_retry", "pickup_empty") and repeat >= REPEAT_AT:
            said += " " + REPEATED % repeat
    return f"{said} {OVER_BOWL} {CHOICES}", default


# The labelling mode (delivery.label.use, data meals): after a delivery, what really happened -- one panel by what the
# engine believed (how), then, where the answer does not settle it, the fork's state: (question, [(id, label), ...]).
LABEL_ASK = {
    "felt": ("Was that a real bite?", [("real_bite", "Real bite"), ("false_bite", "False bite: I did not bite")]),
    "early": ("The arm stopped near you. What happened?",
              [("took_it", "I took it"), ("touched_not_taken", "I touched the fork but did not take it"),
               ("nothing_touched", "Nothing touched it")]),
    "no_bite": ("No bite was counted. What happened?",
                [("did_not_bite", "I did not bite"), ("bit_missed", "I bit and it missed it")]),
    "refused": ("The arm stopped on the way in. What happened?",
                [("touched", "I touched it"), ("nothing_touched", "Nothing touched it")]),
}
LABEL_FORK = ("Is there food on the fork?", [("food_on", "Food still on the fork"), ("fork_empty", "Fork is empty")])
LABEL_EMPTY = ("real_bite", "took_it")    # (answers that say the fork is empty: no second panel)


def bite_question(last=None):
    """The question's text for `last` (None, a declined result dict, or an EngineError's (code, message)): bite_choice's,
    as before 0.8.16's callers had it."""
    if last is None:
        return bite_choice()[0]
    if isinstance(last, dict):
        return bite_choice("declined")[0]
    return bite_choice(last[0], code_message=last[1])[0]


def done(action_id, result):
    """The Done notice for an action's `result`."""
    result = result or {}
    if action_id == "finish_feeding":
        if result.get("not_in_gripper"):              # (held_state: the fingers closed on nothing)
            return FORK_NOT_HELD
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
