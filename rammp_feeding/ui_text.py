"""What feeding's panels on the UI say: Done, Stopped, what went wrong, and the meal's question between bites.

A failure, a refusal, a Stop and a retry question all say the same five things, each on its own line (failure()):

    what happened                 one plain sentence, for the person in the chair
    Source: <part of the stack>   from SOURCES, by where the error was raised (source_of: the error's own `source`, set
                                  where it is raised (tag), else its class, else the error code, else the stage) --
                                  never by reading the message
    During: <step>. <state>       which step it stopped in, whether anything moved, whether the arm is near the person
                                  and whether the fork is still held (safety: always said when true)
    Details: <key facts>          the one or two numbers that matter, with the limit they broke, the setting that
                                  decides it, the planner's own status (facts(): tidied from the raw message), the code
    what to do next               one sentence, for the person in the chair

The log, the run record and the action result keep the raw message whole: engine.py logs it with its source and stage,
the run's events record it (action_result, failure), and the failed result's payload carries {source, stage, detail}.

Box opening's ui_text.py was the first pattern (what happened, the state left in, what to do per error code); the
shared capability_ui.wording is no longer used for the failure panel (its fallback put the raw message on the screen).

Text only: nothing here decides anything. No ROS imports.
"""

from __future__ import annotations

import re

PUT_BACK = "Put the fork back"            # finish_feeding's label
FEED = "Feed a bite"                      # the meal's two buttons (engine.FEED_BUTTON, FINISH_BUTTON)
FINISH = "Done eating"

FORK_HELD = f"When the arm is clear, tap {PUT_BACK}."     # (the During line says the fork is held)
# what the put-back will do from where the arm is (failure's near_user; engine._away_from_user)
FORK_HELD_NEAR = f"Tap {PUT_BACK}: the arm moves back over the bowl first, then returns the fork."
FORK_HELD_AWAY = f"Tap {PUT_BACK} to return the fork to its holder."
FORK_STILL = "The fork is still in the gripper."
FOOD_ON_FORK = "The food is still on the fork."
FOOD_UNKNOWN = "The arm can't tell whether the food is still on the fork."
CHECK_ARM = "Check where the arm is, then try again."
CONTACT_CLEAR = "Support the arm and the fork, then clear the fault on the arm panel (/clear_faults)"   # (contact_stop)
CONTACT_MOVED = "The arm is not holding its position and can sink slowly."
# the bowl out of reach once the fork is held (engine._put_back_first): the fork goes back before any chair move is said
PUT_BACK_FIRST = "The bowl is too far. Putting the fork back first."
FORK_BACK_FIRST = "the fork put back first"          # (in the raw message: the panel says the fork is back)
FORK_BACK = "The fork is back in its holder."
STAND_MET = "the block met the stand: off its place"   # (fork.lower_step's stop: the put-back's way into the holder)
# the put-back that cannot go where the pick was (the chair driven since, or the block met the stand off its place):
# the failure panel carries this button (engine.RELEASE_FORK_BUTTON) beside Stop
RELEASE_FORK = "Release the fork"
# (never "move the chair back": the arm stands at or over the holder with the fork in it, and a chair driven now drags
# the fork through whatever is there -- the move that caused this)
RELEASE_TODO = f"Hold the fork and tap {RELEASE_FORK}, then put it in its holder by hand."
RELEASED = (f"The fingers let go of the fork. Nothing else moved. Put the fork in its holder by hand, then start the "
            f"meal again when you're ready.")
GENERIC = "Something went wrong and I stopped."

# The parts of the stack a failure can come from: key (the result's payload, the log, the events) -> what the panel
# says after "Source: ". A fixed list: source_of() only ever returns one of these keys.
SOURCES = {
    "planner": "motion planner (cuRobo)",
    "arm_driver": "arm driver",
    "force_guard": "force guard (/ee_state observer)",
    "torque_guard": "contact guard (joint torques)",
    "estop": "emergency stop",
    "gripper": "gripper",
    "camera": "camera / perception",
    "face": "face tracking",
    "orchestrator": "orchestrator / object tracker",
    "held_record": "held-object record",
    "site_config": "site config / calibration",
    "engine_check": "feeding engine check",
    "engine": "feeding engine",
    "user": "Stop button (on the screen)",
    "unknown": "unknown (see the node log)",
}

# By the error's class (its own or a base's, the first in its MRO that is named here): where that class is raised.
CLASS_SOURCES = {
    "PlanError": "planner",                  # arm.PlanError: the planner gave no path, or none passed our checks
    "NoWayOver": "planner",                  # reach.NoWayOver: the planned move over the bowl refused
    "HolderOutOfReach": "engine_check",      # fork.holder_reach: our reach check, before anything moved
    "OutOfReach": "engine_check",            # reach: the line-up ran out
    "Unsettled": "force_guard",              # force.Unsettled: the force estimate did not settle for its zero
    "EarlyBite": "force_guard",              # deliver.EarlyBite: a bite felt on the way in
    "LiftRecovered": "torque_guard",         # fork: the lift stuck in its holder (the torque step), let go
    "ForkLost": "gripper",                   # fork.check_held: the fingers read as not holding the fork
    "CupLost": "gripper",                    # (rammp_drinking's)
    "NoTarget": "camera",                    # perception.NoTarget
    "Unreadable": "site_config",             # config.Unreadable: a state file that cannot be read
    "FileNotFoundError": "site_config",      # a calibration or a captured pose missing
    "Refused": "engine_check",               # fork_wiggle.Refused
    "BaseMoved": "engine_check",             # fork.BaseMoved: the chair driven since the pick, the put-back refused
    "RobotError": "unknown",                 # ros.RobotError without its own source: a node missing (which: the log)
    "ContactStop": "arm_driver",             # contact_stop.ContactStop: the driver stopped the arm itself on contact
}

# By the error code, where neither the error nor its cause says more.
CODE_SOURCES = {
    "cup_held": "held_record", "no_session_token": "orchestrator", "not_set_up": "site_config",
    "bowl_not_found": "camera", "perception_failed": "camera", "fork_not_found": "camera",
    "no_pickable_piece": "camera", "pickup_empty": "camera", "no_bite": "force_guard",
    "presentation_refused": "engine", "not_lined_up": "engine_check", "fork_out_of_reach": "engine_check",
    "bowl_out_of_reach": "planner", "chair_moved": "engine_check",
}
# By the stage, last.
STAGE_SOURCES = {"find": "camera", "perceive": "camera", "locate": "camera", "look": "camera"}

# Which step of the action, as "During: ..." says it (the engine's step names, and the delivery's own).
STAGES = {
    "starting": "starting", "setup": "getting the arm ready", "look": "looking for the fork",
    "find": "finding the fork's holder", "grasp": "picking up the fork", "seat": "checking the fork's holder",
    "place": "putting the fork back", "home": "going home", "pick_up_fork": "picking up the fork",
    "put_down_fork": "putting the fork back", "locate": "finding the bowl", "detect": "moving over the bowl",
    "over": "moving over the bowl", "perceive": "finding the food", "acquire": "picking up food",
    "wiggle": "checking the food on the fork", "no_food": "checking the food on the fork",
    "deliver": "bringing the food to you", "swing": "bringing the food to you",
    "present": "waiting for an open mouth", "approach": "moving the food to your mouth",
    "bite": "waiting for the bite", "retract": "moving back from you", "wait_tap": "waiting between bites",
    "lineup": "lining up with the bowl",
}

# Codes refused before anything moved (the action's own checks first).
NOTHING_MOVED = ("cup_held", "no_session_token", "not_set_up", "fork_out_of_reach")

# error_code -> (what happened, the state left in, what to do). None: not said. Where the fork is comes from the fork's
# own state (failure's `fork_held`), never from here.
WORDS = {
    "not_set_up": ("Feeding isn't set up on this robot yet.", None, "Ask the team to finish the setup."),
    "no_session_token": ("The meal didn't start: the screen wasn't linked to it.", None, "Try again."),
    "robot_unavailable": ("Part of the robot's software didn't answer.", None,
                          "Check the arm driver, planner and cameras are running, then try again."),
    "bowl_not_found": ("I couldn't find the bowl.", None,
                       "Put the bowl on the table in view of the camera, then try again."),
    "perception_failed": ("I couldn't make out the food.", None, "Try again."),
    "pickup_retry": ("I couldn't pick that piece up.", None, None),
    "pickup_empty": ("I couldn't pick a piece up.", None, None),
    "delivery_retry": ("I couldn't find a way to bring the food to you.", None, None),
    "no_pickable_piece": ("I can see food, but no piece the fork can pick up.", None,
                          "Move the food toward the middle of the bowl, then try again."),
    "pickup_failed": ("I couldn't pick up the food.", None, CHECK_ARM),
    "delivery_failed": ("I couldn't bring the food to you.", None, CHECK_ARM),
    "no_bite": ("No bite was felt.", FOOD_ON_FORK, None),
    "presentation_refused": ("I couldn't bring the food close enough to your mouth.", FOOD_UNKNOWN, None),
    "fork_not_found": ("I couldn't find the fork's holder.", "Nothing was picked up.",
                       "Check the fork is in its holder in view of the camera, then try again."),
    "fork_pickup_failed": ("I couldn't pick up the fork.", None, CHECK_ARM),
    "fork_putdown_failed": ("I couldn't put the fork back in its holder.", None, CHECK_ARM),
    # the chair driven since the fork was picked (fork.BaseMoved): the put-back refused before it moved
    "chair_moved": ("The chair has moved since the fork was picked up, so the arm can't find its holder.",
                    "The put-back was refused before it moved.", RELEASE_TODO),
    "move_failed": ("The arm couldn't finish its move.", None, CHECK_ARM),
    # the line-up ran out, or had no UI to guide anyone (rammp_feeding/reach.py): what the user was last told is the
    # next step (failure: after TOLD in the raw message)
    "not_lined_up": ("The bowl is out of the arm's reach from where the chair is.", None,
                     "Move the chair nearer the bowl, then start the meal again."),
    # the bowl found, then the move over it refused (cli.detect)
    "bowl_out_of_reach": ("I found the bowl but couldn't reach over it.", None,
                          "Move the chair or the bowl nearer the arm, then start the meal again."),
    # the drink's cup in the gripper (rammp_drinking's drink_state.json): the meal refused before anything moved
    "cup_held": ("The meal didn't start: the arm is holding the cup.", None,
                 "Tap Put the drink down first. If the gripper is really empty, ask the team to clear the cup record."),
    # the fork's holder found, too far to pick the fork from (fork.holder_reach)
    "fork_out_of_reach": ("The fork's holder is too far for the arm.", "Nothing was picked up.",
                          "Move the chair nearer the fork's holder, then start the meal again."),
    # the arm driver's own contact stop (contact_stop.ContactStop): it floats the arm until /clear_faults
    "contact_stop": ("The arm stopped itself on contact and is NOT holding its position: it can sink slowly.", None,
                     CONTACT_CLEAR + ", then try again."),
}
TOLD = "the user was told: "              # (engine._line_up's raw message: what the line-up said last, after this)

# A raw message that says more than its code: (pattern, what happened, what to do). The first match wins. (The
# words only: the source never comes from the message.)
SAYS = (
    ("the planner refused the world", "The planner couldn't load the feeding area's obstacles.",
     "Check the planner can read feeding's world file (docs/ui_runbook.md), then try again."),
    ("the planner refused the obstacles", "The planner couldn't load the feeding area's obstacles.",
     "Check the planner's log for why (docs/ui_runbook.md), then try again."),
    ("retry pick_up_fork", "The fork stuck in its holder, so I let go of it.",
     "The fork is back in its holder. Try again."),
    ("the gripper already holds the fork", "The fork is already in the gripper.", f"Tap {PUT_BACK} first."),
    ("the fork is not in the gripper", "The fork isn't in the gripper.", None),
    ("the fingers read as not holding", "The fingers don't seem to be holding the fork.",
     "Check the fork, then try again."),
    (STAND_MET, "The fork met its holder away from where it was picked up: the chair has probably "
     "moved since.", None),
    (FORK_BACK_FIRST, "The bowl is out of the arm's reach from where the chair is.", None),
)

# What to do by the source, where the code has nothing of its own.
SOURCE_TODO = {
    "estop": "Release the emergency stop, then try again.",
    "arm_driver": "Check nothing is holding the arm and clear the arm's fault, then try again.",
    "planner": "Try again; if it repeats, move the chair or the bowl a little.",
    "camera": "Check the camera can see the table, then try again.",
    "site_config": "Ask the team to finish the setup.",
    "orchestrator": "Try again from the start.",
}

# Within a meal: a bite that ended one of these ways leaves the arm where the next bite starts from, so the meal goes
# on (the next Feed a bite presents the food still on the fork, or looks again); any other failure ends the meal.
BITE_RETRY_CODES = ("no_bite", "presentation_refused", "no_pickable_piece", "pickup_retry", "delivery_retry",
                    "pickup_empty")
# a bite that failed with the arm safe near the bowl, then back over it (engine._fell_back): the question says what
# failed; the same failure at the same stage REPEAT_AT times in a row says so too
REPEAT_AT = 3
REPEATED = "That has failed %d times: the bowl may need moving."      # (never the fork's holder: the fork is held)

QUESTION = "Ready for the next bite?"


def tag(error, source):
    """`error` with its `source` (a SOURCES key) set where it is raised: raise tag(MoveError(...), "planner")."""
    error.source = source
    return error


def _chain(error):
    seen = []
    while error is not None and error not in seen and len(seen) < 8:
        seen.append(error)
        error = error.__cause__ or error.__context__
    return seen


def source_of(error_code=None, error=None, stage=None) -> str:
    """The SOURCES key a failure came from: the error's (or its cause's) own `source`, set where it was raised; else
    its class's; else the error code's; else the stage's; else "unknown"."""
    chain = _chain(error)
    for e in chain:
        s = getattr(e, "source", None)
        if s in SOURCES:
            return s
    for e in chain:
        for cls in type(e).__mro__:
            s = CLASS_SOURCES.get(cls.__name__)
            if s is not None and s != "unknown":
                return s
    return CODE_SOURCES.get(error_code) or STAGE_SOURCES.get(stage) or "unknown"


def stage_words(stage) -> str:
    stage = str(stage or "starting")
    return STAGES.get(stage, stage.replace("_", " "))


def _num(v):
    try:
        f = float(v)
    except ValueError:
        return v
    return ("%.3f" % f).rstrip("0").rstrip(".") if abs(f) < 10 else "%.1f" % f


# The key facts in a raw message: (pattern, how it is said). In this order; at most MAX_FACTS.
_FACTS = (
    (r"joint (\d+), \|r\| ([\d.]+) N\.m over its ([\d.]+) N\.m threshold",       # (contact_stop.words)
     lambda m: "arm driver's contact stop on joint %s: %s N.m external torque (threshold %s N.m)" % m.groups()),
    (r"the arm is ([\d.]+) deg from the path's start", lambda m: "the arm %s deg off its path's start (at most "
     "motion.near_pose_deg)" % m.group(1)),
    (r"\b([A-Z]{2,}(?:_[A-Z]+)+)\b", lambda m: "planner status %s" % m.group(1)
     if m.group(1) not in ("CONTACT_STOP",) else "arm driver %s" % m.group(1)),
    (r"joint[ _](\d+) to (-?[\d.]+) deg, ([\d.]+) deg from its limit[^(]*\(([\d.]+) deg, ([\w.]+)\)",
     lambda m: "joint %s would be %s deg from its limit (needs %s deg, %s)" % (
         m.group(1), _num(m.group(3)), _num(m.group(4)), m.group(5))),
    (r"joint[ _](\d+) is ([\d.]+) rad from its position limit", lambda m: "joint %s %s rad from its limit" % (
        m.group(1), _num(m.group(2)))),
    (r"(\d+(?:\.\d+)?) deg from every joint'?s? limit", lambda m: "no arm shape keeps %s deg from every joint limit"
     % _num(m.group(1))),
    (r"joint (\d+) torque stepped (-?[\d.]+) -> (-?[\d.]+) N\.m", lambda m: "joint %s torque jumped %s to %s N.m" % (
        m.group(1), m.group(2), m.group(3))),
    (r"([\d.]+) N ([a-z ]{0,40}?)\(at most ([\d.]+)\)", lambda m: "force %s N %s(limit %s N)" % (
        m.group(1), (m.group(2).strip() + " ") if m.group(2).strip() else "", m.group(3))),
    (r"held \(([\d.]+) N\)", lambda m: "force %s N on the fork" % m.group(1)),
    (r"fingers (?:stopped at|opened fully \(|are at) ?([\d.]+)\)?(?:[^(]*\(seated is ([\d.]+)-([\d.]+)\))?",
     lambda m: "fingers at %s" % m.group(1) + (" (seated is %s-%s)" % (m.group(2), m.group(3)) if m.group(2) else "")),
    (r"at \((-?\d+\.\d+), (-?\d+\.\d+)\)", lambda m: "at x %s m, y %s m" % (m.group(1), m.group(2))),
    (r"in ([\d.]+) s \(([\w.]+)\)", lambda m: "waited %s s (%s)" % (m.group(1), m.group(2))),
    (r"\b([a-z_]+_state\.json)\b(?:[^)]*since (\d\d:\d\d(?::\d\d)?))?",
     lambda m: "record %s" % m.group(1) + (", held since %s" % m.group(2) if m.group(2) else "")),
    (r"\b((?:planner|delivery|utensil|acquisition|guards|workspace|force|food_check|node|perception|reach|bowl|"
     r"drinking)\.[a-z_]+(?:\.[a-z_]+)*)\b", lambda m: "setting %s" % m.group(1)),
)
MAX_FACTS = 4
MAX_CLAUSE = 120


def _clause(raw):
    """The raw message's first clause (up to its first " -- " or "; "), at most MAX_CLAUSE characters."""
    text = re.split(r" -- |; ", raw, maxsplit=1)[0].strip(" :;-")
    return text if len(text) <= MAX_CLAUSE else text[:MAX_CLAUSE - 3].rsplit(" ", 1)[0] + "..."


def facts(raw, error_code=None, error=None) -> str:
    """The key facts in `raw` for the Details line: the numbers that matter with their limits, the setting that
    decides it, the planner's status; else (none known) the message's first clause, the error's type before it when it
    is not an EngineError; the error code last."""
    raw = " ".join(str(raw or "").split())
    said, out = set(), []
    for pattern, say in _FACTS:
        for m in re.finditer(pattern, raw):
            text = say(m)
            key = text.split(" (")[0]
            name = text[len("setting "):] if text.startswith("setting ") else None
            if text and key not in said and not any(key in o or (name and name in o) for o in out):
                said.add(key)
                out.append(text)
            if len(out) >= MAX_FACTS:
                break
        if len(out) >= MAX_FACTS:
            break
    if any("from its limit (needs" in o for o in out):
        out = [o for o in out if not o.endswith("rad from its limit")]              # (the same limit twice)
    if not out and raw:
        kinds = [type(e).__name__ for e in _chain(error) if type(e).__name__ != "EngineError"]
        out.append("%s: %s" % (kinds[-1], _clause(raw)) if kinds else _clause(raw))
    if error_code:
        out.append("code %s" % error_code)
    return "; ".join(out) if out else "none recorded"


def _sentence(text):
    text = " ".join(str(text or "").split()).strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?", "...")) else text + "."


def panel(happened, source, during, details, todo) -> str:
    """The five lines, each its own paragraph on the panel (RunUI.wrap keeps them)."""
    return "\n".join((_sentence(happened), "Source: %s" % SOURCES.get(source, source), _sentence(during),
                      "Details: %s" % details, _sentence(todo)))


# What has to be cleared before the arm moves again (the put-back's step after an e-stop or a driver fault).
CLEAR_FIRST = {"estop": "Release the emergency stop",
               "arm_driver": "Check nothing is holding the arm and clear the arm's fault"}


# What the arm did, by the source (moved_words): a refusal before the move, or a stop where it was.
STOPPED_WHERE = ("force_guard", "torque_guard", "estop", "arm_driver", "gripper")


def moved_words(error_code, source):
    if error_code in NOTHING_MOVED:
        return "Nothing moved."
    if source == "planner" and error_code != "robot_unavailable":
        return "The planned move was refused before it started."
    if source in STOPPED_WHERE:
        return "The arm stopped where it was."
    return None


def state_line(stage, moved=None, near_user=None, fork_held=False, food_on_fork=False, extra=None) -> str:
    """The During line: the step, what the arm did (`moved`: a sentence or None), where the arm is, the fork and the
    food (the safety facts are always said when true)."""
    parts = ["During: %s." % stage_words(stage)]
    if moved:
        parts.append(moved)
    if extra:
        parts.append(_sentence(extra))
    if near_user:
        parts.append("The arm is near you.")
    if fork_held:
        parts.append(FORK_STILL)
        if food_on_fork:
            parts.append(FOOD_ON_FORK)
    return " ".join(parts)


def failure(error_code, message, fork_held=False, food_on_fork=False, near_user=None, stage=None, error=None,
            source=None, release=False):
    """The failed notice for an EngineError (`error_code`, its raw `message`), five lines (the module's doc): what
    happened (the code's words, or a known message's), the source (source_of: `error` and its cause, the code, the
    stage; or `source` given), the stage with what was left (the fork held: said, near the user: said), the key facts,
    what to do (the fork held: the put-back, from where the arm is). near_user (the fork held): True, the arm at the
    user's side of a delivery; False, away from them; None, not known. With the fork held no chair move is ever said:
    the fork goes back first (PUT_BACK_FIRST), and the move comes on the panel after it. release: the panel carries
    Release the fork (the put-back could not go where the pick was): what to do is RELEASE_TODO."""
    text = " ".join(str(message or "").split())
    reason, state, todo = WORDS.get(error_code, (None, None, None))
    for pattern, said, own_todo in SAYS:
        if pattern in text:
            reason, todo = said, own_todo
            break
    src = source if source in SOURCES else source_of(error_code, error, stage)
    if reason is None:
        reason = GENERIC
    todo = (SOURCE_TODO.get(src) if src in ("estop", "arm_driver") and todo in (None, CHECK_ARM) else todo) or \
        SOURCE_TODO.get(src) or CHECK_ARM                  # (the e-stop's and the driver's own step before ours)
    told = text.split(TOLD, 1)[1].strip().rstrip(".") if TOLD in text else ""
    if error_code in ("not_lined_up", "bowl_out_of_reach", "fork_out_of_reach") and told.startswith(("Move", "Turn")):
        todo = "%s, then start the meal again." % told                       # (which way to move the chair)
    moved = CONTACT_MOVED if error_code == "contact_stop" else moved_words(error_code, src)
    if fork_held:
        # the meal is over and a new one is not offered while the fork is held: the one next step is the put-back
        todo = FORK_HELD if near_user is None else FORK_HELD_NEAR if near_user else FORK_HELD_AWAY
        if error_code == "contact_stop":               # (floating: held up by hand until the driver is cleared)
            todo = "%s, then tap %s." % (CONTACT_CLEAR, PUT_BACK)
        elif src in ("estop", "arm_driver"):            # (the put-back cannot move until that is cleared)
            todo = "%s, then tap %s." % (CLEAR_FIRST[src], PUT_BACK)
        elif release:
            todo = RELEASE_TODO
        state = None if state in (FOOD_ON_FORK, FOOD_UNKNOWN) else state
    elif state in (FOOD_ON_FORK, FOOD_UNKNOWN):
        state = None                                   # (the fork, and the food on it, are back in the holder)
    if FORK_BACK_FIRST in text and not fork_held:
        state = FORK_BACK
    during = state_line(stage, moved=moved, near_user=bool(near_user) and fork_held, fork_held=fork_held,
                        food_on_fork=food_on_fork, extra=state)
    return panel(reason, src, during, facts(text, error_code, error), todo)


def stopped_note(fork_held=False, food_on_fork=False, stage=None, near_user=None):
    """What RunUI's "Stopped. The arm is holding still where it was." adds after a Stop on the screen: the source,
    the step with the fork and the food (near the user: said), the details, what to do."""
    todo = (FORK_HELD if near_user is None else FORK_HELD_NEAR if near_user else FORK_HELD_AWAY) if fork_held else \
        "Start again when you are ready."
    during = state_line(stage, near_user=bool(near_user), fork_held=fork_held, food_on_fork=food_on_fork)
    return "\n" + "\n".join(("Source: %s" % SOURCES["user"], during, "Details: Stop pressed on the screen",
                             _sentence(todo)))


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


def bite_choice(ended=None, food=None, code_message=None, repeat=0, source=None, stage=None, detail=None):
    """The question between bites: (its text, the default button: "feed" for the meal's first, else "new" or
    "same"). ended: how the last bite ended -- None (the meal's first question), "bite" (felt, Got it, taken early,
    or no bite felt and the fork seen empty), "no_bite", "presentation_refused", "declined" (no open mouth),
    "not_now", "early_food" (stopped near the mouth, the food seen still on), "no_pickable_piece", "pickup_retry",
    "delivery_retry", "pickup_empty"; food: the food check's verdict (True / False / None: not known or off); repeat:
    how many times in a row the same failure came (REPEAT_AT or more: said).

    A bite that failed (presentation_refused, no_pickable_piece, pickup_retry, delivery_retry, pickup_empty, or an
    ending not known here) is a retry question: failure()'s five lines -- what happened, the source (`source`, else
    source_of the code), the stage (`stage`) with the arm back over the bowl and the food, the details (`detail`, the
    raw message, else `code_message`), the choices. code_message: pickup_empty's own sentence (the wiggle's count)."""
    if ended is None:
        return f"{QUESTION} Tap {FEED} or {FINISH}.", "feed"
    if ended == "bite":
        return f"Bite taken. Ready for the next one? {OVER_BOWL} {CHOICES}", "new"
    if ended == "no_bite":
        said, default = "No bite was felt. " + (STILL_ON if food else MAYBE_ON), "same"
        return f"{said} {OVER_BOWL} {CHOICES}", default
    if ended == "declined":
        return f"No open mouth was seen. {FOOD_ON_FORK} {OVER_BOWL} {CHOICES}", "same"
    if ended == "not_now":
        return f"OK, not now. {FOOD_ON_FORK} {OVER_BOWL} {CHOICES}", "same"
    if ended == "early_food":
        return f"The arm stopped near your mouth. {STILL_ON} {OVER_BOWL} {CHOICES}", "same"
    on = None
    if ended == "presentation_refused":
        on = STILL_ON if food else "The fork looks empty." if food is False else FOOD_UNKNOWN
        said, default = WORDS["presentation_refused"][0], "new" if food is False else "same"
    elif ended == "pickup_empty":
        said, default = code_message or WORDS["pickup_empty"][0], "new"
    else:
        said = WORDS.get(ended, (GENERIC, None, None))[0]
        default = "same" if ended == "delivery_retry" else "new"
    if ended in ("pickup_retry", "delivery_retry", "pickup_empty") and repeat >= REPEAT_AT:
        said = _sentence(said) + " " + REPEATED % repeat
    src = source if source in SOURCES else source_of(ended, None, stage)
    during = state_line(stage or ("deliver" if ended == "presentation_refused" else "acquire"),
                        moved=OVER_BOWL, extra=on)
    raw = detail if detail is not None else ("" if ended == "pickup_empty" else code_message)
    return panel(said, src, during, facts(raw, ended), CHOICES), default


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
