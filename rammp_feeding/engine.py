"""rammp_feeding as a RAMMP capability engine (rammp-kitchen-capability-engines' CapabilityEngine): registered with the
orchestrator, it runs an action only when the orchestrator starts one -- nothing moves otherwise.

  start_meal      one continuous run: the fork picked up, the scene camera finds the bowl (the arm goes to look at it
                  and centres over it, food_detect_start), then one bite per "Feed" tap (repeated) until "Finish
                  eating" is tapped or the bowl runs out, then the fork put back. One bite: SAM3 finds the pieces, the
                  fork plunges and scoops one, swings to the user, waits for an open mouth, stops 80 mm short, feels
                  the bite, and goes back over the bowl. A piece still on the fork (the user did not take it) is
                  presented again by the next bite, not scooped anew
  finish_feeding  the fork put back (a recovery/escape-hatch action for when start_meal ended early, e.g. the user
                  Stopped it, leaving the fork in the gripper)
  meal_mode       eating and drinking as one action (rammp_feeding/meal.py), offered on a food container and on a
                  drink: the wrist camera looks at the table from a high pose and finds the food, the fork's holder and
                  the drinks; the user picks Eat (start_meal's own run, its bowl aimed from that look) or Have a drink
                  (the drinking engine's `drink`, run on its own node with this action's token), and again, until Done

  Both actions need a stand to pick the fork from (utensil.pick.use, rammp_feeding/fork.py); start_meal needs the
  gripper empty, finish_feeding needs it holding this engine's own fork (world state: gripper.holding, objects[...]
  .perception_class -- availability()). Picking the fork up creates its world-state object (a fresh instance_id,
  perception_class "fork") and sets gripper.holding to it; putting it back clears gripper.holding (issue #8) --
  this is the one engine in the fleet that creates its own object, rather than one Perception already reports.

The gripper is commanded only while putting the fork on/off, through the engine library's self.arm. Each action builds
its own ros.Robot on this node: its subscriptions, clients and publishers live only while it runs.
Our collision world goes into the shared planner while the action plans and the planner's own comes back as it ends. A
cancel stops the move in flight, waits for the arm to settle, and ends the action as cancelled. The waits at the mouth
are bounded (node.*) so that a bite ends within the orchestrator's 120 s; start_meal's Feed/Finish wait between bites
re-asks (node.feed_wait_poll_s) well under that same 120 s, so a long-idle wait is never mistaken for a stuck action.

Its ROS parameters (docs/interface.md) select the site's profiles and state; the node loads config/ with them before
importing anything that reads it.

    ros2 launch rammp_feeding feeding.launch.py                          # with the orchestrator
    ros2 launch rammp_feeding feeding.launch.py use_orchestrator:=false  # standalone
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid

from capability_engine import Action, Cancelled, CapabilityEngine, EngineError, run
from capability_ui import RunUI, cancel_own_run
from rammp_orchestrator_interfaces.msg import ActionAvailability

from rammp_feeding import config
from rammp_feeding.config import PARAMS, apply_parameters

log = logging.getLogger("rammp")

FORK_PERCEPTION_CLASS = "fork"          # the world-state object this engine itself creates on pick-up (issue #8)
FEED_BUTTON = {"button_id": "feed", "label": "Feed a bite"}
FINISH_BUTTON = {"button_id": "finish", "label": "Done eating"}
# between bites (after the meal's first question), always these three in this order: the person says what is true and
# what to do next, whatever the engine believes (which only picks the sentence and the default: ui_text.bite_choice)
NEW_BUTTON = {"button_id": "new", "label": "New bite"}           # a new piece picked up, then brought
SAME_BUTTON = {"button_id": "same", "label": "Same bite again"}  # the fork brought back as it is, no stab
# at the mouth, while the bite is waited for, beside Stop (_BitePress; the felt bite still ends it with no press)
GOT_BUTTON = {"button_id": "got", "label": "Got it"}             # the bite taken: counted, back over the bowl
NOT_NOW_BUTTON = {"button_id": "not_now", "label": "Not now"}    # back over the bowl with the food, no bite


NO_FOOD_BUTTON = {"button_id": "no_food", "label": "No food — try again"}   # the carry and the mouth: the fork is empty
RETRY_FOOD_BUTTON = {"button_id": "retry_food", "label": "Try again", "default": True}
DELIVER_ANYWAY_BUTTON = {"button_id": "deliver_anyway", "label": "Deliver anyway"}
# on the failure panel of a put-back that cannot go where the pick was (Feeding._offer_release): the fingers let go
RELEASE_FORK_BUTTON = {"button_id": "release_fork", "label": "Release the fork"}
# State-machine Prev / Retry / Next navigation buttons (standard RunUI / sheppy-ui-bridge contract)
RESCAN_BOWL_BUTTON = {"button_id": "rescan_bowl", "label": "Re-scan bowl"}
OTHER_PIECE_BUTTON = {"button_id": "other_piece", "label": "Different piece"}
BACK_ALIGN_BUTTON = {"button_id": "back_align", "label": "Back to align"}
RETRY_FORK_BUTTON = {"button_id": "retry_fork", "label": "Retry fork"}
SKIP_FORK_BUTTON = {"button_id": "skip_fork", "label": "Find bowl"}
RETRY_BOWL_BUTTON = {"button_id": "retry_bowl", "label": "Retry bowl"}
BACK_PUT_FORK_BUTTON = {"button_id": "back_put_fork", "label": "Put fork back"}
BACK_BOWL_BUTTON = {"button_id": "back_bowl", "label": "Back to bowl"}
RETRY_BITE_BUTTON = {"button_id": "retry_bite", "label": "Try bite again", "default": True}
RETRY_PUT_BUTTON = {"button_id": "retry_put", "label": "Retry put-back"}
# between bites in meal_mode only (Feeding._feed_loop): the fork put back, then the drink (rammp_feeding/meal.py)
MEAL_DRINK_BUTTON = {"button_id": "meal_drink", "label": "Have a drink"}
FOOD_CLASSES = ["food container", "food", FORK_PERCEPTION_CLASS]
DRINK_CLASSES = ["drink cup", "cup", "mug", "can", "soda can", "drink can"]  # rammp_drinking's own perception_classes
STATE_ASK_WAIT_S = 60.0
RELEASE_WAIT_S = 60.0                    # that panel waits this long for the tap (capability_ui's NOTICE_TIMEOUT_S)
NO_SESSION_TOKEN = "no session token in the goal: the screen would not show this meal; press Start again"
CARRY_WORDS = {"swing": "Bringing the food over", "present": "Waiting for an open mouth",   # (the delivery's steps:
               "bite": "Waiting for the bite", "retract": "Going back to the bowl"}        # Feeding._deliver)


class NoFood(BaseException):
    """No food tapped on the carry's panel: raised once by the engine's check() (polled by every move and wait), so the
    arm halts as Stop halts it -- the trajectory cancelled where it is -- and the meal goes on (Feeding._feed: back
    over the bowl, another piece). A BaseException, as Cancelled is: no handler on the way treats it as a failure."""


class _NoFoodTries:
    """Count user-tapped No food retries within a bite (at most max_tries stabs), avoiding failed spots."""

    def __init__(self, max_tries: int = 3):
        self.max_tries = max(1, int(max_tries))
        self.n = 0
        self.say = ""
        self.message = ""

    def stabbed(self) -> None:
        self.n += 1

    def retry(self, xy) -> bool:
        """Record an empty stab at xy; return True to try another piece, False when max_tries are spent."""
        from rammp_feeding import perception
        if xy is not None:
            perception.avoid(xy)
        if self.n >= self.max_tries:
            self.message = "Couldn't pick a piece up after %d tries." % self.n
            return False
        self.say = "Trying another piece (%d of %d)" % (self.n + 1, self.max_tries)
        return True


class _BitePress:
    """The delivery's one panel, from the swing to the end of the wait at the mouth, updated in place (RunUI.send on
    the open goal: no new goal, so nothing for the bridge's ~30 ms accept race, #55, to drop). While it is open the
    Stop watcher is quieted and this is the only reader of the UI's events: a thread polls them every 0.05 s from
    open() (the carry: Stop and No food), and at the mouth (the first call, deliver.pressed every sample) Got it and
    Not now join them on the same panel -- one reader throughout, so no press falls between two. Stop cancels the
    action as the watcher would; No food (delivery.no_food.use) sets no_food, and the engine's check() raises NoFood
    once (raise_if_no_food). Returns "got" / "not_now" once pressed (and on every call after), else None. Every
    press: event bite_choice (the engine's belief and the last food check's verdict and score: the label data).
    Without open() (the mouth only, as before) the events are polled on each call instead."""

    def __init__(self, ui, ctx, belief: dict, no_food: bool = False, unsure: bool = False):
        self.ui, self.ctx, self.belief, self.with_no_food, self.unsure = ui, ctx, belief, no_food, unsure
        self.shown, self.pressed, self.t_poll = False, None, 0.0
        self.no_food, self.raised, self.message = threading.Event(), False, None
        self.quit = threading.Event()
        self._owner = threading.get_ident()
        self.reader, self.lock = None, threading.Lock()

    def buttons(self, mouth: bool) -> list:
        try:
            from capability_ui.panels import STOP
        except ImportError:                              # (the offline tests' stand-in library)
            STOP = {"button_id": "stop", "label": "Stop"}
        return ([GOT_BUTTON, NOT_NOW_BUTTON] if mouth else []) + ([NO_FOOD_BUTTON] if self.with_no_food else []) + [
            STOP]

    def open(self, message: str) -> None:
        """The carry's panel (No food beside Stop), its reader started."""
        self.ui.quiet()
        self.update(message)
        self.reader = threading.Thread(target=self.read_loop, name="carry-panel", daemon=True)
        self.reader.start()

    def update(self, message: str) -> bool:
        """The same panel, new words (the deliver steps', engine step()); True: taken. At the mouth its words stay.
        The retract's words end it (closed: False, the caller's Stop panel from there). The wiggle unsure: its sentence
        kept through the swing and the look."""
        from rammp_feeding import ui_text
        if message == CARRY_WORDS["retract"]:
            self.close()
            return False
        if self.unsure and message in (CARRY_WORDS["swing"], CARRY_WORDS["present"]):
            message = ui_text.UNSURE_CARRY
        with self.lock:
            if not self.shown:
                self.message = message
                self.ui.send(message, self.buttons(False))
        return True

    def close(self) -> None:
        self.quit.set()
        if self.reader is not None:
            self.reader.join(timeout=1.0)
        self.reader = None

    @property
    def active(self) -> bool:
        return self.reader is not None and not self.quit.is_set()

    def read_loop(self) -> None:
        while not self.quit.is_set():
            try:
                self.poll_once()
            except Cancelled:
                return
            except Exception as e:  # noqa: BLE001          (the panel is never in the way of the arm)
                log.info("  the carry's panel: %s: %s", type(e).__name__, e)
            self.quit.wait(0.05)

    def poll_once(self) -> None:
        from rammp_feeding import food_check, record
        event = self.ctx.poll_ui_event() or {}
        if event.get("type") != "button":
            return
        button = event.get("button_id")
        if button == "stop":
            stop = getattr(self.ui, "_stop", None)
            if stop is not None:
                stop()
            raise Cancelled()
        last = dict(verdict=food_check.LAST.get("verdict"), score=food_check.LAST.get("score"),
                    after=food_check.LAST.get("after"))
        if button == NO_FOOD_BUTTON["button_id"] and self.with_no_food and not self.no_food.is_set():
            self.no_food.set()
            record.event("bite_choice", button=button, at="mouth" if self.shown else "carry", food_check_last=last,
                         **self.belief)
            log.info("  [start_meal] pressed %s %s (the food check said %s, %s px)", button,
                     "at the mouth" if self.shown else "on the way", last["verdict"], last["score"])
        elif button in (GOT_BUTTON["button_id"], NOT_NOW_BUTTON["button_id"]) and self.shown and self.pressed is None:
            self.pressed = button
            record.event("bite_choice", button=button, at="mouth", food_check_last=last, **self.belief)
            log.info("  [start_meal] pressed at the mouth: %s", button)

    def raise_if_no_food(self) -> None:
        """NoFood, once, on the main action thread only (never stolen by background camera/crop threads)."""
        if threading.get_ident() != self._owner:
            return
        if self.no_food.is_set() and not self.raised:
            self.raised = True
            raise NoFood()

    def __call__(self):
        from rammp_feeding import ui_text
        if self.pressed is not None:
            return self.pressed
        if not self.shown:
            with self.lock:
                self.shown = True
                if self.reader is None:
                    self.ui.quiet()
                self.ui.send(ui_text.AT_MOUTH, self.buttons(True))
        if self.ctx.cancelled():
            raise Cancelled()
        self.raise_if_no_food()
        if self.reader is None:                         # (no carry panel: polled from here, as before)
            now = time.monotonic()
            if now - self.t_poll >= 0.05:
                self.t_poll = now
                self.poll_once()
        return self.pressed


# an UpdateUserInputPanel refused "no active RequestUserInput goal" against the goal just accepted is sent again after
# each of these (s) before the library's own reopen (Feeding._ui_on_update_response)
UI_UPDATE_RETRY_S = (0.1, 0.2, 0.4, 0.8)


def ui_rejected(ctx) -> int:
    """How many of this run's panel goals the UI bridge has rejected (Feeding._ui_on_goal_response); 0 unknown."""
    return int(getattr(getattr(ctx, "_run", None), "feeding_ui_rejected", 0) or 0)


def cup_held() -> bool:
    """rammp_drinking's cup in the gripper: its session (drink_state.json in the shared state folder) says held. The
    two engines share one gripper; drinking refuses a pick while the fork is held (fork_held), this the reverse."""
    import json
    from rammp_feeding.config import state_dir
    try:
        return bool(json.loads((state_dir() / "drink_state.json").read_text()).get("holding"))
    except (OSError, ValueError, AttributeError):
        return False


def cup_held_since() -> str:
    """", since HH:MM:SS" (drink_state.json's last write, local time) for the cup_held refusal's message; "" when it
    cannot be read."""
    from rammp_feeding.config import state_dir
    try:
        return ", since %s" % time.strftime("%H:%M:%S", time.localtime((state_dir() / "drink_state.json").stat().st_mtime))
    except (OSError, ValueError):
        return ""


def error_code(stage: str, e: Exception, robot_error=()) -> tuple[str, bool]:
    """(error code, recoverable) for an action's failure: by the stage it failed in, a missing calibration, the robot
    unavailable -- and the fork's lift let go by the engine itself (fork.LiftRecovered: on its stand, retry)."""
    from rammp_feeding.fork import LiftRecovered
    from rammp_feeding.reach import NoWayOver
    if isinstance(e, LiftRecovered):
        return "fork_pickup_failed", True
    from rammp_feeding.fork import BaseMoved
    if isinstance(e, BaseMoved):                     # (the chair driven since the pick: the put-back refused, unmoved)
        return "chair_moved", True
    if isinstance(e, NoWayOver):                     # (the bowl found, the move over it refused: its reach, said so)
        return "bowl_out_of_reach", True
    if isinstance(e, FileNotFoundError) or "not measured" in str(e) or "not calibrated" in str(e):
        return "not_set_up", False
    if robot_error and isinstance(e, robot_error):
        return "robot_unavailable", True
    return {"locate": ("bowl_not_found", True), "detect": ("bowl_not_found", True),
            "perceive": ("perception_failed", True), "acquire": ("pickup_failed", False),
            "deliver": ("delivery_failed", False), "find": ("fork_not_found", True),
            "grasp": ("fork_pickup_failed", False), "place": ("fork_putdown_failed", False)
            }.get(stage, ("move_failed", False))

class Feeding(CapabilityEngine):
    display_name = "Eating"
    perception_classes = FOOD_CLASSES + DRINK_CLASSES      # (a drink: meal_mode only -- its own actions are drinking's)
    required_resources = ["arm", "gripper"]                  # the gripper: the fork's pick and put-back, self.arm
    actions = [
        Action("meal_mode", "Eat and drink"),
        Action("reset_meal", "Reset meal"),
        Action("start_meal", "Start the meal", perception_classes=list(FOOD_CLASSES)),
        Action("finish_feeding", "Put the fork back", perception_classes=list(FOOD_CLASSES)),
    ]

    def __init__(self, engine_id: str = "feeding"):
        super().__init__(engine_id)
        values = {name: self.declare_parameter(name, default).value for name, (default, _) in PARAMS.items()}
        apply_parameters(values)
        from rammp_feeding import record
        record.setup_logging()
        from rammp_feeding import reply_retry               # a goal's accept not lost to a client just started
        reply_retry.install_from(config.cfg)
        for level, line in config.state_report():           # what the state folder holds; an unreadable file, ignored
            log.log(level, "  %s", line)
        from std_msgs.msg import Empty
        from tf2_ros import StaticTransformBroadcaster
        self._static = StaticTransformBroadcaster(self)      # (publishers for the node's life: what it publishes)
        self._reset = self.create_publisher(Empty, str(config.cfg.ros.planner_reset), 1)
        self._meal = False                                   # this meal's bowl found (start_meal, or its first feed)
        self._holding = False                                # a piece on the fork, not yet taken (None: not known)
        self._fork_id = None                                 # the fork's world-state object while we say it is held
        self._held_seen = None                               # the held object's class, as availability() last saw it
        self._run_ui = None                                  # the running action's (RunUI, ctx): the line-up's panel
        self._chair = None                                   # fork.DriveWatch on the MIB's speed (the node's life)
        self._chair_at_pick = None                           # its total() as the fork was picked
        self._user_forced_start = False                      # user tapped "Start anyway" on alignment overlay this run
        self._world_client = None                            # live /rammp_orchestrator/get_world_state for alignment
        self._in_meal = False                                # meal_mode's eat leg: the chair stays put (no line-up)
        self._meal_drink = False                             # ... and Have a drink is on the bite question
        self._meal_world = None                              # meal_mode: the world state with its look's items in it
        self._meal_picked = False                            # meal_mode: the fork was picked up in this action
        self._meal_holder = None                             # meal_mode: the look's fork holder (x, y, top z): the pick's
                                                             # close look (meal.pick_direct)
        self._drinks = None                                  # meal.DrinkEngine: the drinking engine's action server
        self._meal_stick = None                              # stick.NodeStick: the joystick and the base (meal.stick)
        self._meal_hold = None                               # stick.Hold: meal_mode's hold on the base, this action's
        try:
            from rclpy.callback_groups import ReentrantCallbackGroup
            from rammp_orchestrator_interfaces.srv import GetWorldState
            from capability_engine.engine import ORCHESTRATOR
            self._world_client = self.create_client(GetWorldState, "%s/get_world_state" % ORCHESTRATOR,
                                                    callback_group=ReentrantCallbackGroup())
        except Exception as e:  # noqa: BLE001
            log.debug("  get_world_state client skipped: %s", e)
        self._reach_pub = None
        if not self.mock:
            self._publish_scene_pose()
            self._watch_chair()
            self._watch_stick()
            try:
                from rammp_feeding import align
                self._reach_pub = align.LiveTopicOverlay(self)
            except Exception as e:  # noqa: BLE001
                log.debug("  feeding reachability live topic publisher skipped: %s", e)
            threading.Thread(target=self._warm_vision_models, name="warm_vision_models", daemon=True).start()
            try:
                from rammp_feeding import meal
                drink_engine = str(meal.M()["drink"].get("engine") or "")
                if drink_engine:                             # (meal_mode's drink: sent only inside that action)
                    self._drinks = meal.DrinkEngine(self, self._group, drink_engine)
            except Exception as e:  # noqa: BLE001
                log.warning("  meal_mode will offer no drink: no client for the drinking engine (%s: %s)",
                            type(e).__name__, e)

    @staticmethod
    def _warm_vision_models() -> None:
        for mod_name in ("fork_holder_model", "bowl_model"):
            try:
                mod = __import__("rammp_feeding." + mod_name, fromlist=["warm"])
                mod.warm(log=lambda m: log.info("  %s", m))
            except Exception as e:  # noqa: BLE001
                log.debug("  %s boot warm skipped: %s", mod_name, e)

    # ------------------------------------------------------------------ the engine contract
    def availability(self, instance_id, world_state):
        """Fast, no side effects. Both actions need a stand to pick the fork from (utensil.pick.use), and start_meal
        needs the gripper empty (gripper.holding unset) -- both unconditional, not part of the world-state gating
        below: a meal started with something in the fingers (the fork after a Stop, another engine's object) would
        take it to the fork's stand, as box opening's open_box is never offered with the gripper holding. With
        world_state_checking_bypass (default True): that's all; otherwise finish_feeding also needs the gripper
        holding this engine's own fork (gripper.holding naming an object whose perception_class is "fork" -- the
        object this engine itself creates on pick-up, issue #8)."""
        from rammp_feeding import fork, selection
        selection.keep(instance_id, world_state)             # (the tapped object as the tracker placed it: the bowl's
                                                             # first look, perception.bowl_from_selection)
        stand = fork.used()
        stand_why = "" if stand else "no stand to pick the fork from (utensil.pick.use false)"
        holding = (world_state.get("gripper") or {}).get("holding")
        held_class = ((world_state.get("objects") or {}).get(holding) or {}).get("perception_class")
        self._held_seen = held_class if holding else None    # (finish_feeding: a fork said held by an earlier process)
        holding_fork = held_class == FORK_PERCEPTION_CLASS
        start_why = stand_why or ("" if (not holding or holding_fork) else
                                  "the gripper holds %s: empty it before a meal" % holding)
        # meal_mode: on a food container and on a drink alike; with the fork or a drink held it goes on from there
        # (a drink picked inside a meal is held under the look's id, which the world has no record of: the drinking
        # engine's own state says it is the cup)
        meal_why = "" if (not holding or holding_fork or held_class in DRINK_CLASSES
                          or (held_class is None and cup_held())) else \
            "the gripper holds %s: empty it before a meal" % holding
        meal = [
            ActionAvailability(action_id="meal_mode", available=not meal_why, reason=meal_why),
            ActionAvailability(action_id="reset_meal", available=True, reason=""),
        ]
        tapped_class = ((world_state.get("objects") or {}).get(instance_id) or {}).get("perception_class")
        if tapped_class in DRINK_CLASSES:                    # (a drink tapped: its own actions are the drinking engine's)
            return meal
        fork_now = holding_fork or (stand and fork.holding())
        finish_why = stand_why or ("" if fork_now else "the gripper holds no fork")
        return meal + [
            ActionAvailability(action_id="finish_feeding", available=stand and fork_now, reason=finish_why),
            ActionAvailability(action_id="start_meal", available=False, reason="use meal_mode"),
        ]

    def hibernate(self):
        from rammp_feeding import selection
        self._meal = False
        selection.forget()

    def execute(self, action_id, params, ctx):
        """The action, its result returned to the engine library (which sends it to the client): one log line and the
        event action_result at that point, the result or the error going back, and how long it took."""
        t0 = time.time()
        try:
            result = self._execute(action_id, params, ctx)
        except BaseException as e:
            self._returned(action_id, t0, "raised %s: %s" % (type(e).__name__, e))
            raise
        self._returned(action_id, t0, "returned %s" % (result,))
        return result

    def _require_session(self, action_id: str) -> None:
        """Orchestrated and the goal's token all-zero (the library's _assigned_token unset for this run): every panel
        would be skipped ("standalone/no session token") and the meal would run blind, its questions unanswerable
        (2026-12-07 01:33: the orchestrator's adapter replaced by a heartbeat re-registration between its token push
        and the goal). Refused at once, before anything moves: no_session_token, recoverable. Standalone
        (use_orchestrator false) runs with no token as always; the CLI never comes here."""
        if getattr(self, "orchestrated", False) and bytes(getattr(self, "_assigned_token", bytes(16))) == bytes(16):
            log.error("  [%s] %s (source: orchestrator)", action_id, NO_SESSION_TOKEN)
            error = EngineError("no_session_token", NO_SESSION_TOKEN, recoverable=True)
            error.payload = {"source": "orchestrator", "stage": "starting", "detail": NO_SESSION_TOKEN}
            raise error                                  # (no panel: without the token none would show)

    def _refuse(self, ctx, action_id: str, error: EngineError) -> None:
        """A refusal before anything moved (before the action's own panel): the raw message to the log with its source,
        the event failure, the five lines on a "not started" panel (ui_text.failure), raised. (Before 0.8.54 nothing
        was shown: the action just ended.)"""
        from rammp_feeding import record, ui_text
        source = ui_text.source_of(error.error_code, error, "starting")
        log.error("  [%s] refused (source: %s): %s: %s", action_id, source, error.error_code, error)
        if getattr(error, "payload", None) is None:
            error.payload = {"source": source, "stage": "starting", "detail": str(error)}
        try:
            record.event("failure", action=action_id, stage="starting", source=source, error_code=error.error_code,
                         message=str(error)[:2000])
        except Exception:  # noqa: BLE001
            pass
        try:
            ctx.progress("refused", 1.0, "refused", pausable=False)    # (the orchestrator's silence watchdog)
            RunUI(ctx, self._label(action_id), cancel=lambda: cancel_own_run(self), logger=log).refuse(
                ui_text.failure(error.error_code, str(error), stage="starting", error=error, source=source))
        except Exception as e:  # noqa: BLE001  (never in the way of the refusal)
            log.warning("  [%s] the refusal's panel was not shown (%s)", action_id, e)
        raise error

    @staticmethod
    def _returned(action_id: str, t0: float, outcome: str) -> None:
        from rammp_feeding import record
        s = round(time.time() - t0, 1)
        log.info("[%s] result to the engine library after %.1f s: %s", action_id, s, outcome)
        try:
            record.event("action_result", action=action_id, outcome=outcome[:500], seconds=s)
        except Exception:  # noqa: BLE001  (never in the way of the result)
            pass

    def _reset_meal(self, ctx) -> dict:
        """Clear stale meal state (drink_state.json, fork holding flag, last_mouth.json, orchestrator gripper.holding)
        without moving the arm or gripper, preserving the saved fork stand location."""
        from rammp_feeding import fork, record, scene
        cleared = []
        sdir = config.state_dir()
        for fname in ("drink_state.json", "last_mouth.json"):
            p = sdir / fname
            try:
                if p.exists():
                    p.unlink()
                    cleared.append(fname)
            except OSError as e:
                log.warning("  [reset_meal] could not remove %s: %s", fname, e)
        try:
            st = fork.state()
            if st.get("holding") or st.get("in_holder"):
                keep = {"stand": st["stand"]} if st.get("stand") else ({"stand": st["hole"]} if st.get("hole") else {})
                fork.save_state(dict(holding=False, in_holder=False, **keep))
                cleared.append("utensil_state.json")
        except Exception as e:  # noqa: BLE001
            log.warning("  [reset_meal] could not reset utensil_state.json: %s", e)
        try:
            scene.measured_mouth(None)
        except Exception:  # noqa: BLE001
            pass
        self._meal = False
        self._holding = None
        self._fork_id = None
        self._chair_at_pick = None
        if ctx is not None and hasattr(ctx, "write_world_state"):
            try:
                ctx.write_world_state(gripper={"holding": None})
                cleared.append("world_state.gripper")
            except Exception as e:  # noqa: BLE001
                log.warning("  [reset_meal] could not clear world state gripper: %s", e)
        log.info("  [reset_meal] cleared %s", cleared or ["nothing stale"])
        try:
            record.event("reset_meal", cleared=cleared)
        except Exception:  # noqa: BLE001
            pass
        if ctx is not None:
            try:
                ctx.progress("reset_meal", 1.0, "Meal state reset", pausable=False)
                RunUI(ctx, self._label("reset_meal"), cancel=lambda: cancel_own_run(self), logger=log).done(
                    "Meal state reset. Make sure the gripper is empty before starting."
                )
            except Exception as e:  # noqa: BLE001
                log.warning("  [reset_meal] panel notice skipped: %s", e)
        return {"reset": True, "cleared": cleared}

    def _execute(self, action_id, params, ctx):
        if self.mock:                                        # (no hardware: the actions' results, nothing moves)
            return self._mock(action_id, ctx)
        if action_id == "reset_meal":
            return self._reset_meal(ctx)
        self._require_session(action_id)                     # (orchestrated, no token in the goal: no panel would show)
        from rammp_feeding import scene
        from rammp_feeding.arm import Arm, MoveError
        from rammp_feeding.ros import RobotError
        from rammp_feeding.scene_camera import in_use
        if config.UNREADABLE:                                # a state file that cannot be read: as if it were missing
            self._refuse(ctx, action_id, EngineError("not_set_up", "unreadable: %s" % "; ".join(config.UNREADABLE),
                                                     recoverable=False))
        cup = action_id in ("start_meal", "meal_mode") and self._cup_really_held(action_id)
        if cup and action_id == "start_meal":                # (one gripper: the fork's pick would open it on the cup)
            self._refuse(ctx, action_id, EngineError("cup_held", "REFUSED, nothing moved: the gripper holds the drink's cup (drink_state.json%s) "
                              "-- put it down first" % cup_held_since(), recoverable=True))

        def check():                                         # polled by every wait and every move in flight
            if ctx.cancelled():
                raise Cancelled()
            carry = getattr(self, "_carry", None)            # (No food tapped on the carry's panel: halts the move as
            if carry is not None:                            # a cancel does; the meal goes on, Feeding._feed)
                carry.raise_if_no_food()
        stage = ["starting"]
        label = self._label(action_id)
        ui = RunUI(ctx, label, cancel=lambda: cancel_own_run(self), logger=log)
        self._run_ui = (ui, ctx)                             # (the line-up's panel: _line_up)

        def step(name, pct, message):
            stage[0] = name
            ctx.checkpoint()                                 # pause and cancel between steps
            self._sync_fork(ctx)                             # gripper.holding as the fork's state says, as it changes
            ctx.progress(name, pct, message, pausable=False)
            self._show_step(ui, message, pct, name)
            log.info("  [%s] %s", action_id, message)
            from rammp_feeding import food_check
            food_check.note_phase(name, message)              # (the tines' crops' lines: food_check.log_crops)
        roles = (("camera", "scene_camera")
                 if action_id in ("start_meal", "meal_mode") and (in_use() or bool(config.cfg.get("scene_camera.streams", None)))
                 else ("camera",))
        robot = arm = None

        def reopen(close_only: bool = False):
            """meal_mode, round the drinking engine's turn with the arm: this action's Robot closed (the planner's own
            world back first: the drink pushes its own), and made again after."""
            nonlocal robot, arm
            if robot is not None:
                if getattr(robot, "world_pushed", False):
                    scene.restore_world(robot)
                robot.close()
            robot = arm = None
            if not close_only:
                robot = self._robot(roles, check)
                arm = Arm(robot)

        def do_work():
            nonlocal robot, arm
            robot = self._robot(roles, check)
            step("setup", 0.0, "Getting the arm ready")
            arm = Arm(robot)
            self._user_boxes(arm)
            if action_id == "start_meal":
                return self._start_meal(robot, arm, ctx, step, ui)
            if action_id == "meal_mode":
                from rammp_feeding import fork, meal
                start = "drink" if cup else "eat" if fork.used() and fork.holding() else ""
                return meal.Meal(self, ctx, step, ui, lambda: (robot, arm), reopen, self._drinks).run(start)
            return self._finish_feeding(robot, arm, ctx, step)

        from rammp_feeding import ui_text

        def failed(error, cause=None):                       # the raw message to the log (and, raised, the record),
            code = getattr(error, "error_code", "exception")  # with its source and stage; the five lines to the panel
            source = ui_text.source_of(code, cause if cause is not None else error, stage[0])
            log.warning("  [%s] failed at %s (source: %s): %s: %s", action_id, stage[0], source, code, error)
            if isinstance(error, EngineError) and getattr(error, "payload", None) is None:   # (the result's machine fields)
                error.payload = {"source": source, "stage": stage[0], "detail": str(error)}
            try:
                from rammp_feeding import record
                record.event("failure", action=action_id, stage=stage[0], source=source, error_code=code,
                             message=str(error)[:2000])
            except Exception:  # noqa: BLE001  (never in the way of the result)
                pass
            self._sync_fork_after(ctx)
            if not ui.user_stopped:                          # Stop already showed its own "Stopped" notice
                held = self._fork_held()
                release = held and self._release_offered(code, cause if cause is not None else error)
                text = ui_text.failure(code, str(error), fork_held=held, food_on_fork=self._holding,
                                       near_user=self._near_user(arm) if held else None, stage=stage[0],
                                       error=cause if cause is not None else error, source=source, release=release)
                if release:
                    self._offer_release(ui, ctx, text, label)
                else:
                    ui.error(text)
        finished, drive_note = False, ""
        try:
            result = ui.motion(f"{label}: the arm is moving.", do_work,
                               stopped_note=lambda: ui_text.stopped_note(
                                   self._fork_held(), self._holding, stage=stage[0],
                                   near_user=self._near_user(arm) if self._fork_held() else None))
            finished = True
        except Cancelled:
            raise
        except EngineError as error:
            failed(error, error.__cause__)
            raise
        except (MoveError, RobotError, RuntimeError, OSError, ValueError) as e:
            from rammp_feeding.reach import OutOfReach
            code, recoverable = error_code(stage[0], e, RobotError)
            told = ui_text.TOLD + e.told if isinstance(e, OutOfReach) else ""      # (which way to move the chair)
            error = EngineError(code, "%s -- %s" % (e, told) if told else str(e), recoverable=recoverable)
            failed(error, e)
            raise error
        except Exception as e:                               # (a bug: the engine library reports it as "exception");
            failed(e)                                        # the panel says so, with its type, instead of nothing
            raise
        finally:
            from rammp_feeding import food_check
            food_check.crops.stop()                           # (the meal's tines' crops end with its action)
            self._in_meal, self._meal_drink, self._meal_world = False, False, None
            if getattr(self, "_meal_hold", None) is not None:   # meal_mode's base hold, let go once: Done hands
                from rammp_feeding import stick                  # driving back, a failure or a cancel leaves it IDLE
                drive_note = stick.end_meal(self, ui, ctx, finished)
            if robot is not None:
                if getattr(robot, "world_pushed", False):     # the shared planner's own world back, for its other users
                    try:
                        scene.restore_world(robot)
                    except Exception as e:  # noqa: BLE001
                        log.error("  the planner's own world was not restored (%s): it still holds ours", e)
                robot.close()
        ui.done(ui_text.done(action_id, result) + (" " + drive_note if drive_note else ""))
        return result

    def _cup_really_held(self, action_id: str) -> bool:
        """rammp_drinking's cup in the gripper (cup_held: drink_state.json), checked against the fingers: said held
        with the fingers reading empty (shut, or wide open; for a soda can, past squeeze_to) is a stale file, cleared
        and logged."""
        if not cup_held():
            return False
        g_pos = self._gripper().position()
        if g_pos is None:
            return True
        p = config.state_dir() / "drink_state.json"
        vessel = ""
        try:
            if p.exists():
                vessel = str((json.loads(p.read_text()) or {}).get("vessel") or "")
        except (OSError, ValueError, TypeError):
            pass
        # Soda can (65 mm, squeeze_to 0.35): fingers < 0.08 (wide open) or > 0.45 (closed past the can) are empty;
        # mug handle (held by opening): < 0.15 or > 0.88 is empty.
        empty = (g_pos < 0.08 or g_pos > 0.45) if vessel == "can" else (g_pos < 0.15 or g_pos > 0.88)
        if not empty:
            return True
        log.info("  [%s] stale drink_state.json holding=True (vessel=%s, live gripper=%.3f, empty): clearing",
                 action_id, vessel or "mug", g_pos)
        try:
            d = json.loads(p.read_text()) if p.exists() else {}
            d["holding"] = False
            p.write_text(json.dumps(d, indent=1))
        except OSError:
            pass
        return False

    @staticmethod
    def _near_user(arm) -> bool | None:
        """Whether the arm is at the user's side of a delivery (deliver.at_user); None when that cannot be read (only
        ever for what a panel says)."""
        if arm is None:
            return None
        try:
            from rammp_feeding.deliver import at_user
            return at_user(arm)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _user_boxes(arm) -> None:
        """The user's boxes (scene.measured_mouth: a module global, so they outlive an action in this long-lived node)
        kept into a new action only where the arm is still at the user's side of a delivery (a meal stopped or failed
        there: the way back plans with them); else dropped -- never carried into the put-back, home or the next meal."""
        from rammp_feeding import scene
        if scene.user_mouth() is not None and Feeding._near_user(arm) is not True:
            log.info("  the user's boxes from an earlier delivery dropped (the arm is not at the user)")
            scene.measured_mouth(None)

    def _away_from_user(self, robot, arm, step, pct: float) -> None:
        """Before a put-back: from at or near the user (deliver.at_user: a meal stopped or failed at the mouth or the
        delivery look), first back the way the arm came -- the retract the bite loop uses (straight back to the
        delivery look, then the planned way to food_detect_start), its back-off waiting for the fork to be let go --
        so the put-back starts over the bowl, not with a long way round from the user's face."""
        from rammp_feeding import scene
        from rammp_feeding.config import cfg
        from rammp_feeding.deliver import back_off, retract
        if self._near_user(arm) is not True:
            return
        step("retract", pct, "Moving back over the bowl")

        def say(text):
            step("retract", pct, text)
        ask = self._let_go_ask("retract", pct)
        try:
            retract(robot, arm, say, ask)
        except FileNotFoundError:                   # (no bowl read: back to the delivery look, then the put-back)
            Te, Re = arm.tool(scene.deliver_joints())
            back_off(arm, Te, Re, float(cfg.delivery.retract.back_off_mps), "back to the delivery look", say, ask)
            scene.measured_mouth(None)

    @staticmethod
    def _fork_held() -> bool:
        """The fork in the gripper, as its own state says (fork.holding()); False when that cannot be read."""
        from rammp_feeding import fork
        try:
            return fork.holding()
        except Exception:  # noqa: BLE001                   (only ever for what a panel says)
            return False

    # ------------------------------------------------------------------ the actions
    def _fork(self, robot, arm, action_id, ctx, step, check_bowl=None, visual: bool = False) -> dict:
        """pick_up_fork / put_down_fork (fork.pick_up, fork.put_down): the gripper through self.arm, its commands
        carrying the orchestrator's token. Internal now (not an orchestrator-dispatched action itself) -- called from
        start_meal (both ends) and finish_feeding (put-down only)."""
        from rammp_feeding import fork
        if action_id == "pick_up_fork":
            in_meal = getattr(self, "_in_meal", False)
            near = getattr(self, "_meal_holder", None) if in_meal else None
            return fork.pick_up(robot, arm, self._gripper(), step, fork.record_dir("pick_fork"),
                                home=fork.then_home() and not self._meal_direct(), check_bowl=check_bowl, near=near)
        return fork.put_down(robot, arm, self._gripper(), step, visual=visual, home=not self._meal_direct())

    def _meal_direct(self) -> bool:
        """meal_mode with meal.direct_moves (on): the fork's pick and put-back go to and from the meal's look's side
        of the table without the move home (the arm returns to meal_look after the leg, Meal.run)."""
        from rammp_feeding.config import cfg
        return bool(getattr(self, "_in_meal", False)) and bool(cfg.get("meal.direct_moves", True))

    def _gripper(self):
        """The gripper through self.arm (its commands carry the action's token): fork.Gripper."""
        from rammp_feeding import fork
        from rammp_feeding.arm import MoveError

        def move(position, speed, force):
            if not self.arm.gripper(float(position), force=float(force), speed=float(speed)):
                raise MoveError("the gripper: %s" % (self.arm.last_error or "refused"))

        def position():
            try:
                s = self.arm.gripper_state()
            except Exception:  # noqa: BLE001                (the arm node serves none)
                return None
            return float(s.position) if s.present else None
        return fork.Gripper(move, position)

    def _ask_recovery(self, ui, title: str, phase_msg: str, err: Exception, buttons: list) -> str | None:
        """Ask the user how to recover from a phase error using standard RunUI buttons (Back / Retry / Next / Stop).
        Returns the tapped button_id, or None when no UI is connected or the prompt times out (so callers re-raise)."""
        if ui is None or getattr(ui, "connected", None) is False or not hasattr(ui, "ask"):
            return None
        from rammp_feeding import record
        brief = " ".join(str(err).split())
        if len(brief) > 160:
            brief = brief[:157].rsplit(" ", 1)[0] + "..."
        text = "%s\n%s" % (phase_msg, brief)
        try:
            tapped = ui.ask(text, buttons, timeout_s=STATE_ASK_WAIT_S, title=title, style="error")
        except TypeError:                                # (older / simplified UI stubs without title/style kwargs)
            tapped = ui.ask(text, buttons, timeout_s=STATE_ASK_WAIT_S)
        valid = {b["button_id"] for b in buttons}
        if tapped in valid:
            record.event("state_recovery", title=title, button=tapped)
            log.info("  [start_meal] recovery (%s): user tapped %s", title, tapped)
            return tapped
        return None

    def _meal_leg_ends(self, where: str, e: Exception) -> bool:
        """meal_mode's eat leg, a state failed with the gripper empty (the fork put back first, or never picked): True
        -- the caller raises e as it is and the meal's menu says what happened in one line (meal.py), not this state's
        recovery panel (its Retry is the menu's Eat; an empty gripper has nothing to put back, and waiting on the
        panel for STATE_ASK_WAIT_S held the arm still for nothing: Snorlax 2026-12-10 16:29, 60 s with the fork
        already in its holder). meal.leg_fail_to_menu false, outside meal_mode, or the fork held: False (the panel, as
        before)."""
        from rammp_feeding.config import cfg
        if not getattr(self, "_in_meal", False) or not bool(cfg.get("meal.leg_fail_to_menu", True)):
            return False
        if self._fork_held():
            return False
        from rammp_feeding import record
        log.info("  [meal_mode] %s failed with the gripper empty: back to the meal's menu, no recovery panel (%s)",
                 where, " ".join(str(e).split())[:200])
        record.event("meal_leg_to_menu", state=where, message=str(e)[:300])
        return True

    def _start_meal(self, robot, arm, ctx, step, ui) -> dict:
        """The whole meal, one continuous state machine (align -> pick_fork -> find_bowl -> feed -> put_back).
        Every state provides clear Previous / Retry / Next / Stop recovery buttons over standard RunUI so the user
        is never stuck mid-meal, and every failure message is scoped cleanly to its exact phase."""
        from rammp_feeding import align, fork, sensing
        resuming = fork.used() and fork.holding()
        st = None
        fork_id = self._fork_id
        picked = {}
        meal = {"bites": 0}
        first_bite = not resuming
        visual_put = False
        self._user_forced_start = False

        if resuming:
            # Reconcile stale utensil_state.json against the live gripper sensor: if the fingers are physically empty
            # (closed or fully open), auto-clear holding=False and start a fresh fork pickup instead of blocking.
            try:
                fork.check_held(self._gripper().position, "before resuming the meal",
                                on=fork.put_down_check_on(), then="clearing stale record")
            except fork.ForkLost as e:
                log.info("  [start_meal] stale holding=True (%s): clearing to empty and starting fresh fork pick", e)
                fork.save_state(dict(fork.state(), holding=False, in_holder=False))
                self._sync_fork(ctx)
                resuming = False
                first_bite = True

        if resuming:
            log.info("  [start_meal] fork already held: resuming meal from current state")
            self._sync_fork(ctx)
            fork_id = self._fork_id
            sensing.warm_face()
            lifted = bool(fork.state().get("in_holder"))
            if lifted:
                step("recover", 0.03, "Lifting the fork clear of its holder")
                fork.recover(robot, arm)
            self._away_from_user(robot, arm, step, 0.06)
            self._out_of_bowl(arm)
            if not lifted:                               # (just lifted out of the holder: recover's hold kept -- the
                arm.hold(None)                           # block out of the planner's world, as after a pick -- until
            self._holding = None                         # the move over the bowl is done, resume_bowl)
            state = "resume_bowl"
        else:
            self._holding = False                        # (a fresh pick: no piece on the fork from an earlier leg)
            state = "align"

        def put_back_failed(e):
            """A put-back that failed (the put_back state's, or _put_back_first's inside find_bowl / resume_bowl):
            the next state, a result to return, or raises. meal_mode with the gripper empty: the menu
            (_meal_leg_ends). The fork no longer held (released, then the way up stopped) or lost from the fingers
            (ForkLost): Release the fork only -- Retry put-back and Back to bowl cannot work without it."""
            nonlocal visual_put
            if self._meal_leg_ends("put_back", e):
                raise e
            held = self._fork_held() and not isinstance(e, fork.ForkLost)
            tapped = self._ask_recovery(
                ui, "Put fork back: failed",
                "Couldn't put the fork back in its holder. Retry visually, go back to the bowl, or release the fork "
                "by hand." if held else
                "Couldn't put the fork back: it is not held by the gripper now. Release the fork to finish, and put "
                "it in its holder by hand.",
                e, [RETRY_PUT_BUTTON, BACK_BOWL_BUTTON, RELEASE_FORK_BUTTON] if held else [RELEASE_FORK_BUTTON],
            )
            if tapped == "retry_put":
                visual_put = True
                return "put_back"
            if tapped == "back_bowl":
                fork.recover(robot, arm)                 # (the fingers in the block: straight up out of it first)
                self._holding = False
                return "resume_bowl"
            if tapped == "release_fork":
                fork.release_by_hand(self._gripper())
                self._sync_fork(ctx)
                return {"bowl_xy_m": [float(v) for v in (st or {}).get("bowl_xy", [0.0, 0.0])],
                        "fork_instance_id": fork_id, **meal, "put_down": True, "released_by_hand": True}
            raise e

        while True:
            if ctx is not None and hasattr(ctx, "checkpoint"):
                ctx.checkpoint()
            if state == "align":
                self._align_before_pick(robot, arm, ctx, step, ui)
                sensing.warm_face()
                state = "pick_fork"

            elif state == "pick_fork":
                step("pick_up_fork", 0.05, "Picking up the fork")
                try:
                    picked = self._fork(robot, arm, "pick_up_fork", ctx, step,
                                        check_bowl=lambda b: self._check_fork_look_bowl(arm, b, step=step))
                    self._meal_picked = True                # (meal_mode: eating has begun -- the chair stays put)
                except align.BowlPrePickOutOfReach as e:
                    self._meal_stays_put(e.xy, getattr(e, "told", "") or "")
                    log.warning("  [start_meal] wrist-measured bowl at (%.3f, %.3f) is out of reach (empty gripper) "
                                "-- opening live alignment overlay", *e.xy)
                    tapped = self._guide_align(robot, arm, ctx, ui, initial_xy=e.xy)
                    self._user_forced_start = (tapped == "start_anyway")
                    ui.moving("Picking up the fork", 0.05, "pick_up_fork")
                    continue
                except Exception as e:
                    if isinstance(e, Cancelled):
                        raise
                    if self._meal_leg_ends("pick_fork", e):
                        raise
                    in_meal = getattr(self, "_in_meal", False)   # (meal_mode: the chair stays put, no Back to align)
                    if self._fork_held():                # (the lift or the firm grip failed: a Retry is refused at
                        tapped = self._ask_recovery(     # once, "the gripper already holds the fork")
                            ui, "Pick up fork: failed",
                            "The fork is in the gripper, but its pick-up did not finish. Go on to the bowl.",
                            e, [SKIP_FORK_BUTTON])
                    else:
                        tapped = self._ask_recovery(
                            ui, "Pick up fork: failed",
                            "Couldn't pick up the fork. Retry, or continue if the fork is held." if in_meal else
                            "Couldn't pick up the fork. Move the chair to align, retry, or continue if the fork is "
                            "held.",
                            e, [RETRY_FORK_BUTTON, SKIP_FORK_BUTTON] if in_meal else
                            [RETRY_FORK_BUTTON, BACK_ALIGN_BUTTON, SKIP_FORK_BUTTON],
                        )
                    if tapped == "retry_fork":
                        continue
                    if tapped == "back_align":
                        bowl_xy = self._live_tracked_xy(robot, ctx, ["food container", "food"], max_age_s=15.0)
                        got = self._guide_align(robot, arm, ctx, ui, initial_xy=bowl_xy)
                        self._user_forced_start = (got == "start_anyway")
                        continue
                    if tapped == "skip_fork":
                        lifted = bool(fork.state().get("in_holder"))
                        fork.recover(robot, arm)         # (a lift that stopped: the fingers straight up out of the
                        self._sync_fork(ctx)             # block before any planned move; its hold kept for it)
                        self._chair_at_pick = self._chair_total()
                        fork_id = self._fork_id
                        if self._fork_held():
                            self._meal_picked = True
                        picked = {"holding": True, "home": not lifted}
                        state = "find_bowl"
                        continue
                    raise
                if not picked.get("holding"):
                    return picked                        # stopped mid-pick-up (stopped_after): not holding it
                self._sync_fork(ctx)
                self._chair_at_pick = self._chair_total()
                fork_id = self._fork_id
                if picked.get("home") is not False:
                    arm.hold(None)
                state = "find_bowl"

            elif state == "resume_bowl":
                try:
                    st = self._resume_bowl(robot, arm, step)
                    arm.hold(None)
                    state = "feed"
                except Exception as e:
                    if isinstance(e, Cancelled):
                        raise
                    if getattr(e, "put_back_failed", False):   # (_put_back_first's put-down failed: its panel)
                        got = put_back_failed(e)
                        if isinstance(got, dict):
                            return got
                        state = got
                        continue
                    if self._meal_leg_ends("resume_bowl", e):
                        raise
                    tapped = self._ask_recovery(
                        ui, "Find bowl: failed",
                        "Couldn't move over the bowl. Retry finding the bowl, or put the fork back first.",
                        e, [RETRY_BOWL_BUTTON, BACK_PUT_FORK_BUTTON],
                    )
                    if tapped == "retry_bowl":
                        state = "find_bowl"
                        continue
                    if tapped == "back_put_fork":
                        state = "put_back"
                        continue
                    raise

            elif state == "find_bowl":
                try:
                    st = self._find_bowl(robot, arm, step, (0.2, 0.4),
                                         over=picked.get("home") is False,
                                         seen=picked.get("bowl"), remeasure=bool(picked.get("remeasure")))
                    arm.hold(None)
                    picked = {}
                    state = "feed"
                except Exception as e:
                    if isinstance(e, Cancelled):
                        raise
                    if getattr(e, "put_back_failed", False):   # (_put_back_first's put-down failed: its panel)
                        got = put_back_failed(e)
                        if isinstance(got, dict):
                            return got
                        state = got
                        continue
                    if self._meal_leg_ends("find_bowl", e):    # (bowl_out_of_reach: the fork already put back)
                        raise
                    tapped = self._ask_recovery(
                        ui, "Find bowl: failed",
                        "Couldn't find or reach the bowl. Retry scanning the bowl, or put the fork back.",
                        e, [RETRY_BOWL_BUTTON, BACK_PUT_FORK_BUTTON],
                    )
                    if tapped == "retry_bowl":
                        picked = {}
                        arm.hold(None)
                        continue
                    if tapped == "back_put_fork":
                        arm.hold(None)
                        state = "put_back"
                        continue
                    raise

            elif state == "feed":
                meal = self._feed_loop(robot, arm, ctx, step, ui, first=first_bite)
                first_bite = False
                if meal.pop("rescan_bowl", False):
                    self._meal = False
                    picked = {"remeasure": True}         # (Re-scan bowl: the wrist camera's look again, never the
                    state = "find_bowl"                  # same trusted reading, scene_camera.skip_wrist_look)
                    continue
                state = "put_back"

            elif state == "put_back":
                moved_why = fork.driven_why(getattr(self, "_chair_at_pick", None), self._chair_total())
                if moved_why and fork.visual_put_back_on():
                    log.info("  [start_meal] chair moved since pick (%s) -- using visual empty-holder put-back", moved_why)
                    visual_put = True
                elif moved_why:
                    self._check_base(robot)
                try:
                    self._away_from_user(robot, arm, step, 0.88)
                    self._out_of_bowl(arm)
                    step("put_down_fork", 0.9, "Putting the fork back")
                    put = self._fork(robot, arm, "put_down_fork", ctx, step, visual=visual_put)
                    self._sync_fork(ctx)
                    return {"bowl_xy_m": [float(v) for v in (st or {}).get("bowl_xy", [0.0, 0.0])],
                            "fork_instance_id": fork_id, **meal, **put}
                except Exception as e:
                    if isinstance(e, Cancelled):
                        raise
                    got = put_back_failed(e)
                    if isinstance(got, dict):
                        return got
                    state = got

    def _resume_bowl(self, robot, arm, step) -> dict:
        """Resume a meal with the fork already held: reuse the recent bowl reading (scene_state.json) if fresh,
        move smoothly to food_detect_start if not already there, and start food_check crops."""
        from rammp_feeding import cli, food_check, reach, record, scene
        from rammp_feeding.config import read_json, state_dir
        f = state_dir() / "scene_state.json"
        st = None
        if f.exists():
            try:
                cand = read_json(f)
                if cand.get("bowl_xy") and (time.time() - float(cand.get("t", 0.0))) < 1800.0:
                    st = cand
            except (OSError, ValueError, TypeError):
                st = None
        if st is None:
            return self._find_bowl(robot, arm, step, (0.15, 0.30))
        record.end_session()
        if not scene.is_at_food_detect_start(arm):
            step("detect", 0.25, "Moving over the bowl")
            try:
                cli.over_bowl(arm, lambda goal: arm.travel(goal, "to food_detect_start"))
            except reach.OutOfReach as e:
                self._put_back_first(robot, arm, step, e)
        self._meal = True
        food_check.forget()
        food_check.crops.start(robot, arm, lambda: getattr(self, "_holding", None), record.session("meal"))
        return st

    def _world_now(self, ctx, timeout_s: float = 1.5) -> dict | None:
        """Live orchestrator world snapshot (/rammp_orchestrator/get_world_state), or None if unavailable."""
        import copy
        import json
        from capability_engine.arm import wait_until
        meal = copy.deepcopy(getattr(self, "_meal_world", None))   # meal_mode's eat leg: its look's items, as
        client = getattr(self, "_world_client", None)              # tracked ones, beside the live world's own
        if client is None or not getattr(self, "orchestrated", True):
            return meal
        if not wait_until(client.service_is_ready, timeout_s, ctx):
            return meal
        from rammp_orchestrator_interfaces.srv import GetWorldState
        future = client.call_async(GetWorldState.Request())
        if not wait_until(future.done, timeout_s, ctx) or future.result() is None:
            return meal
        live = json.loads(future.result().snapshot_json or "{}")
        if meal is not None:
            live["objects"] = dict(live.get("objects") or {}, **{
                k: v for k, v in (meal.get("objects") or {}).items() if (v or {}).get("source") == "meal_look"})
        return live

    def _live_tracked_xy(self, robot, ctx, classes, max_age_s: float = 15.0) -> tuple[float, float] | None:
        """Freshest tracked object XY in arm_mount frame from live orchestrator world state (or kept snapshot)."""
        from rammp_feeding import selection
        from rammp_feeding.config import cfg
        base = str(cfg.arm.base_frame)
        snap = None
        w = self._world_now(ctx, timeout_s=1.0)
        if w is not None:
            k = selection.kept()
            snap = {"instance_id": k.get("instance_id", ""), "world": w, "t": time.time()}
        got = selection.locate(robot, base, classes, max_age_s=max_age_s, snapshot=snap)
        if "xy" in got:
            return (float(got["xy"][0]), float(got["xy"][1]))
        any_got = selection.locate_any(robot, base, classes, max_age_s=max_age_s, snapshot=snap)
        if any_got is not None and "xy" in any_got:
            return (float(any_got["xy"][0]), float(any_got["xy"][1]))
        return None

    def _meal_stays_put(self, xy, told: str) -> None:
        """meal_mode: the chair does not move once the meal has begun -- its look measured the food, the fork's holder
        and the drink from where it stands, all within the arm's reach or said on its menu before anything was picked.
        So no line-up opens inside it: with the bowl out of reach the eat leg ends bowl_out_of_reach, the gripper
        empty, and the meal's menu says so. Outside meal_mode: nothing."""
        if not getattr(self, "_in_meal", False):
            return
        at = "" if xy is None else " at (%.3f, %.3f)" % (float(xy[0]), float(xy[1]))
        e = EngineError("bowl_out_of_reach", "the food%s is out of the arm's reach from here%s" % (
            at, ": %s" % told if told else ""), recoverable=True)
        e.told = told
        raise e

    def _guide_align(self, robot, arm, ctx, ui, initial_xy) -> str:
        self._meal_stays_put(initial_xy, "")                 # (never inside meal_mode: raises there)
        from rammp_feeding import align
        from rammp_feeding.config import cfg
        bowl_classes = ["food container", "food"]
        cup_classes = list(cfg.get("workspace.drink_cup.classes", DRINK_CLASSES) or DRINK_CLASSES)
        cup_xy = self._live_tracked_xy(robot, ctx, cup_classes, max_age_s=15.0)
        return align.guide_alignment(
            self, arm, ui, ctx,
            read_xy=lambda: self._live_tracked_xy(robot, ctx, bowl_classes, max_age_s=15.0),
            initial_xy=initial_xy,
            cup_xy=cup_xy,
            read_cup_xy=lambda: self._live_tracked_xy(robot, ctx, cup_classes, max_age_s=15.0),
            budget_s=float(cfg.get("reach.line_up_s", 120.0) or 120.0),
        )

    def _align_before_pick(self, robot, arm, ctx, step, ui) -> None:
        """URDF-derived cushioned pre-start alignment check (empty gripper, before moving).
        Green and amber proceed immediately with zero extra click; only genuinely RED opens the live Scene Camera
        alignment overlay (with Start anyway escape hatch if tracker is noisy)."""
        from rammp_feeding import align, reach, record
        from rammp_feeding.config import cfg
        if not (reach.on() and bool(cfg.get("reach.align_before_pick", True))):
            return
        if getattr(self, "_in_meal", False) and getattr(self, "_meal_reach_ok", False):
            log.info("  align: the meal's menu found the food in reach at this look -- not checked again")
            return
        try:
            rmap = align.get_reach_map(arm)
            if rmap is None:
                return
            bowl_xy = self._live_tracked_xy(robot, ctx, ["food container", "food"], max_age_s=15.0)
            if bowl_xy is None:
                log.info("  align: no fresh tracked bowl before pick -- proceeding to fork_look")
                return
            st, margin = rmap.check_point(bowl_xy)
            log.info("  align: tracked bowl at (%.3f, %.3f) -> %s (margin %.1f deg)", *bowl_xy, st, margin)
            record.event("align_pre_pick", xy=list(bowl_xy), status=st, margin_deg=round(margin, 1))
            if st in ("green", "amber"):
                return
            _, dist_m = rmap.nearest_target(bowl_xy)
            if dist_m <= 0.22:
                log.info("  align: tracked bowl is %.0f mm outside reach map (within odom3d bias) -- verifying with wrist camera at fork_look",
                         1000.0 * dist_m)
                return
        except Exception as e:  # noqa: BLE001
            log.warning("  align: pre-pick check skipped (%s: %s)", type(e).__name__, e)
            return
        tapped = self._guide_align(robot, arm, ctx, ui, initial_xy=bowl_xy)
        self._user_forced_start = (tapped == "start_anyway")
        ui.moving("Picking up the fork", 0.05, "pick_up_fork")

    def _check_fork_look_bowl(self, arm, bowl: dict | None, step=None) -> None:
        """Ground-truth wrist-camera check at fork_look while the gripper is still 100% empty.
        Raises BowlPrePickOutOfReach only if the real wrist-measured bowl is genuinely RED and the user did not
        already tap Start anyway."""
        from rammp_feeding import align, reach
        from rammp_feeding.config import cfg
        if self._user_forced_start or not (reach.on() and bool(cfg.get("reach.align_before_pick", True))):
            return
        if not bowl or "bowl_xy" not in bowl:
            return
        rmap = align.get_reach_map(arm)
        if rmap is None:
            return
        xy = (float(bowl["bowl_xy"][0]), float(bowl["bowl_xy"][1]))
        st, margin = rmap.check_point(xy)
        log.info("  align (fork_look wrist): bowl at (%.3f, %.3f) -> %s (margin %.1f deg)", *xy, st, margin)
        if st == "red":
            msg, _, _ = rmap.direction_for(xy)
            if step is not None and not getattr(self, "_in_meal", False):   # (meal_mode: no line-up, _meal_stays_put)
                step("align", 0.08, "Bowl is out of reach -- lining up the chair")
            raise align.BowlPrePickOutOfReach(xy, msg)

    def _feed_loop(self, robot, arm, ctx, step, ui, first: bool = True) -> dict:
        """One bite per Feed tap, until Finish is tapped, the bowl runs out, or there is no UI to wait on at all
        (standalone, no session: ui.connected is False right after the first ask()): {bites, bowl_empty}. Re-asks
        every node.feed_wait_poll_s while idle, each after a fresh progress heartbeat, well under the orchestrator's
        120 s silence timeout (the question stays the panel: no Stop-only panel between). A bite that ended in
        ui_text.BITE_RETRY_CODES (no bite felt, the mouth out of reach, no piece to pick) leaves the arm where the
        next bite starts from, as the old per-bite action did: the question says what happened and the meal goes on.
        Every other failure ends the meal (the action fails, the fork still held)."""
        from rammp_feeding import record, ui_text
        from rammp_feeding.config import cfg
        poll_s = float(cfg.node.feed_wait_poll_s)
        bites, deliveries = 0, 0
        last_fail, repeats = None, 0                             # (the same failure in a row: said at 3)
        self._belief = {"ended": None, "food": None}
        piece_note = None
        while True:
            if ctx is not None and hasattr(ctx, "checkpoint"):
                ctx.checkpoint()
            ctx.progress("wait_tap", 0.65, "Waiting for a choice between bites", pausable=False)
            t0 = time.monotonic()
            ended, food = (None, None) if first else (self._belief.get("ended"), self._belief.get("food"))
            text, default = ui_text.bite_choice(ended if first or ended is not None else "resumed", food,
                                                self._belief.get("message"),
                                                self._belief.get("repeat", 0), source=self._belief.get("source"),
                                                stage=self._belief.get("stage"), detail=self._belief.get("detail"))
            if piece_note:
                text = piece_note
            if getattr(self, "_holding", None) is True and ended != "bite" and ui_text.FOOD_ON_FORK not in text:
                text = "%s %s" % (ui_text.FOOD_ON_FORK, text)    # (Done eating / Have a drink put it back loaded:
                default = "same"                                 # said, the default stays Same bite again)
            buttons = ([FEED_BUTTON, OTHER_PIECE_BUTTON, RESCAN_BOWL_BUTTON, FINISH_BUTTON] if first else
                       [NEW_BUTTON, OTHER_PIECE_BUTTON, SAME_BUTTON, RESCAN_BOWL_BUTTON, FINISH_BUTTON])
            if getattr(self, "_meal_drink", False):          # (meal_mode: the fork put back, then the drink)
                buttons = buttons[:-1] + [MEAL_DRINK_BUTTON, buttons[-1]]
            buttons = [dict(b, default=True) if b["button_id"] == default else b for b in buttons]
            self._prepare(robot, arm)                            # (acquisition.sequence poke: planned meanwhile)
            tapped, chose_note = self._bite_question(ui, text, buttons, poll_s)   # (taps on the pieces, the stick)
            if tapped == OTHER_PIECE_BUTTON["button_id"]:
                record.event("bite_choice", button=tapped, default=default, ended=ended, food_check=food,
                             holding=getattr(self, "_holding", None), bites=bites)
                prep = getattr(self, "_prep", None)
                if prep is None:
                    was = getattr(self, "_holding", None)
                    self._holding = False                        # (_prepare plans only for an empty fork; the
                    try:                                         # belief about the fork kept: New bite says so)
                        self._prepare(robot, arm)
                    finally:
                        self._holding = was
                    prep = getattr(self, "_prep", None)
                picked_info = prep.next_piece() if prep is not None else None
                if picked_info is not None:
                    i_now, n_tot = picked_info
                    piece_note = ("Piece %d of %d highlighted in yellow. Tap %s to pick it up, or Different piece."
                                  % (i_now, n_tot, FEED_BUTTON["label"] if first else NEW_BUTTON["label"]))
                else:
                    piece_note = "No other piece in view right now. Tap Re-scan bowl or try feeding."
                continue
            piece_note = chose_note if tapped is None and chose_note else None   # (a piece chosen: its sentence kept)
            if tapped in (FINISH_BUTTON["button_id"], SAME_BUTTON["button_id"], RESCAN_BOWL_BUTTON["button_id"],
                          MEAL_DRINK_BUTTON["button_id"]):
                self._unprepare()                                # (no new piece: the plan and its view dropped)
            if tapped == RESCAN_BOWL_BUTTON["button_id"]:
                return {"bites": bites, "rescan_bowl": True}
            if tapped in {b["button_id"] for b in buttons}:          # (the label data: what was pressed, believing)
                record.event("bite_choice", button=tapped, default=default, ended=ended, food_check=food,
                             holding=getattr(self, "_holding", None), bites=bites)
                log.info("  [start_meal] pressed %s (the engine believed: %s, food check %s; default %s)", tapped,
                         ended, food, default)
            if tapped == SAME_BUTTON["button_id"]:
                self._holding = True                             # (the fork brought back as it is: no stab)
            elif tapped in (NEW_BUTTON["button_id"], FEED_BUTTON["button_id"]):
                self._holding = False                            # (a new piece picked up first)
            if tapped in (FEED_BUTTON["button_id"], NEW_BUTTON["button_id"], SAME_BUTTON["button_id"]):
                first = False
                try:
                    result = self._feed(robot, arm, step)
                except Exception as e:
                    from rammp_feeding import fork, scene
                    if isinstance(e, (Cancelled, fork.ForkLost, fork.LiftRecovered)):
                        raise
                    if isinstance(e, EngineError) and e.error_code in ui_text.BITE_RETRY_CODES:
                        log.warning("  [start_meal] the bite ended %s: %s -- the meal goes on", e.error_code, e)
                        try:
                            record.event("bite_failed", code=e.error_code, stage=self._belief.get("stage"),
                                         message=str(e)[:500])
                        except Exception:  # noqa: BLE001
                            pass
                        if self._belief.get("ended") != e.error_code:
                            self._belief = {"ended": e.error_code, "food": None, "message": str(e)}
                        self._belief.setdefault("source", ui_text.source_of(e.error_code, e, self._belief.get("stage")))
                        self._belief["detail"] = str(e)
                        log.warning("  [start_meal] the retry question: source %s, stage %s", self._belief["source"],
                                    self._belief.get("stage"))
                        key = (e.error_code, self._belief.get("stage"))
                        repeats = repeats + 1 if key == last_fail else 1
                        last_fail = key
                        self._belief["repeat"] = repeats
                        deliveries += e.error_code in ("no_bite", "presentation_refused")
                        if e.error_code in ("no_bite", "presentation_refused"):
                            self._ask_label(ui, deliveries)
                        continue
                    log.warning("  [start_meal] the bite failed unexpectedly (%s: %s) -- offering recovery",
                                type(e).__name__, e)
                    try:
                        record.event("bite_failed",
                                     code=getattr(e, "error_code", None) or type(e).__name__,
                                     stage=self._belief.get("stage"), message=str(e)[:500])
                    except Exception:  # noqa: BLE001
                        pass
                    tapped_rec = self._ask_recovery(
                        ui, "Feeding: interrupted",
                        "The bite was interrupted. Try the bite again, go back to the bowl, or put the fork back.",
                        e, [RETRY_BITE_BUTTON, BACK_BOWL_BUTTON, BACK_PUT_FORK_BUTTON],
                    )
                    if tapped_rec == RETRY_BITE_BUTTON["button_id"]:
                        try:
                            self._away_from_user(robot, arm, step, 0.85)
                            self._out_of_bowl(arm)
                        except Exception as e_rec:  # noqa: BLE001
                            log.warning("  [start_meal] recovery retract before retry failed (%s)", e_rec)
                        try:
                            over = bool(scene.is_at_food_detect_start(arm))
                        except Exception:  # noqa: BLE001
                            over = False
                        if not over:
                            try:
                                over = bool(self._back_over_bowl(robot, arm))
                            except Exception:  # noqa: BLE001
                                over = False
                        self._holding = None
                        if not over:
                            return {"bites": bites, "rescan_bowl": True}
                        self._belief = {"ended": "delivery_retry", "food": None,
                                        "message": "The last bite was interrupted. Choose Same bite again or New bite."}
                        continue
                    if tapped_rec == BACK_BOWL_BUTTON["button_id"]:
                        try:
                            self._away_from_user(robot, arm, step, 0.85)
                            self._out_of_bowl(arm)
                        except Exception as e_rec:  # noqa: BLE001
                            log.warning("  [start_meal] recovery retract back to bowl failed (%s)", e_rec)
                        self._holding = False
                        try:
                            over = bool(scene.is_at_food_detect_start(arm))
                        except Exception:  # noqa: BLE001
                            over = False
                        if not over:
                            return {"bites": bites, "rescan_bowl": True}
                        self._belief = {"ended": None, "food": None, "message": "Back at the bowl."}
                        continue
                    if tapped_rec == BACK_PUT_FORK_BUTTON["button_id"]:
                        return {"bites": bites}
                    raise
                last_fail, repeats = None, 0
                bites += bool(result.get("bite_taken"))
                if result.get("bowl_empty"):
                    return {"bites": bites, "bowl_empty": True}
                if result.get("finish_meal"):
                    return {"bites": bites}
                if result.get("choose_other"):
                    self._holding = False
                    self._belief = {"ended": "pickup_empty", "food": False,
                                    "message": "No food stayed on the fork. Pick another piece or tap New bite."}
                    continue
                ended = ("bite" if result.get("bite_taken") else "declined" if result.get("declined") else
                         "not_now" if result.get("not_now") else "early_food")
                if self._belief.get("ended") != ended:          # (_after_delivery's own, with its food check, kept)
                    self._belief = {"ended": ended, "food": None}
                deliveries += 1
                if ended != "declined":                         # (no open mouth: nothing touched, nothing to ask)
                    self._ask_label(ui, deliveries)
                continue
            if tapped == FINISH_BUTTON["button_id"]:
                return {"bites": bites}
            if tapped == MEAL_DRINK_BUTTON["button_id"]:
                return {"bites": bites, "drink": True}
            if ui.connected is False:                 # no UI session at all: nothing left to wait on
                return {"bites": bites}
            if time.monotonic() - t0 < 1.0:           # the question not sent (the bridge not ready): no busy loop
                time.sleep(1.0)

    def _ask_label(self, ui, n: int) -> dict | None:
        """The labelling mode (delivery.label.use): after delivery n, what really happened, asked by what the engine
        believed (ui_text.LABEL_ASK), then the fork's state where the answer does not settle it (LABEL_FORK) -- at most
        two single-tap panels, each delivery.label.timeout_s (10 s) at most: no press, "unlabelled", and the meal goes
        on. A bite confirmed with Got it is the person's own label: recorded, nothing asked. Event bite_label: the
        answers, the engine's belief, what the delivery measured (deliver.LAST: times presented / bite felt / back-off,
        the bite's peak and threshold, the approach's stop) and the last food check (food_check.LAST)."""
        from rammp_feeding import deliver as dv, food_check, record, ui_text
        from rammp_feeding.config import cfg
        if not dv.label_on():
            return None
        b = dict(getattr(self, "_belief", {}) or {})
        ended, how = b.get("ended"), b.get("how")
        kind = ({"got_it": None, "early": "early", "food_check": "felt"}.get(how, "felt") if ended == "bite" else
                "early" if ended == "early_food" else "no_bite" if ended in ("no_bite", "not_now") else
                "refused" if ended == "presentation_refused" else None)
        timeout = float(cfg.get("delivery.label.timeout_s", 10.0))
        label = dict(bite=n, ended=ended, how=how, food_check=b.get("food"), what=None, fork=None,
                     t_asked=time.time())
        if kind is None:
            label["what"] = "got_it" if how == "got_it" else None
        else:
            question, choices = ui_text.LABEL_ASK[kind]
            got = ui.ask(question, [{"button_id": i, "label": t} for i, t in choices], timeout_s=timeout)
            label["what"] = got if got in {i for i, _ in choices} else "unlabelled"
        if label["what"] in ui_text.LABEL_EMPTY + ("got_it",):
            label["fork"] = "fork_empty"                     # (implied: taken)
        elif label["what"] not in (None, "unlabelled"):
            question, choices = ui_text.LABEL_FORK
            got = ui.ask(question, [{"button_id": i, "label": t} for i, t in choices], timeout_s=timeout)
            label["fork"] = got if got in {i for i, _ in choices} else "unlabelled"
        label.update(t_answered=time.time(), delivery={k: v for k, v in dv.LAST.items()},
                     food_check_last=dict(food_check.LAST))
        record.event("bite_label", **label)
        log.info("  [start_meal] label for delivery %d: %s, fork %s (the engine believed %s/%s)", n, label["what"],
                 label["fork"], ended, how)
        return label

    def _finish_feeding(self, robot, arm, ctx, step) -> dict:
        """Recovery/escape-hatch action: the fork put back on its own (e.g. after start_meal ended early, Stopped
        with the fork still in the gripper). Uses visual empty-holder put-back automatically when the chair moved and
        fork_holder_seg.pt is active; otherwise enforces BaseMoved as before."""
        from rammp_feeding import fork
        visual_put = False
        if fork.holding():
            moved_why = fork.driven_why(getattr(self, "_chair_at_pick", None), self._chair_total())
            if moved_why and fork.visual_put_back_on():
                log.info("  [finish_feeding] chair moved since pick (%s) -- using visual empty-holder put-back", moved_why)
                visual_put = True
            else:
                self._check_base(robot)
        if not fork.holding():
            if self._fork_id is not None or self._held_seen == FORK_PERCEPTION_CLASS:
                self._fork_id = None
                ctx.write_world_state(gripper={"holding": None})
                log.info("  world state: the gripper holds nothing (the fork was on its stand already)")
            return {"put_down": True, "already_on_stand": True}
        self._away_from_user(robot, arm, step, 0.3)
        self._out_of_bowl(arm)                              # (a meal stopped in the bowl: out of it first)
        step("put_down_fork", 0.5, "Putting the fork back")
        put = self._fork(robot, arm, "put_down_fork", ctx, step, visual=visual_put)
        self._sync_fork(ctx)
        return put

    @staticmethod
    def _out_of_bowl(arm) -> None:
        """Before a put-back: the utensil's tip over the bowl and under our free-space floor there (a meal stopped in
        the poke, the rise, the wiggle or the scoop): straight up to food_detect_start's height first, so the put-back's
        plan starts clear of the bowl (the 2026-12-07 Stop campaign: from mid-poke, every way back over the holder and
        to fork_look took the tip under our floor, the fork left held). Anywhere else (at the holder: fork.recover's),
        nothing."""
        import math
        from rammp_feeding import scene
        from rammp_feeding.acquire import rise
        from rammp_feeding.config import cfg
        try:
            ws, tip = scene.workspace(), arm.tip()
            over = math.hypot(tip[0] - ws["bowl_xy"][0], tip[1] - ws["bowl_xy"][1]) < ws["bowl_radius"] + float(
                cfg.motion.free_space.bowl_margin_m) + 0.04
            low = over and tip[2] < scene.tip_floor(float(tip[0]), float(tip[1])) + 0.025
        except (OSError, KeyError, ValueError):              # (no bowl read this meal: nothing of ours to clear)
            return
        if low:
            log.info("  the fork's tip in the bowl: straight up out of it before the put-back")
            rise(arm, "out of the bowl")

    def _sync_fork(self, ctx) -> None:
        """The world state's gripper.holding as the fork's own state says (fork.holding(): utensil_state.json, saved
        as the fingers take the fork and as they let it go), written once each time it changes, between steps -- not
        only at an action's end, so a run stopped or failed between the grip and the release leaves it said (box
        opening's _sync_held). Held: a fresh fork object (_write_fork_holding); let go: holding cleared. One write
        each way; one the orchestrator refuses is logged by the engine library and not retried."""
        from rammp_feeding import fork
        held = fork.holding()
        if held == (self._fork_id is not None):
            return
        if held:
            self._fork_id = self._write_fork_holding(ctx)
            log.info("  world state: the gripper holds the fork (%s)", self._fork_id)
        else:
            self._fork_id = None
            self._chair_at_pick = None
            ctx.write_world_state(gripper={"holding": None})
            log.info("  world state: the gripper holds nothing")

    def _sync_fork_after(self, ctx) -> None:
        """_sync_fork as a failed action ends (not after a cancel: the engine library takes no write then); never in
        the way of the failure itself."""
        try:
            if not ctx.cancelled():
                self._sync_fork(ctx)
        except Exception as e:  # noqa: BLE001
            log.warning("  world state not updated as the action failed: %s", e)

    def _write_fork_holding(self, ctx) -> str:
        """A fresh fork object (issue #8: this engine creates it itself, unlike Perception-reported objects
        elsewhere) and the gripper set to hold it."""
        fork_id = "fork_%s" % uuid.uuid4().hex[:8]
        ctx.update_object(fork_id, perception_class=FORK_PERCEPTION_CLASS)
        ctx.write_world_state(gripper={"holding": fork_id})
        return fork_id

    def _find_bowl(self, robot, arm, step, pct: tuple[float, float], over: bool = False,
                   seen: dict | None = None, remeasure: bool = False) -> dict:
        """This meal's bowl: the scene camera's reading -- with none, this meal's pick's look from fork_look (seen:
        scene_camera.from_fork_look's), else where it is laid -- then the wrist camera's from over it
        (scene_state.json), the arm left at food_detect_start. Once a meal (start_meal, or the meal's first feed); every
        bite after it uses it. over: the arm still over the fork's holder (utensil.pick.then_home off), the move to the
        bowl said so. remeasure: Re-scan bowl -- the wrist camera measures it again from over it (cli.detect). In
        meal_mode it is always measured again there, the look aimed and checked (_aimed_bowl)."""
        from rammp_feeding import record
        from rammp_feeding.cli import detect
        from rammp_feeding.scene_camera import locate
        record.end_session()
        step("locate", pct[0], "Finding the bowl")
        st = locate(robot, record.session("meal"), fresh=seen)
        step("detect", pct[1], "Taking the fork over the bowl" if over else "Looking at the bowl")
        from rammp_feeding import reach
        aimed = self._aimed_bowl()
        try:
            detect(robot, arm, remeasure=remeasure, **({"aimed": True} if aimed else {}))
        except reach.OutOfReach as e:
            if not self._fork_held():
                raise
            self._put_back_first(robot, arm, step, e)   # (raises bowl_out_of_reach once the fork is back)
        self._meal = True
        from rammp_feeding import food_check, perception
        perception.avoid_clear()                        # (a new meal: no spot where a stab came up empty yet)
        if food_check.on() and getattr(self, "_holding", False) is False:   # (never with a piece on it, or not known)
            food_check.take_reference(robot, arm)
        else:
            food_check.forget()
        food_check.crops.start(robot, arm, lambda: getattr(self, "_holding", None), record.session("meal"))
        return st

    def _aimed_bowl(self) -> bool:
        """meal_mode's eat leg with meal.remeasure.use (on): the bowl is measured again from over it before the leg's
        first bite, the wrist camera aimed at the place the meal's look gave it and the look checked (cli.detect's
        aimed, rammp_feeding/aimed_look.py) -- whatever perception.fork_look_bowl.skip_wrist_look says: the look's
        place may be minutes old (meal.look_after_leg false) and the bowl may have been nudged since."""
        from rammp_feeding.cli import aimed_settings
        return bool(getattr(self, "_in_meal", False)) and bool(aimed_settings()["use"])

    def _put_back_first(self, robot, arm, step, e) -> None:
        """The bowl out of reach once the fork is held (the look after the pick, its line-up refused with the fork held,
        or the move over it refused: e, reach.OutOfReach with what the user is to do): the fork put back in its stand
        first ("The bowl is too far. Putting the fork back first."), the normal put-back, and only then the move said:
        the action ends bowl_out_of_reach (recoverable), its panel "Move closer, about 5 cm, then start the meal again"
        with the fork in its holder. 2026-12-08 02:26, Snorlax: told to move the chair with the fork held, the user
        did, and the put-back then met the stand where the chair had left it."""
        from rammp_feeding import record, ui_text
        _, ctx = self._run_ui
        told = getattr(e, "told", "") or ""
        log.warning("  the bowl out of reach with the fork held (%s): the fork put back first, then the user told: %s",
                    e, told)
        record.event("put_back_first", why=str(e)[:500], told=told)
        self._check_base(robot)
        self._out_of_bowl(arm)
        step("put_down_fork", 0.9, ui_text.PUT_BACK_FIRST)
        try:
            self._fork(robot, arm, "put_down_fork", ctx, step)
        except Exception as pe:
            if not isinstance(pe, Cancelled):
                pe.put_back_failed = True               # (start_meal: the put-back's panel, not "Find bowl: failed")
            raise
        self._sync_fork(ctx)
        step("lineup", 0.95, ui_text.FORK_BACK)
        raise EngineError("bowl_out_of_reach", "%s -- %s -- %s%s" % (e, ui_text.FORK_BACK_FIRST, ui_text.TOLD, told),
                          recoverable=True) from e

    def _watch_chair(self) -> None:
        """The MIB's status for the node's life (ros.mib_status, read only, best effort): its ground speed into
        fork.DriveWatch (utensil.pick.base_moved), so a drive between the pick and the put-back is known across actions.
        Never in the way of the engine: no topic, no message type, nothing watched (the put-back as before)."""
        from rammp_feeding import fork
        from rammp_feeding.config import cfg
        topic = cfg.ros.get("mib_status", None)
        if not topic or not fork.base_moved_on():
            return
        try:
            from rammp_base_interfaces.msg import MibStatus
            from rclpy.qos import qos_profile_sensor_data
            B = fork._bm()
            self._chair = fork.DriveWatch(float(B.get("min_speed_mps", 0.03)), float(B.get("min_s", 0.5)))
            self.create_subscription(MibStatus, str(topic), lambda m: self._chair.feed(m.speed, time.monotonic()),
                                     qos_profile_sensor_data)
            log.info("  the chair's drives watched on %s (utensil.pick.base_moved)", topic)
        except Exception as e:  # noqa: BLE001
            self._chair = None
            log.warning("  %s not watched (%s: %s): the put-back cannot tell a chair driven since the pick", topic,
                        type(e).__name__, e)

    def _watch_stick(self) -> None:
        """The joystick (XYTwist) and the base's control (the MIB's ControlStatus token, SHARED) for the node's life,
        as fridge peering makes them (stick.NodeStick): the meal's menu and the bite's piece choice select with the
        stick only while the base is SHARED and ours. meal.stick.use false, or no interfaces: taps and the panel
        only."""
        from rammp_feeding import stick
        try:
            S = stick.S()
            if not bool(S["use"]):
                return
            self._meal_stick = stick.NodeStick(self, S)
            log.info("  the joystick on %s selects in meal_mode while the base is SHARED and ours (meal.stick)",
                     S["topic"])
        except Exception as e:  # noqa: BLE001
            self._meal_stick = None
            log.warning("  meal_mode's joystick off (%s: %s): taps and the panel only", type(e).__name__, e)

    def _chair_total(self) -> float | None:
        """How far the chair has been driven so far (fork.DriveWatch.total), or None where not known."""
        watch = getattr(self, "_chair", None)
        return None if watch is None else watch.total()

    def _check_base(self, robot) -> None:
        """Before a put-back: fork.BaseMoved (chair_moved, the put-back refused before it moves) where the MIB's ground
        speed says the chair was driven since the pick (utensil.pick.base_moved); else nothing (driven too little, or
        not known: the put-back goes as before, its torque guard and Release the fork the last defence)."""
        from rammp_feeding import fork, record, ui_text
        at, now = getattr(self, "_chair_at_pick", None), self._chair_total()
        why = fork.driven_why(at, now)
        if at is not None and now is not None:
            record.event("chair_since_pick", driven_m=round(now - at, 3), refused=why is not None)
        if why:
            raise ui_text.tag(fork.BaseMoved(why), "engine_check")

    @staticmethod
    def _release_offered(code: str, error) -> bool:
        """The fork held and the put-back cannot go where the pick was: the chair driven since (chair_moved), or the
        block met the stand off its place, or where the pick was is not known (put back by hand). The failure panel
        then carries Release the fork."""
        from rammp_feeding import ui_text
        text = str(error)
        return code == "chair_moved" or ui_text.STAND_MET in text or (
            code in ("fork_putdown_failed", "move_failed") and "put it back by hand" in text)

    def _offer_release(self, ui, ctx, text: str, label: str) -> None:
        """The failure panel with Release the fork beside Stop (ui.ask: the button is this panel's own, the action still
        running -- no new action for the orchestrator), waited on RELEASE_WAIT_S. Tapped: the fingers let go
        (fork.release_by_hand: the closed position at the stand's low force, nothing else moves), the fork's state and
        the world state's gripper.holding cleared, and a notice says so. Never in the way of the failure itself."""
        from rammp_feeding import fork, record, ui_text
        try:
            tapped = ui.ask(text, [RELEASE_FORK_BUTTON], timeout_s=RELEASE_WAIT_S, title="%s: failed" % label,
                            style="error")
        except BaseException as e:  # noqa: BLE001           (Stop, or the panel gone: the failure as it was)
            log.info("  the release panel ended: %s", type(e).__name__)
            return
        if tapped != RELEASE_FORK_BUTTON["button_id"]:
            return
        try:
            record.event("button", button=tapped, at="put-back failure")
            fork.release_by_hand(self._gripper())
            self._sync_fork(ctx)
            ui.notice(ui_text.RELEASED, title="%s: the fork released" % label)
        except Exception as e:  # noqa: BLE001
            log.error("  Release the fork: %s: %s", type(e).__name__, e)
            ui.error(ui_text.failure("fork_putdown_failed", "the release: %s" % e, fork_held=self._fork_held(),
                                     stage="release", error=e))

    # -- the action's UI goal: capability_engine's own _ui_* (ENGINES_SHA), two of its callbacks extended ------------
    # The bridge answers a RequestUserInput goal's accept before its execute callback has made the goal its active one
    # (rammp-ui-bridge ui_bridge_node.py: _on_request_user_input_goal accepts, _on_request_user_input_execute sets
    # _active_input_goal). The library flushes the panel to the goal the moment it is accepted (_ui_on_goal_response);
    # an UpdateUserInputPanel that lands in between is refused "no active RequestUserInput goal", and the library then
    # drops the goal it holds and opens another, which the bridge rejects ("another engine's goal is already active":
    # its own first one). From then on the engine holds no goal, every panel opens one more and is rejected, and the
    # screen keeps the first panel for the rest of the action (2026-12-06 19:55, sheppy: "Move closer, about 5 cm"
    # never shown). Here a refusal of that kind against the goal still held is sent again (UI_UPDATE_RETRY_S) before
    # the library's own reopen; and every rejected goal is counted on the run (ui_rejected) for the line-up.

    def _ui_on_update_response(self, run, token, goal_handle, future, *args, **kwargs) -> None:
        try:
            response = future.result()
        except Exception:  # noqa: BLE001  (the library logs it)
            response = None
        tries = getattr(run, "feeding_ui_retry", (None, 0))
        tries = tries[1] if tries[0] is goal_handle else 0
        if response is not None and not response.accepted and "no active" in str(getattr(response, "message", "")) \
                and tries < len(UI_UPDATE_RETRY_S):
            with run.ui_lock:
                ours = not run.ui_closed and run.ui_goal_handle is goal_handle
            if ours:
                run.feeding_ui_retry = (goal_handle, tries + 1)
                log.info("  UI: the panel's update refused (%s) just after its goal was accepted: sent again in "
                         "%.1f s, the goal kept", response.message, UI_UPDATE_RETRY_S[tries])
                timer = threading.Timer(UI_UPDATE_RETRY_S[tries], self._ui_update_again, (run, goal_handle))
                timer.daemon = True
                timer.start()
                return
        super()._ui_on_update_response(run, token, goal_handle, future, *args, **kwargs)

    def _ui_update_again(self, run, goal_handle) -> None:
        """The run's whole panel sent again by the library's own update (_ui_update_panel): to the goal it holds, its
        answer back to _ui_on_update_response; or, where that goal has ended meanwhile (a button), in a fresh goal, as
        the library's reopen would have."""
        import json
        import types
        with run.ui_lock:
            # Identity checks only: rclpy Humble's ClientGoalHandle.__eq__(None) raises AttributeError on None.goal_id.
            if run.ui_closed or (run.ui_goal_handle is not None and run.ui_goal_handle is not goal_handle):
                return                                       # (the run over, or a newer goal already holds the panel)
            state = dict(run.ui_desired_state)
        panel = json.loads(state["panel_json"]) if "panel_json" in state else None
        self._ui_update_panel(types.SimpleNamespace(_run=run), panel_json=panel, objects=state.get("objects"),
                              selected_instance_id=state.get("selected_instance_id"))

    def _ui_on_goal_response(self, run, send_future) -> None:
        super()._ui_on_goal_response(run, send_future)
        try:
            handle = send_future.result()
        except Exception:  # noqa: BLE001  (a send that failed: not a rejection)
            return
        if handle is None or not handle.accepted:
            run.feeding_ui_rejected = getattr(run, "feeding_ui_rejected", 0) + 1

    def _feed(self, robot, arm, step) -> dict:
        from rammp_feeding import scene
        from rammp_feeding.acquire import acquire, back_over
        from rammp_feeding.cli import perceive_target
        from rammp_feeding.config import cfg
        from rammp_feeding.deliver import deliver
        from rammp_feeding import food_check, fork, record, sensing
        from rammp_feeding.arm import MoveError, PlanError
        from rammp_feeding import poke
        N = cfg.node
        found_s = 0.0
        if not self._meal:                                  # the meal's first bite: its bowl found first (never the
            t0 = time.time()                                # reading a past meal left in scene_state.json)
            self._recover(robot, arm, to_bowl=False)
            self._find_bowl(robot, arm, step, (0.01, 0.03))
            found_s = time.time() - t0                      # (taken off the wait for an open mouth: within ~105 s still)
        tries, say = _NoFoodTries(), None
        while True:
            if self._holding:                               # the food still on the fork: present it again
                self._recover(robot, arm, to_bowl=False)
            else:
                if say is not None:
                    step("acquire", 0.25, say)
                try:
                    if self._pick_checked(robot, arm, step, scene, acquire, back_over, perceive_target, record, fork,
                                          MoveError, tries):
                        return {"bite_taken": False, "bowl_empty": True}
                finally:
                    self._unprepare()                        # (a plan not used: dropped with its view)
                if poke.on():
                    try:
                        poke.level(arm)
                    except MoveError as e:
                        self._fell_back("pickup_retry", "level", e, robot, arm)
                empty_act = self._after_pick_check(robot, arm, step, food_check, tries)
                if empty_act == "retry":
                    say = tries.say or "No food on the fork -- trying deeper"
                    continue
                if empty_act == "choose_other":
                    return {"bite_taken": False, "choose_other": True}
                if empty_act == "finish":
                    return {"bite_taken": False, "finish_meal": True}
                self._holding = True
            stage_dir = record.stage("deliver")
            info = {}
            carry = self._carry_panel(step)                  # (the panel from the swing to the mouth: _BitePress)
            self._press = arm.bite_press = carry
            try:
                rc = self._deliver(deliver, robot, arm, sensing, stage_dir, info, N, found_s, step, food_check, fork)
            except PlanError as e:                          # (the swing's plan refused: nothing moved, over the bowl)
                if info.get("stage", "swing") != "swing":
                    self._retry_if_over_bowl("delivery_retry", info.get("stage", "deliver"), e, arm)
                self._fell_back("delivery_retry", "swing", e, robot, arm)
            except MoveError as e:                          # (the bite's stop -- the hold's limit, the force estimate
                self._retry_if_over_bowl("delivery_retry", info.get("stage", "deliver"), e, arm)   # -- after retract)
            except NoFood:                                  # (No food tapped: the arm halted where it was)
                say = self._no_food(robot, arm, step, tries, info)
                continue
            finally:
                arm.bite_press = None
                self._carry = None
                if carry is not None:
                    carry.close()
            return self._after_delivery(robot, arm, rc, info)

    def _show_step(self, ui, message, pct, name) -> None:
        """A step's words on the panel: the carry's one panel while it is open (updated in place: no Stop-only panel,
        no second reader of the UI's events), else RunUI's moving panel with Stop."""
        carry = getattr(self, "_carry", None)
        if carry is None or not carry.active or not carry.update(message):
            ui.moving(message, pct, name)

    def _carry_panel(self, step):
        """The delivery's one panel (_BitePress), open from the swing: No food beside Stop (delivery.no_food.use);
        None with no action's UI."""
        from rammp_feeding.config import cfg
        run_ui = getattr(self, "_run_ui", None)
        if run_ui is None:
            return None
        p = _BitePress(*run_ui, {"ended": "waiting_for_bite", "holding": self._holding},
                       no_food=bool(cfg.get("delivery.no_food.use", True)))
        if p.with_no_food:
            self._carry = p
            p.open(CARRY_WORDS["swing"])
        return p

    def _no_food(self, robot, arm, step, tries, info) -> str:
        """No food tapped on the way or at the mouth: the arm halted where it was (NoFood); away from the user and back
        over the bowl, then try another piece (avoiding this spot), up to tries.max_tries."""
        from rammp_feeding import deliver as dv
        stage = info.get("stage", "swing")
        log.warning("  [start_meal] No food tapped during the %s -- the arm stopped; back over the bowl", stage)
        carry, self._carry = getattr(self, "_carry", None), None
        if carry is not None:
            carry.close()                                    # (its reader gone before the Stop watcher's comes back)
        step("retract", 0.9, "OK, no food on the fork. Going back to the bowl.")
        from rammp_feeding.arm import MoveError
        try:
            dv.retract(robot, arm)
        except MoveError as e:                               # (escaped the meal before: only where back over the bowl)
            self._retry_if_over_bowl("delivery_retry", "retract", e, arm)
        self._holding = False
        xy = ((getattr(self, "_last_target", None) or {}).get("piece") or {}).get("xy")
        if not tries.retry(xy):
            self._belief = {"ended": "pickup_empty", "food": False, "stage": "no_food", "message": tries.message}
            raise EngineError("pickup_empty", "No food tapped, %d stab(s) this bite" % tries.n, recoverable=True)
        return tries.say

    def _after_pick_check(self, robot, arm, step, food_check, tries) -> str | None:
        """Fast (~15 ms) forkfood.onnx check right after poke+rise over the bowl (before wasting 25 s swinging an
        empty fork to the user). On confirmed empty tines (p <= empty_max): auto-retries once deeper, and if still
        empty offers Try again / Different piece / Deliver anyway / Done eating right over the bowl."""
        from rammp_feeding import perception, record
        from rammp_feeding.config import cfg
        if not (food_check.on() and bool(cfg.get("food_check.nn.use", False))):
            return None
        cam = getattr(robot, "cameras", {}).get("camera") if isinstance(getattr(robot, "cameras", None), dict) else None
        if cam is None:
            return None
        try:
            time.sleep(0.15)
            _, rgb = cam.frame(after=time.time() - 0.05)
            p, _ = food_check.nn_score(rgb)
            empty_max = float(cfg.get("food_check.nn.empty_max", 0.20) or 0.20)
            food_min = float(cfg.get("food_check.nn.food_min", 0.80) or 0.80)
            verdict = food_check.judge(p, food_min, empty_max)
            log.info("  fork food after pick: %s (p=%.3f; empty <= %.2f, food >= %.2f)",
                     verdict.upper(), p, empty_max, food_min)
            record.event("fork_food", after="acquire", verdict=verdict, score=round(float(p), 4), nn=True)
            food_check.LAST.clear()
            food_check.LAST.update(after="acquire", verdict=verdict, score=float(p), t=time.time())
        except Exception as e:  # noqa: BLE001
            log.info("  fork food after pick skipped (%s: %s)", type(e).__name__, e)
            return None
        if verdict != food_check.EMPTY:
            return None
        xy = ((getattr(self, "_last_target", None) or {}).get("piece") or {}).get("xy")
        if xy is not None:
            perception.avoid(xy)
        # First miss: auto-retry once immediately with deeper pierce (+15 mm) without nagging the user.
        if tries.n <= 1:
            tries.say = "Missed the piece -- trying again deeper"
            log.warning("  [start_meal] empty fork after pick (p=%.3f) -- auto-retrying deeper", p)
            self._over_bowl_or_end(robot, arm)
            return "retry"
        # Subsequent miss: let the user choose Try again / Different piece / Deliver anyway / Done eating!
        run_ui = getattr(self, "_run_ui", None)
        if run_ui is None:
            return None
        ui, _ = run_ui
        self._over_bowl_or_end(robot, arm)
        tapped = ui.ask(
            "The fork came up empty. Tap Try again to pierce deeper, pick a different piece, or deliver anyway.",
            [RETRY_FOOD_BUTTON, OTHER_PIECE_BUTTON, DELIVER_ANYWAY_BUTTON, FINISH_BUTTON],
            timeout_s=STATE_ASK_WAIT_S,
            title="Start the meal: no food on fork",
        )
        record.event("bite_choice", button=tapped, at="after_pick", food_check_last=dict(food_check.LAST))
        if tapped == RETRY_FOOD_BUTTON["button_id"]:
            tries.say = "Trying again deeper"
            return "retry"
        if tapped == DELIVER_ANYWAY_BUTTON["button_id"]:
            return None
        if tapped == FINISH_BUTTON["button_id"]:
            return "finish"
        return "choose_other"

    def _pick_checked(self, robot, arm, step, scene, acquire, back_over, perceive_target, record, fork, MoveError,
                      tries=None) -> bool:
        """Pick up a piece with the wrist view open; True when the bowl is empty."""
        tries = tries or _NoFoodTries()
        prev_dropped = (getattr(self, "_belief", None) or {}).get("ended") in ("pickup_empty", "missed_bite")
        extra_depth_m = 0.015 * (tries.n + (1 if prev_dropped else 0))
        view = self._wrist_view(robot, arm)
        try:
            empty = self._pick_up(robot, arm, step, view, scene, acquire, back_over, perceive_target, record,
                                  fork, MoveError, extra_depth_m=extra_depth_m)
        finally:
            if view is not None:
                view.close()
        if empty:
            return True
        tries.stabbed()
        return False

    def _bite_question(self, ui, text: str, buttons: list, timeout_s: float):
        """The question between bites, asked -> (the button id or None, the panel's sentence after a piece chosen on
        the picture, "" none): bite_choice.py (a tap on a piece, the stick in meal_mode); without a pollable UI, as
        RunUI.ask always asked it."""
        from rammp_feeding import bite_choice
        if not bite_choice.Question.usable(ui):
            return ui.ask(text, buttons, timeout_s=timeout_s), ""
        return bite_choice.ask(self, ui, text, buttons, timeout_s)

    def _prepare(self, robot, arm) -> None:
        """acquisition.sequence poke: while the question is on the screen, the next piece found and its poke planned
        (poke.Prepared: its own thread, nothing moved), the wrist view up showing the pieces -- where the next press
        picks a new piece (the fork not believed to hold one) and the arm is at food_detect_start. Kept across
        re-asks; dropped (_unprepare) at Finish or Same, or once the bite's pick-up is done."""
        from rammp_feeding import poke, record, scene
        if not poke.on() or getattr(self, "_prep", None) is not None or getattr(self, "_holding", False):
            return
        try:
            if not scene.is_at_food_detect_start(arm):
                return
            record.bite()
            self._prep_view = self._new_wrist_view(robot, arm)
            if self._prep_view is not None:
                self._prep_view.look()
            self._prep = poke.Prepared(robot, arm, self._prep_view, out_of=lambda: record.stage("perceive"))
        except Exception as e:  # noqa: BLE001                (planned at the press instead)
            log.warning("  poke: not prepared before the press (%s: %s)", type(e).__name__, e)

    def _unprepare(self) -> None:
        prep, view = getattr(self, "_prep", None), getattr(self, "_prep_view", None)
        self._prep = self._prep_view = None
        if prep is not None:
            prep.stop()
        if view is not None:
            view.close()

    def _poke_up(self, robot, arm, step, view, perceive_target, record, fork, MoveError,
                 extra_depth_m: float = 0.0) -> bool:
        """acquisition.sequence poke's pick-up: the plan made before the press where it still holds (poke.Prepared;
        the first pick-up after a press only, unless piercing deeper after a dropped bite), else the piece found and
        planned now; automatically skips unreachable pieces in one scan. True: the bowl is empty."""
        from rammp_feeding import perception, poke, scene, wrist_view
        prep = getattr(self, "_prep", None)
        self._prep = None
        if extra_depth_m > 0.0:
            if prep is not None:
                prep.stop()
            p, why = None, "deeper pierce (+%.0f mm) after dropped food" % (1000 * extra_depth_m)
        else:
            p, why = prep.take() if prep is not None else (None, "not planned ahead")
        record.event("poke_ready", ahead=p is not None, why=why)
        if p is not None:
            log.info("  [start_meal] poke: planned before the press, %.1f s ago", time.time() - p["t"])
            target = p["target"]
        else:
            log.info("  [start_meal] poke: looked and planned at the press (%s)", why)
            if not scene.is_at_food_detect_start(arm):
                step("over", 0.05, "Moving over the bowl")
                self._recover(robot, arm)
                if not self._back_over_bowl(robot, arm):
                    raise MoveError("not over the bowl -- not poking")
            step("perceive", 0.1, "Finding the food" if view is None else wrist_view.LOOKING)
            if view is not None:
                view.look()
            try:
                rc, target = perceive_target(robot, arm)
            except (MoveError, RuntimeError, ValueError) as e:
                self._fell_back("pickup_retry", "perceive", e, robot, arm)
            if rc == 3:
                return True
            if rc != 0:
                self._belief = {"ended": "no_pickable_piece", "food": None}
                raise EngineError("no_pickable_piece", "food is left in the bowl but no piece can be picked up")
            try:
                p, target, _ = poke.plan_best(robot, arm, target, extra_depth_m=extra_depth_m)
            except (MoveError, RuntimeError, ValueError) as e:
                xy = (target.get("piece") or {}).get("xy") if isinstance(target, dict) else None
                if xy is not None:
                    perception.avoid(xy)
                self._fell_back("pickup_retry", "acquire", e, robot, arm)
        self._last_target = target                               # (where it aimed: fork_wiggle's retries)
        if view is not None:
            view.aim(target)                                     # (the yellow ring, at once)
        step("acquire", 0.25, "Picking up the food" if view is None else wrist_view.AIMING)
        try:
            poke.run(robot, arm, p, record.stage("acquire"))
        except (fork.ForkLost, fork.LiftRecovered):
            raise
        except (MoveError, RuntimeError, ValueError) as e:           # (refused before moving, or a guard's stop)
            self._fell_back("pickup_retry", "acquire", e, robot, arm)
        return False

    def _pick_up(self, robot, arm, step, view, scene, acquire, back_over, perceive_target, record, fork, MoveError,
                 extra_depth_m: float = 0.0):
        """A new piece found and picked up (the bite's first half), the wrist view told what it shows as it goes.
        True: the bowl is empty (nothing picked up). acquisition.sequence poke: _poke_up."""
        from rammp_feeding import poke
        if poke.on():
            return self._poke_up(robot, arm, step, view, perceive_target, record, fork, MoveError,
                                 extra_depth_m=extra_depth_m)
        if not scene.is_at_food_detect_start(arm):
            step("over", 0.05, "Moving over the bowl")
            self._recover(robot, arm)
            back_over(arm)                              # (out of the bowl: straight back across, no planner)
            arm.travel(scene.overlook_joints(arm), "to food_detect_start")
        from rammp_feeding import wrist_view                     # (with the view: its words, the picture's legend)
        step("perceive", 0.1, "Finding the food" if view is None else wrist_view.LOOKING)
        if view is not None:
            view.look()
        try:
            rc, target = perceive_target(robot, arm)
        except (MoveError, RuntimeError, ValueError) as e:      # (a depth read, implausible food: nothing moved)
            self._fell_back("pickup_retry", "perceive", e, robot, arm)
        if rc == 3:
            return True
        if rc != 0:
            self._belief = {"ended": "no_pickable_piece", "food": None}
            raise EngineError("no_pickable_piece", "food is left in the bowl but no piece can be picked up")
        self._last_target = target                               # (where it aimed: fork_wiggle's retries)
        if view is not None:
            view.aim(target)
            target = self._piece_choice(view, target)
            self._last_target = target
        step("acquire", 0.25, "Picking up the food" if view is None else wrist_view.AIMING)
        try:
            acquire(robot, arm, target, record.stage("acquire"))
        except (fork.ForkLost, fork.LiftRecovered):
            raise                                                    # (the fork not in the fingers: the meal ends)
        except (MoveError, RuntimeError, ValueError) as e:           # (refused before moving, or a guard's stop)
            self._fell_back("pickup_retry", "acquire", e, robot, arm)
        return False

    def _piece_choice(self, view, target):
        """The user's window to pick another piece on the wrist view (piece_choice.py, node.wrist_view.choose_s) ->
        the target the fork goes for. No action's UI, choose_s 0, one piece: target as it was."""
        if getattr(self, "_run_ui", None) is None:
            return target
        from rammp_feeding import piece_choice
        return piece_choice.run(self, view, target)

    def _wrist_view(self, robot, arm):
        """This bite's wrist view (rammp_feeding/wrist_view.py), or None: node.wrist_view.use off, no action's UI, or
        it could not start (logged; the bite goes on without it). The one up since the question (poke's _prepare):
        that one, once."""
        view = getattr(self, "_prep_view", None)
        if view is not None:
            self._prep_view = None
            return view
        return self._new_wrist_view(robot, arm)

    def _new_wrist_view(self, robot, arm):
        from rammp_feeding import wrist_view
        run_ui = getattr(self, "_run_ui", None)
        if run_ui is None or not wrist_view.on():
            return None
        try:
            return wrist_view.WristView(run_ui[0], robot, arm)
        except Exception as e:  # noqa: BLE001
            log.warning("  wrist view: not started (%s: %s)", type(e).__name__, e)
            return None

    def _deliver(self, deliver, robot, arm, sensing, stage_dir, info, N, found_s, step, food_check, fork):
        stages = {"swing": (0.5, CARRY_WORDS["swing"]), "present": (0.6, CARRY_WORDS["present"]),
                  "bite": (0.8, CARRY_WORDS["bite"]), "retract": (0.9, CARRY_WORDS["retract"])}
        return deliver(robot, arm, sensing.now().face(arm), stage_dir, info=info,  # noqa: E128
                     open_timeout_s=max(float(N.open_mouth_timeout_s) - found_s, float(N.open_mouth_min_s)),
                     bite_timeout_s=float(N.bite_timeout_s), settle_s=float(N.bite_settle_s),
                     step=lambda name: (info.__setitem__("stage", name), step("deliver", *stages[name]),
                                        food_check.note_phase("deliver." + name, stages[name][1])),
                     say=lambda text: step("deliver", 0.9, text), ask=self._let_go_ask("deliver", 0.9))

    def _let_go_ask(self, name: str, pct: float):
        """The back-off's question once the fork has been held past delivery.back_off_ask_s (deliver.back_off): the
        action's panel (RunUI.ask: the buttons and Stop; Stop cancels), a progress step first so the orchestrator hears
        the action is alive. None without an action's UI (the CLI): the back-off waits as before."""
        run_ui = getattr(self, "_run_ui", None)
        if run_ui is None:
            return None
        ui, ctx = run_ui

        def ask(text, buttons, timeout_s):
            ctx.progress(name, pct, text, pausable=False)
            return ui.ask(text, buttons, timeout_s=timeout_s)
        return ask

    def _fell_back(self, code: str, stage: str, e: Exception, robot, arm) -> None:
        """A bite that failed with the arm safe over or near the bowl (a refusal before moving, a guard's stop in the
        plunge or the scoop, the swing's plan refused): the arm back to food_detect_start (_back_over_bowl) and
        EngineError(code: pickup_retry / delivery_retry, in ui_text.BITE_RETRY_CODES), so the meal's question comes
        back with what failed -- what is on the fork not claimed (_holding not known). Where the arm cannot get back
        over the bowl: the original failure, as before."""
        log.warning("  [start_meal] the bite failed at %s: %s -- back over the bowl", stage, e)
        if not self._back_over_bowl(robot, arm):
            raise e
        self._holding = None
        from rammp_feeding import ui_text
        self._belief = {"ended": code, "food": None, "stage": stage, "message": str(e),
                        "source": ui_text.source_of(code, e, stage)}
        raise EngineError(code, "%s: %s" % (stage, e), recoverable=True) from e

    def _retry_if_over_bowl(self, code: str, stage: str, e: Exception, arm) -> None:
        """A bite's failure after which the arm may already be back at food_detect_start (deliver retracts before it
        re-raises the bite's stop; the No food path's own retract): there, the fork held -- EngineError(code, in
        ui_text.BITE_RETRY_CODES), the question again with what failed, the food on the fork not claimed. Anywhere
        else (not verified safe): e, as before -- the meal ends where the arm stopped. Nothing moves here."""
        from rammp_feeding import fork, scene, ui_text
        if isinstance(e, (fork.ForkLost, fork.LiftRecovered)):   # (the fork not in the fingers: never the question)
            raise e
        try:
            there = bool(scene.is_at_food_detect_start(arm))
        except Exception:  # noqa: BLE001
            there = False
        if not there or not self._fork_held():
            raise e
        log.warning("  [start_meal] the bite failed at %s with the arm back over the bowl (%s) -- the question again",
                    stage, e)
        self._holding = None
        self._belief = {"ended": code, "food": None, "stage": stage, "message": str(e),
                        "source": ui_text.source_of(code, e, stage)}
        raise EngineError(code, "%s: %s" % (stage, e), recoverable=True) from e

    def _over_bowl_or_end(self, robot, arm) -> None:
        """_back_over_bowl, which must succeed: an empty pick is retried or asked about only from over the bowl. False
        (the arm could not get back): MoveError -- the meal ends there, as the retry's own pick-up then ended it."""
        from rammp_feeding.arm import MoveError
        if not self._back_over_bowl(robot, arm):
            raise MoveError("the fork came up empty and the arm could not get back over the bowl -- not retrying")

    def _back_over_bowl(self, robot, arm) -> bool:
        """The arm back to food_detect_start after a failed bite near the bowl: out of the bowl (_recover: straight
        up), straight across where it can (acquire.back_over), else straight up to food_detect_start's height (rise:
        away from the holder, where a start inside the planner's padded stand is refused) and then the planned move.
        False (logged) where none of that goes."""
        from rammp_feeding import scene
        from rammp_feeding.acquire import back_over, rise, rise_clear, start_in_world
        from rammp_feeding.arm import PlanError
        try:
            self._recover(robot, arm)
            if scene.is_at_food_detect_start(arm) or back_over(arm):
                return True
            rise(arm, "up, away from the holder")
            try:
                arm.travel(scene.overlook_joints(arm), "back to food_detect_start")
            except PlanError as e:                      # (a start inside the planner's padded stand: up, once more)
                if not start_in_world(e) or rise_clear(arm, refused=e) <= 0.0:
                    raise
                arm.travel(scene.overlook_joints(arm), "back to food_detect_start")
            return True
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            log.warning("  [start_meal] could not get back over the bowl (%s: %s) -- the meal ends", type(e).__name__, e)
            return False

    def _after_delivery(self, robot, arm, rc: int, info: dict) -> dict:
        """What a delivery's end means for the fork and the count, and what the engine believes (self._belief: the
        next question's sentence and default, ui_text.bite_choice)."""
        from rammp_feeding import food_check
        after = {4: "no_bite", 8: "presentation_refused"}.get(rc)
        food_check.note_phase("delivered", "rc %s%s" % (rc, " (%s)" % after if after else ""))   # (the crops' label)
        seen = self._food_on_fork(robot, arm, after) if after else None
        if after == "no_bite" and seen is False:            # (no bite felt, but the food gone: taken)
            rc = 0
        if rc == 0:                                         # (a bite felt, Got it, or seen gone by food_check)
            press = getattr(self, "_press", None)
            how = ("got_it" if press is not None and press.pressed == GOT_BUTTON["button_id"] else
                   "food_check" if after == "no_bite" else "felt")
            self._holding = False
            self._belief = {"ended": "bite", "food": seen, "how": how}
            return {"bite_taken": True}
        if rc == 5:                                         # (Not now at the mouth: back with the food)
            self._holding = True
            self._belief = {"ended": "not_now", "food": None}
            return {"bite_taken": False, "not_now": True, "food_on_fork": True}
        if rc == 7:
            self._belief = {"ended": "declined", "food": None}
            return {"bite_taken": False, "declined": True, "food_on_fork": True}
        if rc == 4:
            self._belief = {"ended": "no_bite", "food": seen}
            raise EngineError("no_bite", "no bite was felt; the food is still on the fork", recoverable=True)
        self._belief = {"ended": "presentation_refused", "food": seen}
        self._holding = seen                                # (stopped on the way in: the food may have been taken;
                                                            # None, not known: the user asked, _feed_loop)
        raise EngineError("presentation_refused", "the arm could not present the food at the mouth; whether the food "
                          "is still on the fork is not known", recoverable=True)

    @staticmethod
    def _food_on_fork(robot, arm, after: str) -> bool | None:
        """food_check.food_on_fork, the bite loop's one call site for "is there food on the fork?" (after: early_bite,
        presentation_refused, no_bite): True / False, or None -- off (food_check.use), unsure, or the check failed
        (logged) -- for today's behaviour."""
        from rammp_feeding import food_check, record
        if not food_check.on():
            return None
        try:
            seen = food_check.food_on_fork(robot, arm, after)
        except Exception as e:  # noqa: BLE001              (never in the way of the meal: not known)
            log.warning("  food on the fork: the check failed after %s (%s: %s) -- not known", after, type(e).__name__, e)
            seen = None
        log.info("  food on the fork after %s: %s", after, {True: "yes", False: "no", None: "not known"}[seen])
        record.event("food_check", after=after, seen=seen)
        return seen

    def _label(self, action_id: str) -> str:
        return next(a.label for a in self.actions if a.action_id == action_id)

    def _mock(self, action_id, ctx) -> dict:
        """No hardware: a RunUI panel (progress + Stop) stands in for the arm actually moving, so the UI's
        behaviour (Stop, the final notice) can be exercised without it. Stop cancels like the orchestrator's own
        cancel would (RunUI.motion's `cancel` callback). start_meal mirrors the real Feed/Finish loop (ui.ask); with
        no UI session (the usual case under test) it ends immediately after pick-up, same as the real _feed_loop."""
        label = self._label(action_id)
        ui = RunUI(ctx, label, cancel=lambda: cancel_own_run(self), logger=log)

        def do_work():
            for pct in (0.3, 0.6):
                ctx.checkpoint()
                ui.moving(f"{label} (mock)", pct, action_id)
                time.sleep(0.3)
            if action_id == "start_meal":
                fork_id = self._write_fork_holding(ctx)
                self._meal = True
                bites = 0
                tapped = ui.ask("Ready for the next bite, or done eating? (mock)",
                                [FEED_BUTTON, FINISH_BUTTON], timeout_s=5.0)
                while tapped == FEED_BUTTON["button_id"]:
                    bites += 1
                    ctx.progress("feed", 0.7, "Feeding a bite (mock)", pausable=False)
                    tapped = ui.ask("Ready for the next bite, or done eating? (mock)",
                                    [FEED_BUTTON, FINISH_BUTTON], timeout_s=5.0)
                ctx.write_world_state(gripper={"holding": None})
                return {"bowl_xy_m": [0.45, 0.0], "fork_instance_id": fork_id, "bites": bites, "put_down": True}
            if action_id == "meal_mode":                     # (the menu once, then done: nothing moves, no drink sent)
                from rammp_feeding import meal
                ui.ask("Eat, drink, or done? (mock)", [meal.EAT_BUTTON, meal.DRINK_BUTTON, meal.DONE_BUTTON],
                       timeout_s=5.0)
                return {"bites": 0, "drinks": 0, "sips": 0, "rounds": 0, "put_down": True}
            self._meal = False
            ctx.write_world_state(gripper={"holding": None})
            return {"put_down": True}
        result = ui.motion(f"{label} (mock).", do_work)
        ctx.progress(action_id, 1.0, "Done (mock)", pausable=False)
        from rammp_feeding import ui_text
        ui.done(ui_text.done(action_id, result), mock=True)
        return result

    def _recover(self, robot, arm, to_bowl: bool = True) -> None:
        """Clear of the user and the bowl before a planned move, after an action was cancelled mid-way (the planner
        refuses a start inside its world): at the user, back the way the approach came (and on over the bowl, to_bowl);
        with the tip under the free-space floor (in the bowl), straight up to food_detect_start's height."""
        from rammp_feeding import scene
        from rammp_feeding.acquire import rise
        from rammp_feeding.config import cfg
        from rammp_feeding.deliver import retract
        from rammp_feeding.geometry import axis
        T, R = arm.tool()
        Te, Re = arm.tool(scene.deliver_joints())
        if abs(axis(R)[2]) <= float(cfg.delivery.level_tol) and float((T - Te) @ axis(Re)) > float(cfg.motion.arrived_m):
            if to_bowl:
                retract(robot, arm)
            else:
                arm.straight(Te, Re, float(cfg.delivery.retract.back_off_mps), "back to the delivery look",
                             inside=("user",), carrying=True, torque_stop=False)
            return
        tip = arm.tip()
        try:
            low = tip[2] < scene.tip_floor(float(tip[0]), float(tip[1]))
        except (OSError, KeyError, ValueError):              # (no bowl read this meal: nothing of ours to clear)
            low = False
        if low:
            rise(arm, "out of the bowl")

    # ------------------------------------------------------------------ the robot, per action
    def _robot(self, roles, check):
        from rammp_feeding.ros import Robot
        return Robot(node=self, group=self._group, roles=roles, check=check, static_tf=self._static.sendTransform,
                     reset=self._reset, token=self._assigned_token)

    def _publish_scene_pose(self) -> None:
        """Our measured pose of the scene camera, latched on /tf_static for the node's life (not when the robot's own
        /tf_static places it)."""
        from rammp_feeding.config import cfg, state_dir
        from rammp_feeding.ros import transform_msg
        from rammp_feeding.scene_camera import SC, extrinsic, from_platform
        if not from_platform() and (state_dir() / "scene_extrinsic.json").exists():
            try:
                T = extrinsic()[0]
            except config.Unreadable as e:                   # as if not measured: start_meal answers not_set_up
                log.warning("  ignored, as if missing: %s", e)
                return
            self._static.sendTransform(transform_msg(self.get_clock().now().to_msg(), str(cfg.arm.base_frame),
                                                     str(SC.link_frame), T))


def main():
    run(Feeding)


if __name__ == "__main__":
    main()
