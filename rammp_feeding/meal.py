"""Meal mode (the action meal_mode, `meal` in config/rammp.yaml): eating and drinking as one action -- the fork picked
up, bites, the fork put back, the drink picked up, sips, the drink put down, and round again -- started from the food
container's menu or from a drink's.

    look     the arm to the meal's look (meal_look.py: a captured high pose over the table); the wrist camera finds the
             food's container, the fork's holder and the drinks, where the scene camera loses the ones behind
    choose   the look's picture on the screen, the items tinted, and the question: Eat / Have a drink / Look again /
             Done (a tap on an item in the picture rings it and says which button is its)
    eat      start_meal's own state machine (Feeding._start_meal: line-up, the fork's pick, the bowl, a bite per tap,
             the put-back), its bowl first aimed from this look. Between bites its question has one more button,
             "Have a drink": the fork is put back and the drink follows without the menu
    drink    rammp_drinking's `drink` (its pick, its sips, its put-down) run on the drinking engine's own node through
             its action server, with this action's session token -- the arm, the gripper and the screen take it as this
             action's -- and its first look aimed from this look (its activate, with the look's world)
    ...      the menu again, its default the other one, until Done (or nothing tapped for meal.idle_s)

The gripper is one: a leg ends with it empty (the fork in its holder, the cup on the table) before the other starts. A
leg that fails with the gripper empty comes back to the menu, the failure said there; one that fails holding the fork
or the cup ends the action as start_meal and drink end today, and meal_mode started again resumes it (the fork held:
the bites; the cup held: the sips).

Why the drink runs in the drinking engine and not here: rammp_drinking lays its own settings over rammp_feeding's as it
loads (drinking.delivery over delivery: how near the mouth, how long) and both keep module state (the user's boxes, the
run record), so the two in one process would each need the other's settings swapped out under it at the face. Its node
runs the action exactly as the orchestrator starts it; only who sends the goal differs.
"""

from __future__ import annotations

import json
import logging
import threading
import time

import numpy as np

from rammp_feeding import meal_look
from rammp_feeding.config import cfg

log = logging.getLogger("rammp")

EAT_BUTTON = {"button_id": "eat", "label": "Eat"}
DRINK_BUTTON = {"button_id": "drink", "label": "Have a drink"}
LOOK_BUTTON = {"button_id": "look", "label": "Look again"}
DONE_BUTTON = {"button_id": "done_meal", "label": "Done"}
STOP_BUTTON = {"button_id": "stop", "label": "Stop"}            # capability_ui's (RunUI.ask adds it; send() does not)
DEFAULTS = dict(idle_s=600.0, look_each_round=False, pick_direct=True, look_after_leg=False, direct_moves=True,
                drink=dict(engine="drinking", action="drink", held_action="give_sip", put_down_action="put_down_drink",
                           accept_s=10.0, cancel_s=30.0, front_bias_frac=0.5,
                           classes=["drink cup", "cup", "mug", "can", "soda can", "drink can"]))
SUCCESS, FAILED, CANCELLED = 0, 1, 2                             # rammp_orchestrator_interfaces/Result's status


def M() -> dict:
    d = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in dict(cfg.get("meal", {}) or {}).items():
        if k == "look" or v is None:
            continue
        d[k] = dict(d[k], **{a: b for a, b in dict(v).items() if b is not None}) if isinstance(d.get(k), dict) else v
    return d


class DrinkRefused(RuntimeError):
    """The drinking engine did not take the goal (not up, busy, rejected): nothing moved."""


class DrinkEngine:
    """The drinking engine's actions from this node: its activate (the look's world, the drink as the tapped object)
    and its execute_action (the goal carrying this action's token). Clients for the node's life; nothing is sent
    outside meal_mode."""

    def __init__(self, node, group, engine_id: str):
        from rclpy.action import ActionClient
        from rammp_orchestrator_interfaces.action import ExecuteAction
        from rammp_orchestrator_interfaces.srv import Activate
        self.engine_id = str(engine_id)
        self._Goal, self._Activate = ExecuteAction.Goal, Activate.Request
        self._action = ActionClient(node, ExecuteAction, "/%s/execute_action" % self.engine_id, callback_group=group)
        self._activate = node.create_client(Activate, "/%s/activate" % self.engine_id, callback_group=group)

    def why_not(self) -> str:
        """"" when its action server is there now, else why a drink cannot be given."""
        return "" if self._action.server_is_ready() else "the %s engine is not running" % self.engine_id

    def run(self, action_id: str, instance_id: str, world: dict, token: bytes, ctx, on_progress=None,
            params: dict | None = None, accept_s: float = 10.0, cancel_s: float = 30.0) -> dict:
        """One action of the drinking engine, waited for -> dict(status, error_code, recoverable, payload). A cancel
        of our own action cancels it and waits (cancel_s) for it to stop the arm, then raises ours. DrinkRefused:
        not started."""
        from capability_engine.arm import wait_until
        why = self.why_not()
        if why:
            raise DrinkRefused(why)
        if instance_id:                                      # its selection, as the orchestrator's activate sets it
            if not wait_until(self._activate.service_is_ready, 2.0, ctx):
                raise DrinkRefused("the %s engine's activate is not served" % self.engine_id)
            fut = self._activate.call_async(self._Activate(instance_id=str(instance_id),
                                                           world_state_snapshot_json=json.dumps(world)))
            if not wait_until(fut.done, 5.0, ctx):
                raise DrinkRefused("the %s engine's activate did not answer" % self.engine_id)
        last = [None]

        def feedback(msg):
            last[0] = msg.feedback.progress
        goal = self._Goal(engine_id=self.engine_id, action_id=str(action_id), params_json=json.dumps(params or {}),
                          token=list(bytes(token)))
        sent = self._action.send_goal_async(goal, feedback_callback=feedback)
        t0 = time.monotonic()                                # (the goal is out: waited for whatever happens to ours,
        while not sent.done() and time.monotonic() - t0 < float(accept_s):   # never left to be accepted unwatched)
            time.sleep(0.02)
        if not sent.done() or sent.result() is None:
            def late(f):                                     # accepted after all: cancelled at once, before it moves
                h = f.result() if not f.cancelled() and f.exception() is None else None
                if h is not None and h.accepted:
                    log.error("  [meal_mode] the %s engine accepted %s late: cancelled", self.engine_id, action_id)
                    h.cancel_goal_async()
            sent.add_done_callback(late)
            ctx.checkpoint()
            raise DrinkRefused("the %s engine did not answer the goal in %.0f s" % (self.engine_id, accept_s))
        handle = sent.result()
        if not handle.accepted:
            raise DrinkRefused("the %s engine refused %s (it is running another action, or is stopping)" % (
                self.engine_id, action_id))
        result = handle.get_result_async()
        cancelled_at, said = None, None
        while not result.done():
            if ctx.cancelled() and cancelled_at is None:     # ours cancelled (the orchestrator's, or Stop): theirs too
                cancelled_at = time.monotonic()
                handle.cancel_goal_async()
                log.warning("  [meal_mode] cancelled: the %s engine's %s cancelled with it", self.engine_id, action_id)
            if cancelled_at is not None and time.monotonic() - cancelled_at > float(cancel_s):
                log.error("  [meal_mode] the %s engine's %s did not end %.0f s after its cancel", self.engine_id,
                          action_id, cancel_s)
                break
            p = last[0]
            if p is not None and on_progress is not None and (p.phase, p.message) != said:
                said = (p.phase, p.message)
                on_progress(str(p.phase), float(p.pct), str(p.message))
            time.sleep(0.1)
        if cancelled_at is not None:
            ctx.checkpoint()                                 # raises the engine's Cancelled
        r = result.result().result.result                    # (the action's Result wraps the orchestrator's Result)
        try:
            payload = json.loads(r.payload_json or "{}")
        except ValueError:
            payload = {}
        return dict(status=int(r.status), error_code=str(r.error_code), recoverable=bool(r.recoverable), payload=payload)


class _Still:
    """The look's picture kept on the screen while the menu waits: the frame sent again every period (the feed shows
    what it was last sent), opened after the first, closed by close(). Its own thread; never raises into the meal.
    draw: a function -> the frame now (or None: unchanged), called every period on this thread (meal_menu.Menu.frame:
    the outlines' sparkles drawn in the render worker), else the frame show() last gave."""

    def __init__(self, ui, period_s: float = 0.5, draw=None):
        self.ui, self.period, self.draw = ui, float(period_s), draw
        self._img, self._lock, self._quit, self._shown = None, threading.Lock(), threading.Event(), False
        self._thread = threading.Thread(target=self._run, name="meal_look_view", daemon=True)
        self._thread.start()

    def show(self, img: np.ndarray) -> None:
        with self._lock:
            self._img = img

    def _run(self) -> None:
        from rammp_feeding.wrist_view import image_msg
        while not self._quit.is_set():
            if self.draw is not None:
                try:
                    got = self.draw()
                    if got is not None:
                        self.show(got)
                except Exception as e:  # noqa: BLE001     (the last frame stays; the menu goes on)
                    log.warning("  meal look: its picture was not drawn (%s: %s): the last one stays", type(e).__name__,
                                e)
                    self.draw = None
            with self._lock:
                img = self._img
            try:
                if img is not None and self.ui.publish_overlay_image(image_msg(img)) and not self._shown:
                    self.ui.show_overlay()
                    self._shown = True
            except Exception as e:  # noqa: BLE001
                log.warning("  meal look: its picture was not shown (%s: %s)", type(e).__name__, e)
                return
            self._quit.wait(self.period)

    def close(self) -> None:
        self._quit.set()
        self._thread.join(timeout=2.0)
        if self._shown:
            try:
                self.ui.hide_overlay()
            except Exception:  # noqa: BLE001
                pass
            self._shown = False


def seen_text(found: list) -> str:
    """What the look found, for the menu: "I can see the food, the fork and 2 drinks." """
    n = {r: sum(1 for i in found if i.role == r) for r in meal_look.ROLES}
    parts = (["the food"] if n["food"] else []) + (["the fork"] if n["fork"] else []) + (
        ["a drink"] if n["drink"] == 1 else ["%d drinks" % n["drink"]] if n["drink"] else [])
    if not parts:
        return "I can't see the food, the fork or a drink from here."
    seen = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    missing = [w for r, w in (("food", "the food"), ("fork", "the fork"), ("drink", "a drink")) if not n[r]]
    return "I can see %s." % seen + (" I can't see %s." % " or ".join(missing) if missing else "")


def out_of_reach_text(told: str, began: bool = False) -> str:
    """The food out of the arm's reach, and what to do about it: only ever said on the menu, with the gripper empty.
    Before the meal's first leg the chair may still be moved (told: align's "Move closer, about 5 cm", where it has
    one); once it has begun (began) the chair stays put, so it is the food that is moved."""
    return "The food is out of the arm's reach from here. %s, then tap Look again." % (
        "Move the food toward the arm" if began else told if str(told).startswith("Move") else "Move closer to it")


def menu(found: list, drink_why: str, default: str, note: str = "", chosen: str = "",
         eat_why: str = "", began: bool = False) -> tuple[str, list]:
    """The question and its buttons. found: the look's items; drink_why: why no drink can be given ("" when it can);
    default: eat or drink; note: what the last leg ended with; chosen: the item a tap rang; eat_why: what the user is
    told where the arm does not reach the food from here ("": it does) -- no Eat then."""
    drinks = [i for i in found if i.role == "drink"]
    buttons = [] if eat_why else [dict(EAT_BUTTON)]
    for i in drinks:                                        # (meal_look.items: left to right in the picture)
        same = [j for j in drinks if j.label == i.label]
        which = ("" if len(same) == 1 else ("left ", "right ")[same.index(i)] if len(same) == 2 else
                 "%s " % ("first", "second", "third", "fourth", "fifth")[min(same.index(i), 4)])
        label = DRINK_BUTTON["label"] if len(drinks) == 1 else "Drink from %s%s" % (which, i.label)
        buttons.append({"button_id": "drink:%s" % i.instance_id, "label": label})
    if drink_why:
        buttons = [b for b in buttons if not b["button_id"].startswith("drink")]
    buttons += [dict(LOOK_BUTTON), dict(DONE_BUTTON)]
    ids = [b["button_id"] for b in buttons]
    first_drink = next((b for b in ids if b.startswith("drink:")), None)
    if chosen:                                              # a tap on the picture: that item's button
        want = "drink:%s" % chosen if "drink:%s" % chosen in ids else "eat"
    else:
        want = first_drink if default == "drink" and first_drink else "eat"
    if want not in ids:                                     # (no Eat: the drink, else Look again)
        want = first_drink or LOOK_BUTTON["button_id"]
    buttons = [dict(b, default=True) if b["button_id"] == want else b for b in buttons]
    lines = ([note] if note else []) + [seen_text(found)]
    if drinks and drink_why:
        lines.append("No drink for now: %s." % drink_why)
    elif not drinks and not drink_why:
        lines.append("For a drink, place it in view of the camera and tap Look again.")
    if eat_why:                                             # (said before anything is picked: the chair is moved
        lines.append(out_of_reach_text(eat_why, began))     # now, or not at all)
    legs = ([] if eat_why else ["Eat"]) + (["drink"] if first_drink else [])
    if len(legs) == 2:
        lines.append("Eat, drink, or done?")
    elif legs:
        lines.append("%s or done?" % legs[0].capitalize())
    else:
        lines.append("Look again, or done?")
    return "\n".join(lines), buttons


def drink_params(item, looked_at) -> dict:
    """The drinking goal's params: meal (no closing Done notice of its own; its put-down ends where the pick began,
    not at home) and, for a pick, the look's measure of the chosen drink -- the drinking engine goes from the look's
    pose straight to it, with no home and no far look of its own (its drinking.meal_direct; it checks the measure and
    does today's search where it refuses it). xyz: the centre x, y and the top's z in the arm's base frame (z null
    where the look placed it by its foot: no depth on it); t: the look's time, epoch s."""
    out = {"meal": True}
    if item is None or looked_at is None:
        return out
    x, y, z = (float(v) for v in item.xyz)
    out["drink"] = dict(xyz=[round(x, 4), round(y, 4), None if item.how == "foot" else round(z, 4)],
                        frame=str(cfg.arm.base_frame), t=float(looked_at), height_m=round(float(item.height_m), 4),
                        radius_m=round(float(item.radius_m), 4), label=str(item.label), how=str(item.how),
                        instance_id=str(item.instance_id))
    return out


def ringed(found: list, buttons: list) -> str:
    """The item the default button is for (its instance_id): that drink, or the food for Eat; "" with neither."""
    d = next((b["button_id"] for b in buttons if b.get("default")), "")
    if d.startswith("drink:"):
        return d.partition(":")[2]
    return next((i.instance_id for i in found if i.role == "food"), "") if d == "eat" else ""


class Meal:
    """One meal_mode action. engine: the Feeding node; legs: get() -> (robot, arm) and reopen(close_only) from
    Feeding._execute (the action's Robot is closed while the drinking engine has the arm, and made again after)."""

    def __init__(self, engine, ctx, step, ui, get, reopen, drinks: DrinkEngine | None):
        self.engine, self.ctx, self.step, self.ui = engine, ctx, step, ui
        self._get, self._reopen, self.drinks = get, reopen, drinks
        self.items: list = []
        self.eat_why = ""                                    # why the food cannot be eaten from here ("": it can)
        self.food_reach_ok = False                           # the menu found the food in reach at this look
        self.chair_at_look = None                            # the chair's driven total as the look was taken
        self.rgb = None
        self.table_z = None
        self.looked_at = None
        self.out = dict(bites=0, drinks=0, sips=0, rounds=0)
        self.began = False                                   # the fork or a drink was picked up: the chair stays put
        if engine is not None:
            engine._meal_picked = False                      # (set by the eat leg's pick, for this action)

    # ------------------------------------------------------------------ the look
    def look(self) -> None:
        """The arm to the look's pose and the table looked at: SAM3, the items measured. The first look, Look again,
        the chair driven, a leg that failed -- not after a leg that went well (back_to_look: the items remembered)."""
        from rammp_feeding import record
        robot, arm = self._to_look("Looking at the table")
        self.engine._meal_world = None                       # (the tracker's own, for where the bowl was tapped)
        food_xy = self.engine._live_tracked_xy(robot, self.ctx, ["food container", "food"], max_age_s=15.0)
        if food_xy is None and cfg.workspace.get("bowl_centre_m", None) is not None:
            food_xy = [float(v) for v in cfg.workspace.bowl_centre_m]
        got = meal_look.look(robot, arm, record.here(), food_xy=food_xy)
        self.items, self.rgb, self.table_z, self.looked_at = got["items"], got["rgb"], got["table_z"], got["t"]
        self.out["items"] = [i.brief() for i in self.items]
        self.eat_why = self._food_reach(arm)
        self.chair_at_look = self._chair_total()

    def back_to_look(self) -> None:
        """After a leg that went well: the arm back at the look's pose, nothing looked at again. The items are the
        last look's: the chair has not moved (run checks it before every leg), the fork is back in its holder and the
        drink was set down where it was picked up. The menu's picture is that look's too. What was moved by hand
        meanwhile: Look again; a drink no longer where it was is found by the drinking engine's own close look."""
        self._to_look("Going back to the menu")
        log.info("  [meal_mode] back at the look's pose: its %d item(s) kept, no look (the chair has not moved)",
                 len(self.items))

    def _to_look(self, say: str):
        """The empty gripper to the look's pose -> (robot, arm)."""
        self._no_cup("look at the table")
        robot, arm = self._get()
        q, name = meal_look.joints()
        self.step("meal_look", 0.05, say)
        from rammp_feeding import acquire, fork
        if fork.used():                                      # the empty gripper as the fork's own look takes it there
            fork.recover(robot, arm)                         # (a pick that failed with the fingers in the opening,
                                                             # now straight to the menu: straight up out of it first)
            st = fork.state()
            stand_at = (st.get("stand") or st.get("hole") or {}).get("centre")
            arm.hold(fork.AtStand(stand_at))                 # (fork.look_step: the fingers closed, out of the
            fork._close_fingers(self.engine._gripper())        # camera's view; the fingertips over the table)
        else:
            arm.hold(None)
        if name != str(meal_look.L()["pose"]):
            log.info("  meal look: %s is not captured (rammp capture %s): looking from %s", meal_look.L()["pose"],
                     meal_look.L()["pose"], name)
        acquire.travel_clear(arm, q, "to %s" % name, carrying=False)
        return robot, arm

    def _food_reach(self, arm) -> str:
        """"" where the arm reaches the look's food from here (start_meal's own check: align's reach map), else what
        the user is told -- on the menu, before anything is picked: the chair is moved then or not at all."""
        from rammp_feeding import reach, record
        self.food_reach_ok = False                           # (green or amber at this look: the leg's own check skipped)
        food = next((i for i in self.items if i.role == "food"), None)
        if food is None or not (reach.on() and bool(cfg.get("reach.align_before_pick", True))):
            return ""
        try:                                                 # (best effort, as start_meal's own check before the pick)
            from rammp_feeding import align
            rmap = align.get_reach_map(arm)
            if rmap is None:
                return ""
            st, margin = rmap.check_point(food.xyz[:2])
            told = rmap.direction_for(food.xyz[:2])[0] if st == "red" else ""
        except Exception as e:  # noqa: BLE001
            log.warning("  [meal_mode] the food's reach not checked (%s: %s)", type(e).__name__, e)
            return ""
        log.info("  [meal_mode] the food at (%.3f, %.3f) -> %s (margin %.1f deg)", *food.xyz[:2], st, margin)
        record.event("meal_reach", xy=[round(float(v), 3) for v in food.xyz[:2]], status=st, margin_deg=round(margin, 1))
        self.food_reach_ok = st in ("green", "amber")
        return told

    def _chair_total(self):
        total = getattr(self.engine, "_chair_total", None)
        return total() if callable(total) else None

    def _chair_moved(self) -> float | None:
        """How far the chair was driven since the look (the MIB's ground speed, as the put-back's own check reads it)
        where that is more than utensil.pick.base_moved.max_m; None: not, or not known."""
        from rammp_feeding import fork
        now = self._chair_total()
        if not fork.base_moved_on() or self.chair_at_look is None or now is None:
            return None
        d = float(now) - float(self.chair_at_look)
        return d if d > float(fork._bm().get("max_m", 0.02)) else None

    @staticmethod
    def _no_cup(what: str) -> None:
        """The fingers are about to close or open for the fork: never with the cup in them (one gripper)."""
        _no_cup_held(what)

    def _world(self, front_bias_frac: float) -> dict:
        """The orchestrator's world now (where it answers) with the look's items in it (meal_look.world)."""
        self.engine._meal_world = None
        live = self.engine._world_now(self.ctx, timeout_s=1.0)
        return meal_look.world(self.items, str(cfg.arm.base_frame), live=live, tz=self.table_z,
                               front_bias_frac=front_bias_frac)

    @staticmethod
    def _look_after_leg(P: dict) -> bool:
        """The look taken again (SAM3) after a leg that ended well: meal.look_after_leg (off: the arm goes back to the
        look's pose and the last look's items are kept -- nothing in the scene moved but by the arm itself)."""
        return bool(P.get("look_after_leg"))

    # ------------------------------------------------------------------ the menu
    def _menu_session(self, began: bool):
        """The menu's picture and inputs (meal_menu.Menu: outlines, taps, the joystick, the camera's tilt), or None
        where the UI cannot be polled that way (then today's menu: RunUI.ask, a tap rings an item). The base's hold is
        the meal's (stick.Hold on the engine: taken here once the stick may select, kept across the legs, taken again
        after a loss, let go at the action's end); with the food found out of reach before the first leg, driving is
        handed back now (the user may drive closer). Never raises; nothing left running when it fails."""
        from rammp_feeding import meal_menu, meal_tilt, record, stick
        if self.rgb is None or not meal_menu.Menu.usable(self.ui):
            return None
        tilter = None
        try:
            S = stick.S()
            ns = getattr(self.engine, "_meal_stick", None)
            hold = getattr(self.engine, "_meal_hold", None)
            allow = bool(S["use"]) and ns is not None and (began or not self.eat_why)
            if not allow and hold is not None and not began:   # (out of reach before the first leg: drive closer)
                log.info("  [meal_mode] the food is out of reach before the meal's first leg: driving handed back")
                self.engine._meal_hold = None
                stick.hand_back(hold, self.ui, self.ctx)
                hold = None
            elif bool(S["use"]) and ns is not None and not allow:
                log.info("  [meal_mode] the joystick is not taken on this menu: the food is out of reach before the "
                         "meal's first leg, so the chair may be driven closer")
            if allow and hold is None:
                hold = stick.Hold(ns, self.ctx.cancelled)
                self.engine._meal_hold = hold
            TP = meal_tilt.T()
            if bool(TP["use"]):
                try:
                    _, arm = self._get()
                    q_look = meal_look.joints()[0]
                    points = {}
                    for i in self.items:
                        z = i.xyz[2] if np.isfinite(i.xyz[2]) else (self.table_z or 0.0) + 0.5 * float(
                            meal_look.L()["size_m"][i.role]["nominal_height"])
                        points[i.instance_id] = [float(i.xyz[0]), float(i.xyz[1]), float(z)]
                    tilter = meal_tilt.Tilter(arm, q_look, points, TP, cancelled=self.ctx.cancelled)
                    if not tilter.start():
                        tilter = None
                except Exception as e:  # noqa: BLE001
                    if stick.is_cancel(e):
                        raise
                    log.info("  [meal_mode] no tilt toward the items (%s: %s)", type(e).__name__, e)
                    if tilter is not None:
                        tilter.stop()
                    tilter = None
            V = dict(cfg.get("meal.view", {}) or {})
            session = meal_menu.Menu(self.ui, self.ctx, self.items, self.rgb, hold=hold if allow else None,
                                     tilter=tilter, began=began, P=S, record_event=record.event,
                                     worker=bool(V.get("worker", True)))
            if allow:
                hold.start()                                 # (ours already: nothing; lost: taken again)
            return session
        except Exception as e:  # noqa: BLE001
            if tilter is not None:
                tilter.stop()
            if stick.is_cancel(e):
                raise
            log.warning("  [meal_mode] the menu's picture and joystick are off (%s: %s): today's menu",
                        type(e).__name__, e)
            return None

    def choose(self, default: str, note: str) -> str:
        """eat, drink:<instance_id>, look or done."""
        from rammp_feeding import record
        P = M()
        poll_s = float(cfg.node.feed_wait_poll_s)
        live = self.rgb is not None and getattr(self.ui, "connected", None) is not False
        began = self.began
        session = view = None
        state = dict(chosen="", mapping=None)
        t_start = time.monotonic()
        result = "failed"                                    # (what session.close stops the tilt after)
        try:                                                 # (everything opened below is closed in finally)
            session = self._menu_session(began) if live else None
            rate = float(dict(cfg.get("meal.view", {}) or {}).get("rate_hz", 4.0) or 4.0)
            view = (_Still(self.ui, 1.0 / max(0.5, rate), draw=session.frame) if session is not None else
                    _Still(self.ui) if live else None)

            def idle() -> bool:                              # (nothing done for idle_s: a tap, a step or a selection
                last = max(t_start, session.last_input if session is not None else t_start)   # restarts it)
                return time.monotonic() - last > float(P["idle_s"])
            while True:
                self.ctx.checkpoint()
                self.ctx.progress("meal_menu", 0.1, "Waiting for a choice: eat or drink", pausable=False)
                why = ("no drinking engine is set (meal.drink.engine)" if self.drinks is None else
                       self.drinks.why_not())
                text, buttons = menu(self.items, why, default, note, state["chosen"], self.eat_why, began)
                ring = ringed(self.items, buttons)
                if session is not None:                      # (the outlines, taps, the joystick, the tilt)
                    def remake(chosen, why=why):
                        state["chosen"] = chosen
                        return menu(self.items, why, default, note, chosen, self.eat_why, began)
                    got = session.ask(text, buttons, poll_s, remake, selected=ring)
                    ids = {b["button_id"] for b in buttons} | {b["button_id"] for b in remake(state["chosen"])[1]}
                    if got in ids:
                        record.event("meal_choice", button=got, default=default, items=[i.brief() for i in self.items])
                        log.info("  [meal_mode] pressed %s", got)
                        result = {"look": "look", "done_meal": "done"}.get(got, got)
                        return result
                    if self.ui.connected is False or idle():
                        if self.ui.connected is not False:
                            log.info("  [meal_mode] nothing tapped for %.0f s: the meal ends", float(P["idle_s"]))
                        result = "done"
                        return result
                    continue
                if view is not None:
                    img, state["mapping"] = meal_look.frame(self.rgb, self.items, ring)
                    view.show(img)

                def tapped_image(ev):
                    nonlocal t_start
                    it = (meal_look.item_at(ev.get("tap_point") or [0, 0], ev.get("image_size") or [0, 0],
                                            state["mapping"], self.items) if state["mapping"] else None)
                    if it is None:
                        return
                    t_start = time.monotonic()               # (a tap: the idle timer again)
                    state["chosen"] = it.instance_id
                    t2, b2 = menu(self.items, why, default, note, it.instance_id, self.eat_why, began)
                    img2, state["mapping"] = meal_look.frame(self.rgb, self.items, ringed(self.items, b2))
                    view.show(img2)
                    self.ui.send(t2, b2 + [STOP_BUTTON])
                    record.event("meal_tap", item=it.brief())
                t0 = time.monotonic()
                got = self.ui.ask(text, buttons, timeout_s=poll_s, title="Meal",
                                  on_image_tap=tapped_image if view is not None else None)
                if got in {b["button_id"] for b in buttons}:
                    record.event("meal_choice", button=got, default=default, items=[i.brief() for i in self.items])
                    log.info("  [meal_mode] pressed %s", got)
                    return {"look": "look", "done_meal": "done"}.get(got, got)
                if self.ui.connected is False:               # no screen to ask on (standalone): nothing to wait for
                    return "done"
                if idle():
                    log.info("  [meal_mode] nothing tapped for %.0f s: the meal ends", float(P["idle_s"]))
                    return "done"
                if time.monotonic() - t0 < 1.0:              # the question not sent (the bridge not ready)
                    time.sleep(1.0)
        finally:
            try:
                if session is not None:                      # (the choice shown taken, then the camera back at the
                    session.close(result if not self.ctx.cancelled() else "cancelled")   # look: before a leg only)
            finally:
                if view is not None:
                    view.close()

    # ------------------------------------------------------------------ the legs
    def eat(self) -> dict:
        """start_meal's state machine, its bowl aimed from the look -> its result (drink: True when Have a drink was
        tapped between bites)."""
        from rammp_feeding import food_check, selection
        self._no_cup("pick up the fork")
        robot, arm = self._get()
        before = selection.kept()
        food = next((i for i in self.items if i.role == "food"), None)
        if food is not None:                                 # the look's bowl as the tapped food container
            w = self._world(float(cfg.get("perception.bowl_from_selection.front_bias_frac", 0.5) or 0.0))
            self.engine._meal_world = w
            selection.keep(food.instance_id, w)
            log.info("  [meal_mode] the bowl's first look aimed from the meal's look: (%.3f, %.3f)", *food.xyz[:2])
        else:
            self.engine._meal_world = None
            log.info("  [meal_mode] the look found no food container: the bowl as start_meal finds it")
        holder = next((i for i in self.items if i.role == "fork"), None)
        self.engine._meal_holder = (list(holder.xyz) if holder is not None and M()["pick_direct"] else None)
        if self.engine._meal_holder is not None:             # (fork.near_look_step: the pick's close look over it,
            log.info("  [meal_mode] the fork's pick aimed from the meal's look: its holder at (%.3f, %.3f, %.3f)",
                     *holder.xyz)                            # not up to fork_look)
        self.engine._meal_reach_ok = bool(getattr(self, "food_reach_ok", False))   # (align_check: not again)
        self.engine._in_meal = True                          # (the chair stays put: no line-up opens in this leg)
        self.engine._meal_drink = bool(self.drinks is not None and not self.drinks.why_not()   # (Have a drink between
                                       and any(i.role == "drink" for i in self.items))     # bites: only one to give)
        try:
            return self.engine._start_meal(robot, arm, self.ctx, self.step, self.ui)
        finally:
            self.engine._in_meal = self.engine._meal_drink = False
            self.engine._meal_world = self.engine._meal_holder = None
            self.engine._meal_reach_ok = False
            selection.restore(before)                        # (the activate's selection, for whatever comes next)
            food_check.crops.stop()                          # (the tines' crops end with the fork's leg)

    def drink(self, instance_id: str, held: bool = False, action: str = "") -> dict:
        """The drinking engine's action -> its result (DrinkEngine.run's). The screen and the arm are its own for as
        long: our panel's goal ended, our Stop watcher quiet, our Robot closed (its planner world taken back)."""
        P = M()["drink"]
        if self.drinks is None:
            raise DrinkRefused("no drinking engine is set (meal.drink.engine)")
        item = next((i for i in self.items if i.instance_id == instance_id), None)
        w = {}
        if item is not None:
            w = self._world(float(P["front_bias_frac"]))
            log.info("  [meal_mode] the drink's first look aimed from the meal's look: %r at (%.3f, %.3f)", item.label,
                     *item.xyz[:2])
        action = str(action or (P["held_action"] if held else P["action"]))
        self.ctx.progress("drink", 0.1, "Getting the drink" if action == str(P["action"]) else
                          "The drink is in the gripper", pausable=False)   # (no panel of ours: theirs come next)
        self.ui.quiet()
        release_panel(self.engine)
        self._reopen(close_only=True)
        token = bytes(getattr(self.engine, "_assigned_token", bytes(16)))
        try:
            got = self.drinks.run(action, instance_id if item is not None else "", w, token, self.ctx,
                                  on_progress=lambda phase, pct, message: self.ctx.progress(
                                      "drink_%s" % phase, pct, message, pausable=False),
                                  params=drink_params(item if action == str(P["action"]) else None, self.looked_at),
                                  accept_s=float(P["accept_s"]), cancel_s=float(P["cancel_s"]))
        finally:
            if not self.ctx.cancelled():
                self._reopen()
        if got["status"] == CANCELLED:                       # Stop on its own panel (its Stopped notice shown there):
            from capability_ui import cancel_own_run         # the meal stops with it
            log.warning("  [meal_mode] the %s engine's %s was stopped: the meal stops", self.drinks.engine_id, action)
            cancel_own_run(self.engine)
            self.ctx.checkpoint()
        return got

    # ------------------------------------------------------------------ the meal
    def run(self, start: str = "") -> dict:
        """start: "" (the look and the menu), eat (the fork is held: its bites first) or drink (the cup is held)."""
        from capability_engine import EngineError
        from rammp_feeding import record
        from rammp_feeding.arm import MoveError
        from rammp_feeding.ros import RobotError
        P = M()
        note, default, nxt, relook, auto_drink, away = "", "eat", start, True, False, False
        self.began = bool(start)                             # (resumed holding the fork or the cup: begun already)
        while True:
            self.ctx.checkpoint()
            if not nxt:
                if not (relook or P["look_each_round"]) and away:   # (a leg went well: back to the pose, the
                    try:                                     # items remembered -- no SAM3)
                        self.back_to_look()
                        away = False
                    except (MoveError, RobotError, RuntimeError, OSError, ValueError) as e:
                        if isinstance(e, EngineError):
                            raise
                        log.warning("  [meal_mode] the arm did not get back to the look's pose (%s): the menu", e)
                if relook or P["look_each_round"]:
                    try:
                        self.look()
                        relook = away = False
                    except (MoveError, RobotError, RuntimeError, OSError, ValueError) as e:
                        if self.looked_at is None or isinstance(e, EngineError):   # (no look yet, or the cup held:
                            raise                            # the action's failure, nothing moved)
                        log.warning("  [meal_mode] the look failed (%s): the menu with the last look's items", e)
                        note = (note + " " if note else "") + "I couldn't look at the table again."
                nxt = self.choose(default, note)
                note = ""
            if nxt.startswith("drink:") and auto_drink and not relook:   # (Have a drink between bites, the scene
                auto_drink = False                           # remembered: from over the fork's holder straight to it)
            if nxt.startswith("drink:") and auto_drink:       # (meal.look_after_leg, or the leg left a look owed: the
                auto_drink = False                           # look again from meal_look first, the drink measured now
                try:                                         # and gone to from there)
                    self.look()
                    relook = away = False
                    drinks = [i for i in self.items if i.role == "drink"]
                    nxt = "drink:%s" % drinks[0].instance_id if len(drinks) == 1 else ""
                    if not nxt:
                        note = ("I can't see the drink any more." if not drinks else "")
                except (MoveError, RobotError, RuntimeError, OSError, ValueError) as e:
                    if isinstance(e, EngineError):
                        raise
                    log.warning("  [meal_mode] the look before the drink failed (%s): the menu", e)
                    note, nxt = "I couldn't look at the table again.", ""
                if not nxt:
                    default = "drink"
                    continue
            if nxt == "look":
                nxt, relook = "", True
                continue
            if nxt == "done":
                break
            moved = self._chair_moved() if nxt == "eat" or nxt.startswith("drink:") else None
            if moved is not None and not self.engine._fork_held():   # (the look's places are in the arm's frame: they
                log.warning("  [meal_mode] the chair was driven %.0f mm since the look: looking again", 1000 * moved)
                record.event("meal_chair_moved", driven_m=round(moved, 3), before=nxt)   # went with the chair)
                note, nxt, relook = "The chair moved, so I looked at the table again.", "", True
                continue
            self.out["rounds"] += 1
            if nxt == "eat":
                try:
                    r = self.eat()
                except (EngineError, MoveError, RobotError, RuntimeError, OSError, ValueError) as e:
                    self.began = self.began or bool(getattr(self.engine, "_meal_picked", False))
                    if self.engine._fork_held():             # (the fork in the hand: start_meal's failure, as it is)
                        raise
                    note = (out_of_reach_text(getattr(e, "told", "") or "", began=self.began)
                            if "bowl_out_of_reach" in (getattr(e, "code", ""), getattr(e, "error_code", ""))
                            else "The eating part ended early: %s" % brief(e))
                    log.warning("  [meal_mode] the eat leg failed with the gripper empty (%s): back to the menu", e)
                    record.event("meal_leg_failed", leg="eat", message=str(e)[:500])
                    nxt, default, relook = "", "eat", True
                    continue
                self.began = True
                self.out["bites"] += int(r.get("bites", 0) or 0)
                self.out["bowl_empty"] = bool(r.get("bowl_empty")) or self.out.get("bowl_empty", False)
                if not r.get("put_down"):                    # (the pick stopped part way: nothing held)
                    note = "The fork wasn't picked up."
                elif r.get("bowl_empty"):
                    note = "The bowl is empty."
                default = "drink"
                relook = relook or self._look_after_leg(P)
                away = True                                  # (meal.direct_moves: the arm is over the fork's holder)
                drinks = [i for i in self.items if i.role == "drink"]
                nxt = ("drink:%s" % drinks[0].instance_id
                       if r.get("drink") and len(drinks) == 1 and self.drinks is not None and not self.drinks.why_not()
                       else "")
                auto_drink = bool(nxt)
                continue
            held = nxt == "drink"                            # (the cup already in the gripper: its sips, its put-down)
            iid = nxt.partition(":")[2]
            from rammp_feeding import engine as engine_mod
            try:
                got = self.drink(iid, held=held)
                pay = got["payload"]
                self.began = True                            # (its arm moved: the chair stays put from here)
                if got["status"] == SUCCESS:
                    self.out["drinks"] += 1
                    self.out["sips"] += int(pay.get("sips", 1 if pay.get("sip_given") else 0) or 0)
                    if engine_mod.cup_held():                # (a sip with no put-down of its own: the cup down now,
                        got = self.drink("", held=True, action=str(P["drink"]["put_down_action"]))   # before the fork)
                        pay = got["payload"]
            except DrinkRefused as e:
                if engine_mod.cup_held():                    # (the cup in the gripper and nobody to put it down: the
                    raise EngineError(                       # meal ends here, nothing moved -- never on to the fork)
                        "cup_held", "the gripper holds the drink's cup and %s -- put it down from the drink's own "
                        "menu (Put the drink down), then start the meal again" % e, recoverable=True) from e
                note = "No drink: %s." % e
                log.warning("  [meal_mode] %s", note)
                nxt, default = "", "eat"
                continue
            if got["status"] != SUCCESS and engine_mod.cup_held() and not held:
                first = got                                  # (failed holding the cup, e.g. the sip refused with it back
                log.warning("  [meal_mode] the drink ended holding the cup (%s): its put-down", got["error_code"])
                try:                                         # at its hold: put down once, by the drinking engine)
                    self.drink("", held=True, action=str(P["drink"]["put_down_action"]))
                except DrinkRefused as e:
                    log.warning("  [meal_mode] the cup's put-down was refused (%s)", e)
                got, pay = first, first["payload"]
            if got["status"] != SUCCESS:
                if engine_mod.cup_held():                    # (failed holding the cup: its own panel said so)
                    e = EngineError(got["error_code"] or "delivery_failed",
                                    "the drink ended holding the cup: %s" % (pay.get("detail") or got["error_code"]),
                                    recoverable=got["recoverable"])
                    e.payload = dict(pay, source=pay.get("source", "drinking"))
                    raise e
                note = "The drink ended early (%s)." % (got["error_code"] or "failed")
                record.event("meal_leg_failed", leg="drink", error_code=got["error_code"], payload=pay)
                relook = True
            relook = relook or self._look_after_leg(P)
            away = True                                      # (the drinking engine left the arm where its way back ended)
            nxt, default = "", "eat"
        self.out["home"] = self._end_home()
        return dict(self.out, put_down=True)

    def _end_home(self) -> bool | None:
        """Done: the arm home (cli.home), out of the user's way and off the table -- with meal.direct_moves no leg ends
        there, and the menu stands at meal_look. meal.end_home false: left at the look (None). Best effort: a refused
        way home is said in the log and the result (False), the meal still ends well -- the gripper is empty."""
        if not bool(cfg.get("meal.end_home", True)):
            return None
        from rammp_feeding import fork
        from rammp_feeding.arm import MoveError
        from rammp_feeding.ros import RobotError
        try:
            robot, arm = self._get()
            self.step("home", 0.95, "Going home")
            fork._home(robot, arm)
            return True
        except (MoveError, RobotError, RuntimeError, OSError) as e:
            log.warning("  [meal_mode] the arm did not go home at the meal's end (%s): left where it is", e)
            return False


def brief(e: Exception, n: int = 140) -> str:
    s = " ".join(str(e).split())
    return s if len(s) <= n else s[:n - 3].rsplit(" ", 1)[0] + "..."


def _no_cup_held(what: str) -> None:
    from capability_engine import EngineError
    from rammp_feeding import engine as engine_mod
    if engine_mod.cup_held():
        raise EngineError("cup_held", "the gripper holds the drink's cup (drink_state.json%s): it is put down before "
                          "the arm may %s -- nothing moved" % (engine_mod.cup_held_since(), what), recoverable=True)


def release_panel(engine) -> None:
    """Our open panel goal ended, as a button press ends it: the UI bridge holds one RequestUserInput goal at a time
    ("another engine's goal is already active"), and the drinking engine's panels come next under the same token. The
    run stays open: our next panel opens a new goal (unlike the engine library's _ui_close, which ends the run's UI)."""
    run = getattr(engine, "_current", None)
    lock = getattr(run, "ui_lock", None)
    if run is None or lock is None:
        return
    t0 = time.monotonic()                                    # (a panel of ours sent a moment ago is still opening its
    while getattr(run, "ui_opening", False) and time.monotonic() - t0 < 2.0:   # goal: ended too, once it is there)
        time.sleep(0.02)
    with lock:
        handle = getattr(run, "ui_goal_handle", None)
        run.ui_goal_handle = None
        run.ui_pending_event = None
    if handle is not None:
        try:
            handle.cancel_goal_async()
        except Exception as e:  # noqa: BLE001
            log.warning("  [meal_mode] our panel's goal was not ended (%s): the drink's panels may be refused", e)
        time.sleep(0.3)                                      # (the bridge drops it before the next engine asks)
