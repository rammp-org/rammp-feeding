"""Whether the arm reaches the bowl where it stands, and if not, which way and how far to move the chair.

The wheelchair is parked wherever the user stops it, and the arm rides on it: a bowl a few centimetres too far leaves
joint 6 at its limit with the fork straight down over it (Snorlax, 2026-12-05: the container at (0.674, -0.192), about
6 cm past where the plunge reaches), and the engine's own moves were refused one by one with a joint-limit message.
Box opening's line-up (rammp-kitchen-capability-engines, capabilities/box_opening: guide.py, line_up.py, reach_zone.py)
is the pattern: the run finds it cannot reach from where the chair stands, tells the user which way to move and about
how far ("Move closer, about 10 cm"), watches the container while they do, asks once it is in reach, and the arm goes
on only at their yes. Its words are its guide's (instruction, words: copied below, its rounding and its directions).

What is different here is the boundary. Box opening's is a grid a child process fills with its run's own proof; ours is
the engine's own chain from where the bowl is read, computed on the spot from the captured overlook (no grid, nothing
typed in, no new zone):

    chain(arm, xy)      food_detect_start over a bowl at xy (scene.overlook_joints: continuous IK from the captured
                        overlook), OVER to the tip above the bowl's centre, the straight plunge to
                        utensil.punch_floor_margin_m over the bowl's own floor, and the straight lift back -- each by
                        the IK the engine runs them with, every limited joint kept as acquisition.precheck keeps it
                        (joint_margin_deg, or no nearer than the plunge's start already is). None: it goes; else why not
    judge(arm)          the chain at the bowl as last read (scene_state.json); where it does not go, the smallest move
                        of the bowl in the arm's base frame that makes it go (rings of reach.step_m out to reach.max_m),
                        and what the user is told: the chair moves the bowl the opposite way, so a bowl that must come
                        nearer is "Move closer", one that must go to the arm's right is "Move left"

The user faces the table (+x) whichever side of the arm they sit on (workspace.user_side), so their left is the base's
+y. The bowl's centre is what is judged: where the chain reaches it nothing changes (a piece far off the centre may
still be refused by the pre-check before its plunge, as before); where it does not, a meal could at best have picked
from the bowl's near side before its moves were refused, and the user is told to move instead. Where the check itself
cannot run (no reading, a model error) it says so in the log and the meal goes on as it always has (judge: None).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np

from rammp_feeding import scene
from rammp_feeding.arm import MoveError
from rammp_feeding.config import cfg
from rammp_feeding.geometry import densify

log = logging.getLogger("rammp")

# box opening's guide.py (ROUND_M, LITTLE_M, AXIS_SWITCH_M, instruction, words): the same words for the same move
ROUND_M = 0.05                      # distances are said to the nearest 5 cm ...
LITTLE_M = 0.04                     # ... and under this, "a little"
AXIS_SWITCH_M = 0.03                # the other axis is named only where its miss is this much the larger
# what the panel says while the user lines up (box opening's guide: its MOVE, HOLD, READY and UNSEEN, of the bowl)
HOLD = "Hold still, checking"
ASK = "Ready. Start eating?"                         # box opening's "Ready. Open the container?"
START = {"button_id": "start", "label": "Start"}     # ... and its Open: the arm goes on only at this tap
UNSEEN = "The arm cannot see the bowl. Move the chair in front of it"
NO_ZONE = "The arm cannot reach the bowl from here"  # box opening's "The arm cannot open it from here"
# the line-up's panel goals the UI bridge may reject before the wait ends (bowl_out_of_reach): no one can see a panel
# that was never shown, so looking on would only stand the arm still with no reason given
PANEL_REJECTED_MAX = 2


def planner_margin_deg() -> float:
    """planner.joint_limit_margin_rad in degrees: how near its limit the shared planner lets a goal's joint be
    (RAMMP-CuRobo refuses a goal inside it: GOAL_IN_LIMIT_MARGIN)."""
    return math.degrees(float(cfg.get("planner.joint_limit_margin_rad", 0.1) or 0.0))


def on() -> bool:
    """reach.use: the check before the meal's first plunge (default on)."""
    return bool(cfg.get("reach.use", True))


def instruction(to_zone, axis=None):
    """The user's move that brings a bowl `to_zone` away from where the arm reaches it there: (word, metres, axis).
    The place nearer the arm than the bowl (dx < 0) is "closer", further "back"; the place to the bowl's right
    (dy < 0) means the bowl stands too far left: "left", toward it. The larger miss is named; `axis` ("x" | "y", the
    one named last) is kept unless the other is AXIS_SWITCH_M larger. (Box opening's guide.instruction.)"""
    dx, dy = float(to_zone[0]), float(to_zone[1])
    ax, ay = abs(dx), abs(dy)
    if axis == "x":
        pick = "y" if ay > ax + AXIS_SWITCH_M else "x"
    elif axis == "y":
        pick = "x" if ax > ay + AXIS_SWITCH_M else "y"
    else:
        pick = "x" if ax >= ay else "y"
    if pick == "x":
        return ("closer" if dx < 0 else "back"), ax, "x"
    return ("left" if dy < 0 else "right"), ay, "y"


def words(word, metres):
    """An instruction in the user's words: "Move closer, about 15 cm"; "Move left a little". (Box opening's
    guide.words.)"""
    if metres < LITTLE_M:
        return "Move %s a little" % word
    return "Move %s, about %d cm" % (word, int(round(max(metres, ROUND_M) / ROUND_M) * ROUND_M * 100))


@dataclass
class Short:
    """The bowl out of the chain's reach: where it was read (xy), why the chain does not go there (why), the bowl's
    move in the base frame that brings it into reach with reach.margin_m to spare (to_zone, m; None: none found within
    reach.max_m), and what the user is told (message)."""
    xy: tuple
    why: str
    to_zone: tuple | None
    message: str
    axis: str | None = None

    def line(self) -> str:
        """One line for the log and the CLI."""
        if self.to_zone is None:
            return "the bowl at (%.3f, %.3f) is out of the arm's reach and no chair move within %.0f cm brings it in " \
                   "(%s)" % (*self.xy, 100 * float(cfg.reach.max_m), self.why)
        return "the bowl at (%.3f, %.3f) is out of the arm's reach (%s): %s -- the bowl %+.0f, %+.0f cm in the arm's " \
               "frame" % (*self.xy, self.why, self.message, 100 * self.to_zone[0], 100 * self.to_zone[1])


# ------------------------------------------------------------------ the chain
def chain(arm, xy) -> str | None:
    """None where the engine's chain goes for a bowl centred at xy (base frame): food_detect_start, OVER to the bowl's
    centre, the plunge to its floor and the lift back; else why not, in the engine's own words."""
    xy = (float(xy[0]), float(xy[1]))
    try:
        q_fd = scene.overlook_joints(arm, xy)
    except MoveError as e:
        return str(e)
    need = planner_margin_deg()                          # (a planned goal: the planner's own margin, not just the limit)
    if arm.margin(q_fd) < need - 1e-6:
        j = min(arm.limits, key=lambda i: arm.limits[i] - abs(q_fd[i]))
        return "food_detect_start takes joint %d to %.1f deg, %.2f deg from its limit: inside the planner's " \
               "joint-limit margin (%.2f deg, planner.joint_limit_margin_rad)" % (j + 1, q_fd[j], arm.margin(q_fd), need)
    tg = scene.target_goal(arm, q_fd, xy)                 # (OVER as perceive aims it: tilted, the turn back down)
    over, why, _ = arm.line(q_fd, np.array(tg["tool_goal"]), np.array(tg.get("tool_goal_rot", arm.tool(q_fd)[1])))
    if over is None:
        return "OVER: %s" % why
    q0 = over[-1]
    T0, R0 = arm.tool(q0)
    tip_z = float((T0 + R0 @ arm.tip_tool)[2])
    floor = scene.workspace()["table_z"] + float(cfg.bowl.floor_above_table_m) + float(cfg.utensil.punch_floor_margin_m)
    down = tip_z - floor
    if down <= 0:
        return "the tip at food_detect_start is %.0f mm under the bowl's floor" % (-1000 * down)
    n = int(math.ceil(down / float(cfg.acquisition.plunge.ik_step_m)))
    plunge, why = arm.homotopy(q0, lambda s: (T0 - np.array([0.0, 0.0, down * s]), R0), n)
    if plunge is None:
        return "the plunge: %s" % why
    lift, why, _ = arm.line(plunge[-1], T0, R0)
    if lift is None:
        return "the lift: %s" % why
    want = min(float(cfg.acquisition.precheck.joint_margin_deg), arm.margin(q0))   # (acquire.precheck's rule)
    step = float(cfg.motion.free_space.check_step_deg)
    for name, path in (("the plunge", plunge), ("the lift", lift)):
        for q in densify(path, step):
            m = arm.margin(q)
            if m < want - 1e-6:
                j = min(arm.limits, key=lambda i: arm.limits[i] - abs(q[i]))
                return "%s takes joint %d to %.1f deg, %.1f deg from its limit (at least %.1f wanted)" % (
                    name, j + 1, q[j], m, want)
    return None


def _directions(n: int) -> list[tuple[float, float]]:
    """n unit moves of the bowl, the bowl coming nearer (the chair driven closer, the usual cure) first."""
    a = [math.pi + 2 * math.pi * k / n for k in range(n)]
    a.sort(key=lambda t: abs(math.remainder(t - math.pi, 2 * math.pi)))
    return [(math.cos(t), math.sin(t)) for t in a]


def nearest(arm, xy, goes=chain) -> tuple[float, float] | None:
    """The smallest move (dx, dy) of the bowl from xy (base frame) after which goes(arm, xy + move) is None: rings of
    reach.step_m out to reach.max_m, reach.directions round each; None when none goes. Where the rings run out of
    reach.search_s first, the bowl straight nearer the arm (the chair driven closer, the usual cure) is tried on out to
    reach.max_m, one try a step (2026-12-08 02:24, Snorlax: the rings stopped at 4 cm in 3 s while the face model
    loaded beside them, and the user was told no move within 30 cm brings the bowl in; the next start, the same bowl,
    found "Move closer, about 10 cm" in 1.8 s)."""
    R = cfg.reach
    step, top, dirs = float(R.step_m), float(R.max_m), _directions(int(R.directions))
    budget, t0 = float(R.get("search_s", 3.0) or 0.0), time.monotonic()
    r = step
    while r <= top + 1e-9:
        for ux, uy in dirs:
            if budget > 0 and time.monotonic() - t0 > budget:      # (each try is IK: on the Jetson ~10x slower than a
                log.warning("  reach: no chair move found in %.1f s (reach.search_s), out to %.0f cm -- the bowl "
                            "straight nearer tried on", budget, 100 * r)   # laptop; 2026-12-07 this took 60 s to say no)
                return _straight_closer(arm, xy, goes, r, step, top)
            d = (r * ux, r * uy)
            if goes(arm, (xy[0] + d[0], xy[1] + d[1])) is None:
                return d
        r += step
    return None


def _straight_closer(arm, xy, goes, r: float, step: float, top: float) -> tuple[float, float] | None:
    """nearest's fallback once its rings run out of time at r: the bowl moved straight nearer the arm (-x, "Move
    closer"), from r on out to top, one try a step (at most top / step tries)."""
    while r <= top + 1e-9:
        if goes(arm, (xy[0] - r, xy[1])) is None:
            return (-r, 0.0)
        r += step
    return None


def advise(xy, why: str, move) -> Short:
    """A Short for the bowl at xy (why: the chain's refusal there), `move` the smallest move of the bowl that goes
    (nearest), lengthened by reach.margin_m so the chair stops inside the boundary, not on it."""
    if move is None:
        return Short(tuple(xy), why, None, NO_ZONE)
    d = float(np.hypot(*move))
    k = (d + float(cfg.reach.margin_m)) / d
    to_zone = (move[0] * k, move[1] * k)
    word, metres, axis = instruction(to_zone)
    return Short(tuple(xy), why, to_zone, words(word, metres), axis)


def judge(arm, xy=None) -> Short | None:
    """The chain at the bowl as last read (scene.workspace(), or xy): None where it goes, or where the check cannot run
    (logged: the meal goes on as before); else a Short. Event reach."""
    from rammp_feeding import record
    t0 = time.monotonic()
    keep = dict(scene._RESOLVED)                         # (the places tried are not food_detect_start)
    try:
        xy = tuple(scene.workspace()["bowl_xy"]) if xy is None else (float(xy[0]), float(xy[1]))
        why = chain(arm, xy)
        if why is None:
            log.info("  reach: the bowl at (%.3f, %.3f) is in the arm's reach (%.1f s)", *xy, time.monotonic() - t0)
            record.event("reach", xy=list(xy), goes=True)
            return None
        short = advise(xy, why, nearest(arm, xy))
    except Exception as e:  # noqa: BLE001                (never in the way of a meal that would have gone)
        log.warning("  reach: not checked (%s: %s) -- the meal goes on as before", type(e).__name__, e)
        return None
    finally:
        scene._RESOLVED.clear()
        scene._RESOLVED.update(keep)
    log.info("  reach: %s (%.1f s)", short.line(), time.monotonic() - t0)
    record.event("reach", xy=list(xy), goes=False, why=why, to_zone=None if short.to_zone is None else
                 [round(v, 3) for v in short.to_zone], message=short.message)
    return short


# ------------------------------------------------------------------ the line-up
class OutOfReach(MoveError):
    """The bowl out of the chain's reach and the user not lined up (no UI to guide them, or reach.line_up_s ran out):
    `told`, the last thing the user was told to do."""

    def __init__(self, why: str, told: str):
        super().__init__(why)
        self.told = told


MOVE_A_LITTLE = "Move the chair a little nearer the bowl"   # (the chain goes, the planner still refuses: no way known)


class NoWayOver(OutOfReach):
    """The bowl found, then the planned move over it refused (cli.detect): `told`, what the user is told -- judge's
    move where the chain itself fails there, else MOVE_A_LITTLE."""


def no_way_over(arm, e: Exception) -> NoWayOver:
    """The refusal of a move over the bowl as found (e: the planner's or the IK's), as what to tell the user: judge at
    the bowl as read (the same chain and margin as the line-up's)."""
    short = judge(arm) if on() else None
    told = MOVE_A_LITTLE if short is None else short.message
    return NoWayOver("the move over the bowl refused (%s)%s" % (e, "" if short is None else ": " + short.line()), told)


def line_up(short: Short, look, ui, progress=lambda message: None, clock=time.monotonic, rejected=lambda: 0) -> None:
    """Box opening's line-up (line_up.LineUp with guide.Guide) for the bowl `short` says is out of reach: the user told
    which way to move (the larger miss first; the axis kept unless the other is AXIS_SWITCH_M larger), the bowl looked
    at again every reach.look_s while they do, "Hold still, checking" once it is in reach, and "Ready. Start eating?"
    with Start once it has read in reach on two looks in a row within reach.steady_m of each other. Returns at Start;
    nothing moves before it. Stop cancels the action (ui.ask raises). OutOfReach where there is no UI to guide anyone
    (ui.connected False: said once, nothing waited on) or reach.line_up_s runs out.

    look() -> (the bowl's xy, judge's Short or None) from a fresh look (RuntimeError: no bowl in view, "The arm cannot
    see the bowl"); ui: a RunUI (ask, connected); progress(message): the orchestrator's progress, every look;
    rejected(): how many of the run's panel goals the UI bridge has rejected so far -- PANEL_REJECTED_MAX of them
    since the line-up began and it ends NoWayOver (bowl_out_of_reach, recoverable: the failure panel), not a wait the
    user cannot see (2026-12-06: the panel never reached the screen and the arm stood still for a minute)."""
    R = cfg.reach
    budget, every, steady = float(R.line_up_s), float(R.look_s), float(R.steady_m)
    end = clock() + budget
    told = say = short.message
    axis, ok_at = short.axis, None
    log.info("  reach: lining up -- %s", say)
    rejected_before = rejected()
    while True:
        ready = say == ASK
        tapped = ui.ask(say, [START] if ready else [], timeout_s=every)
        if ready and tapped == START["button_id"]:
            log.info("  reach: in place, Start tapped -- going on")
            return
        if ui.connected is False:
            raise OutOfReach("REFUSED, nothing moved toward the bowl: %s" % short.line(), told)
        if rejected() - rejected_before >= PANEL_REJECTED_MAX:
            raise NoWayOver("the line-up's panel was rejected by the UI bridge %d times (the user cannot see it): %s"
                            % (rejected() - rejected_before, short.line()), told)
        if clock() > end:
            raise OutOfReach("not in reach within %.0f s (last told: %s)" % (budget, told), told)
        was = say
        try:
            xy, now = look()
        except RuntimeError as e:                    # (refine: the wrist camera sees no bowl)
            log.info("  reach: %s", e)
            say, ok_at = UNSEEN, None
        else:
            if now is None:
                still = ok_at is not None and math.hypot(xy[0] - ok_at[0], xy[1] - ok_at[1]) <= steady
                say, ok_at = (ASK if still else HOLD), tuple(xy)
            else:
                ok_at = None
                if now.to_zone is None:
                    say = told = now.message
                else:
                    word, metres, axis = instruction(now.to_zone, axis)
                    say = told = words(word, metres)
        if say != was:
            log.info("  reach: %s", say)
        progress(say)
