"""Food acquisition from food_detect_start, the wrist camera's target in hand.

  over     at the overlook height, a level slide until the tip's vertical line passes through the target piece
           (refused unless at food_detect_start: a correction inside the bowl, never a transit)
  plunge   straight down through the piece to utensil.punch_floor_margin_m over the floor read beside it (never
           under bowl.floor_above_table_m: a clear bowl reads the table through it), or exactly acquisition.plunge.
           bite_m under the piece's top where that is set (one cube of a heap or a layer), in one move: fast, easing to slow
           above the piece; the contact guard strict above the food, a firm piece's piercing allowed once the tines
           are in it; the wrist camera's view where it stops saved (acquire/plunge_end.jpg). acquisition.plunge.impedance
           (off by default): run compliant, stiff along the fork and soft across it, a touch across ridden through up to
           its limits, past them backed up the way it came (Compliant)
  break    (acquisition.break.use, off by default) where the plunge ends, the utensil tilted turn_deg in place about
           the tines' tips or the piece's centre, nothing risen (a stab's piece pried off the floor), held, and turned
           back (back) or the scoop starting tilted; planned with the plunge and the scoop, the pre-check covers it;
           guarded as the scoop is (event break: the planned and reached angles)
  scoop    the piece rises while the utensil turns from vertical to level about it (acquisition.scoop.turn_deg about the
           base's x axis: its sign is the user's side), to acquisition.scoop.lift_m over the free-space floor above the
           bowl's centre (end_over plunge: above where it went in); stopped if the food point leaves its path or drops
  lift     then straight up, the utensil level, to food_detect_start's height: the whole arm clear of the planner's
           world, where the swing starts
  measure  what is under the tip (sensing.under: the wrist camera's depth, or the fake food's)
  precheck before the plunge starts (acquisition.precheck): the plunge, the scoop and the lift planned as one motion
           and checked as they will run -- every limited joint joint_margin_deg from its limit, the checks each part
           gets when it starts (our tip floor, the utensil against our boxes), and with arm_links the arm's wrist and
           gripper against our boxes (the fork's stand) -- a refusal naming the part, the joint or link, the limit or
           box, and how far along; nothing in the food (event precheck)
  pick     over -> a fresh depth reading from there -> plunge -> scoop, planned before the plunge starts (no pause);
           a plunge that ran keeps the piece's height and where it ended with the bite (acquire/food.json): a scoop
           run on its own (--start-at scoop) starts from there
  descend / rise   the hover route for aim checks (tip_px): from OVER, down to a hover above the piece (never under
           the bowl's own floor), and straight back up
  back_over        OVER reversed: from over the bowl at food_detect_start's height, the utensil near vertical (a rise
           out of the bowl, after a cancelled plunge), straight across to food_detect_start -- no planned path, whose
           start may sit inside the planner's joint-limit margin there
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rammp_feeding.ui_text import tag
from rammp_feeding import fakes, force, record, scene, sensing
from rammp_feeding.arm import Arm, MoveError, TorqueGuard
from rammp_feeding.config import cfg
from rammp_feeding.geometry import axis, densify, max_step, rot, rot_log

log = logging.getLogger("rammp")
A = cfg.acquisition
G = cfg.guards.torque_step_nm


@dataclass
class Food:
    """The piece on the tines, as the plunge measured it: where its centre (the scoop's pivot) is."""
    height: float                       # m, the floor to its top
    floor_m: float                      # how far above the floor the tip stopped


def measure(robot, arm: Arm, out: Path | None, name: str) -> dict:
    """What is under the tip, from depth frames that arrived after the arm stopped here (sensing.under: the real reading
    or the fake food's)."""
    u = sensing.now().under(robot, arm, out, name)
    record.save_json(out, "under_%s.json" % name, u)
    log.info("  under the tip: the top %.0f mm down%s", 1000 * u["gap_top"],
             ", the floor %.0f mm down, the food %.0f mm tall" % (1000 * u["gap_floor"], 1000 * u["height"])
             if "floor_z" in u else ", no floor seen")
    return u


def over(arm: Arm, target: dict) -> None:
    q = arm.q()
    scene.at_food_detect_start(arm, q)
    T, R = arm.tool(q)
    goal = np.array(target["tool_goal"], float)
    Rg = np.array(target["tool_goal_rot"], float) if target.get("tool_goal_rot") is not None else R
    turn = {} if Rg is R else {"turn_deg": round(math.degrees(float(np.linalg.norm(rot_log(Rg @ R.T)))), 2)}
    record.event("over", goal=goal, across_m=math.hypot(*(goal[:2] - T[:2])), **turn)
    arm.straight(goal, Rg, float(A.over_speed_mps), "OVER", links=links_on())


def plunge_depth(u: dict, tip_z: float) -> tuple[float, Food]:
    """(m down from here, the piece as the scoop will see it): to the bowl floor beside the piece, never under the bowl's
    own floor (bowl.floor_above_table_m: a clear bowl's depth reads the table beneath it). acquisition.plunge.bite_m
    (0: off): instead exactly that far under the piece's top, whatever the floor read beside it (pieces in a layer:
    that "floor" is the neighbours' tops; a heap: the floor far under two cubes), still never under the bowl's own
    floor; the piece's height is then not checked against food_height_range_m, and it is Food(the bite, 0): the tips'
    end its floor. Refused if the top reads under the bowl's own floor bound, or (a piece under the range) over the
    bowl's rim."""
    if "floor_z" not in u:
        raise MoveError("no floor reading beside the piece -- not plunging")
    floor_m = float(cfg.utensil.punch_floor_margin_m)
    bite = float(cfg.get("acquisition.plunge.bite_m", 0.0) or 0.0)
    down, height = u["gap_floor"] - floor_m, u["height"]
    lo, hi = (float(v) for v in A.plunge.food_height_range_m)
    if bite <= 0 and not lo < height < hi:
        raise MoveError("food %.0f mm tall is implausible -- re-measure" % (1000 * height))
    ws = scene.workspace()
    lowest = ws["table_z"] + float(cfg.bowl.floor_above_table_m) + floor_m
    touched = touched_floor()
    if touched is not None:                             # (force.plunge.persist_floor: this meal's floor, as met)
        lowest = touched + floor_m
    if bite > 0:                                        # acquisition.plunge.bite_m: this far under the top
        top_z = tip_z - u["gap_top"]
        if top_z <= lowest:
            raise MoveError("the food's top reads %.0f mm under the bowl's own floor bound -- re-measure"
                            % (1000 * (lowest - top_z)))
        if height <= lo and top_z > ws["bowl_top_z"] + ws["scene_error_m"]:
            raise MoveError("the food's top reads %.0f mm over the bowl's rim -- re-measure"
                            % (1000 * (top_z - ws["bowl_top_z"])))
        log.info("    %.0f mm into the piece (acquisition.plunge.bite_m): %+.0f mm on the floor read beside it",
                 1000 * bite, 1000 * (u["gap_top"] + bite - down))
        down, height, floor_m = u["gap_top"] + bite, bite, 0.0   # (the tips' end the floor: the bite above it)
    if tip_z - down < lowest:
        log.info("    the %s reads %.0f mm under the bowl's own floor (seen through it): stopping above that floor",
                 "bite" if bite > 0 else "floor", 1000 * (lowest - (tip_z - down)))
        down, height = tip_z - lowest, (tip_z - u["gap_top"]) - (lowest - floor_m)
    return down, Food(height, floor_m)


def touched_floor() -> float | None:
    """force.plunge.persist_floor: the bowl's floor as a plunge met it this meal (scene_state.json bowl_floor_touched:
    the tines' tip where the force first rose), else None."""
    if not (bool(cfg.force.plunge.get("persist_floor", False)) and bool(cfg.force.plunge.get("use", False))):
        return None
    try:
        from rammp_feeding.config import read_json, state_dir
        got = read_json(state_dir() / "scene_state.json").get("bowl_floor_touched")
    except FileNotFoundError:
        return None
    return None if not got else float(got["z"])


def _speed(slow_at: float):
    """The plunge's tool speed at distance x: a ramp in, fast, a smoothstep to slow from slow_at."""
    P = A.plunge
    fast, slow = float(P.fast_mps), float(P.slow_mps)

    def v(x: float) -> float:
        w = min(1.0, max(0.0, (x - (slow_at - float(P.ease_m))) / float(P.ease_m)))
        return min(1.0, float(P.ramp_start_frac) + x / float(P.ramp_m)) * (fast + (slow - fast) * w * w * (3 - 2 * w))
    return v


def plunge(arm: Arm, u: dict, out: Path | None, scoop_after: bool = True) -> Food:
    q0 = arm.q()
    T0, R0 = arm.tool(q0)
    down, food = plunge_depth(u, float((T0 + R0 @ arm.tip_tool)[2]))
    n = int(math.ceil(down / float(A.plunge.ik_step_m)))
    path, err = arm.homotopy(q0, lambda s: (T0 - np.array([0, 0, down * s]), R0), n)
    if path is None:
        raise MoveError("no continuous plunge path (%s) -- nothing moved" % err)
    slow_at = max(0.0, u["gap_top"] - float(A.plunge.slow_above_food_m))
    v = _speed(slow_at)
    dist = [down * k / n for k in range(n + 1)]
    durations = [(dist[k] - dist[k - 1]) / v(0.5 * (dist[k] + dist[k - 1])) for k in range(1, n + 1)]
    brk, scoop = after_plunge(arm, path[-1], T0 - np.array([0, 0, down]), R0, food) if scoop_after else (None, None)
    log.info("    plunge: %.0f mm down, slow from %.0f mm; %.1f s", 1000 * down, 1000 * slow_at, sum(durations))
    record.event("plunge_plan", down_m=down, food_height_m=food.height, slow_at_m=slow_at, under=u)
    precheck(arm, [("plunge", path)] + (after_parts(arm, brk, scoop) if scoop is not None else []), "the plunge")
    # the contact guard, zoned by depth: strict above the food (the rim, a wrong reading), a firm piece's piercing
    # allowed once the tines are in it; the bowl is kept off by where the plunge ends, not by the guard
    guard, in_food = TorqueGuard(float(G.default)), u["gap_top"] - float(A.plunge.in_food_from_above_m)
    FP = cfg.force.plunge                                # (force.plunge: the force back up the fork, by zone too)
    fg = force.ForceGuard(arm.robot, "plunge", axis=axis(R0), settle=True) if force.on("force.plunge.use") else None
    zone = [False]

    def contact(q, tau, t):
        inside = zone[0] = T0[2] - arm.tool(q)[0][2] >= in_food
        guard.limit = float(G.plunge_in_food) if inside else float(G.default)
        hit = guard.update(tau)
        if hit or fg is None:
            return ("joint %d torque step %s" % (hit[0] + 1, "in the food" if inside else "above the food")) if hit else None
        fg.along_n = float(FP.in_food_n) if inside else float(FP.above_food_n)
        why = fg(q, tau, t)
        return why and "%s, %s" % (why, "in the food" if inside else "above the food")
    arm.check_world(path, "plunge", inside=("bowl",))
    if fg is not None:
        fg.start()
    soft = compliant(arm, path, R0, T0 + R0 @ arm.tip_tool, fg)
    try:
        arm.run(path, "plunge", durations=durations, torque_stop=False, check=force.both(contact, soft),
                **({} if soft is None else dict(impedance=soft.gains, offset_rad=soft.offset)))
    except MoveError as e:
        if soft is not None and soft.why is not None:
            soft.back_up(T0, R0, e)
        if fg is None or fg.hit is None:
            raise
        left = float(arm.tip()[2] - (T0 + R0 @ arm.tip_tool)[2] + down)
        if not (zone[0] and fg.hit["kind"] == "along" and left <= float(FP.floor_within_m)):
            raise
        log.info("    the plunge met the bowl's floor %.0f mm above its planned end (%s): it ends here", 1000 * left, e)
        record.event("plunge_floor", left_m=left, felt=fg.hit)
        if bool(FP.get("persist_floor", False)):   # (this meal's later plunges)
            from rammp_feeding.config import persist
            z = float(arm.tip(fg.hit.get("q_onset") or arm.q())[2])
            persist("scene_state.json", bowl_floor_touched=dict(z=round(z, 5), xy=[round(float(v), 5) for v in
                                                                                  arm.tip()[:2]], t=time.time()))
            log.info("    the bowl's floor kept: z %.4f (the tines' tip where the force rose)", z)
        food = Food(food.height, food.floor_m + max(0.0, left))
        if scoop is not None:                         # (planned from the planned end: again from here)
            brk, scoop = after_plunge(arm, arm.q(), *arm.tool(), food)
            precheck(arm, after_parts(arm, brk, scoop), "the break" if brk is not None else "the scoop")
    finally:
        if fg is not None:
            fg.save()
        if soft is not None:
            soft.done()
    record.save_json(out, "food.json", dict(height=food.height, floor_m=food.floor_m, joints_deg=arm.q()))
    if out is not None:
        record.save_image(out, "plunge_end.jpg", arm.robot.cameras["camera"].frame(after=time.time())[1])
    if scoop is not None:
        run_after(arm, brk, scoop)
    return food


def run_after(arm: Arm, brk: dict | None, scoop: dict) -> None:
    """(The break,) the scoop (or, planned, its straight part and the planned turn to level), the lift."""
    if brk is not None:
        run_break(arm, brk)
    run_scoop(arm, scoop)
    if "goal" in scoop:                                   # (scoop.plan_level: the planner's turn to level)
        arm.travel(scoop["goal"], "level above the bowl", pose=True, carrying=True)
    rise(arm, "lift")                                     # clear of the planner's world: the swing starts from here


def scoop_on() -> bool:
    """acquisition.scoop.use: true (default) turns the utensil level after the stab; false retracts straight up clear of
    the bowl rim and lets cuRobo plan directly from that vertical pose to the delivery / face-detection look."""
    return bool(cfg.get("acquisition.scoop.use", True))


def plan_vertical_retract(arm: Arm, q0, T0, R0, food: Food) -> dict:
    """No-scoop vertical retract (acquisition.scoop.use: false): pulls the pierced piece straight up out of the bowl,
    keeping R0 vertical (zero wrist pitch inside or over the bowl), until the tines clear the free-space tip floor by
    10 mm (ignoring the old horizontal scoop's large lift_m so poke's already-cleared vertical rise does not hit J6's
    upper limit) so cuRobo can plan directly from here to the face-detection / deliver pose."""
    tip = arm.tip_tool
    o_piv = tip - np.array([0, 0, max(0.0, food.height / 2.0 - food.floor_m)])
    piv0 = T0 + R0 @ o_piv
    ws = scene.workspace()
    cx, cy = ws["bowl_xy"]
    tip0_z = float((T0 + R0 @ tip)[2])
    target_tip_z = scene.tip_floor(cx, cy) + 0.010
    rise_m = max(0.0, target_tip_z - tip0_z)
    if rise_m <= float(cfg.motion.arrived_m):
        log.info("    retract (no scoop): already %.0f mm above bowl rim (tines vertical, clear)",
                 1000 * (tip0_z - ws["bowl_top_z"]))
        return dict(path=[list(q0)], o_piv=o_piv, plan=np.array([piv0, piv0]), piv0=piv0, vertical_only=True)
    n = max(4, int(math.ceil(rise_m / max(0.004, float(A.plunge.ik_step_m)))))

    def piv_at(s):
        return piv0 + np.array([0.0, 0.0, rise_m * s])

    def at(s):
        return T0 + np.array([0.0, 0.0, rise_m * s]), R0

    path, why = arm.homotopy(q0, at, n)
    if path is None:
        raise MoveError("no continuous vertical retract out of the bowl (%s) -- nothing moved" % why)
    log.info("    retract (no scoop): straight up %.0f mm (tines vertical, clear of bowl rim); joint margin >= %.1f deg",
             1000 * rise_m, min(arm.margin(q) for q in path))
    return dict(path=path, o_piv=o_piv, plan=np.array([piv_at(k / 200) for k in range(201)]),
                piv0=piv0, vertical_only=True)


def after_plunge(arm: Arm, q, T, R, food: Food, with_break: bool = True,
                 pre_deg: float = 0.0) -> tuple[dict | None, dict]:
    """(the break or None, the scoop or vertical retract) planned from where the plunge ends: when acquisition.scoop.use
    is false, retracts straight up clear of the bowl rim without tilting so cuRobo plans straight to the delivery look."""
    brk = plan_break(arm, q, T, R, food) if with_break and break_on() else None   # (the poke: its rise pries)
    start = brk["end"] if brk is not None else (q, T, R)
    if not scoop_on():
        record.event("scoop_route", route="vertical_retract")
        return brk, plan_vertical_retract(arm, *start, food)
    if not bool(A.scoop.get("plan_level", False)):
        return brk, plan_scoop(arm, *start, food, pre_deg=pre_deg)
    try:
        scoop = plan_scoop(arm, *start, food, pre_deg=pre_deg)
        want = min(float(A.precheck.joint_margin_deg), arm.margin(start[0])) if precheck_on() else 0.0
        least = min(arm.margin(q_) for _, p in after_parts(arm, None, scoop) for q_ in p)
        if least < want - 1e-6:
            raise MoveError("a joint %.1f deg from its limit (at least %.1f wanted)" % (least, want))
        record.event("scoop_route", route="continuation")
        return brk, scoop
    except MoveError as e:
        log.info("    scoop: the continuation will not do (%s): the turn to level planned", e)
        record.event("scoop_route", route="planned", why=str(e))
        return brk, plan_scoop(arm, *start, food, planned=True, pre_deg=pre_deg)


def after_parts(arm: Arm, brk: dict | None, scoop: dict) -> list:
    """The pre-check's parts after the plunge: (the break,) the scoop (planned: its straight part, the turn to level as
    the planner has it now), the lift."""
    level = [("level", scoop["level"])] if "level" in scoop else []
    end = (level or [("scoop", scoop["path"])])[-1][1][-1]
    return ([("break", brk["path"])] if brk is not None else []) + [("scoop", scoop["path"])] + level + [
        ("lift", lift_path(arm, end))]


# ------------------------------------------------------------------ the compliant plunge (acquisition.plunge.impedance)
class Compliant:
    """The plunge in the driver's joint impedance (motion.impedance[gains]: the shoulder and elbow stiff, the wrist soft
    -- the tines stiff along the fork, soft across it), the springs' setpoints offset to carry what the tool reads at
    rest (force.payload_offset, as delivery.hold). A check of the plunge's: a stop when the force across the fork
    changes by more than across_n against force.touch's moving baseline, or the tines' tips are pushed more than
    off_line_m off the plunge's vertical line (from the joints: no drift); under both, ridden through, the peaks kept
    (event plunge_compliant). The floor stays where the plunge's path ends: a spring never reaches past its setpoint."""

    def __init__(self, arm: Arm, R0, tip0, base):
        P, TC = A.plunge.impedance, cfg.force.touch
        self.arm, self.gains, self.tip0, self.why = arm, str(P.gains), np.asarray(tip0, float), None
        self.offset = force.payload_offset(arm.kin, arm.q(), base, cfg.motion.impedance[self.gains]["kq"])
        self.side = force.ForceGuard(arm.robot, "plunge across", axis=axis(R0), across_n=float(P.across_n),
                                     baseline_s=TC.baseline_s, now_samples=TC.get("now_samples"),
                                     blank_s=TC.get("blank_s"))
        self.side.base, self.side.t0, self.peak_off = np.asarray(base, float), time.time(), 0.0

    def __call__(self, q, tau, t) -> str | None:
        off = float(np.hypot(*(self.arm.tip(q)[:2] - self.tip0[:2])))
        self.peak_off = max(self.peak_off, off)
        lim = float(A.plunge.impedance.off_line_m)
        self.why = ("the tines' tips pushed %.1f mm off the plunge's line (at most %.1f): they would miss the piece" % (
            1000 * off, 1000 * lim)) if off > lim else self.side(q, tau, t)
        return self.why

    def back_up(self, T0, R0, e: MoveError) -> None:
        """Stopped by this check: straight back up to where the plunge started, compliant, then MoveError."""
        try:
            self.arm.straight(T0, R0, float(A.stepped.rise_mps), "plunge back up", inside=("bowl",), torque_stop=False,
                              impedance=self.gains, offset_rad=self.offset)
        except MoveError as e2:
            raise MoveError("%s; NOT backed up: %s" % (e, e2))
        raise MoveError("%s -- backed up to where the plunge started" % e)

    def done(self) -> None:
        self.side.save()
        ev = dict(gains=self.gains, peak_across_n=round(self.side.peak_across, 2), peak_off_line_m=round(self.peak_off, 4),
                  offset_deg=np.degrees(self.offset).round(3).tolist(), outcome=self.why or "done")
        record.event("plunge_compliant", **ev)
        log.info("    plunge compliant (%s): at most %.1f N across, %.1f mm off its line; %s", self.gains,
                 ev["peak_across_n"], 1000 * self.peak_off, ev["outcome"])


def compliant(arm: Arm, path, R0, tip0, fg) -> Compliant | None:
    """acquisition.plunge.impedance.use: the plunge's Compliant; None when off (as before), or when it cannot be here --
    a continuous joint across +-180 (Arm.run refuses that compliant), or what the tool carries offsetting a spring
    past max_offset_deg -- then position control as before, said so (event plunge_compliant)."""
    if not bool(cfg.get("acquisition.plunge.impedance.use", False)):
        return None
    j, soft = arm.crosses_180(path), None
    why = "joint %d crosses +-180 deg on it" % (j + 1) if j is not None else None
    if why is None:
        soft = Compliant(arm, R0, tip0, fg.base if fg is not None else force.zero(arm.robot, "plunge"))
        worst = math.degrees(float(np.abs(soft.offset).max()))
        if worst > float(A.plunge.impedance.max_offset_deg):
            why = "what the tool carries would offset joint %d's spring %.1f deg (at most %.1f)" % (
                int(np.abs(soft.offset).argmax()) + 1, worst, float(A.plunge.impedance.max_offset_deg))
    if why is None:
        return soft
    log.warning("    plunge: not compliant (%s) -- position control, as without acquisition.plunge.impedance", why)
    record.event("plunge_compliant", outcome="position control", why=why)
    return None


# ------------------------------------------------------------------ the scoop
def plan_scoop(arm: Arm, q0, T0, R0, food: Food, planned: bool = False, pre_deg: float = 0.0) -> dict:
    """From a given state (here, or where the plunge will end): the food point -- the piece's centre on the tines --
    rises while the utensil turns turn_deg about it (the turn = turn_deg * s**rot_exp), to lift_m over the
    free-space tip floor above the bowl's centre (scene.tip_floor: the bowl's top + min_tip_above_bowl_m + the scene
    camera's error_m), moving across to that centre once past steep (backoff_from) -- or, end_over plunge, staying over
    where the tines went in; the arm's shape follows on from where it starts. turn_after_tip_clears_m: straight up,
    the utensil as it starts, until the tines' tips are that far over the bowl's top; the turn from there. planned:
    only that straight part, and the turn to the same end pose left to the planner (another arm shape, if it needs one):
    goal (joints at that pose) and level (the planner's path as it plans it now, for the pre-check). pre_deg: R0 already
    turned that far about the base's x axis toward turn_deg (the poke's rise end tilt): the turn is the rest of it, so
    the utensil ends turned turn_deg from where it started straight down."""
    S = A.scoop
    tip = arm.tip_tool
    o_piv = tip - np.array([0, 0, max(0.0, food.height / 2.0 - food.floor_m)])
    piv0 = T0 + R0 @ o_piv
    ws = scene.workspace()
    cx, cy = ws["bowl_xy"]                              # ends lift_m over the free-space floor there: where the swing
    pivE = np.array([cx, cy, scene.tip_floor(cx, cy) + float(S.lift_m)])   # that follows may start from
    if str(S.get("end_over", "bowl_centre")) == "plunge":   # (or straight above where the tines went in)
        pivE[:2] = piv0[:2]
    back = pivE - piv0
    rise = back[2]
    back[2] = 0.0
    frm = float(S.backoff_from)

    def piv_at(s):
        x = min(1.0, max(0.0, (s - frm) / (1 - frm)))
        return piv0 + np.array([0, 0, rise * s]) + x * x * (3 - 2 * x) * back

    turn_deg = scoop_turn_deg()
    s0 = turn_from(S, float((T0 + R0 @ tip)[2]), ws, rise, int(S.waypoints))
    roll = float(S.get("roll_deg", 0.0) or 0.0)
    if roll and s0 is None:
        raise MoveError("acquisition.scoop.roll_deg needs turn_after_tip_clears_m (the roll is made there, the utensil "
                        "upright) -- nothing moved")

    def at(s, r=None):
        """The pose at s; rolled r deg about the utensil's own axis through the food point (None: roll once past s0)."""
        x = s if s0 is None else max(0.0, (s - s0) / (1.0 - s0))
        R = rot("x", (turn_deg - pre_deg) * x ** float(S.rot_exp)) @ R0
        r = (roll if s0 is not None and s > s0 + 1e-9 else 0.0) if r is None else r
        if r:
            R = R @ rot("z", r)
        return piv_at(s) - R @ o_piv, R
    if planned:
        return plan_level(arm, q0, at, piv_at, o_piv, s0, piv0)
    if roll:
        path, why = rolled_scoop(arm, q0, at, s0, roll, int(S.waypoints))
    else:
        path, why = arm.homotopy(q0, at, int(S.waypoints))
    if path is None:
        raise MoveError("no continuous scoop path from here (%s) -- nothing moved" % why)
    log.info("    scoop: the food rises %.0f mm, %.0f mm across to over the bowl's centre, turning %.0f deg; joint margin "
             ">= %.1f deg",
             1000 * rise, 1000 * np.linalg.norm(back), turn_deg, min(arm.margin(q) for q in path))
    if s0 is not None:
        log.info("    scoop: straight up until the tips are %.0f mm over the bowl's top (%.0f%% of the rise), turning from "
                 "there", 1000 * float(S.turn_after_tip_clears_m), 100 * s0)
    return dict(path=path, o_piv=o_piv, plan=np.array([piv_at(k / 400) for k in range(401)]), piv0=piv0)


def rolled_scoop(arm: Arm, q0, at, s0: float, roll: float, n: int) -> tuple[list | None, str | None]:
    """acquisition.scoop.roll_deg: straight up to s0, the roll in place about the utensil's axis through the food point
    (the utensil upright), then the turn with it rolled -- whichever way round (roll, or roll - 360 the other way: the
    same end pose) keeps the limited joints, over it and its lift, the furthest from their limits. (path, None) or
    (None, why); event scoop_roll (the way, joint 7's travel, the margin)."""
    from rammp_feeding.arm import sweep
    k = max(1, int(round(s0 * n)))
    up, why = arm.homotopy(q0, lambda s: at(s * s0), k)
    if up is None:
        return None, why
    best, whys = None, []
    for r in (roll, roll - math.copysign(360.0, roll)):
        rl, why = arm.homotopy(up[-1], lambda f: at(s0, r * f), max(2, int(math.ceil(abs(r) / 6.0))))
        turn, why = (arm.homotopy(rl[-1], lambda s: at(s0 + (1.0 - s0) * s, r), max(2, n - k)) if rl is not None
                     else (None, why))
        if turn is None:
            whys.append("rolled %+.0f: %s" % (r, why))
            continue
        path = up + rl[1:] + turn[1:]
        try:
            margin = min(arm.margin(q) for q in path + lift_path(arm, path[-1]))
        except MoveError as e:
            whys.append("rolled %+.0f: %s" % (r, e))
            continue
        if best is None or margin > best[1]:
            best = (path, margin, r, float(sweep(rl)[6]))
    if best is None:
        return None, "; ".join(whys)
    path, margin, r, j7 = best
    log.info("    scoop: rolled %+.0f deg about the utensil's axis at the top of the straight rise (joint 7 %.0f deg); joint "
             "margin >= %.1f deg", r, j7, margin)
    record.event("scoop_roll", roll_deg=r, j7_travel_deg=round(j7, 1), joint_margin_deg=round(margin, 2))
    return path, None


def turn_from(S, tip_z: float, ws: dict, rise: float, n: int) -> float | None:
    """acquisition.scoop.turn_after_tip_clears_m: the fraction of the scoop's rise at which the tines' tips (from
    tip_z, the utensil as it starts) are that far over the bowl's top, on to the next of the n waypoints (the arm runs
    straight between them: the turn starts after that one, never before the tips clear) -- straight up until there;
    MoveError when the rise ends before it (lift_m short). None (the key null): as before."""
    clear = S.get("turn_after_tip_clears_m", None)
    if clear is None:
        return None
    need = ws["bowl_top_z"] + float(clear) - tip_z
    s0 = math.ceil(max(0.0, need / rise if rise > 0 else math.inf) * n - 1e-9) / n
    if s0 >= 1.0:
        raise MoveError("the scoop rises %.0f mm, the tips clear the bowl's top + %.0f mm only after %.0f mm: raise "
                        "acquisition.scoop.lift_m -- nothing moved" % (1000 * rise, 1000 * float(clear), 1000 * need))
    return s0


def plan_level(arm: Arm, q0, at, piv_at, o_piv, s0, piv0) -> dict:
    """scoop.plan_level's route: the straight part of the scoop (to s0, the utensil as it starts) as the scoop runs it,
    then the planner to the scoop's end pose -- free space over the bowl, the arm's shape its to pick. goal: joints at
    that pose (the planner plans to the pose); level: its path from the straight part's top, as it plans it now."""
    if s0 is None:
        raise MoveError("acquisition.scoop.plan_level needs turn_after_tip_clears_m (where the planned turn may start) "
                        "-- nothing moved")
    n = max(2, int(math.ceil(s0 * int(A.scoop.waypoints))))
    up, why = arm.homotopy(q0, lambda s: at(s * s0), n)
    if up is None:
        raise MoveError("no continuous straight rise out of the bowl (%s) -- nothing moved" % why)
    T1, R1 = at(1.0)
    from rammp_feeding import seeds as teacher_seeds
    ws = scene.workspace()
    t_seeds = teacher_seeds.nearest_seeds("feeding_bowl_seeds", "post_acquire", ws["bowl_xy"], k=5)
    rng, sols = np.random.default_rng(0), []
    for seed in t_seeds + [up[-1]] + [np.asarray(up[-1]) + rng.normal(0.0, 45.0, 7) for _ in range(60)]:
        q = arm.ik(T1, R1, list(seed))
        if q is not None:
            sols.append(q)
            if len(sols) >= 3 and seed in t_seeds and arm.margin(q) >= 12.0:
                break
    if not sols:
        raise MoveError("no arm shape reaches the scoop's end pose -- nothing moved")
    goal = max(sols, key=arm.margin)
    from rammp_feeding.scene import push_world
    push_world(arm.robot)
    try:
        pos, _ = arm._plan(up[-1], goal, "level above the bowl", False, True)
    except RuntimeError as e:
        raise MoveError("the planner: no turn to level from the straight rise's top (%s) -- nothing moved" % e)
    level = [[float(v) for v in p] for p in pos]
    floor, spheres, boxes = arm._checks(True)            # (as travel checks it when it runs: free space, no exemption)
    try:
        arm.check_path(level, floor, None, spheres, boxes, None)
    except MoveError as e:
        raise MoveError("the planner's turn to level: %s -- nothing moved" % e)
    log.info("    scoop: straight up %.0f%% of the rise, then planned to level (%d waypoints; the goal's joints >= %.1f "
             "deg from their limits)", 100 * s0, len(level), arm.margin(goal))
    return dict(path=up, o_piv=o_piv, plan=np.array([piv_at(k * s0 / 400) for k in range(401)]), piv0=piv0, goal=goal,
                level=level)


# ------------------------------------------------------------------ the break (acquisition.break)
def break_on() -> bool:
    return bool(cfg.get("acquisition.break.use", False))


def plan_break(arm: Arm, q0, T0, R0, food: Food) -> dict:
    """From where the plunge ends (q0, at T0 R0): the utensil turned turn_deg about the base's x axis (the scoop's sign
    rule) in place, nothing risen -- about the tines' tips (pivot tip) or the piece's centre (pivot piece, the scoop's
    food point) -- smoothstep in, and with back the same way back to q0. path: out and (back) back, one joint path;
    end: (q, T, R) where it leaves the utensil (q0's with back); durations: the out leg's (the back leg's the same,
    reversed) at speed_dps the utensil's peak rate."""
    B = A.get("break")
    pivot = str(B.get("pivot", "tip"))
    if pivot not in ("tip", "piece"):
        raise MoveError("acquisition.break.pivot is tip or piece, not %r" % pivot)
    turn = float(B.turn_deg)
    o_piv = arm.tip_tool - np.array([0, 0, 0.0 if pivot == "tip" else max(0.0, food.height / 2.0 - food.floor_m)])
    piv = T0 + R0 @ o_piv
    n = max(2, int(B.get("waypoints", 10)))

    def at(s):
        R = rot("x", turn * s * s * (3 - 2 * s)) @ R0
        return piv - R @ o_piv, R
    out, why = arm.homotopy(q0, at, n)
    if out is None:
        raise MoveError("no continuous break from where the plunge ends (%s) -- nothing moved" % why)
    total = 1.5 * abs(turn) / max(1e-6, float(B.speed_dps))      # (the smoothstep's peak rate 1.5x its mean)
    durations = [max(total / n, 0.02)] * n
    back = bool(B.get("back", True))
    path = out + out[-2::-1] if back else out
    end = (list(q0), np.asarray(T0, float), np.asarray(R0, float)) if back else (out[-1], *arm.tool(out[-1]))
    log.info("    break: %+.1f deg about the %s in place, held %.1f s%s; %.1f s each way", turn, pivot,
             float(B.hold_s), ", then back" if back else ", the scoop from there", sum(durations))
    return dict(out=out, path=path, back=back, durations=durations, o_piv=o_piv, piv=piv, R0=np.asarray(R0, float),
                turn_deg=turn, pivot=pivot, end=end)


def turned_deg(R, R0) -> float:
    """R's turn from R0 about the base's x axis (deg, the scoop's sign rule)."""
    return math.degrees(float(rot_log(np.asarray(R) @ np.asarray(R0).T)[0]))


def run_break(arm: Arm, plan: dict) -> None:
    """The break as planned, guarded as the scoop is: the scoop's torque step (guards.torque_step_nm.scoop) and its
    food-point rule on the pivot (off its place by guards.scoop_food_off_path_m, or under it by scoop_food_drop_m:
    stopped). Out, held hold_s, and (back) back; the event break: the planned and the reached angles."""
    guard, worst = TorqueGuard(float(G.scoop)), [0.0]

    def pivot_kept(q, tau, t):
        T, R = arm.tool(q)
        pv = T + R @ plan["o_piv"]
        off = math.hypot(*(pv[:2] - plan["piv"][:2]))
        worst[0] = max(worst[0], off, plan["piv"][2] - pv[2])
        if off > float(cfg.guards.scoop_food_off_path_m):
            return "the %s %.0f mm off its place" % (plan["pivot"], 1000 * off)
        if pv[2] < plan["piv"][2] - float(cfg.guards.scoop_food_drop_m):
            return "the %s %.0f mm under its place" % (plan["pivot"], 1000 * (plan["piv"][2] - pv[2]))
        hit = guard.update(tau)
        return "joint %d torque step" % (hit[0] + 1) if hit else None
    ev = dict(planned_deg=plan["turn_deg"], pivot=plan["pivot"], back=plan["back"], hold_s=float(A.get("break").hold_s))
    out = [arm.q()] + plan["out"][1:]
    arm.check_world(out, "break", inside=("bowl",), carrying=True, links=links_on())
    try:
        arm.run(out, "break", durations=plan["durations"], torque_stop=False, check=pivot_kept)
        ev["reached_deg"] = round(turned_deg(arm.tool()[1], plan["R0"]), 2)
        time.sleep(float(A.get("break").hold_s))
        if plan["back"]:
            arm.run([arm.q()] + plan["out"][-2::-1], "break back", durations=plan["durations"][::-1],
                    torque_stop=False, check=pivot_kept)
            ev["back_deg"] = round(turned_deg(arm.tool()[1], plan["R0"]), 2)
    except MoveError as e:
        ev.update(outcome="stopped", why=str(e), at_deg=round(turned_deg(arm.tool()[1], plan["R0"]), 2))
        raise
    finally:
        ev.setdefault("outcome", "done")
        record.event("break", worst_pivot_off_m=round(worst[0], 4), **ev)
    log.info("    break: reached %+.1f deg (planned %+.1f)%s; the %s at most %.1f mm off its place", ev["reached_deg"],
             plan["turn_deg"], ", back to %+.1f" % ev["back_deg"] if "back_deg" in ev else "", plan["pivot"],
             1000 * worst[0])


def run_scoop(arm: Arm, plan: dict) -> None:
    if len(plan["path"]) < 2:
        return
    path = [arm.q()] + plan["path"][1:]
    arm.check_world(path, "scoop", inside=("bowl",), carrying=True, links=links_on())
    guard, worst, food_log = TorqueGuard(float(G.scoop)), [0.0], []

    def food_on_path(q, tau, t):
        T, R = arm.tool(q)
        pv = T + R @ plan["o_piv"]
        near = plan["plan"][np.argmin(np.linalg.norm(plan["plan"] - pv, axis=1))]
        off = math.hypot(*(pv[:2] - near[:2]))
        worst[0] = max(worst[0], off)
        food_log.append([t, *pv])
        if off > float(cfg.guards.scoop_food_off_path_m):
            return "the food point %.0f mm off its path" % (1000 * off)
        if pv[2] < near[2] - float(cfg.guards.scoop_food_drop_m):
            return "the food point %.0f mm under its path" % (1000 * (near[2] - pv[2]))
        hit = guard.update(tau)
        return "joint %d torque step" % (hit[0] + 1) if hit else None
    try:
        arm.run(path, "scoop", dps=float(A.scoop.speed_dps), torque_stop=False, check=food_on_path)
    finally:
        record.save_arrays("scoop_food_path", planned=plan["plan"], actual=np.array(food_log, float))
    log.info("    scoop: worst %.1f mm off the food's path", 1000 * worst[0])


# ------------------------------------------------------------------ the check before the plunge
def precheck_on() -> bool:
    return bool(cfg.get("acquisition.precheck.use", True))


def end_margin_deg() -> float:
    """How far from its limit every limited joint must be where a straight motion ends that a planned move or the
    wiggle starts from: the planner's own joint-limit margin (planner.joint_limit_margin_rad: a start inside it is
    refused, START_IN_LIMIT_MARGIN) + acquisition.precheck.end_extra_deg."""
    from rammp_feeding.reach import planner_margin_deg
    return planner_margin_deg() + float(cfg.get("acquisition.precheck.end_extra_deg", 0.5) or 0.0)


def scoop_turn_deg() -> float:
    """The scoop's turn to level about the base's x axis (deg): acquisition.scoop.turn_deg, or 90 toward the user's
    side."""
    td = A.scoop.get("turn_deg", None)
    return float(90.0 * (scene.user_y_sign() or 1.0) if td is None else td)


def links_on() -> bool:
    """acquisition.precheck.arm_links: the arm's own wrist and gripper checked on acquisition's paths."""
    return precheck_on() and bool(cfg.get("acquisition.precheck.arm_links", False))


def planner_margin() -> float:
    """acquisition.precheck.planner_margin_m: how far the wrist and gripper end clear of every box as the planner pads
    it, for cuRobo's spheres against ours (a few mm apart: Snorlax 2026-12-07 15:07)."""
    return float(cfg.get("acquisition.precheck.planner_margin_m", 0.01) or 0.0)


def lift_top(arm: Arm, q, label: str = "lift") -> float:
    """The height (tool z) the lift from joints q goes straight up to: food_detect_start's (scene.rise_top), or higher
    where the arm would end there nearer a box than the planner's padding plus planner_margin (Arm.planner_gap: the
    swing's plan could not start there) -- up in acquisition.scoop.extra_lift_step_m steps until it clears, at most
    acquisition.scoop.extra_lift_max_m over where it would end (event lift_clear). Without the pre-check's arm_links (the
    arm's spheres stand for the fork held), or with no arm spheres: food_detect_start's."""
    T, R = arm.tool(q)
    top = scene.rise_top(arm)
    if not links_on():
        return top
    S = A.scoop
    cap, step = float(S.get("extra_lift_max_m", 0.10) or 0.0), float(S.get("extra_lift_step_m", 0.01) or 0.01)
    base, need = max(top, float(T[2])), planner_margin()
    z, first, best = base, None, None
    while True:
        qe = q
        if z - T[2] > float(cfg.motion.arrived_m):
            path, _, _ = arm.line(q, np.array([T[0], T[1], z]), R)
            qe = path[-1] if path is not None else None
        got = arm.planner_gap(qe) if qe is not None else None
        if got is None:                                   # (no spheres, or no line this high: as far as it went)
            z = best if best is not None else (top if first is None else base)
            break
        first = first or got
        best = z
        if got[0] >= need - 1e-6 or z - base >= cap - 1e-6:
            break
        z = min(z + step, base + cap)
    if first is not None and z > base + 1e-6:
        end = arm.planner_gap(arm.line(q, np.array([T[0], T[1], z]), R)[0][-1])
        record.event("lift_clear", label=label, extra_m=round(z - base, 4), gap_m=round(first[0], 4),
                     gap_after_m=round(end[0], 4), link=first[1], obstacle=first[2], need_m=need)
        log.info("    %s: the %s would end %.0f mm from %s as the planner pads it (at least %.0f wanted): %.0f mm "
                 "higher, %.0f mm clear", label, first[1], 1000 * first[0], first[2], 1000 * need,
                 1000 * (z - base), 1000 * end[0])
    return z


def lift_path(arm: Arm, q) -> list:
    """The lift as rise(arm, "lift") will run it from joints q: straight up to lift_top (food_detect_start's height, or
    higher where the planner's padded world needs it), the utensil's orientation held."""
    T, R = arm.tool(q)
    top = lift_top(arm, q)
    if top - T[2] <= float(cfg.motion.arrived_m):
        return [list(q)]
    path, why, _ = arm.line(q, np.array([T[0], T[1], top]), R)
    if path is None:
        raise MoveError("no continuous lift from where the scoop ends (%s) -- nothing moved" % why)
    return path


def precheck(arm: Arm, parts: list, before: str) -> None:
    """parts [(name, joint path)], one motion in order (the plunge, the scoop, the lift), checked as it will run before
    `before` starts: MoveError naming the part, the joint or link, the limit or box, and how far along; nothing moved.
    Every limited joint acquisition.precheck.joint_margin_deg from its limit (or no nearer than the motion's start
    already is), and where the motion ends at least end_margin_deg (the planner's own joint-limit margin + end_extra_deg:
    a planned move or the wiggle starts there); the scoop and the lift against our tip floor and the utensil against
    our boxes, as each gets when it starts (Arm.check_world); with arm_links, the arm's wrist and gripper against our
    boxes on each part. The event precheck: what was checked and the nearest each came."""
    if not precheck_on():
        return
    P = A.precheck
    step = float(cfg.motion.free_space.check_step_deg)
    dense = [(name, densify(path, step)) for name, path in parts]
    total = sum(len(qs) for _, qs in dense) - 1

    def where(i: int, k: int, n: int) -> str:
        """part i's sample k of n: how far along it, and along the whole motion."""
        done = sum(len(qs) for _, qs in dense[:i]) + k
        return "the %s %d%% along (%d%% of %s)" % (dense[i][0], round(100 * k / max(1, n - 1)),
                                                round(100 * done / max(1, total)), " + ".join(n_ for n_, _ in parts))

    def refuse(why: str, **ev) -> None:
        record.event("precheck", outcome="refused", before=before, why=why, **ev)
        raise tag(MoveError("acquire REFUSED before %s starts: %s -- nothing moved" % (before, why)), "engine_check")

    # every limited joint, its margin_deg kept (or no nearer than where the motion starts)
    want = min(float(P.joint_margin_deg), arm.margin(dense[0][1][0]))
    least = (math.inf, 0, 0, 0)
    for i, (name, qs) in enumerate(dense):
        for k, q in enumerate(qs):
            for j, lim in arm.limits.items():
                m = lim - abs(q[j])
                if m < least[0]:
                    least = (m, i, k, j)
    m, i, k, j = least
    q = dense[i][1][k]
    if m < want - 1e-6:
        refuse("joint %d at %.1f deg, %.1f deg from its limit (%.1f; at least %.1f wanted), %s" % (
            j + 1, q[j], m, math.copysign(arm.limits[j], q[j]), want, where(i, k, len(dense[i][1]))),
            joint=j + 1, joint_deg=float(q[j]), margin_deg=float(m), part=dense[i][0])
    ev = dict(joint_margin_deg=round(float(m), 2), joint=j + 1)
    # the checks each part gets when it starts, now (the plunge's own: run by plunge before it moves)
    for name, path in parts:
        if name != "plunge":
            try:
                arm.check_world(path, name, inside=("bowl",), carrying=True)
            except MoveError as e:
                refuse(str(e).replace(" -- not moving", ""), part=name)
    # the arm's wrist and gripper against our boxes (the fork's stand), each part as it runs
    if links_on():
        why = arm.fingers_unfit()
        if why:
            refuse(why, part=dense[0][0])
        nearest = (math.inf, "", "", "")
        for i, (name, path) in enumerate(parts):
            boxes = arm.world_boxes(("bowl",), carrying=name != "plunge")
            got = arm.link_gaps(path, boxes)
            if got is None:
                continue
            gap, names, qs = got
            need = float(cfg.motion.free_space.utensil_clearance_m)
            if i == 0:                                    # (no nearer than the motion's start already is)
                need = np.minimum(need, gap[0])
            short = gap - need + 1e-6
            k, s, b = np.unravel_index(int(np.argmin(short)), short.shape)
            if short[k, s, b] < 0:
                g = float(gap[k, s, b])
                refuse("the arm's %s %.0f mm %s %s, %s" % (names[s], 1000 * abs(g), "into" if g < 0 else "from",
                                                            boxes[3][b], where(i, k, len(qs))),
                       link=names[s], obstacle=boxes[3][b], gap_m=round(g, 4), part=name)
            if gap[k, s, b] < nearest[0]:
                nearest = (float(gap[k, s, b]), names[s], boxes[3][b], name)
        if nearest[1]:
            ev.update(link_gap_m=round(nearest[0], 4), link=nearest[1], obstacle=nearest[2], part=nearest[3])
        # where the motion ends the next move is planned from (the swing): the stand as the planner pads it there,
        # so what this allows the planner can leave from (Snorlax 2026-12-06: passed "2 mm from fork_stand" on our
        # box, then "start collides with fork_stand (5 mm)" on the planner's 20 mm)
        name, path = parts[-1]
        boxes = arm.world_boxes(("bowl",), carrying=name != "plunge")
        got = arm.link_gaps([path[-1]], boxes, planner=True)
        if got is not None:
            gap, names, _ = got
            s, b = np.unravel_index(int(np.argmin(gap[0])), gap[0].shape)
            if boxes[3][b] == "fork_stand" and gap[0][s, b] < 0:
                g = float(gap[0][s, b])
                refuse("the arm's %s ends %.0f mm into fork_stand as the planner pads it (planner.world_padding_m, "
                       "and holder_padding_m): the swing could not start there" % (names[s], 1000 * abs(g)),
                       link=names[s], obstacle="fork_stand", gap_m=round(g, 4), part=name, end=True)
            if "fork_stand" in boxes[3]:
                ev["end_planner_gap_m"] = round(float(gap[0][:, list(boxes[3]).index("fork_stand")].min()), 4)
    # where the motion ends, a planned move (the turn to level, the swing, a way back after a Stop) or the wiggle
    # starts: every limited joint the planner's own margin + end_extra_deg from its limit there (Snorlax 2026-12-07:
    # the rise ended J6 2.9-4.4 deg from its limit; the wiggle refused it 4 of 6 times and, after Stop, the planner).
    # Checked last, so what the motion runs into, and which way, is said first.
    q_end, need = dense[-1][1][-1], end_margin_deg()
    m_end = arm.margin(q_end)
    if m_end < need - 1e-6:
        j = min(arm.limits, key=lambda i: arm.limits[i] - abs(q_end[i]))
        refuse("joint %d ends at %.1f deg, %.1f deg from its limit: at least %.1f wanted there (the planner's "
               "joint-limit margin + acquisition.precheck.end_extra_deg), the %s's end" % (
                   j + 1, q_end[j], m_end, need, dense[-1][0]),
               joint=j + 1, joint_deg=float(q_end[j]), margin_deg=float(m_end), part=dense[-1][0], end=True)
    ev["end_margin_deg"] = round(float(m_end), 2)
    record.event("precheck", outcome="clear", before=before, parts=[n for n, _ in parts], **ev)
    log.info("    checked before %s: %s; joints >= %.1f deg from their limits%s", before,
             " + ".join(n for n, _ in parts), m, "; the wrist and gripper %.0f mm from %s" % (
                 1000 * ev["link_gap_m"], ev["obstacle"]) if "link_gap_m" in ev else "")


def start_in_world(e: Exception) -> bool:
    """A plan refused because the arm starts inside a box of the planner's padded world (fork_stand or table), by the
    boxes the refusal names (arm.start_collision, the update_scene prefix stripped); a refusal naming no box matches the
    fork stand alone, as before."""
    from rammp_feeding.arm import start_collision
    msg = str(e)
    if "INVALID_START_STATE_WORLD_COLLISION" not in msg:
        return False
    hits = start_collision(msg)
    if hits:
        return any(k.split("/")[-1] in ("fork_stand", "drink_cup", "table") for k, _ in hits)
    return "fork_stand" in msg or "drink_cup" in msg


def rise_clear(arm: Arm, label: str = "up, clear of the holder", refused: Exception | str | None = None,
               already_m: float = 0.0) -> float:
    """After a plan refused for a start inside the planner's padded fork stand or table (start_in_world): straight up
    in acquisition.scoop.extra_lift_step_m steps, each a guarded straight move (our boxes, the arm's links), until the
    wrist and gripper are planner_margin clear of every box as the planner pads it (Arm.planner_gap) -- and, where the
    refusal is given (refused), at least its reported depth + planner_margin: the planner's word over our spheres
    (2026-12-07 campaign, chain c0017: ours 12 mm clear, the planner's "fork_stand (0 mm)", nothing risen, the swing
    refused with the food on the fork) -- at most acquisition.scoop.extra_lift_max_m in all with already_m risen
    before. Returns the metres risen (event rise_clear); MoveError from a step."""
    from rammp_feeding.arm import start_collision
    S = A.scoop
    cap, step = float(S.get("extra_lift_max_m", 0.10) or 0.0), float(S.get("extra_lift_step_m", 0.01) or 0.01)
    cap = max(0.0, cap - already_m)
    need, up = planner_margin(), 0.0
    depth = max([mm for k, mm in start_collision(str(refused))
                 if k.split("/")[-1] in ("fork_stand", "drink_cup", "table")] or [-1.0])
    at_least = min(cap, depth / 1000.0 + need) if depth >= 0 else 0.0
    first = arm.planner_gap(arm.q())
    got = first
    while (up < at_least - 1e-6 or (got is not None and got[0] < need - 1e-6)) and up < cap - 1e-6:
        T, R = arm.tool()
        dz = min(step, cap - up)
        arm.straight(T + np.array([0.0, 0.0, dz]), R, float(A.stepped.rise_mps), label, inside=("bowl",),
                     carrying=True, links=links_on())
        up += dz
        got = arm.planner_gap(arm.q())
    record.event("rise_clear", risen_m=round(up, 4), planner_mm=None if depth < 0 else depth,
                 gap_m=None if first is None else round(first[0], 4),
                 gap_after_m=None if got is None else round(got[0], 4), need_m=need)
    log.info("    %s: %.0f mm up (%s)", label, 1000 * up, "no arm spheres to judge by" if got is None else
             "%.0f mm from %s as the planner pads it" % (1000 * got[0], got[2]))
    return up


# ------------------------------------------------------------------ the hover route
def descend(arm: Arm, u: dict, to_above: float) -> None:
    """Straight down, in one move, until the tip is to_above over the piece's top, or over the bowl's own floor where
    the depth reads lower (nothing there, or the table through a clear bowl)."""
    S = A.stepped
    floor = scene.workspace()["table_z"] + float(cfg.bowl.floor_above_table_m)
    down = float(arm.tip()[2]) - (max(u["top_z"], floor) + to_above)
    if down <= 0:
        return
    T, R = arm.tool()
    arm.straight(T - np.array([0, 0, down]), R, float(S.descend_mps), "descend", inside=("bowl",))


def back_over(arm: Arm) -> bool:
    """Straight across to food_detect_start, the utensil turned to its orientation, when the arm is over the bowl at
    that height or above it with the utensil within motion.max_tilt_deg of vertical; False, nothing moved,
    otherwise."""
    T, R = arm.tool()
    T1, R1 = scene.overlook_goal(arm)
    ws, tip = scene.workspace(), arm.tip()
    over = math.hypot(tip[0] - ws["bowl_xy"][0], tip[1] - ws["bowl_xy"][1]) < ws["bowl_radius"] + float(
        cfg.motion.free_space.bowl_margin_m)
    if not over or T[2] < T1[2] - float(cfg.motion.arrived_m) or arm.tilt(R) > float(cfg.motion.max_tilt_deg):
        return False
    arm.straight(T1, R1, float(A.over_speed_mps), "back to food_detect_start", inside=("bowl",))
    return True


def rise(arm: Arm, label: str = "rise") -> None:
    """Straight up to food_detect_start's height, where it is, the utensil's orientation held: vertical after a hover
    or a plunge, level after the scoop."""
    T, R = arm.tool()
    top = lift_top(arm, arm.q(), label) if label == "lift" else scene.rise_top(arm)
    if top - T[2] > float(cfg.motion.arrived_m):
        arm.straight(np.array([T[0], T[1], top]), R, float(A.stepped.rise_mps), label, inside=("bowl",),
                     carrying=label == "lift", links=label == "lift" and links_on())


def acquire(robot, arm: Arm, target: dict, out: Path | None, stop_after: str = "", start_at: str = "over",
            fingers=None) -> int:
    """over -> measure -> plunge + scoop + lift (the default), or the hover route (stop_after hover30 / hover10).
    utensil.pick.held_check: the fork in the fingers before anything moves toward the food (fork.check_held; fingers:
    the gripper's position reader, None: the robot's gripper_position; the pre-check's arm_links reads the fingers by
    it too)."""
    H = A.stepped
    if start_at not in ("over", "plunge", "scoop"):
        raise ValueError("acquire starts at over, plunge or scoop, not %r" % start_at)
    fingers = fingers or getattr(robot, "gripper_position", None)
    arm.fingers = fingers                                 # (the arm's links read the fingers by the same reader)
    if start_at == "scoop":                               # the tines in the piece, where this bite's plunge left them
        f = out / "food.json" if out is not None else None
        if f is None or not f.exists():
            raise FileNotFoundError("no plunge in this bite (%s) -- the scoop starts where a plunge ends" % f)
        kept = json.loads(f.read_text())
        q = arm.q()
        if max_step(q, kept["joints_deg"]) > float(cfg.motion.near_pose_deg):
            raise MoveError("not where this bite's plunge ended (%.1f deg away) -- not scooping from here"
                            % max_step(q, kept["joints_deg"]))
        T, R = arm.tool(q)
        brk, plan = after_plunge(arm, q, T, R, Food(kept["height"], kept["floor_m"]))
        precheck(arm, after_parts(arm, brk, plan), "the break" if brk is not None else "the scoop")
        run_after(arm, brk, plan)
        return 0
    from rammp_feeding import fork
    fork.check_held(fingers, "before the plunge", then="stopped, nothing moved toward the food")
    if start_at == "over":
        over(arm, target)
        if stop_after == "over":
            return 0
    if stop_after in ("hover30", "hover10"):              # one reading from here, one move down
        descend(arm, measure(robot, arm, out, "to_" + stop_after), float(H.hover_m[stop_after]))
        return 0
    u = measure(robot, arm, out, "over")
    plunge(arm, u, out, scoop_after=stop_after != "plunge")
    if stop_after != "plunge" and fakes.on("food"):     # (the fake piece on the fork: gone from the bowl)
        fakes.taken(target["piece"]["xy"])
    return 0
