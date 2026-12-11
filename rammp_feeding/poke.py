"""The poke (acquisition.sequence poke): a bite picked up as a quick stab, planned while the user decides.

  plan     at food_detect_start, before the press (Prepared's thread): the piece found (perceive), OVER, the poke and
           the rise with its tilt planned as joint paths and pre-checked as one motion (acquire.precheck: the fork's
           stand, the joints' margins, our tip floor and boxes) -- nothing moves
  fresh    at the press: the plan still holds where the arm is where it was planned (motion.near_pose_deg) and the
           wrist camera's frame over the bowl has not changed (changed(): a grey thumbnail's mean difference, no SAM3)
  run      OVER (as today), the poke: one straight move down to the floor bound -- the table + bowl.floor_above_table_m
           + utensil.punch_floor_margin_m (or this meal's touched floor, force.plunge.persist_floor) -- at fast_mps to
           slow_zone_m above it, then slow_mps; the force along the fork armed all the way (above_food_n over the
           piece's top as perceive read it, in_food_n under it): met in the food (the floor, a wrong table height) it
           ends there, the floor kept for the meal; above the food, stopped. Then the rise: straight up, the fork
           turned tilt_deg about its tips over the first tilt_up_m and back to straight down by tilt_back_frac of the
           rise, ending with the tips acquisition.scoop.turn_after_tip_clears_m over the bowl's top (where the turn to
           level starts) -- the break's pry, made while it rises
  level    the turn to level and the lift from that top pose, as the scoop's continuation runs it (after the check)

The classic sequence (OVER, the under-tip read, the two-speed plunge, the break, the scoop) stays as it was:
acquisition.sequence classic, the repo's default.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path

import numpy as np

from rammp_feeding import force, record, scene, sensing
from rammp_feeding.arm import Arm, MoveError, TorqueGuard
from rammp_feeding.config import cfg
from rammp_feeding.geometry import axis, max_step, rot

log = logging.getLogger("rammp")
A = cfg.acquisition
G = cfg.guards.torque_step_nm


def on() -> bool:
    return str(cfg.get("acquisition.sequence", "classic") or "classic") == "poke"


def K(key: str, default):
    v = cfg.get("acquisition.poke.%s" % key, default)
    return default if v is None else v


def floor_bound() -> float:
    """The lowest the tines' tips go: the calibrated table + bowl.floor_above_table_m + utensil.punch_floor_margin_m
    (plus this meal's touched floor only when acquisition.poke.persist_floor is explicitly enabled)."""
    from rammp_feeding.acquire import touched_floor
    margin = float(cfg.utensil.punch_floor_margin_m)
    if bool(K("persist_floor", False)):
        touched = _kept_floor()
        if touched is None:
            t_acq = touched_floor()
            nom = float(scene.workspace()["table_z"]) + float(cfg.bowl.floor_above_table_m)
            if t_acq is not None and t_acq <= nom + 0.010:
                touched = t_acq
        if touched is not None:
            return touched + margin
    return float(scene.workspace()["table_z"]) + float(cfg.bowl.floor_above_table_m) + margin


def _kept_floor() -> float | None:
    """The floor a poke met this meal (scene_state.json bowl_floor_touched), ignoring any reading > 10 mm above the
    calibrated bowl floor (a firm food piece, not the bowl bottom)."""
    try:
        from rammp_feeding.config import read_json, state_dir
        got = read_json(state_dir() / "scene_state.json").get("bowl_floor_touched")
    except FileNotFoundError:
        return None
    if not got:
        return None
    z = float(got["z"])
    nom = float(scene.workspace()["table_z"]) + float(cfg.bowl.floor_above_table_m)
    return z if z <= nom + 0.010 else None


def speeds(down: float, slow_at_max: float | None = None):
    """The poke's tool speed at x m down (of down): ramp_m from ramp_start_frac of fast_mps up to it, fast_mps until
    slow_zone_m above the end (or slow_at_max -- the piece's top, so tall/firm pieces are never slammed at fast_mps),
    a smoothstep to slow_mps over ease_m before that, slow_mps to the end."""
    fast, slow = float(K("fast_mps", 0.12)), float(K("slow_mps", 0.08))
    zone, ease, ramp = float(K("slow_zone_m", 0.025)), float(K("ease_m", 0.010)), float(K("ramp_m", 0.030))
    slow_at = max(0.0, down - zone)
    if slow_at_max is not None:
        slow_at = min(slow_at, max(0.0, float(slow_at_max)))

    def v(x: float) -> float:
        w = min(1.0, max(0.0, (x - (slow_at - ease)) / ease)) if ease > 0 else float(x >= slow_at)
        up = min(1.0, float(K("ramp_start_frac", 0.25)) + x / ramp) if ramp > 0 else 1.0
        return max(1e-3, min(up * fast, fast + (slow - fast) * w * w * (3 - 2 * w)))
    return v, slow_at


def timed(dist: list[float], v) -> list[float]:
    return [(dist[k] - dist[k - 1]) / v(0.5 * (dist[k] + dist[k - 1])) for k in range(1, len(dist))]


def rise_path(arm: Arm, q0) -> tuple[list, list[float], float]:
    """From q0 (the tines in the bowl): straight up until the tips are acquisition.scoop.turn_after_tip_clears_m over
    the bowl's top (null: acquisition.poke.top_clear_m), the fork turned tilt_deg about the tips over the first
    tilt_up_m and back to straight down by tilt_back_frac of the rise. (path, durations at rise_mps with ramp_m, rise m)."""
    T0, R0 = arm.tool(q0)
    tip0 = T0 + R0 @ arm.tip_tool
    ws = scene.workspace()
    clear = A.scoop.get("turn_after_tip_clears_m", None)
    top = max(ws["bowl_top_z"] + float(K("top_clear_m", 0.03) if clear is None else clear),
              scene.tip_floor(*ws["bowl_xy"]) + 0.015)
    rise = max(0.0, top - tip0[2])
    if rise <= float(cfg.motion.arrived_m):
        return [list(q0)], [], 0.0
    tilt = K("tilt_deg", None)
    tilt = float(cfg.get("acquisition.break.turn_deg", -10.0) if tilt is None else tilt)
    up = min(1.0, float(K("tilt_up_m", 0.035)) / rise)
    back = max(up + 1e-3, min(1.0, float(K("tilt_back_frac", 0.85))))

    def ang(s: float) -> float:
        x = (s / up) if s <= up else 1.0 - min(1.0, (s - up) / (back - up))
        return tilt * x * x * (3 - 2 * x)

    def at(s: float):
        R = rot("x", ang(s)) @ R0
        return tip0 + np.array([0.0, 0.0, rise * s]) - R @ arm.tip_tool, R
    step_m = min(float(A.plunge.ik_step_m), 0.004) if abs(tilt) > 1.0 else float(A.plunge.ik_step_m)
    n = max(4, int(math.ceil(rise / step_m)))
    path, why = arm.homotopy(q0, at, n)
    if path is None:
        raise MoveError("no continuous rise out of the bowl (%s) -- nothing moved" % why)
    mps, ramp = float(K("rise_mps", 0.10)), float(K("ramp_m", 0.030))
    dist = [rise * k / n for k in range(n + 1)]

    def v(x: float) -> float:
        return max(1e-3, mps * min(1.0, 0.25 + min(x, rise - x) / ramp) if ramp > 0 else mps)
    durations = timed(dist, v)
    cap_dps = float(K("rise_max_joint_dps", 25.0) or 0.0)
    if cap_dps > 0.0:
        for k in range(len(durations)):
            durations[k] = max(durations[k], max_step(path[k], path[k + 1]) / cap_dps)
    return path, durations, rise


def plan(robot, arm: Arm, target: dict, q_look=None, extra_depth_m: float = 0.0) -> dict:
    """The whole poke from food_detect_start (q_look, else here), nothing moved: OVER's line, the poke to the floor
    bound and the rise, pre-checked as one motion (acquire.precheck). MoveError: refused, with why."""
    from rammp_feeding.acquire import precheck
    q_look = list(arm.q() if q_look is None else q_look)
    goal = np.array(target["tool_goal"], float)
    _, R_look = arm.tool(q_look)
    Rg = np.array(target["tool_goal_rot"], float) if target.get("tool_goal_rot") is not None else R_look
    over, why, _ = arm.line(q_look, goal, Rg)
    if over is None:
        raise MoveError("no straight line to OVER (%s) -- nothing moved" % why)
    q_over = over[-1]
    tip_z = float((goal + Rg @ arm.tip_tool)[2])
    floor = floor_bound()
    bite = float(cfg.get("acquisition.plunge.bite_m", 0.0) or 0.0)
    depth = bite + max(0.0, float(extra_depth_m))
    piece_z = float(target["piece"].get("height_z", target["piece"].get("top_z", floor)))
    # Honor acquisition.plunge.bite_m (+ extra_depth_m on No-food retry) cleanly across layers: pierces depth below
    # the piece's median top on upper layers and reaches down to floor_bound on lower layers or deeper retries.
    bound = max(floor, piece_z - depth) if (bite > 0.0 and piece_z > floor) else floor
    down = tip_z - bound
    if down <= float(cfg.motion.arrived_m):
        raise MoveError("the tips over the piece are already at the poke depth (z %.3f) -- nothing moved" % bound)
    n = int(math.ceil(down / float(A.plunge.ik_step_m)))
    poke, why = arm.homotopy(q_over, lambda s: (goal - np.array([0.0, 0.0, down * s]), Rg), n)
    if poke is None:
        raise MoveError("no continuous poke path (%s) -- nothing moved" % why)
    top_z = float(target["piece"].get("top_z", tip_z - down))
    v, slow_at = speeds(down, slow_at_max=max(0.0, tip_z - top_z))
    durations = timed([down * k / n for k in range(n + 1)], v)
    up, up_durations, rise = rise_path(arm, poke[-1])
    precheck(arm, [("plunge", poke), ("rise", up)], "the poke")
    log.info("    poke: %.0f mm down to z %.3f (floor %.3f%s), %.2f m/s, %.2f m/s from %.0f mm; %.1f s; the rise %.0f mm, "
             "%.1f s", 1000 * down, bound, floor,
             ", bite %.0f mm%s" % (1000 * bite, "+%.0f" % (1000 * extra_depth_m) if extra_depth_m > 0 else "")
             if bite > 0.0 else "",
             float(K("fast_mps", 0.12)), float(K("slow_mps", 0.08)), 1000 * slow_at,
             sum(durations), 1000 * rise, sum(up_durations))
    record.event("poke_plan", down_m=down, bound_z=bound, floor_z=floor, slow_at_m=slow_at,
                 seconds=round(sum(durations), 2), rise_m=rise, rise_s=round(sum(up_durations), 2), top_z=top_z)
    return dict(target=target, q_look=q_look, goal=goal, Rg=Rg, q_over=list(q_over), poke=poke, durations=durations,
                down=down, top_z=top_z, bound=bound, floor=floor, rise=up, rise_durations=up_durations, t=time.time())


def plan_best(robot, arm: Arm, target: dict, q_look=None, start_idx: int = 0,
              extra_depth_m: float = 0.0) -> tuple[dict, dict, int]:
    """Plan the first reachable candidate from target['_candidates'] starting at start_idx (wrapping around), with
    zero extra SAM3 calls. Falls back to planning target itself if no _candidates list is attached.
    Returns (plan_dict, chosen_target, chosen_idx)."""
    cands = target.get("_candidates") if isinstance(target, dict) else None
    if not cands:
        return plan(robot, arm, target, q_look, extra_depth_m=extra_depth_m), target, 0
    n = len(cands)
    last_err: Exception | None = None
    for off in range(n):
        idx = (start_idx + off) % n
        cand = cands[idx]
        try:
            p = plan(robot, arm, cand, q_look, extra_depth_m=extra_depth_m)
            if off > 0:
                log.info("    poke: skipped %d unreachable piece(s) -> picked piece %d of %d at (%.3f, %.3f)",
                         off, idx + 1, n, *cand["piece"]["xy"])
            return p, cand, idx
        except MoveError as e:
            last_err = e
            continue
    raise last_err if last_err is not None else MoveError("no reachable food piece in the bowl")


# ------------------------------------------------------------------ is the plan still good at the press?
def stale(arm: Arm, p: dict) -> str | None:
    """Why the plan no longer holds (None: it does): the arm moved off where it was planned, or it is older than
    max_age_s."""
    d = max_step(arm.q(), p["q_look"])
    if d > float(cfg.motion.near_pose_deg):
        return "the arm %.1f deg from where it was planned" % d
    if time.time() - p["t"] > float(K("max_age_s", 120.0)):
        return "planned %.0f s ago" % (time.time() - p["t"])
    return None


# ------------------------------------------------------------------ the motion
def _guard(robot, label: str, R) -> force.ForceGuard:
    """The force along the fork (its axis), armed before the move: the zero refused (stale or unsettled: MoveError,
    nothing moved) as every guarded move's is."""
    return force.ForceGuard(robot, label, axis=axis(R), along_n=float(K("above_food_n", 3.0)),
                            settle=False).start()                  # (table-side: the food in its bowl)


def run(robot, arm: Arm, p: dict, out: Path | None = None) -> dict:
    """OVER, the poke, the rise, as planned (p). {floor_met: bool, stopped_m}. MoveError: stopped (said why)."""
    from rammp_feeding.acquire import over, precheck, links_on
    force.fresh(robot, "poke")                           # (the force estimate fresh before anything moves: else
    over(arm, p["target"])                               # REFUSED, nothing moved -- the poke's stop depends on it)
    if bool(K("under_read", False)):                     # (kept by config: logged and saved, the poke unchanged)
        from rammp_feeding.acquire import measure
        measure(robot, arm, out, "over")
    q = arm.q()
    if max_step(q, p["q_over"]) > float(cfg.motion.near_pose_deg):
        raise MoveError("OVER ended %.1f deg from where the poke was planned -- not poking" % max_step(q, p["q_over"]))
    path = [q] + p["poke"][1:]
    arm.check_world(path, "plunge", inside=("bowl",))
    T0, R0 = arm.tool(q)
    tip0 = float((T0 + R0 @ arm.tip_tool)[2])
    in_food = tip0 - (p["top_z"] + float(A.plunge.in_food_from_above_m))
    fg = _guard(robot, "poke", R0)
    tg, zone = TorqueGuard(float(G.default)), [False]

    def contact(q, tau, t):
        inside = zone[0] = tip0 - float(arm.tip(q)[2]) >= in_food
        tg.limit = float(G.plunge_in_food) if inside else float(G.default)
        hit = tg.update(tau)
        if hit:
            return "joint %d torque step %s" % (hit[0] + 1, "in the food" if inside else "above the food")
        fg.along_n = float(K("in_food_n", 20.0)) if inside else float(K("above_food_n", 3.0))
        why = fg(q, tau, t)
        return why and "%s, %s" % (why, "in the food" if inside else "above the food")
    met = False
    try:
        arm.run(path, "poke", durations=p["durations"], torque_stop=False, check=contact)
    except MoveError as e:
        if fg.hit is None or fg.hit["kind"] != "along" or not zone[0]:
            raise
        left = float(arm.tip()[2] - p.get("floor", p["bound"]))
        met = True
        z = float(arm.tip(fg.hit.get("q_onset") or arm.q())[2])
        log.info("    the poke met resistance %.0f mm above the floor (%s): it ends here", 1000 * left, e)
        record.event("poke_floor", left_m=left, felt=fg.hit, z=z)
        floor_win = float(cfg.force.plunge.get("floor_within_m", 0.010))
        if bool(K("persist_floor", False)) and left <= floor_win:
            from rammp_feeding.config import persist
            persist("scene_state.json", bowl_floor_touched=dict(z=round(z, 5), xy=[round(float(v), 5) for v in
                                                                                  arm.tip()[:2]], t=time.time()))
            log.info("    the bowl's floor kept for this meal: z %.4f (the tines' tip where the force rose)", z)
    finally:
        fg.save()
    up, durs = p["rise"], p["rise_durations"]
    if met or max_step(arm.q(), up[0]) > float(cfg.motion.near_pose_deg):
        up, durs, _ = rise_path(arm, arm.q())   # (from where it stopped: planned and checked again)
        precheck(arm, [("rise", up)], "the rise")
    if len(up) > 1:
        rise_run(arm, [arm.q()] + up[1:], durs, links_on())
    if out is not None:
        record.save_json(out, "poke.json", dict(floor_met=met, joints_deg=arm.q()))
    return dict(floor_met=met)


def rise_run(arm: Arm, path, durations, links: bool) -> None:
    """The rise with the tilt, guarded as the break and the scoop are (guards.torque_step_nm.scoop)."""
    arm.check_world(path, "rise", inside=("bowl",), carrying=True, links=links)
    guard = TorqueGuard(float(G.scoop))

    def step(q, tau, t):
        hit = guard.update(tau)
        return "joint %d torque step" % (hit[0] + 1) if hit else None
    arm.run(path, "rise", durations=durations, torque_stop=False, check=step)


def level(arm: Arm) -> None:
    """From the rise's top (the fork straight down): vertical retract / scoop continuation and lift; pre-checked first."""
    from rammp_feeding.acquire import Food, after_parts, after_plunge, precheck, run_after
    q = arm.q()
    T, R = arm.tool(q)
    _, scoop = after_plunge(arm, q, T, R, Food(0.0, 0.0), with_break=False)
    precheck(arm, after_parts(arm, None, scoop), "the turn to level")
    run_after(arm, None, scoop)


# ------------------------------------------------------------------ planned while the user decides
class Prepared:
    """The next bite's poke found and planned on a thread while the question is on the screen (the arm at
    food_detect_start, still): perceive, plan; again (at most every redetect_s) if the arm moved or the plan aged out.
    take(), at the press: the last finished plan if it still holds (stale: arm joints + max_age_s), else (None, why)."""

    def __init__(self, robot, arm: Arm, view=None, out_of=None, start: bool = True):
        self.robot, self.arm, self.view = robot, arm, view
        self.out_of = out_of or (lambda: None)
        self.plan: dict | None = None
        self.target: dict | None = None
        self.cand_idx = 0
        self.why: str | None = None
        self.error: Exception | None = None
        self.rc = 0
        self.plans = 0
        self._lock = threading.Lock()
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="poke_prepare", daemon=True)
        if start:
            self._thread.start()

    def once(self) -> None:
        """One look and plan (automatically picking the first reachable ranked piece), kept unless the press came first."""
        from rammp_feeding.perception import NoTarget
        try:
            q = list(self.arm.q())
            if not scene.is_at_food_detect_start(self.arm, q):
                with self._lock:
                    self.plan, self.why = None, "the arm is not at food_detect_start"
                return
            try:
                target = sensing.now().target(self.robot, self.arm, self.out_of())
            except NoTarget as e:
                with self._lock:
                    if not self._quit.is_set():
                        self.plan, self.target, self.rc, self.why = None, None, e.rc, str(e)
                return
            p, chosen, idx = plan_best(self.robot, self.arm, target, q, start_idx=0)
            with self._lock:
                if self._quit.is_set():
                    return                                # (pressed meanwhile: dropped, the view left alone)
                self.plan, self.target, self.cand_idx = p, target, idx
                self.rc, self.why, self.error = 0, None, None
                self.plans += 1
                if self.view is not None:
                    self.view.aim(chosen, ring=True)
        except Exception as e:  # noqa: BLE001     (the press plans again, on the critical path, and says why)
            with self._lock:
                if not self._quit.is_set():
                    self.plan, self.error = None, e
            log.info("  poke: not planned ahead (%s: %s)", type(e).__name__, e)

    def next_piece(self, wait_s: float = 3.0) -> tuple[int, int] | None:
        """Cycle to the next reachable ranked piece from the current scan (zero extra SAM3 calls) and update the live
        yellow ring on the wrist view. Returns (1-based index, total candidates), or None if no candidates exist."""
        t_end = time.monotonic() + wait_s
        while time.monotonic() < t_end:
            with self._lock:
                tgt, idx, p = self.target, self.cand_idx, self.plan
            if tgt is not None:
                break
            time.sleep(0.05)
        with self._lock:
            tgt, idx = self.target, self.cand_idx
        if tgt is None:
            return None
        cands = tgt.get("_candidates") or [tgt]
        n = len(cands)
        if n <= 1:
            return (1, n)
        try:
            q = list(self.arm.q())
            p, chosen, new_idx = plan_best(self.robot, self.arm, tgt, q, start_idx=(idx + 1) % n)
        except MoveError:
            return None
        with self._lock:
            if self._quit.is_set():
                return None
            self.plan, self.cand_idx, self.rc, self.why, self.error = p, new_idx, 0, None, None
            self.plans += 1
            if self.view is not None:
                self.view.aim(chosen, ring=True)
        log.info("  poke: user picked different piece %d of %d at (%.3f, %.3f)",
                 new_idx + 1, n, *chosen["piece"]["xy"])
        return (new_idx + 1, n)

    def select_piece(self, k: int, target: dict | None = None) -> tuple[int, int]:
        """The user's piece (a tap on it, the stick; bite_choice.py): candidate k of the current scan (its rank index;
        zero extra SAM3 calls) planned and pre-checked exactly as next_piece plans one, then the target, its ring on
        the wrist view. target: the scan k was read from (another since: refused). -> (1-based index, total).
        MoveError (the plan refused, or no such piece): nothing changed -- the previous target stays."""
        with self._lock:
            tgt = self.target
        if tgt is None or (target is not None and target is not tgt):
            raise MoveError("the pieces were looked at again meanwhile")
        cands = tgt.get("_candidates") or [tgt]
        n = len(cands)
        if not 0 <= int(k) < n:
            raise MoveError("no piece %d of %d" % (int(k) + 1, n))
        cand = cands[int(k)]
        p = plan(self.robot, self.arm, cand, list(self.arm.q()))      # (MoveError: refused, nothing kept)
        with self._lock:
            if self._quit.is_set() or self.target is not tgt:
                raise MoveError("the question was answered, or the pieces looked at again, meanwhile")
            self.plan, self.cand_idx, self.rc, self.why, self.error = p, int(k), 0, None, None
            self.plans += 1
            if self.view is not None:
                self.view.aim(cand, ring=True)
        log.info("  poke: user chose piece %d of %d at (%.3f, %.3f)", int(k) + 1, n, *cand["piece"]["xy"])
        return int(k) + 1, n

    def _loop(self) -> None:
        self.once()
        every = float(K("redetect_s", 2.0))
        while not self._quit.wait(every):
            with self._lock:
                p, rc = self.plan, self.rc
            if p is None and rc:
                continue                                  # (no piece: the press says so; nothing to refresh)
            why = stale(self.arm, p) if p is not None else "none yet"
            if why is not None and not self._quit.is_set():
                log.info("  poke: looked and planned again before the press (%s)", why)
                self.once()

    def take(self) -> tuple[dict | None, str]:
        """At the press: no more looks kept; (the plan, "") where it still holds, else (None, why)."""
        with self._lock:
            self._quit.set()
            p, why, err = self.plan, self.why, self.error
        if p is None:
            return None, why or ("planning failed: %s" % err if err else "not planned yet")
        s = stale(self.arm, p)
        return (None, s) if s else (p, "")

    def stop(self) -> None:
        """Not pressed (Finish, the question re-asked): no more looks."""
        self._quit.set()
