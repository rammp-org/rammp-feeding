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
    """The lowest the tines' tips go: this meal's touched floor (force.plunge.persist_floor) + the margin, else the
    table + bowl.floor_above_table_m + utensil.punch_floor_margin_m (plunge_depth's own bound)."""
    from rammp_feeding.acquire import touched_floor
    margin = float(cfg.utensil.punch_floor_margin_m)
    touched = touched_floor() if bool(K("persist_floor", True)) else None
    if touched is None and bool(K("persist_floor", True)):
        touched = _kept_floor()
    if touched is not None:
        return touched + margin
    return float(scene.workspace()["table_z"]) + float(cfg.bowl.floor_above_table_m) + margin


def _kept_floor() -> float | None:
    """The floor a poke met this meal (scene_state.json bowl_floor_touched), whatever force.plunge.use says."""
    try:
        from rammp_feeding.config import read_json, state_dir
        got = read_json(state_dir() / "scene_state.json").get("bowl_floor_touched")
    except FileNotFoundError:
        return None
    return None if not got else float(got["z"])


def speeds(down: float):
    """The poke's tool speed at x m down (of down): ramp_m from ramp_start_frac of fast_mps up to it, fast_mps until
    slow_zone_m above the end, a smoothstep to slow_mps over ease_m before that, slow_mps to the end."""
    fast, slow = float(K("fast_mps", 0.12)), float(K("slow_mps", 0.03))
    zone, ease, ramp = float(K("slow_zone_m", 0.025)), float(K("ease_m", 0.010)), float(K("ramp_m", 0.030))
    slow_at = max(0.0, down - zone)

    def v(x: float) -> float:
        w = min(1.0, max(0.0, (x - (slow_at - ease)) / ease)) if ease > 0 else float(x >= slow_at)
        up = min(1.0, float(K("ramp_start_frac", 0.25)) + x / ramp) if ramp > 0 else 1.0
        return max(1e-3, min(up * fast, fast + (slow - fast) * w * w * (3 - 2 * w)))
    return v, slow_at


def timed(dist: list[float], v) -> list[float]:
    return [(dist[k] - dist[k - 1]) / v(0.5 * (dist[k] + dist[k - 1])) for k in range(1, len(dist))]


def rise_path(arm: Arm, q0, end_tilt: float = 0.0) -> tuple[list, list[float], float]:
    """From q0 (the tines in the bowl): straight up until the tips are acquisition.scoop.turn_after_tip_clears_m over
    the bowl's top (null: acquisition.poke.top_clear_m), the fork turned tilt_deg (acquisition.break.turn_deg's sign rule; default its value,
    else 3) about the tips over the first tilt_up_m and back to its start by tilt_back_frac of the rise -- and, end_tilt
    (deg, about the base's x axis: the scoop's sign rule), turned that far by the rise's end (end_tilted_rise). (path,
    durations at rise_mps with ramp_m in and out, the rise in m)."""
    T0, R0 = arm.tool(q0)
    tip0 = T0 + R0 @ arm.tip_tool
    ws = scene.workspace()
    clear = A.scoop.get("turn_after_tip_clears_m", None)
    top = ws["bowl_top_z"] + float(K("top_clear_m", 0.03) if clear is None else clear)
    rise = max(0.0, top - tip0[2])
    if rise <= float(cfg.motion.arrived_m):
        return [list(q0)], [], 0.0
    tilt = K("tilt_deg", None)
    tilt = float(cfg.get("acquisition.break.turn_deg", 3.0) if tilt is None else tilt)
    up = min(1.0, float(K("tilt_up_m", 0.015)) / rise)
    back = max(up + 1e-3, min(1.0, float(K("tilt_back_frac", 0.6))))

    def ang(s: float) -> float:
        if s <= up:
            x = s / up
        else:
            x = 1.0 - min(1.0, (s - up) / (back - up))
        e = max(0.0, (s - up) / (1.0 - up)) if up < 1.0 else 1.0
        return tilt * x * x * (3 - 2 * x) + end_tilt * e * e * (3 - 2 * e)

    def at(s: float):
        R = rot("x", ang(s)) @ R0
        return tip0 + np.array([0.0, 0.0, rise * s]) - R @ arm.tip_tool, R
    n = max(4, int(math.ceil(rise / float(A.plunge.ik_step_m))))
    path, why = arm.homotopy(q0, at, n)
    if path is None:
        raise MoveError("no continuous rise out of the bowl (%s) -- nothing moved" % why)
    mps, ramp = float(K("rise_mps", 0.10)), float(K("ramp_m", 0.030))
    dist = [rise * k / n for k in range(n + 1)]

    def v(x: float) -> float:
        return max(1e-3, mps * min(1.0, 0.25 + min(x, rise - x) / ramp) if ramp > 0 else mps)
    return path, timed(dist, v), rise


_end: dict = {}                     # the last poke's rise: its end tilt (level() turns to level from there)


def end_tilted_rise(arm: Arm, q0) -> tuple[list, list[float], float, float]:
    """rise_path from q0, ending where the next moves can start: every limited joint at least the planner's
    joint-limit margin + acquisition.precheck.end_extra_deg from its limit (acquire.end_margin_deg: the turn to level
    may be planned from there, and a Stop there leaves a start the planner takes), and, with the food check's wiggle
    on, the wiggle planned there (fork_wiggle.plan: its own joint_margin_deg). Straight down first; else the fork
    turned end_tilt_step_deg more at a time toward the scoop's turn (acquisition.scoop.turn_deg's sign: the wrist off
    its limit, Snorlax 2026-12-07 20:41-20:44, J6 2.9-4.4 deg from its limit at 4 of 6 rise ends, the wiggle refused
    there; 3 deg buys 3-3.5 deg of J6), at most end_tilt_max_deg (event poke_end_tilt). (path, durations, rise m, end
    tilt deg); MoveError (nothing moved) where none will do."""
    from rammp_feeding import fork_wiggle
    from rammp_feeding.acquire import end_margin_deg, scoop_turn_deg
    need = end_margin_deg()
    step, cap = float(K("end_tilt_step_deg", 1.0)), float(K("end_tilt_max_deg", 8.0))
    sign = math.copysign(1.0, scoop_turn_deg())
    wiggle, whys = fork_wiggle.on(), []
    for k in range(int(math.floor(cap / step + 1e-9)) + 1 if step > 0 else 1):
        t = sign * k * step
        try:
            up, durs, rise = rise_path(arm, q0, t)
        except MoveError as e:
            whys.append("%+.0f deg: %s" % (t, e))
            continue
        m = arm.margin(up[-1])
        why = None
        if m < need - 1e-6:
            why = "a joint %.1f deg from its limit at the end (at least %.1f)" % (m, need)
        elif wiggle:
            try:
                fork_wiggle.plan(arm, up[-1])
            except (fork_wiggle.Refused, MoveError) as e:
                why = "the wiggle there: %s" % e
        if why is None:
            if k:
                log.info("    poke: the rise ends with the fork turned %+.0f deg (straight down: %s); joints >= %.1f deg "
                         "from their limits there", t, whys[0].split(": ", 1)[1], m)
            record.event("poke_end_tilt", tilt_deg=t, margin_deg=round(float(m), 2), need_deg=round(need, 2),
                         tried=whys)
            return up, durs, rise, t
        whys.append("%+.0f deg: %s" % (t, why))
    record.event("poke_end_tilt", tilt_deg=None, need_deg=round(need, 2), tried=whys)
    raise MoveError("the rise cannot end clear of the joints' limits with the fork turned up to %.0f deg (%s) -- "
                    "nothing moved" % (cap, "; ".join(whys[:1] + whys[-1:])))


def plan(robot, arm: Arm, target: dict, q_look=None) -> dict:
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
    bound = floor_bound()
    down = tip_z - bound
    if down <= float(cfg.motion.arrived_m):
        raise MoveError("the tips over the piece are already at the floor bound (z %.3f) -- nothing moved" % bound)
    n = int(math.ceil(down / float(A.plunge.ik_step_m)))
    poke, why = arm.homotopy(q_over, lambda s: (goal - np.array([0.0, 0.0, down * s]), Rg), n)
    if poke is None:
        raise MoveError("no continuous poke path (%s) -- nothing moved" % why)
    v, slow_at = speeds(down)
    durations = timed([down * k / n for k in range(n + 1)], v)
    up, up_durations, rise, end_tilt = end_tilted_rise(arm, poke[-1])
    precheck(arm, [("plunge", poke), ("rise", up)], "the poke")
    top_z = float(target["piece"].get("top_z", tip_z - down))
    log.info("    poke: %.0f mm down to the floor bound (z %.3f), %.2f m/s, %.2f m/s from %.0f mm; %.1f s; the rise %.0f mm, "
             "%.1f s", 1000 * down, bound, float(K("fast_mps", 0.12)), float(K("slow_mps", 0.03)), 1000 * slow_at,
             sum(durations), 1000 * rise, sum(up_durations))
    record.event("poke_plan", down_m=down, bound_z=bound, slow_at_m=slow_at, seconds=round(sum(durations), 2),
                 rise_m=rise, rise_s=round(sum(up_durations), 2), top_z=top_z)
    return dict(target=target, q_look=q_look, goal=goal, Rg=Rg, q_over=list(q_over), poke=poke, durations=durations,
                down=down, top_z=top_z, bound=bound, rise=up, rise_durations=up_durations, end_tilt=end_tilt,
                t=time.time())


# ------------------------------------------------------------------ is the plan still good at the press?
def thumb(rgb: np.ndarray, size: int = 64) -> np.ndarray:
    """A grey size x size thumbnail (block means), for changed()."""
    g = np.asarray(rgb, float).mean(axis=2)
    H, W = g.shape
    h, w = H // size, W // size
    return g[:h * size, :w * size].reshape(size, h, size, w).mean(axis=(1, 3))


def changed(a: np.ndarray, b: np.ndarray, cells: int = 8) -> float:
    """How much two thumbnails differ where they differ most: each's own mean taken out (the light), the absolute
    difference averaged over each of cells x cells blocks, the largest (grey levels 0..255) -- a 20 mm piece moved at
    0.35 m reads ~10, the camera's noise ~1."""
    d = np.abs((a - a.mean()) - (b - b.mean()))
    n = d.shape[0] // cells
    return float(d[:n * cells, :n * cells].reshape(cells, n, cells, n).mean(axis=(1, 3)).max())


def stale(arm: Arm, p: dict, now_thumb: np.ndarray | None) -> str | None:
    """Why the plan no longer holds (None: it does): the arm moved off where it was planned, the frame over the bowl
    changed by more than stale_grey (a piece or the bowl moved, a hand in it), or it is older than max_age_s."""
    d = max_step(arm.q(), p["q_look"])
    if d > float(cfg.motion.near_pose_deg):
        return "the arm %.1f deg from where it was planned" % d
    if time.time() - p["t"] > float(K("max_age_s", 120.0)):
        return "planned %.0f s ago" % (time.time() - p["t"])
    if now_thumb is not None and p.get("thumb") is not None:
        c = changed(now_thumb, p["thumb"])
        if c > float(K("stale_grey", 6.0)):
            return "the view over the bowl changed (%.1f grey levels)" % c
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
    in_food = tip0 - (p["top_z"] - float(A.plunge.in_food_from_above_m))
    fg = _guard(robot, "poke", R0)
    tg, zone = TorqueGuard(float(G.default)), [False]

    def contact(q, tau, t):
        inside = zone[0] = tip0 - float(arm.tip(q)[2]) >= in_food
        tg.limit = float(G.plunge_in_food) if inside else float(G.default)
        hit = tg.update(tau)
        if hit:
            return "joint %d torque step %s" % (hit[0] + 1, "in the food" if inside else "above the food")
        fg.along_n = float(K("in_food_n", 8.0)) if inside else float(K("above_food_n", 3.0))
        why = fg(q, tau, t)
        return why and "%s, %s" % (why, "in the food" if inside else "above the food")
    met = False
    try:
        arm.run(path, "poke", durations=p["durations"], torque_stop=False, check=contact)
    except MoveError as e:
        if fg.hit is None or fg.hit["kind"] != "along" or not zone[0]:
            raise
        left = float(arm.tip()[2] - p["bound"])
        met = True
        z = float(arm.tip(fg.hit.get("q_onset") or arm.q())[2])
        log.info("    the poke met the floor %.0f mm above its bound (%s): it ends here", 1000 * left, e)
        record.event("poke_floor", left_m=left, felt=fg.hit, z=z)
        if bool(K("persist_floor", True)):
            from rammp_feeding.config import persist
            persist("scene_state.json", bowl_floor_touched=dict(z=round(z, 5), xy=[round(float(v), 5) for v in
                                                                                  arm.tip()[:2]], t=time.time()))
            log.info("    the bowl's floor kept for this meal: z %.4f (the tines' tip where the force rose)", z)
    finally:
        fg.save()
    up, durs, end_tilt = p["rise"], p["rise_durations"], float(p.get("end_tilt", 0.0))
    _end.clear()
    if met or max_step(arm.q(), up[0]) > float(cfg.motion.near_pose_deg):
        up, durs, _, end_tilt = end_tilted_rise(arm, arm.q())   # (from where it stopped: planned and checked again)
        precheck(arm, [("rise", up)], "the rise")
    _end["tilt"] = end_tilt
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
    """From the rise's top (the fork straight down, or turned toward the scoop's turn by the rise's end tilt): the turn
    to level and the lift, as the scoop's continuation (or its planned turn, acquisition.scoop.plan_level) runs them
    from there, the turn going on from the end tilt to the scoop's own end; pre-checked first."""
    from rammp_feeding.acquire import Food, after_parts, after_plunge, precheck, run_after
    q = arm.q()
    T, R = arm.tool(q)
    pre = float(_end.pop("tilt", 0.0))                  # (the rise ended turned this far: the turn goes on from there)
    _, scoop = after_plunge(arm, q, T, R, Food(0.0, 0.0), with_break=False, pre_deg=pre)
    precheck(arm, after_parts(arm, None, scoop), "the turn to level")
    run_after(arm, None, scoop)


# ------------------------------------------------------------------ planned while the user decides
class Prepared:
    """The next bite's poke found and planned on a thread while the question is on the screen (the arm at
    food_detect_start, still): perceive, plan; again (at most every redetect_s) when the view over the bowl changes.
    The wrist view (if any) shows the pieces, no ring. take(), at the press: the last finished plan if it still holds
    (stale: the arm's joints, the frame's thumbnail -- no SAM3), else (None, why): the caller plans on the critical path.
    The thread never moves the arm; a look in flight at the press finishes on its own and is dropped (never waited for,
    never shown)."""

    def __init__(self, robot, arm: Arm, view=None, out_of=None, start: bool = True):
        self.robot, self.arm, self.view = robot, arm, view
        self.out_of = out_of or (lambda: None)
        self.plan: dict | None = None
        self.why: str | None = None
        self.error: Exception | None = None
        self.rc = 0
        self.plans = 0
        self._lock = threading.Lock()
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="poke_prepare", daemon=True)
        if start:
            self._thread.start()

    def _thumb(self) -> np.ndarray | None:
        try:
            return thumb(self.robot.cameras["camera"].frame(after=0.0, wait_s=0.5)[1])
        except Exception:  # noqa: BLE001
            return None

    def once(self) -> None:
        """One look and plan, kept unless the press came first."""
        from rammp_feeding.perception import NoTarget
        try:
            q = list(self.arm.q())
            if not scene.is_at_food_detect_start(self.arm, q):
                with self._lock:
                    self.plan, self.why = None, "the arm is not at food_detect_start"
                return
            th = self._thumb()
            try:
                target = sensing.now().target(self.robot, self.arm, self.out_of())
            except NoTarget as e:
                with self._lock:
                    if not self._quit.is_set():
                        self.plan, self.rc, self.why = None, e.rc, str(e)
                return
            p = plan(self.robot, self.arm, target, q)
            p["thumb"] = th
            with self._lock:
                if self._quit.is_set():
                    return                                # (pressed meanwhile: dropped, the view left alone)
                self.plan, self.rc, self.why, self.error = p, 0, None, None
                self.plans += 1
                if self.view is not None:
                    self.view.aim(target, ring=False)
        except Exception as e:  # noqa: BLE001     (the press plans again, on the critical path, and says why)
            with self._lock:
                if not self._quit.is_set():
                    self.plan, self.error = None, e
            log.info("  poke: not planned ahead (%s: %s)", type(e).__name__, e)

    def _loop(self) -> None:
        self.once()
        every = float(K("redetect_s", 2.0))
        while not self._quit.wait(every):
            with self._lock:
                p, rc = self.plan, self.rc
            if p is None and rc:
                continue                                  # (no piece: the press says so; nothing to refresh)
            why = stale(self.arm, p, self._thumb()) if p is not None else "none yet"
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
        s = stale(self.arm, p, self._thumb())
        return (None, s) if s else (p, "")

    def stop(self) -> None:
        """Not pressed (Finish, the question re-asked): no more looks."""
        self._quit.set()
