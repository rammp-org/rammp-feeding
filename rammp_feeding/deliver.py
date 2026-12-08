"""Food delivery, from where acquisition ends: the piece level, at food_detect_start's height over the bowl.

  swing    one cuRobo path carrying the piece to the delivery look: a fixed pose (rammp capture deliver), the utensil
           level toward the user, the camera on the user's face, the food out of its view of the mouth; planned to that
           pose in the arm shape the planner picks (the captured joints may sit inside its joint-limit margin), or with
           delivery.swing_to_joints to the captured joints where they are clear of it
  present  open loop: the mouth measured once, as it opens (the wrist camera, MediaPipe, its lips' depth), from the
           delivery look -- or, with no face or no usable mouth there, from the second look, delivery.second_look_m
           further -- then one straight move (the utensil turned toward the mouth by at most max_turn_deg) to
           delivery.stop_m short of it (position control, or compliant with delivery.approach_impedance set; a
           compliant path that takes a continuous joint across +-180 is refused). The mouth is measured on every
           delivery, wherever the user sits, and the planner's world has the user there from then on (the retract;
           deliver/mouth.json keeps it for a later --start-at bite / retract of this bite). Exit 7: the user did not
           open their mouth (declined); no usable mouth from either look: the presentation refused (8).
  bite     the force at the tool from the joint torques, against a baseline at rest: above bite_n for bite_hold_s,
           then until it settles (the user has let go), at most bite_settle_s
  retract  from in front of the delivery look (at the user, or a look): straight back to it (the approach reversed),
           never stopped on torque (moving away is the safe direction); then, from there or from anywhere else, one
           cuRobo path to food_detect_start that keeps the tip no further out from the base than where it starts or
           ends, the piece taken as still on the utensil
  Exit 4: no bite in bite_timeout_s (retracted with the piece).
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from rammp_feeding.ui_text import tag
from rammp_feeding import force, record, scene, sensing
from rammp_feeding.arm import Arm, MoveError, PlanError, dps_for
from rammp_feeding.config import cfg
from rammp_feeding.geometry import axis, rot

log = logging.getLogger("rammp")
DL, G = cfg.delivery, cfg.guards.torque_step_nm


def swing(arm: Arm) -> None:
    """_swing; a plan refused for a start inside the planner's padded fork stand (acquire.start_in_world): straight up
    until clear (acquire.rise_clear: guarded steps, capped) and planned once more (Snorlax 2026-12-07 15:07: the bite
    failed there with the food on the fork)."""
    from rammp_feeding.acquire import rise_clear, start_in_world
    risen = 0.0
    while True:
        try:
            return _swing(arm)
        except PlanError as e:
            if not start_in_world(e):
                raise
            log.info("    swing to the user: the start inside the planner's padded fork stand: up first, then again")
            up = rise_clear(arm, refused=e, already_m=risen)
            if up <= 0.0:                            # (at acquisition.scoop.extra_lift_max_m in all: refused)
                raise
            risen += up


def _swing(arm: Arm) -> None:
    """One planned path to the delivery look's pose, carrying, round the arm's base the short way: the utensil at most
    swing_max_tilt_deg off vertical (or 5 deg past where it starts). To the pose (the planner's IK picks the arm's shape,
    then a straight settle onto it, Arm.settle_pose: the planner stops within its own tolerance of a pose), or with
    delivery.swing_to_joints.use to the captured joints themselves where every limited joint is its margin_deg clear of
    its limit -- the same tool pose, so the same camera view (scene.camera_pose is the tool's): to the pose as before
    when they are not, or the planner refuses them (logged, recorded: swing_goal)."""
    goal, kw = scene.deliver_joints(), dict(tilt_cap=float(DL.swing_max_tilt_deg), carrying=True, short_way=True)
    if cfg.get("delivery.swing_to_joints.use", False):
        margin, need = arm.margin(goal), float(cfg.get("delivery.swing_to_joints.margin_deg"))
        why = None if margin >= need else "the delivery look's joints %.1f deg from a limit (under %.1f)" % (margin, need)
        if why is None:
            try:
                arm.travel(goal, "swing to the user", pose_settle=True, **kw)
                record.event("swing_goal", goal="joints", margin_deg=round(margin, 1))
                return
            except PlanError as e:                       # (refused before anything moved)
                why = "no path to its joints (%s)" % e
        log.info("    swing to the user: to its pose (%s)", why)
        record.event("swing_goal", goal="pose", why=why)
    arm.travel(goal, "swing to the user", pose=True, **kw)


def measure_mouth(robot, arm: Arm, face, t_frame: float, rgb, out: Path | None, look: int) -> np.ndarray | None:
    """The mouth in the base frame from a frame taken here (the arm still), from its lips' depth; None if not usable."""
    from rammp_feeding.scene import cam_to_tool
    D = robot.cameras["camera"].depth_median(5, t_frame - 0.2, wait_s=1.5, min_frames=3)
    m = face.mouth(rgb, D, arm.cam)
    why = ("no face" if m is None else "its range is only from the face's size (no depth on the lips)"
           if m["source"] != "depth" else None)
    record.save_json(out, "face_%d.json" % look, dict(mouth=m, why=why))
    record.save_image(out, "look_%d.jpg" % look, rgb)
    record.save_npy(out, "depth_%d.npy" % look, D)
    if why is not None:
        log.info("    the mouth not usable from look %d (%s)", look, why)
        return None
    T, R = arm.tool()
    mouth = T + R @ cam_to_tool(m["cam_xyz"])
    log.info("    the mouth at (%.3f %.3f %.3f), %.0f mm from the camera", *mouth, 1000 * m["cam_xyz"][2])
    return mouth


class EarlyBite(MoveError):
    """The approach stopped on contact near the mouth (within delivery.early_bite_within_m of it):
    the user leaned in and took the food off the moving fork -- a bite taken, not a refused presentation. Raised once
    backed off along the approach's line."""


def _approach_stop(arm: Arm, guard, mouth, T0, Tg, yaw: float, e: MoveError) -> bool:
    """Every approach stop on the tool's force, logged and recorded (event approach_stop): how far along the approach
    (fraction of it), the tip's distance to the measured mouth, the turn toward the mouth so far (of the approach's
    planned turn), and the force per axis at the trip (a false trip in the turn told from a real contact). Returns
    whether it is a bite taken early (EarlyBite): within delivery.early_bite_within_m of the mouth (0.8.9 also took
    half the way: two stops 195 mm out, nobody touching, were counted as bites -- removed)."""
    T = arm.tool()[0]
    d = np.asarray(Tg) - T0
    frac = float(np.clip((T - T0) @ d / max(1e-12, float(d @ d)), 0.0, 1.0))
    dist = float(np.linalg.norm(np.asarray(mouth) - arm.tip()))
    hit = guard.hit or {}
    f = [float(v) for v in hit.get("force_n", [np.nan] * 3)]
    early = dist <= float(DL.get("early_bite_within_m", 0.15))
    log.info("    the approach stopped %.0f%% of the way, the tip %.0f mm from the mouth, turned %.1f of %.1f deg; force "
             "(%.2f, %.2f, %.2f) N, %.1f N (%s): %s", 100 * frac, 1000 * dist, yaw * frac, yaw, *f,
             float(hit.get("magnitude_n", np.nan)), hit.get("kind"),
             "a bite taken early (the food off the fork)" if early else "too far out to tell: refused")
    LAST["approach_stop"] = dict(fraction=round(frac, 3), mouth_m=round(dist, 4), force_n=f, trip=hit.get("kind"),
                                 back_n=hit.get("along_n"), across_n=hit.get("across_n"),
                                 magnitude_n=hit.get("magnitude_n"), t=hit.get("t_trip"))
    record.event("approach_stop", fraction=round(frac, 3), mouth_m=round(dist, 4), turn_deg=round(yaw * frac, 2),
                 turn_planned_deg=round(yaw, 2), force_n=f, trip=hit.get("kind"), early_bite=early, why=str(e)[:300])
    return early


def approach_guard(arm: Arm) -> force.ForceGuard:
    """The approach's guard, zeroed. With delivery.approach_along_n set: judged along the fork's own axis as it turns
    (axis_of: the tool's z at each reading) -- a contact at the mouth pushes the fork back along it, stopped at
    approach_along_n; the force across it (the observer's bias as the wrist turns: Snorlax 12-05, 0.4 N back and
    2.8-3.3 N across in the 30 deg turn, nobody touching) stopped only at approach_across_n; no limit on the
    magnitude. null: the magnitude against approach_n, as before 0.8.10."""
    D = cfg.delivery
    along = D.get("approach_along_n", None)
    if along is None:
        return force.ForceGuard(arm.robot, "approach", limit_n=float(D.approach_n), settle=True).start()
    across = D.get("approach_across_n", None)
    return force.ForceGuard(arm.robot, "approach", axis=axis(arm.tool()[1]), along_n=float(along),
                            across_n=None if across is None else float(across),
                            axis_of=lambda q: axis(arm.tool(q)[1]), settle=True).start()


def approach(arm: Arm, mouth: np.ndarray) -> None:
    q0 = arm.q()
    T0, R = arm.tool(q0)
    ax = axis(R)
    if abs(ax[2]) > float(DL.level_tol):
        raise MoveError("the utensil is not level -- swing first")
    tip0 = T0 + R @ arm.tip_tool
    dh = np.array([mouth[0] - tip0[0], mouth[1] - tip0[1]])
    yaw = math.degrees(math.atan2(ax[0] * dh[1] - ax[1] * dh[0], ax[0] * dh[0] + ax[1] * dh[1]))
    yaw = float(np.clip(yaw, -float(DL.max_turn_deg), float(DL.max_turn_deg)))
    Rg = rot("z", yaw) @ R
    goal_tip = mouth - float(DL.stop_m) * axis(Rg) + np.array([0, 0, float(DL.aim_dz_m)])
    Tg = goal_tip - Rg @ arm.tip_tool
    L = float(np.linalg.norm(Tg - T0))
    record.event("approach_goal", mouth=mouth, goal_tip=goal_tip, distance_m=L, yaw_deg=yaw)
    log.info("    stop: the tip %.0f mm short of the mouth, turned %.0f deg; %.0f mm to go", 1000 * float(DL.stop_m), yaw, 1000 * L)
    n = max(40, int(math.ceil(L / float(DL.approach_step_m))))
    path, err = arm.homotopy(q0, lambda s: (T0 + (Tg - T0) * s, rot("z", yaw * s) @ R), n)
    if path is None:
        raise MoveError("the approach: %s -- the user out of reach from here" % err)
    arm.check_world(path, "approach", inside=("user",), carrying=True)
    with force.contact_profile(arm.robot, "approach"):
        guard = approach_guard(arm) if force.on("delivery.guard_approach") else None
        try:
            arm.run(path, "approach", dps=dps_for(path, L, float(DL.approach_mps)), torque_limit=float(G.approach),
                    impedance=DL.get("approach_impedance"), check=guard)
        except MoveError as e:
            if guard is None or guard.hit is None:
                raise
            _back_from_contact(arm, T0, Tg, e, early=_approach_stop(arm, guard, mouth, T0, Tg, yaw, e))
        finally:
            if guard is not None:
                guard.save()
    LAST["t_presented"] = time.time()
    log.info("    presented: the tip %.0f mm from the mouth", 1000 * np.linalg.norm(mouth - arm.tip()))


def _back_from_contact(arm: Arm, T0, Tg, e: MoveError, early: bool = False) -> None:
    """The approach stopped on the tool's force (delivery.guard_approach): straight back along its line by
    approach_retreat_m (no further than it came), then MoveError saying so -- the presentation refused; early (near
    the mouth: _approach_stop), EarlyBite -- the bite taken."""
    T, R = arm.tool()
    line = (np.asarray(Tg) - T0) / max(1e-9, float(np.linalg.norm(np.asarray(Tg) - T0)))
    back = min(float(cfg.delivery.approach_retreat_m), max(0.0, float((T - T0) @ line)))
    log.info("    the approach stopped on contact (%s): backing off %.0f mm along its line", e, 1000 * back)
    arm.straight(T - back * line, R, float(DL.approach_mps), "back off the contact", inside=("user",), carrying=True,
                 torque_stop=False)
    raise (EarlyBite if early else MoveError)("%s -- backed off %.0f mm along the approach" % (e, 1000 * back))


LET_GO = "Waiting for the fork to be let go before the arm moves back"   # (the panel, while the back-off's zero waits)


def _settle_end() -> float:
    """When the back-off stops waiting on the user (time.monotonic): delivery.back_off_settle_s from now."""
    return time.monotonic() + float(cfg.delivery.get("back_off_settle_s", 0.0) or 0.0)


def _back_off_zero(arm: Arm, label: str, say=None, t_end: float | None = None) -> force.ForceGuard:
    """The back-off's guard, zeroed: with the fork still in the user's mouth the force does not settle, so the zero is
    tried again and again (force.zero_wait_s each) until t_end (None: delivery.back_off_settle_s from now), say(LET_GO)
    before each try after the first (the panel says so, and the orchestrator hears progress); never refused while it
    waits -- the fork stays at the user's face only as long as they hold it. Past t_end: force.Unsettled, as before."""
    t_end = _settle_end() if t_end is None else t_end
    while True:
        try:
            return force.ForceGuard(arm.robot, label, limit_n=float(cfg.delivery.back_off_n), settle=True).start()
        except force.Unsettled as e:
            if time.monotonic() >= t_end:
                raise
            log.info("    %-28s %s -- waiting on (delivery.back_off_settle_s)", label, e)
            record.event("back_off_waits", why=str(e)[:300])
            if say is not None:
                say(LET_GO)


LET_GO_ASK = "Is the fork free of your mouth? Tap Fork is free and the arm moves back slowly."
FORK_FREE_BUTTON = {"button_id": "fork_free", "label": "Fork is free"}


def _level_n(guard: force.ForceGuard) -> float | None:
    """The force now from the guard's zero (what wait_clear judges), None where the estimate is unusable."""
    from rammp_feeding.ros import RobotError
    try:
        return float(np.linalg.norm(guard.force()[1]))
    except RobotError:
        return None


def back_off(arm: Arm, Te, Re, mps: float, label: str, say=None, ask=None) -> None:
    """Straight back to (Te, Re) from at the user, never stopped on torque (moving away is the safe direction). With
    delivery.guard_back_off: stopped when the tool is held (over back_off_n: the user biting on the fork, or chewing
    the food off it), and on from where it stopped once it is let go. Let go is one of:
      - the force back under half of back_off_n from the zero taken where the back-off started, for 0.3 s (wait_clear);
      - re-zeroed where it stopped (delivery.back_off_rebase_m): the tip at least that far back from where it started
        -- the fork out of the mouth -- so the zero from the mouth no longer stands for "nothing on the fork" (the
        observer's bias moves with the pose and with the arm's own motion: Snorlax 2026-12-08 00:40, stopped 261 mm
        back, 6.6 N from the mouth's zero with the arm still and nobody near) -- at most back_off_rebase_max times. The
        next zero is taken as every one is (steady readings, else waited on) and the same guard runs on from there;
      - asked (ask(text, buttons, timeout_s), the panel: Fork is free / Stop) once the hold has lasted
        delivery.back_off_ask_s: Fork is free goes on from a fresh zero, at no more than delivery.approach_mps.
    Both waits -- the zero (_back_off_zero) and the hold (back_off_wait_s per try) -- go on, say(LET_GO) and a progress
    step each try (Stop works), for up to delivery.back_off_settle_s in all from the start; only past that, MoveError
    -- stopped there. Each try an event (back_off_wait: the force from the zero, how far back)."""
    if not force.on("delivery.guard_back_off"):
        arm.straight(Te, Re, mps, label, inside=("user",), carrying=True, torque_stop=False)
        return
    D = cfg.delivery
    limit, per_try = float(D.back_off_n), float(D.back_off_wait_s)
    rebase_m = D.get("back_off_rebase_m", None)
    rebase_max = int(D.get("back_off_rebase_max", 0) or 0)
    ask_s = D.get("back_off_ask_s", None)
    t_end = _settle_end()
    T_start = np.asarray(arm.tool()[0], float)
    rebases, slow = 0, False
    while True:
        guard = _back_off_zero(arm, label, say, t_end)
        speed = min(float(mps), float(D.approach_mps)) if slow else float(mps)
        try:
            arm.straight(Te, Re, speed, label, inside=("user",), carrying=True, torque_stop=False, check=guard)
            return
        except MoveError:
            if guard.hit is None:
                raise
            back_m = float(np.linalg.norm(np.asarray(arm.tool()[0], float) - T_start))
            log.info("    %-28s held (%.1f N), %.0f mm back: waiting for it to be let go (%.0f s a try, "
                     "delivery.back_off_settle_s in all)", label, guard.hit["magnitude_n"], 1000 * back_m, per_try)
            record.event("back_off_held", force_n=round(float(guard.hit["magnitude_n"]), 2), back_m=round(back_m, 4))
            t_held = time.monotonic()
            while True:
                if rebase_m is not None and back_m >= float(rebase_m) and rebases < rebase_max:
                    rebases += 1
                    level = _level_n(guard)
                    log.info("    %-28s %.0f mm back from where it started (at least %.0f, delivery.back_off_rebase_m): "
                             "the fork is out of the mouth, the force %s from the mouth's zero is the estimate's own "
                             "drift -- zeroed again here, the same guard on (%d of %d)", label, 1000 * back_m,
                             1000 * float(rebase_m), "?" if level is None else "%.1f N" % level, rebases, rebase_max)
                    record.event("back_off_rebase", back_m=round(back_m, 4), level_n=level, n=rebases)
                    break
                asking = ask is not None and ask_s is not None and time.monotonic() - t_held >= float(ask_s)
                if asking:
                    got = ask(LET_GO_ASK, [FORK_FREE_BUTTON], per_try)
                    if got == FORK_FREE_BUTTON["button_id"]:
                        log.info("    %-28s Fork is free (on the panel): on from a fresh zero here, at most %.3f m/s",
                                 label, float(D.approach_mps))
                        record.event("back_off_free_pressed", back_m=round(back_m, 4), level_n=_level_n(guard))
                        slow = True
                        break
                elif say is not None:
                    say(LET_GO)
                window = 1.0 if asking else per_try
                t_try = time.monotonic()
                clear = force.wait_clear(guard, limit / 2, 0.3, window)
                level = _level_n(guard)
                record.event("back_off_wait", level_n=level, back_m=round(back_m, 4), clear=bool(clear),
                             asked=bool(asking), waited_s=round(time.monotonic() - t_held, 1))
                if clear:
                    log.info("    %-28s let go: on from here", label)
                    break
                if time.monotonic() - t_try < 0.5 * window:     # (wait_clear gave up early: the estimate unusable)
                    raise tag(MoveError("%s STOPPED: the %s is held and the force estimate went unusable while "
                                        "waiting -- the arm stays here" % (label, arm.held_name.replace("the ", ""))),
                              "force_guard")
                log.info("    %-28s still %s from the zero where it started (under %.1f is let go)", label,
                         "?" if level is None else "%.1f N" % level, limit / 2)
                if time.monotonic() >= t_end:
                    raise tag(MoveError("%s STOPPED: the %s is held (%.1f N) and was not let go in %.0f s "
                                        "(delivery.back_off_settle_s) -- the arm stays here" % (
                                            label, arm.held_name.replace("the ", ""), guard.hit["magnitude_n"],
                                            float(cfg.delivery.get("back_off_settle_s", 0.0) or 0.0))), "force_guard")
        finally:
            guard.save()


def _last_mouth_file() -> Path:
    from rammp_feeding.config import state_dir
    return state_dir() / "last_mouth.json"


def _save_mouth(mouth: np.ndarray, out: Path | None) -> None:
    payload = dict(mouth=[float(v) for v in mouth], t=time.time())
    record.save_json(out, "mouth.json", payload)
    try:
        _last_mouth_file().write_text(json.dumps(payload, indent=1))
    except OSError:
        pass


def _load_mouth(out: Path | None) -> np.ndarray | None:
    for p in ([out / "mouth.json"] if out is not None else []) + [_last_mouth_file()]:
        if p.exists():
            try:
                return np.array(json.loads(p.read_text())["mouth"], float)
            except (ValueError, KeyError, OSError):
                pass
    return None


def wait_before_approach(robot, seconds: float) -> None:
    """Standardized countdown wait (e.g. 5 s for drinking) before moving toward the mouth; checks cancel at 20 Hz."""
    seconds = float(seconds)
    if seconds <= 0.0:
        return
    log.info("    waiting %.1f s before approaching the mouth", seconds)
    t_end = time.time() + seconds
    while time.time() < t_end:
        robot.check()
        time.sleep(0.05)


def observe_mouth(robot, arm: Arm, face, out: Path | None, wait_open: bool = True,
                  open_timeout_s: float | None = None) -> tuple[int, np.ndarray | None]:
    """Find the face from look 1 (or look 2), optionally wait for an open mouth, and return (rc, mouth_xyz).
    rc == 0 with mouth_xyz on success; rc == 7 if the user did not open their mouth; raises MoveError if no usable mouth."""
    cam = robot.cameras["camera"]
    for look in (1, 2):
        if look == 2:
            T, R = arm.tool()
            sl = DL.get("second_look_m", None)
            shift = np.array([0.0, -0.050 * (scene.user_y_sign() or 1.0), 0.0] if sl is None else sl, float)
            arm.straight(T + shift, R, float(DL.look_mps), "to the second look",
                         carrying=True)
        face.orient(scene.camera_pose(arm)[1])
        if not face.find(cam, float(DL.face_find_s)):
            log.info("    no face in view from look %d", look)
            continue
        if wait_open:
            got = face.wait_open(cam, float(DL.open_mouth_timeout_s if open_timeout_s is None else open_timeout_s), out)
            if got is None:
                return 7, None
        else:
            got = cam.frame()
        mouth = measure_mouth(robot, arm, face, got[0], got[1], out, look)
        if mouth is not None:
            scene.measured_mouth(mouth, axis(arm.tool()[1]))   # the user in the planner's world from here on
            _save_mouth(mouth, out)
            return 0, mouth
    raise MoveError("no usable mouth from either look")


def present(robot, arm: Arm, face, out: Path | None, wait_open: bool = True, open_timeout_s: float | None = None,
            pre_approach_wait_s: float | None = None, fingers=None) -> int:
    """fingers: the gripper's position reader, for utensil.pick.held_check before the approach (fork.check_held)."""
    from rammp_feeding import fork
    rc, mouth = observe_mouth(robot, arm, face, out, wait_open, open_timeout_s)
    if rc != 0 or mouth is None:
        return rc
    wait_s = float(DL.get("pre_approach_wait_s", 0.0) if pre_approach_wait_s is None else pre_approach_wait_s)
    wait_before_approach(robot, wait_s)
    fork.check_held(fingers, "before the approach")
    approach(arm, mouth)
    return 0


GOT_IT, NOT_NOW = 0, 5                              # bite()'s ends by a press at the mouth (pressed())
# What this delivery measured, for the label mode's event (engine: bite_label): times (t_start, t_presented, t_bite,
# t_back_off), the bite's peak and threshold, the approach's stop. Cleared as each delivery starts.
LAST: dict = {}


def label_on() -> bool:
    """delivery.label.use: the labelling mode (data meals): what really happened asked after each delivery, and the
    force on the tool kept through the bite."""
    return bool(cfg.get("delivery.label.use", False))


def pressed(arm: Arm) -> int | None:
    """A press at the mouth while the bite is waited for (arm.bite_press: the engine's panel, "got" / "not_now" /
    None; none outside the engine): GOT_IT (the bite confirmed: counted, as a felt one), NOT_NOW (no bite: back off
    with the food), or None."""
    press = getattr(arm, "bite_press", None)
    got = press() if press is not None else None
    if got == "got":
        log.info("    BITE (confirmed on the panel: Got it)")
        record.event("bite_pressed", button="got")
        return GOT_IT
    if got == "not_now":
        log.info("    not now (on the panel): back off with the food")
        record.event("bite_pressed", button="not_now")
        return NOT_NOW
    return None


def bite(robot, arm: Arm, timeout_s: float, settle_s: float | None = None) -> int:
    """Wait (read-only) for the bite: the tip force above bite_n for bite_hold_s. 4 = no bite. A press at the mouth
    (pressed: Got it 0, Not now 5) ends it as said."""
    from rammp_feeding import contact_stop

    def sample(after):
        while True:
            contact_stop.check(robot, "the bite")      # (the driver's own stop: the wait ends at once, nothing planned)
            s = robot.joint_sample()
            if s[0] > after:
                return s
            time.sleep(0.003)
    t, last = time.time(), 0.0
    watch = getattr(arm, "hold_watch", None)        # (delivery.hold: the compliant hold's limit, every sample)
    if str(cfg.get("delivery.bite_source", "joint_torques")) == "ee_state":    # the driver's estimate, from its zero here
        from rammp_feeding.ros import RobotError
        zero, limit = force.zero(robot, "the bite"), float(cfg.delivery.bite_ee_n)

        def felt(tau):
            try:
                return float(np.linalg.norm(robot.ee_wrench(float(cfg.force.max_age_s), wait_s=0.0)[1][:3] - zero[:3]))
            except RobotError as e:
                raise MoveError("the bite: the force estimate is unusable (%s)" % e)
    else:                                           # the tool force from the joint torques, against a baseline here
        base = []
        while len(base) < int(DL.bite_baseline_samples):
            last, _, tau = sample(last)
            base.append(tau)
        base, q, limit = np.median(base, axis=0), arm.q(), float(DL.bite_n)

        def felt(tau):
            return float(np.linalg.norm(arm.tool_force(tau - base, q)))
    log.info("    waiting up to %.0f s for the bite (> %.1f N for %.2f s)", timeout_s, limit, float(DL.bite_hold_s))
    above, peak, trace = None, 0.0, []
    LAST.update(bite_limit_n=limit, bite_source=str(cfg.get("delivery.bite_source", "joint_torques")))
    ee = [] if label_on() and force.in_use() else None   # (label mode: /ee_state as read, through the bite)

    def keep_ee():
        if ee is not None:
            from rammp_feeding.ros import RobotError
            try:
                ts, w = robot.ee_wrench(float(cfg.force.max_age_s), wait_s=0.0)
                if not ee or ts != ee[-1][0]:
                    ee.append([ts, *[float(v) for v in w]])
            except RobotError:
                pass

    def done(rc, why):
        LAST.update(bite_peak_n=round(float(peak), 3), bite_end=why, t_bite_end=time.time())
        record.save_arrays("bite", trace=np.array(trace))
        if ee:
            record.save_arrays("bite_ee", wrench=np.array(ee, float))   # [t, fx fy fz tx ty tz]
        return rc
    while time.time() - t < timeout_s:
        last, raw, tau = sample(last)
        keep_ee()
        why = watch and watch(np.degrees(raw))
        if why:
            raise MoveError("the bite STOPPED: %s" % why)
        said = pressed(arm)
        if said is not None:
            return done(said, "got_it" if said == GOT_IT else "not_now")
        f = felt(tau)
        peak = max(peak, f)
        trace.append((last - t, f))
        if f <= limit:
            above = None
        elif above is None:
            above = last
        elif last - above >= float(DL.bite_hold_s):
            log.info("    BITE (%.1f N)", peak)
            LAST["t_bite"] = time.time()
            t_bite, n = time.time(), int(DL.bite_baseline_samples)
            while time.time() - t_bite < float(DL.bite_settle_s if settle_s is None else settle_s):   # the user lets go
                last, raw, tau = sample(last)
                why = watch and watch(np.degrees(raw))
                if why:
                    raise MoveError("the bite STOPPED: %s" % why)
                trace.append((last - t, felt(tau)))
                keep_ee()
                if len(trace) > n and max(f for _, f in trace[-n:]) < limit:
                    break
            log.info("    settled after %.1f s", time.time() - t_bite)
            return done(0, "felt")
    log.info("    no bite in %.0f s (peak %.1f N)", timeout_s, peak)
    return done(4, "timeout")


def take_bite(robot, arm: Arm, timeout_s: float, settle_s: float | None = None) -> int:
    """The bite (sensing.bite), with the driver's sensitive contact thresholds round it (delivery.sensitive_contact)
    and, with delivery.hold, the arm compliant while the user takes it: past the hold's limit, the hold ends where the
    arm is and MoveError (the caller retracts)."""
    hold = force.Hold.start(arm) if force.on("delivery.hold.use") else None
    arm.hold_watch = None if hold is None else hold.check
    try:
        with force.contact_profile(robot, "the bite"):
            return sensing.now().bite(robot, arm, timeout_s, settle_s)
    except MoveError:
        if hold is not None:
            hold.end()
        raise
    finally:
        arm.hold_watch = None
        if hold is not None:
            hold.save()


def at_user(arm: Arm, q=None) -> bool:
    """The arm on the user's side of a delivery: the utensil level and pointing the delivery look's way (within 60 deg:
    the approach turns it at most max_turn_deg), and either in front of the look (the approach, at the mouth) or within
    delivery.retract.near_look_m of it (the look, the second look) -- not over the bowl, not home (a home holding the
    fork level points elsewhere or sits ~0.5 m off the look)."""
    q = arm.q() if q is None else q
    from rammp_feeding.geometry import max_step
    try:
        if max_step(q, scene.captured("home")) <= float(cfg.motion.near_pose_deg):
            return False
    except (OSError, KeyError, ValueError):             # (no home captured: judged by the look alone)
        pass
    T, R = arm.tool(q)
    Te, Re = arm.tool(scene.deliver_joints())
    if abs(axis(R)[2]) > float(DL.level_tol) or float(axis(R) @ axis(Re)) < 0.5:
        return False
    ahead = float((T - Te) @ axis(Re))                  # how far in front of the delivery look, along its utensil
    return ahead > float(cfg.motion.arrived_m) or float(np.linalg.norm(T - Te)) <= float(
        DL.retract.get("near_look_m", 0.15))


def retract(robot, arm: Arm, say=None, ask=None) -> None:
    """Away from the user to food_detect_start: from in front of the delivery look straight back to it (back_off;
    say: the panel's words while its zero waits), then one planned path. Once there the user's boxes leave the
    planner's world (scene.measured_mouth(None)): they are for the trip to and from the user, never for the put-back,
    home or the next action (the next delivery measures the mouth again)."""
    LAST.setdefault("t_back_off", time.time())
    R_ = DL.retract
    T0, R0 = arm.tool()
    Te, Re = arm.tool(scene.deliver_joints())
    ahead = float((T0 - Te) @ axis(Re))                  # how far in front of the delivery look, along its utensil
    if abs(axis(R0)[2]) <= float(DL.level_tol) and ahead > float(cfg.motion.arrived_m):   # at the user: back the way
        back_off(arm, Te, Re, float(R_.back_off_mps), "back to the delivery look", say, ask)   # (back the way it came)
    goal = scene.overlook_joints(arm)
    reach = max(math.hypot(*arm.tip()[:2]), math.hypot(*arm.tip(goal)[:2])) + float(R_.reach_margin_m)
    arm.travel(goal, "back to food_detect_start", max_reach_m=reach, carrying=True, short_way=True)
    if scene.user_mouth() is not None:
        log.info("    back over the bowl: the user's boxes out of the planner's world")
    scene.measured_mouth(None)


def deliver(robot, arm: Arm, face, out: Path | None, stop_after: str = "", start_at: str = "swing",
            wait_open: bool = True, open_timeout_s: float | None = None, bite_timeout_s: float | None = None,
            settle_s: float | None = None, step=None, fingers=None, say=None, info: dict | None = None,
            ask=None) -> int:
    """swing -> look -> approach (alias: present) -> bite -> retract.
    4: no bite (retracted); 5: Not now pressed at the mouth (retracted, the food on the fork); 7: declined
    (retracted); 8: the presentation refused (retracted). A bite confirmed by Got it: 0, as a felt one.
    fingers: the gripper's position reader (None: the robot's gripper_position, where it has one), for
    utensil.pick.held_check (fork.check_held) before the swing, before the approach and after the bite -- the fork not
    in the fingers: fork.ForkLost raised, before the swing with nothing moved, before the approach and after the bite
    once retracted. say(text): the panel's words while the back-off from the mouth waits for the fork to be
    let go (back_off); ask(text, buttons, timeout_s): the panel's question once that wait has lasted
    delivery.back_off_ask_s (back_off)."""
    from rammp_feeding import fork
    if fingers is None:
        fingers = getattr(robot, "gripper_position", None)
    LAST.clear()
    LAST["t_start"] = time.time()
    stages = ["swing", "look", "approach", "bite", "retract"]
    norm_start = "look" if start_at == "present" else start_at
    norm_stop = "approach" if stop_after == "present" else stop_after
    run = stages[stages.index(norm_start):]
    step = step or (lambda name: None)
    mouth = None
    if "look" not in run:
        mouth = _load_mouth(out)
        if mouth is not None:
            scene.measured_mouth(mouth, axis(arm.tool()[1]))
    if "swing" in run:
        step("swing")
        fork.check_held(fingers, "before the swing")
        swing(arm)
        if norm_stop == "swing":
            return 0
    if "look" in run and "approach" in run and norm_stop != "look":
        # Classic combined present path (retracting on decline/refusal for safety)
        step("present")
        try:
            rc = present(robot, arm, face, out, wait_open, open_timeout_s, fingers=fingers)
        except fork.ForkLost as e:                     # (not a refused presentation: the action fails, said so)
            log.info("    %s -- retracting", e)
            step("retract")
            retract(robot, arm, say, ask)
            raise
        except EarlyBite as e:                         # (the food taken off the fork on the way in: the bite)
            log.info("    a bite taken early (%s) -- retracting", e)
            record.event("early_bite", why=str(e)[:300])
            if info is not None:
                info["early_bite"] = True
            step("retract")
            retract(robot, arm, say, ask)
            return 0
        except MoveError as e:
            log.info("    the presentation stopped (%s) -- retracting", e)
            record.event("present_refused", why=str(e))
            step("retract")
            retract(robot, arm, say, ask)
            return 8
        if rc == 7:
            log.info("    no open mouth -- not approaching; retracting")
            step("retract")
            retract(robot, arm, say, ask)
            return 7
        if norm_stop == "approach":
            return 0
    else:
        if "look" in run:
            step("look")
            rc, mouth = observe_mouth(robot, arm, face, out, wait_open, open_timeout_s)
            if rc == 7:
                log.info("    no open mouth -- stopping at delivery look")
                return 7
            if norm_stop == "look":
                return 0
        if "approach" in run:
            step("approach")
            if mouth is None:
                mouth = _load_mouth(out)
            if mouth is None:
                raise MoveError("no measured mouth yet -- run `rammp deliver --start-at look --stop-after look` first")
            wait_before_approach(robot, float(DL.get("pre_approach_wait_s", 0.0)))
            fork.check_held(fingers, "before the approach")
            approach(arm, mouth)
            if norm_stop == "approach":
                return 0
    if "bite" in run:
        step("bite")
        try:
            rc = take_bite(robot, arm, float(DL.bite_timeout_s if bite_timeout_s is None else bite_timeout_s), settle_s)
        except MoveError as e:                          # (the hold's limit, the force estimate gone): away from the user
            log.info("    the bite stopped (%s) -- retracting", e)
            step("retract")
            retract(robot, arm, say, ask)
            raise
        if norm_stop == "bite":
            return rc
        step("retract")
        try:                                            # (the block can go as the arm leaves the mouth)
            fork.check_held(fingers, "after the bite", then="retracted, then stopped")
        except fork.ForkLost:
            retract(robot, arm, say, ask)                    # (away from the user first: the safe direction)
            raise
        retract(robot, arm, say, ask)
        return rc
    step("retract")
    retract(robot, arm, say, ask)
    return 0
