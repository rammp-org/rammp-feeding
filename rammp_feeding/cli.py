"""rammp -- the feeding module's one command (ros2 run rammp_feeding rammp <command>; under sheppy: rammp feed).

    rammp check                    the arm, the planner, SAM3 and the cameras answer; where the arm is; what the site
                                   has not yet measured or captured. Never moves.
    rammp state                    where the arm is: joints, tool, utensil tip and tilt. Never moves.
    rammp home [--direct [--dps D]]   to feeding_start (a cuRobo path, from anywhere; --direct: one joint move, no
                                   planner -- only for a workspace someone has checked is clear)
    rammp detect [--plan]          to food_detect_start, the wrist camera centred on the bowl: first on the scene
                                   camera's reading, then on the bowl the wrist camera measures from there (cuRobo
                                   paths; --plan: the first, planned only); the bowl out of the engine's reach from
                                   there (rammp reach): refused at the first look, with which way to move the chair
    rammp reach [X Y]              the engine's chain (food_detect_start, OVER, the plunge, the lift) at the bowl as
                                   last read, or at X Y (m, base frame), and what the user would be told ("Move
                                   closer, about 5 cm"): rammp_feeding/reach.py. Never moves.
    rammp perceive                 at food_detect_start: the target piece (a new bite). Never moves.
    rammp acquire [--stop-after over|hover30|hover10|plunge] [--start-at over|scoop]
    rammp rise                     after a hover: straight back up to the overlook height
    rammp deliver [--stop-after swing|present|bite] [--start-at swing|present|bite|retract] [--no-wait-open]
    rammp retract                  from the user back to food_detect_start
    rammp feed [--bites N]         the loop: bite after bite until the bowl is empty or the user declines
    rammp locate-scene             the bowl and the table from the scene camera (state_dir/scene_state.json); with no
                                   scene camera, the site's own bowl (perception.scene.use). Never moves.
    rammp calibrate-wrist [--plan | --board]   the wrist camera's mount and the utensil's pixels, from a printed
                                   ChArUco board laid under the utensil or standing in front of it (from
                                   feeding_start, a few poses round it and back; --plan: the route, nothing moves;
                                   --board: the sheet to print, runs_dir/charuco_board.pdf)
    rammp calibrate-scene          the scene camera's pose through the same board, where both cameras see it (from
                                   feeding_start, the wrist camera's route over it and back; after calibrate-wrist)
    rammp capture home|overlook|deliver|fork_look|meal_look   the arm's joints now as feeding_start / food_detect_start's arm
                                   shape / the delivery look / over the fork's stand (state_dir); also
                                   utensil.pick.back_look.pose where set (the look at the empty top holder). Never moves.
    rammp pick-fork [--start-at S] [--stop-after S]   from feeding_start: the fork picked up from its stand
                                   (utensil.pick), then home; its steps look, hover, in, hold, lift, out
                                   (rammp_feeding/fork.py). With no scene camera, the bowl is read at fork_look too
                                   (perception.fork_look_bowl) and written as the first look's, as start_meal does:
                                   rammp detect aims there (else, said as the fallback, where it is laid)
    rammp put-fork [--start-at S] [--stop-after S]    the fork back on its stand, then home; its steps back, lower,
                                   release, up
    rammp find-fork                at fork_look: the opening on the fork's block, and whether the way in is reachable;
                                   with no scene camera, the bowl as seen from there (perception.fork_look_bowl:
                                   said, not kept). Never moves.
    rammp move DX DY DZ [--into W] the tool straight by (DX, DY, DZ) m, base frame (rammp_feeding/jog.py: one slow move,
                                   checked against the world; --into bowl,stand,user: what it goes into)
    rammp up D | down D [--into W] straight up / down D m
    rammp turn DEG                 turned DEG about the vertical through the tip (counter-clockwise seen from above)
    rammp point-down               turned about the tip until the tool points straight down
    rammp joint J DEG              joint J (1..7) alone by DEG
    rammp touch-table              straight down from here onto the table by touch (force.touch, force.table): where the
                                   force first rose recorded as `rammp state` records it, for rammp kit calc touch-off;
                                   then back off. The closed fingertips (or the fork) over bare table. A side force
                                   past force.table.across_n stops it: not a touch, no height recorded
    rammp tip DX DY                the utensil's tip seen DX, DY m (base frame) from where the tip model puts it, at the
                                   arm's pose now: tip_px moved to match (state_dir/wrist_mount.json). Never moves.
    rammp gripper open|close       open: the fork held; close: not held (in the opening after a stopped step: that step
                                   by hand; else setting up -- the block hung on the closed fingers by hand, or taken
                                   off)
    rammp setup [step ...]         after the arm moved against the table, the bowl or the user: each step in turn
                                   (site, home, scene, overlook, bowl, deliver); Enter runs it, s skips it
    rammp kit ...                  the robot session kit (docs/session-kit.md): presets, evaluators, calculators.
                                   Never moves.

Exit codes: 0 done (feed: also when the bowl is empty or the user declines); 1 stopped or refused (the arm stationary
where it stopped); 3 the bowl is empty (perceive); 4 no bite (deliver, feed: retracted with the piece); 5 food left
but none pickable (perceive, feed); 7 the user declined (deliver: retracted); 8 the presentation refused (deliver,
feed: retracted).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import numpy as np

from rammp_feeding import jog, record, scene
from rammp_feeding.config import CAPTURES, cfg, state_dir
from rammp_feeding.fork import PICK_STEPS, PUT_STEPS
from rammp_feeding.jog import ARGS as JOG_ARGS

log = logging.getLogger("rammp")
# --stop-after / --start-at per command (empty: the whole command / from its first stage)
STAGES = dict(acquire=(("over", "hover30", "hover10", "plunge"), ("over", "scoop")),
              deliver=(("swing", "look", "approach", "present", "bite"),
                       ("swing", "look", "approach", "present", "bite", "retract")))
STAGES.update({"pick-fork": (PICK_STEPS, PICK_STEPS), "put-fork": (PUT_STEPS, PUT_STEPS)})
TIP_FREE = ("check", "state", "capture", "calibrate-wrist", "gripper")   # (and home --direct): no tip model, no wrist
                                                                          # camera
POSES = CAPTURES + ("fork_look", "meal_look")       # rammp capture: the site's poses, over the fork's stand, and
                                                    # meal_mode's high look over the table (rammp_feeding/meal_look.py)


def poses() -> tuple:
    """POSES for `rammp capture`."""
    return POSES


def _robot():
    from rammp_feeding.ros import Robot
    from rammp_feeding.scene_camera import in_use
    return Robot(roles=("camera", "scene_camera") if in_use() else ("camera",))


def report(arm, what: str) -> None:
    from rammp_feeding.geometry import tilt_deg
    q = arm.q()
    T, R = arm.tool(q)
    log.info("  %-18s joints %s", what, " ".join("%7.2f" % v for v in q))
    tip = ", tip (%.4f %.4f %.4f)" % tuple(arm.tip(q)) if arm.tip_tool is not None else ""
    log.info("  %-18s tool (%.4f %.4f %.4f)%s, utensil %.1f deg off vertical", "", *T, tip, tilt_deg(R))
    record.event("at", name=what, joints=q, tool=T, rot=R,     # (rot, tool_from_flange: rammp kit calc touch-off)
                 tool_from_flange=arm.kin.tool_from_flange_m)


def home_tilt_cap(*ends) -> float | None:
    """motion.home_max_tilt_deg for a planned move that starts or ends at feeding_start (a home holding the utensil
    level: the planner's paths between it and the bowl turn it through tines-up), else None: the usual limit."""
    from rammp_feeding.geometry import max_step
    cap = cfg.motion.get("home_max_tilt_deg", None)
    home = scene.captured("home")
    return None if cap is None or not any(max_step(q, home) <= float(cfg.motion.near_pose_deg) for q in ends) else float(cap)


def detect(robot, arm, plan: bool = False, reuse: bool = False, remeasure: bool = False, aimed: bool = False) -> None:
    """To food_detect_start, the wrist camera centred on the bowl: on the first look's reading (coarse), then on the
    bowl as the wrist camera measures it from there (fine). remeasure (start_meal's Re-scan bowl): that second look
    always runs, never skipped for a trusted fork_look / meal look reading (scene_camera.skip_wrist_look).

    aimed (meal_mode, meal.remeasure): the bowl is measured again from over it before it is touched, whatever
    skip_wrist_look says, and the look is checked (rammp_feeding/aimed_look.py, _aimed_bowl): the camera over the place
    the far look measured, the bowl found within max_off_m of it, and whole in the picture -- re-centred on it and
    measured once more where it was off-centre or cut by the picture's edge, refused where it still is."""
    from rammp_feeding.scene_camera import skip_wrist_look
    aimed = bool(aimed) and not plan and not reuse
    ws = scene.workspace()
    log.info("  the bowl at (%.3f, %.3f), table z %.3f (the first look: %s, %s)", *ws["bowl_xy"], ws["table_z"],
             {"site": "where it is laid", "fork_look": "seen from fork_look", "meal_look": "seen from the meal's look",
              "selection": "the tapped food container, as the tracker placed it"}.get(ws["source"], ws["source"]),
             ws["when"])
    # A reading skip_wrist_look takes as the wrist camera's (fork_look's or the meal's look: its own depth on the bowl)
    # is that before the first move as much as after it -- nothing is measured on the way. Taken after the move (as
    # before), the move over the bowl was judged with the laid bowl's ruler error on that same measured top: Snorlax
    # 2026-12-10 16:29, tip floor 0.300 = top 0.255 + 0.015 + bowl_centre_error_m 0.03 against the path's 0.299,
    # refused five times; the same reading one move later would have had 0.010 (perception.wrist_bowl_error_m).
    trusted = None
    if not plan and not reuse and not remeasure and \
            bool(cfg.get("perception.fork_look_bowl.trust_before_first_move", True)):
        trusted = skip_wrist_look()
    first = lambda goal: arm.travel(goal, "to look at the bowl", go=not plan, tilt_cap=home_tilt_cap(arm.q()))  # noqa
    over_bowl(arm, first)
    if plan:
        return
    if aimed:
        _aimed_bowl(robot, arm, rescan=remeasure)
    elif not reuse and trusted is None and (remeasure or skip_wrist_look() is None):
        _refine_or_shift(robot, arm)
    elif trusted is not None:                           # (nothing measured since the first move: food_detect_start
        return                                          # for the same reading is where the arm is -- no second move)
    over_bowl(arm, lambda goal: arm.travel(goal, "to food_detect_start"))


def _refine_or_shift(robot, arm, **kw) -> dict:
    """scene_camera.refine from where the arm is; the wrist camera seeing no bowl: three small shifts of the same look
    (wider, higher, closer), the bowl measured from the first that sees it. None does: refine's own refusal."""
    from rammp_feeding.scene_camera import refine
    try:
        return refine(robot, arm, **kw)
    except RuntimeError as e:
        if "sees no bowl" not in str(e):
            raise
        import numpy as np
        from rammp_feeding.arm import MoveError
        T, R = arm.tool()
        last_err = e
        for shift, lbl in (([-0.06, 0.0, 0.06], "wider look at the bowl"),
                           ([0.0, 0.0, 0.08], "higher look at the bowl"),
                           ([-0.08, 0.0, 0.0], "closer look at the bowl")):
            try:
                log.info("  no bowl in wrist view: shifting %s for a wider view", shift)
                arm.straight(T + np.array(shift, float), R, float(cfg.acquisition.over_speed_mps), lbl)
            except MoveError:
                continue
            try:
                return refine(robot, arm, **kw)
            except RuntimeError as e2:
                if "sees no bowl" not in str(e2):
                    raise
                last_err = e2
        raise last_err from None


def aimed_settings() -> dict:
    """meal.remeasure: the bowl measured again from over it before each eat leg's first bite, the look checked."""
    d = dict(use=True, max_off_m=0.10, recentre_m=0.03, edge_px=6.0)
    d.update({k: v for k, v in dict(cfg.get("meal.remeasure", None) or {}).items() if v is not None})
    return d


MEASURED = ("meal_look", "fork_look", "selection")       # a first look that measured the bowl's place (not a guess)


def _aimed_bowl(robot, arm, rescan: bool = False) -> dict:
    """The bowl measured from over the place the far look gave it, the arm at the look detect's first move ended in.
    Before a frame: the place projected into the picture from where the arm is -- its middle outside it is a wrong aim
    (RuntimeError, nothing measured). Then scene_camera.refine with max_off_m (another bowl is not taken). Found more
    than recentre_m from the far look's place, or cut by the picture's edge: the camera re-centred over what was
    found and the bowl measured once more; still cut there: RuntimeError -- a part of a bowl is not measured as one.

    max_off_m holds only against a place a look measured (MEASURED). Where the first look found no bowl and the place
    is a guess (where it is laid, beside the holder), and at Re-scan bowl (rescan: the user says the bowl is not where
    it was read), the nearest bowl is taken however far, as before -- re-centred on and measured again all the same."""
    from rammp_feeding import aimed_look, record
    from rammp_feeding.scene_camera import refine
    A = aimed_settings()
    ws = scene.workspace()
    top = float(ws.get("bowl_top_z", ws["table_z"]))
    radius = float(ws["bowl_radius"])
    view = aimed_look.in_view(arm, robot.camera_model("camera").colour, [ws["bowl_xy"][0], ws["bowl_xy"][1], top], radius)
    record.event("aimed_look", what="bowl", placed=[round(float(v), 4) for v in ws["bowl_xy"]], **view)
    log.info("  the look over the bowl: its place (%.3f, %.3f) from %s is %s in the wrist camera's picture (%s px from "
             "its centre, %.0f%% of its rim inside)", *ws["bowl_xy"], ws.get("source", "the first look"),
             "whole" if view["whole"] else "in" if view["centre_in"] else "NOT", view["off_px"], 100 * view["frac"])
    if not view["centre_in"]:
        raise RuntimeError("the wrist camera is not over the bowl's place (%.3f, %.3f): not measured from here" % (
            *ws["bowl_xy"],))
    limit = float(A["max_off_m"] or 0.0)
    held = ws.get("source") in MEASURED and not rescan and limit > 0       # (0: no limit)
    if not held:
        log.info("  the bowl's place is %s: the nearest bowl is taken however far (no max_off_m)",
                 "asked to be read again (Re-scan bowl)" if rescan else
                 "a guess (%s), not a look's measurement" % ws.get("source") if limit > 0 else "not limited (max_off_m 0)")
    kw = dict(max_off_m=limit if held else None, edge_px=float(A["edge_px"]))
    st = _refine_or_shift(robot, arm, **kw)
    moved = float(st.get("refine_moved_mm", 0.0) or 0.0) / 1000.0
    if st.get("refine_clipped") or moved > float(A["recentre_m"]):
        log.info("  the bowl %s: re-centring the wrist camera over it and measuring it again",
                 "is cut by the picture's edge" if st.get("refine_clipped") else
                 "is %.0f mm from where the first look placed it" % (1000 * moved))
        over_bowl(arm, lambda goal: arm.travel(goal, "re-centring over the bowl"))
        st = refine(robot, arm, **kw)
        record.event("aimed_look_again", what="bowl", clipped=bool(st.get("refine_clipped")),
                     moved_mm=st.get("refine_moved_mm"))
        if st.get("refine_clipped"):
            raise RuntimeError("the wrist camera sees only part of the bowl, re-centred over it: not measured")
    return st


def over_bowl(arm, go) -> None:
    """go(food_detect_start's joints) for the bowl as read. The bowl found, a refusal before anything moved -- no IK
    to food_detect_start from the captured overlook, or the planner's (PlanError: GOAL_IN_LIMIT_MARGIN, no path) -- is
    the bowl out of the arm's reach, not a bowl not found: reach.NoWayOver, with which way to move the chair."""
    from rammp_feeding import reach
    from rammp_feeding.arm import MoveError, PlanError
    try:
        goal = scene.overlook_joints(arm)
    except MoveError as e:
        raise reach.no_way_over(arm, e) from e
    try:
        go(goal)
    except PlanError as e:
        raise reach.no_way_over(arm, e) from e


def reach_now(arm, xy=None) -> int:
    """rammp reach: URDF reachability check at the bowl (or xy). Never moves. 0: green/amber; 1: red."""
    from rammp_feeding import align
    rmap = align.get_reach_map(arm)
    if rmap is None:
        log.info("  reachability map unavailable")
        return 0
    pt = tuple(scene.workspace()["bowl_xy"]) if xy is None else (float(xy[0]), float(xy[1]))
    st, margin = rmap.check_point(pt)
    msg, _, _ = rmap.direction_for(pt)
    if st in ("green", "amber"):
        log.info("  in reach (%s, margin %.1f deg) at (%.3f, %.3f)", st, margin, *pt)
        return 0
    log.info("  OUT OF REACH at (%.3f, %.3f) -- %s", *pt, msg)
    return 1


def home(robot, arm, direct: bool = False, dps: float | None = None) -> None:
    """To feeding_start: a planned path, ending settled onto its joints (the utensil tilted on the way as far as
    motion.home_max_tilt_deg allows); --direct: one joint move, no planner -- only for a workspace someone has checked
    is clear (the line can pass close to the table)."""
    if direct:
        arm.goto(scene.captured("home"), "direct to feeding_start", dps=dps or float(cfg.motion.direct_dps))
        return
    from rammp_feeding import acquire
    goal = scene.captured("home")
    acquire.travel_clear(arm, goal, "to feeding_start", carrying=False, tilt_cap=home_tilt_cap(goal))


def perceive_target(robot, arm) -> tuple[int, dict | None]:
    """A new bite's target: (0, the target), or (NoTarget's code, None)."""
    from rammp_feeding import sensing
    from rammp_feeding.perception import NoTarget
    record.bite()
    try:
        return 0, sensing.now().target(robot, arm, record.stage("perceive"))
    except NoTarget as e:
        log.info("  %s", e)
        return e.rc, None


def perceive(robot, arm) -> int:
    return perceive_target(robot, arm)[0]


def _target() -> dict:
    p = record.latest_bite() / "perceive" / "target.json"
    if not p.exists():
        raise FileNotFoundError("the latest bite (%s) has no target -- rammp perceive" % p.parent.parent)
    return json.loads(p.read_text())


def feed(robot, arm, face, bites: int) -> int:
    from rammp_feeding.acquire import acquire
    from rammp_feeding.deliver import deliver
    from rammp_feeding.scene_camera import locate
    locate(robot, record.session("feed"))
    detect(robot, arm)
    n = 0
    while n < bites:
        t0 = time.time()
        log.info("\n== bite %d  %s", n + 1, time.strftime("%H:%M:%S"))
        rc, target = perceive_target(robot, arm)
        if rc == 3:
            log.info("the bowl is empty")
            break
        if rc != 0:
            log.info("food left but none pickable -- stopping")
            home(robot, arm)
            return rc
        acquire(robot, arm, target, record.stage("acquire"))
        rc = deliver(robot, arm, face, record.stage("deliver"))
        if rc in (4, 7, 8):
            log.info({4: "no bite: the piece may still be on the utensil -- stopping", 7: "the user declined",
                      8: "the presentation was refused -- stopping"}[rc])
            home(robot, arm)
            return 0 if rc == 7 else rc
        n += 1
        log.info("== bite %d done in %.0f s", n, time.time() - t0)
        record.event("bite_done", n=n, seconds=round(time.time() - t0, 1))
    home(robot, arm)
    return 0


def check(robot, arm) -> int:
    """What the module needs from the stack, each as it is served, and from the site (its measurements, poses and the
    scene camera's pose). Never moves."""
    from rammp_feeding import config
    from rammp_feeding.config import unmeasured
    from rammp_feeding.scene import tip_in_tool
    bad = 0

    def row(ok, name, text, warn=False):
        nonlocal bad
        bad += not ok and not warn
        log.info("  %-4s %-14s %s", "OK" if ok else "WARN" if warn else "FAIL", name, text)
    try:
        report(arm, "the arm")
        row(not robot.estopped, "arm", "e-stop ENGAGED" if robot.estopped else "joint states streaming, e-stop clear")
        row(not robot.arbitration or any(robot.token), "arbitration", "enforced, no token (RAMMP_ARM_TOKEN)"
            if robot.arbitration and not any(robot.token) else "enforced, token held" if robot.arbitration else "disabled")
    except Exception as e:  # noqa: BLE001
        row(False, "arm", str(e))
    row(True, "robot model", "%s, rooted at %s" % (cfg.ros.robot_description, arm.kin.base))
    for name, client in (("trajectories", robot._exec), ("planner", robot._plan)):
        row(client.wait_for_server(timeout_sec=2.0), name, "action server up")
    from rammp_feeding.scene import world_via
    world = robot.update_scene_client() if world_via() == "update_scene" else robot._world   # (planner.world_via)
    for name, client in (("planner world", world), ("sam3", robot._detect)):
        row(client.wait_for_service(timeout_sec=2.0), name, "service up")
    row(robot.planner_listens(), "planner reset", "the planner listens on %s (its own world back after ours)"
        % cfg.ros.planner_reset)
    missing = unmeasured()
    try:
        if missing:
            raise RuntimeError("not yet: %s (local.yaml, rammp calibrate-wrist: docs/porting.md)" % ", ".join(missing))
        row(True, "measured", "the utensil tip at %s m in the tool frame"
            % np.round(tip_in_tool(robot.camera_model("camera")), 4).tolist())
    except Exception as e:  # noqa: BLE001
        row(False, "measured", str(e))
    poses = [n for n in CAPTURES if not (state_dir() / (n + ".json")).exists()]
    row(not poses, "poses", "captured: %s" % ", ".join(CAPTURES) if not poses else "not captured: %s (rammp capture)"
        % ", ".join(poses))
    from rammp_feeding import scene_camera
    if not scene_camera.in_use():
        row(True, "scene camera", "not used (perception.scene.use false): each meal's first look is over "
            "workspace.bowl_centre_m (%.3f, %.3f)" % tuple(cfg.workspace.bowl_centre_m or (float("nan"),) * 2))
    else:
        try:
            scene_camera.extrinsic(robot)
            row(True, "scene pose", "from the robot's /tf_static (pose_from: platform)" if scene_camera.from_platform()
                else "measured (state_dir/scene_extrinsic.json)")
        except Exception as e:  # noqa: BLE001
            row(False, "scene pose", "not measured (rammp calibrate-scene)" if not scene_camera.from_platform()
                else "not on /tf_static: %s" % e)
    for u in config.UNREADABLE:                        # loaded as if missing
        row(False, "state file", "unreadable, ignored: %s" % u)
    kit = config.kit_layer()                           # the session kit's layer over local.yaml (docs/session-kit.md)
    row(not kit, "kit layer", "%d value(s) over local.yaml: %s (rammp kit status)" % (len(kit), ", ".join(sorted(kit)))
        if kit else "none (local.yaml as it is)", warn=True)
    dev = config.dev_code()                            # a development overlay: never the demo's
    row(not dev, "code", "DEVELOPMENT CODE %s -- rammp-dev off, then restart the node" % dev if dev
        else "the installed package (no development overlay)")
    for role, cam in robot.cameras.items():
        try:
            cam.frame(wait_s=5.0)                  # (the first frames after discovery can take a few seconds)
            cam.depth_median(3, time.time() - 1.0, wait_s=5.0, min_frames=1)   # (streaming at all)
            m = robot.camera_model(role)
            row(True, role, "colour + depth streaming; camera_info %dx%d, depth -> colour from /tf_static"
                % (m.colour.width, m.colour.height))
        except Exception as e:  # noqa: BLE001
            row(False, role, str(e))
    return 1 if bad else 0


def main(argv=None) -> int:
    raw_args = sys.argv[1:] if argv is None else list(argv)
    if raw_args and raw_args[0] == "certify":
        from rammp_feeding.certify import main as certify_main
        return certify_main(raw_args[1:])
    if raw_args and raw_args[0] == "kit":
        from rammp_feeding.kit import main as kit_main
        return kit_main(raw_args[1:])
    if raw_args and raw_args[0] == "site":
        from rammp_feeding.site import main as site_main
        return site_main(raw_args[1:])
    ap = argparse.ArgumentParser(prog="rammp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "state", "home", "detect", "reach", "perceive", "acquire", "rise",
                                        "deliver", "retract", "feed", "locate-scene", "calibrate-scene",
                                        "calibrate-wrist", "capture", "setup", "pick-fork", "put-fork", "find-fork", "gripper", "tip",
                                        *JOG_ARGS])
    ap.add_argument("name", nargs="*", help="capture: " + " | ".join(POSES) + "; setup: its steps (default: all); "
                    "reach: X Y (m); "
                    "gripper: open | close; tip: DX DY (m); move: DX DY DZ (m); up, down: D (m); turn: DEG; "
                    "joint: J DEG")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--stop-after", default="", help="acquire: over | hover30 | hover10 | plunge; deliver: swing | "
                    "present | bite; pick-fork, put-fork: a step")
    ap.add_argument("--start-at", default="", help="acquire: over | scoop; deliver: swing | present | bite | retract; "
                    "pick-fork, put-fork: a step")
    ap.add_argument("--into", default="", help="move, up, down, turn, point-down, joint: what the move goes into "
                    "(bowl,stand,user)")
    ap.add_argument("--no-wait-open", action="store_true")
    ap.add_argument("--bites", type=int, default=99)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--dps", type=float, default=None)
    ap.add_argument("--board", action="store_true")
    a, _ = ap.parse_known_args(argv)               # (ros2 run / launch append their own --ros-args)
    stops, starts = STAGES.get(a.command, ((), ()))
    if a.stop_after and a.stop_after not in stops or a.start_at and a.start_at not in starts:
        ap.error("rammp %s: --stop-after %s, --start-at %s" % (a.command, " | ".join(stops) or "(none)",
                                                               " | ".join(starts) or "(none)"))
    from rammp_feeding.setup_steps import STEPS
    if a.command == "capture" and (len(a.name) != 1 or a.name[0] not in poses()):
        ap.error("rammp capture " + " | ".join(poses()))
    if a.command == "setup" and not set(a.name) <= set(STEPS):
        ap.error("rammp setup [%s ...]" % " | ".join(STEPS))
    if a.command == "gripper" and (len(a.name) != 1 or a.name[0] not in ("open", "close")):
        ap.error("rammp gripper open | close")
    if a.command == "reach" and len(a.name) not in (0, 2):
        ap.error("rammp reach [X Y] (m, base frame; none: the bowl as last read)")
    if a.command in ("tip", "reach", *JOG_ARGS):
        try:
            nums = [float(v) for v in a.name]
        except ValueError:
            nums = []
        if a.command == "reach" and len(nums) != len(a.name):
            ap.error("rammp reach [X Y] (m, base frame)")
        if a.command == "tip" and len(nums) != 2:
            ap.error("rammp tip DX DY (m, base frame: where the tip is seen, less where the model puts it)")
        if a.command in JOG_ARGS and len(nums) != JOG_ARGS[a.command]:
            ap.error("rammp move DX DY DZ | up D | down D | turn DEG | point-down | joint J DEG (m, deg)")
    into = tuple(w for w in a.into.split(",") if w)
    if not set(into) <= {"bowl", "stand", "user"}:
        ap.error("--into: bowl, stand, user (comma-separated)")
    import signal

    def _stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)           # docker stop / sheppy: as Ctrl-C, the move in flight cancelled
    record.setup_logging()
    if a.command == "calibrate-wrist" and a.board:     # the sheet to print: no robot needed
        from rammp_feeding.config import runs_dir
        from rammp_feeding.wrist_calibration import board_pdf
        board_pdf(runs_dir() / "charuco_board.pdf")
        log.info("  %s: print it at 100%% (actual size), measure a square", runs_dir() / "charuco_board.pdf")
        return 0
    record.session(a.command)
    from rammp_feeding.arm import Arm, MoveError
    robot = _robot()
    rc = 0
    try:
        # (the arm's model; the tip model -- the measurements and the wrist camera's camera_info -- wherever a command
        # uses it: not where the arm is, the direct move home, a capture, or the measurement of the camera's mount)
        if a.command == "find-fork":                 # (the wrist camera, without the fork's measurements)
            from rammp_feeding.fork import AtStand
            arm = Arm(robot, held=AtStand())
        elif a.command in JOG_ARGS or a.command == "home" and not a.direct:   # (what the gripper holds: the fork,
            arm = Arm(robot, held=jog.held())                                 # or the empty gripper, as pick-fork)
        else:
            arm = Arm(robot, measured=not (a.command in TIP_FREE or a.command == "home" and a.direct))
        from rammp_feeding.scene_camera import publish
        publish(robot)                             # our measured scene camera pose, on /tf_static
        c = a.command
        if c == "check":
            rc = check(robot, arm)
        elif c == "state":
            report(arm, "now")
        elif c == "home":
            home(robot, arm, a.direct, a.dps)
        elif c == "detect":
            detect(robot, arm, a.plan)
        elif c == "reach":
            rc = reach_now(arm, nums or None)
        elif c == "perceive":
            rc = perceive(robot, arm)
        elif c == "acquire":
            from rammp_feeding.acquire import acquire
            rc = acquire(robot, arm, _target(), record.stage("acquire"), a.stop_after, a.start_at or "over")
        elif c == "rise":
            from rammp_feeding.acquire import rise
            rise(arm)
        elif c in ("deliver", "retract", "feed"):
            from rammp_feeding.deliver import deliver
            from rammp_feeding import sensing
            face = sensing.now().face(arm) if c != "retract" else None
            if c == "feed":
                rc = feed(robot, arm, face, a.bites)
            else:
                rc = deliver(robot, arm, face, record.stage("deliver"), a.stop_after,
                             "retract" if c == "retract" else (a.start_at or "swing"), not a.no_wait_open)
        elif c == "locate-scene":
            from rammp_feeding.scene_camera import locate
            locate(robot, record.session("scene"))
        elif c == "calibrate-scene":
            from rammp_feeding.scene_camera import calibrate
            rc = 0 if calibrate(robot, arm) else 1
        elif c == "calibrate-wrist":
            from rammp_feeding.wrist_calibration import calibrate as calibrate_wrist
            rc = 0 if calibrate_wrist(robot, arm, a.plan) or a.plan else 1
        elif c == "capture":
            from rammp_feeding.setup_steps import capture
            capture(arm, a.name[0])
        elif c == "setup":
            from rammp_feeding.setup_steps import run
            rc = run(robot, arm, a.name or STEPS)
        elif c == "tip":
            from rammp_feeding.setup_steps import shift_tip
            shift_tip(arm, nums)
        elif c in JOG_ARGS:
            jog.run(arm, c, nums, into)
        elif c in ("pick-fork", "put-fork", "find-fork", "gripper"):
            from rammp_feeding import fork
            if c != "gripper" and not fork.used():
                raise RuntimeError("no stand to pick the fork from here (utensil.pick.use false)")
            g = fork.Gripper(robot.gripper, robot.gripper_position)
            if c == "pick-fork":
                res = fork.pick_up(robot, arm, g, out=fork.record_dir("pick_fork"), stop_after=a.stop_after,
                                   start_at=a.start_at)
                seen = res.pop("bowl", None)
                log.info("  %s", res)
                if seen is not None:                       # (as start_meal: the first look's bowl, rammp detect's)
                    from rammp_feeding.scene_camera import site_bowl
                    site_bowl(None, seen)
            elif c == "put-fork":
                log.info("  %s", fork.put_down(robot, arm, g, stop_after=a.stop_after, start_at=a.start_at))
            elif c == "gripper":
                fork.by_hand(g, a.name[0] == "open")
            else:
                fork.look(robot, arm, fork.record_dir("find_fork"))
        if c in ("home", "detect", "rise", "retract", "acquire", "deliver", "pick-fork", "put-fork", *JOG_ARGS):
            report(arm, "now")
    except (MoveError, RuntimeError, OSError, ValueError) as e:      # (FileNotFoundError is an OSError)
        log.error("\n  STOPPED: %s", e)
        record.event("stopped", command=a.command, reason=str(e))
        rc = 1
    except KeyboardInterrupt:
        log.error("\n  interrupted -- the move in flight was cancelled")
        rc = 1
    finally:
        if getattr(robot, "world_pushed", False):  # the shared planner's own world back, for its other clients
            try:
                scene.restore_world(robot)
            except Exception as e:  # noqa: BLE001
                log.error("  the planner's own world was not restored (%s): it still holds ours", e)
        robot.close()
    record.event("done", command=a.command, rc=rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
