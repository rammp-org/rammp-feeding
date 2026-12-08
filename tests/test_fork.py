"""The fork picked up from its stand, one whole bite, and the fork hung back, offline, through the module's own code
against tests/fake_robot.py (the level test site: its stand beside the bowl): rammp pick-fork, a bite (to
food_detect_start, perceive, acquire, the presentation, retract, home: tests/test_bite.py's), the stand nudged,
rammp put-fork (the stand found again by its strip).

    python3 tests/test_fork.py [--fakes] [--top] [--force] [--motion] [--blue [--move DX,DY,DEG] [--gone] [--cad]
                               [--looks N]] [--held [--lost]] [--rise M] [--precheck [--refused]] [--stand DX,DY] [--put-empty]
                               [--outline]
        --fakes: the stand, the food and the mouth the module's own stand-ins (rammp_feeding/fakes.py), where the fake
        robot has them
        --top: a holder the fork leaves straight up (utensil.pick.holder top): put back where it was picked from, the
        stand not nudged
        --force: every force switch on, /ee_state the observer's noise at rest (and the fork's weight once held): the
        guards stop nothing on the way
        --motion: both motion switches on (tests/test_bite.py's --motion)
        --blue: the block and its holder as the fjork CAD's, blue (fake_robot.Scene.blue), found by the blue finder
        (utensil.pick.finder blue); with --top the put-back looks at the empty holder first (utensil.pick.back_look,
        from a captured fork_back_look: fork_look's joints) -- the holder moved by --move (m, m, deg) before the
        put-back and the fork put where it is now; past back_look's limits, or the holder gone (--gone): refused,
        "REFUSED AS EXPECTED"; --cad: the empty holder not seen after the pick, the put-back's opening placed from the lip
        by the CAD's offset; --looks: the empty holder found from N looks (utensil.pick.back_look.frames)
        --held: the fork's hold checked before the plunge, the swing, the approach and after the bite (utensil.pick.held_check); --lost: the block
        slides off the fingers in the scoop -- the bite stopped before the swing, nothing moved, "REFUSED AS EXPECTED"
        --rise: straight up M (m) clear of the holder before the first planned move (utensil.pick.home_rise_m)
        --put-empty: the block gone from the fingers after the bite, the put-back refused before it moves
        (utensil.pick.held_check.put_down, on by default), "REFUSED AS EXPECTED"
        --precheck: the scoop-precheck preset's switches (acquisition.precheck.arm_links, joint_margin_deg 2): the
        arm's wrist and gripper kept off the stand on the bite's acquisition, checked before its plunge; --refused:
        the gripper or the wrist reaches the stand in the scoop -- the bite refused after OVER, before the plunge,
        nothing moved past OVER, "REFUSED AS EXPECTED"
        --stand: the stand moved (m, m) from the site's place before the pick
        --outline: site-t18's utensil.pick.holder_outline_m (the stand's box as the holder's own outline, its long side
        toward the notch where the blue finder saw it) and grip_notch_side; the pick and the put-back go into it as
        into block_m's

What it checks: the order of the gripper's commands and where the fingers are at each, the moves' refusals and
geometry, the fork's state across the three. What it cannot: the opening's fit, contact (the block is rendered).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from fake_robot import FakeFace, FakeRobot, Scene  # noqa: E402
from rammp_feeding import fakes, fork, record, scene, scene_camera, sensing  # noqa: E402
from rammp_feeding.acquire import acquire  # noqa: E402
from rammp_feeding.arm import Arm, MoveError  # noqa: E402
from rammp_feeding.cli import _target, detect, home, perceive  # noqa: E402
from rammp_feeding.config import cfg, state_dir  # noqa: E402
from rammp_feeding.deliver import deliver  # noqa: E402


FORCED: list = []


def main() -> int:
    if not fork.used():
        print("NO STAND ON THIS TEST SITE (utensil.pick.use false)")
        return 1
    sc = Scene()
    moved = [float(v) for v in arg("--bowl-moved", "0,0").split(",")]    # the container this far from where it is
    sc.bowl_xy = (sc.bowl_xy[0] + moved[0], sc.bowl_xy[1] + moved[1])    # laid (the chair parked elsewhere)
    sc.piece_xy = (sc.piece_xy[0] + moved[0], sc.piece_xy[1] + moved[1])
    robot = FakeRobot(sc, scene.captured("home"))
    forced = "--force" in sys.argv
    if forced:
        from unit_force import ALL, FORK_N, observer_noise, setting
        FORCED.append(setting(ALL))                  # (for the run: kept, or it is undone as it is dropped)
        FORCED[0].__enter__()
        robot.wrench_fn = lambda r: FORK_N * fork.holding() + observer_noise()
    motion = "--motion" in sys.argv
    if motion:
        from unit_motion import MOTION, watch_timing, setting as motion_setting
        FORCED.append(motion_setting(MOTION))
        FORCED[-1].__enter__()
        watch_timing(robot)
    fork.set_held(False)
    fork.save_state(dict(holding=False))
    faked, top, blue = "--fakes" in sys.argv, "--top" in sys.argv, "--blue" in sys.argv
    if top:
        cfg["utensil"]["pick"].update(holder="top", open_side=None)
    held, lost, rise = "--held" in sys.argv, "--lost" in sys.argv, float(arg("--rise", "0"))
    if held:
        cfg["utensil"]["pick"]["held_check"].update(use=True)
    cfg["utensil"]["pick"].update(home_rise_m=rise)
    precheck = "--precheck" in sys.argv
    sc.move_stand(*[float(v) for v in arg("--stand", "0,0").split(",")], 0.0)
    if precheck:
        cfg["acquisition"]["precheck"].update(arm_links=True, joint_margin_deg=2.0)
        # (the fake's lab block stops the fingers at 0.32, across its 58 mm side; Snorlax's at 0.60, where the gripper's
        # spheres are fitted: here they stand in as they are, the check's plumbing tested, not their fit)
        cfg["planner"]["arm_spheres_fingers"] = [0.3, 1.0]
    outline = "--outline" in sys.argv
    if outline:
        t18 = yaml.safe_load((Path(__file__).resolve().parent.parent / "config/kit/presets/site-t18.yaml").read_text())
        for k in ("utensil.pick.holder_outline_m", "utensil.pick.grip_notch_side"):
            cfg["utensil"]["pick"][k.rsplit(".", 1)[1]] = t18["set"][k]
    move = [float(v) for v in arg("--move", "0,0,0").split(",")]
    gone = "--gone" in sys.argv
    if blue:
        sc.blue = True
        cfg["utensil"]["pick"].update(finder="blue", back_look=dict(use=True, pose="fork_back_look", occluded_rows=0,
                                                                     max_move_m=0.03, max_turn_deg=15.0))
        cfg["utensil"]["pick"]["back_look"].update(frames=int(arg("--looks", "1")))
        (state_dir() / "fork_back_look.json").write_text((state_dir() / "fork_look.json").read_text())
        if "--cad" in sys.argv:                      # (the look after the pick sees nothing: the CAD's offset instead)
            looks = []

            def rim(*a, **k):
                looks.append(1)
                if len(looks) == 1:
                    raise MoveError("not seen (the test's)")
                return fork.rim(*a, **k)
            sensing.use(sensing.Sensing(**dict(vars(sensing.configured()), rim=rim)))
    if faked:                                        # the module's stand-ins where the fake robot has the things
        cfg["fakes"].update(holder={"centre_m": list(sc.hole_at), "long_deg": sc.hole_yaw_deg},
                            food={"pieces_m": [list(sc.piece_xy)]}, mouth={"at_m": list(sc.mouth)}, open_after_s=0.0)
        fakes.refill()
    arm = Arm(robot)
    record.setup_logging()
    record.session("test_fork")
    t0 = time.time()
    P = cfg.utensil.pick
    g = fork.Gripper(robot.gripper, robot.gripper_position)
    out = fork.pick_up(robot, arm, g, out=fork.record_dir("pick_fork"))
    in_hole = np.asarray(sc.hole_at) - [0.0, 0.0, float(P.insert_m)]
    assert [p for p, _ in robot.grips] == [float(P.gripper_closed), float(P.gripper_open), float(P.gripper_open)], \
        robot.grips                                  # (in closed, open in the opening, open again firm once out)
    off = float(np.linalg.norm(robot.grips[1][1] - in_hole))
    assert off < 0.004, "the fingers opened %.1f mm from the hole's depth" % (1000 * off)
    assert fork.holding() and arm.held.fork
    if rise:                                         # (straight up past where the lift ended, before planning on)
        ups = [e for e in events() if e.get("kind") == "home_rise"]
        assert ups and abs(ups[-1]["m"] - rise) < 1e-9, "no rise clear of the holder"
        assert any(e.get("kind") == "move" and e["label"] == "rise clear of the holder" and e["outcome"] == "done"
                   for e in events()), "the rise did not run"
    picked = len(robot.moves)
    notch = fork.Hole.from_json(fork.state()["hole"]).notch is not None    # (the meal's stand: the pick's opening)
    arm = Arm(robot)                                 # (the meal's arm: the fork's usual model)
    face = sensing.now().face(arm) if faked else FakeFace(robot)

    if scene_camera.in_use():                        # the scene camera's reading: the fake scene's
        (state_dir() / "scene_state.json").write_text(json.dumps(dict(
            bowl_xy=list(sc.bowl_xy), table_z=sc.table_z, bowl_top_z=sc.table_z + sc.rim_height,
            rim_radius_m=sc.bowl_radius, t=time.time())))
    else:                                            # (the bowl as the pick saw it from fork_look, as start_meal)
        st = scene_camera.locate(robot, None, fresh=out.get("bowl"))
        if any(moved):                               # (the first look aimed where fork_look saw it, not where laid)
            assert st["source"] == "fork_look", st
            assert np.hypot(*np.subtract(st["bowl_xy"], sc.bowl_xy)) < 0.005, (st["bowl_xy"], sc.bowl_xy)
    detect(robot, arm)                               # the bite, as rammp feed runs it (the bite's force aside)
    assert perceive(robot, arm) == 0, "perceive"
    try:
        acquire(robot, arm, _target(), record.stage("acquire"))
    except MoveError as e:
        if not (precheck and "--refused" in sys.argv and "before the plunge starts" in str(e)):
            raise
        moves = [e_ for e_ in events() if e_.get("kind") == "move"]
        assert moves[-1]["label"] == "OVER", "refused, yet the arm moved past OVER: %s" % moves[-1]
        assert [e_ for e_ in events() if e_.get("kind") == "precheck"][-1]["outcome"] == "refused"
        print("REFUSED AS EXPECTED (%s)" % e)
        return 0
    assert "--refused" not in sys.argv, "the bite was not refused before the plunge"
    if lost:                                         # (the block slid off the open fingers in the scoop)
        robot.drop_fork()
        n = len(robot.goals)
        try:
            deliver(robot, arm, face, record.stage("deliver"), stop_after="present")
        except fork.ForkLost as e:
            assert len(robot.goals) == n, "the fork lost, yet the arm moved on"
            assert [e_ for e_ in events() if e_.get("kind") == "fork_held"][-1]["ok"] is False
            print("REFUSED AS EXPECTED (%s)" % e)
            return 0
        raise AssertionError("the fork lost in the scoop, yet the bite went on")
    assert deliver(robot, arm, face, record.stage("deliver"), stop_after="present") == 0, "present"
    assert deliver(robot, arm, face, record.stage("deliver"), start_at="retract") == 0, "retract"
    home(robot, arm)
    assert g_at(arm, scene.captured("home")), "the bite did not end home"
    if held:                                         # (checked before the swing and before the approach, held)
        checks = [e for e in events() if e.get("kind") == "fork_held"]
        assert [c["where"] for c in checks] == ["before the plunge", "before the swing", "before the approach"], checks
        assert all(c["ok"] for c in checks), checks
    fed = len(robot.moves) - picked

    if not top:
        sc.move_stand(0.012, 0.009, -6.0)            # (bumped during the meal: the put-back finds it again)
    elif blue:
        sc.move_stand(*move)                         # (the empty holder moved: the look before the put-back finds it)
        sc.blue_seen = not gone
    if faked:
        cfg["fakes"]["holder"] = {"centre_m": list(sc.hole_at), "long_deg": sc.hole_yaw_deg}
    in_hole = np.asarray(sc.hole_at) - [0.0, 0.0, float(P.insert_m)]
    robot.grips.clear()
    if "--put-empty" in sys.argv:                    # (the block went as the arm left the mouth: open, empty fingers)
        robot.drop_fork()
        n = len(robot.goals)
        try:
            fork.put_down(robot, arm, g)
        except fork.ForkLost as e:
            assert len(robot.goals) == n and not robot.grips, "refused, yet something moved"
            print("REFUSED AS EXPECTED (%s)" % e)
            return 0
        raise AssertionError("the put-back went on with nothing in the fingers")
    expect_refusal = blue and top and (gone or math.hypot(*move[:2]) > 0.03 or abs(move[2]) > 15.0)
    try:
        fork.put_down(robot, arm, g)
    except MoveError as e:
        if not expect_refusal:
            raise
        assert fork.holding() and not robot.grips, "refused, yet the fingers moved"
        print("REFUSED AS EXPECTED (%s)" % e)
        return 0
    assert not expect_refusal, "the put-back went through where it should have been refused"
    assert [p for p, _ in robot.grips] == [float(P.gripper_open), float(P.gripper_closed)], robot.grips
    off = float(np.linalg.norm(robot.grips[-1][1] - in_hole))
    assert off < 0.004, "the fingers let go %.1f mm from the hole's depth" % (1000 * off)
    assert not fork.holding() and "hole" not in fork.state()
    assert any(o["name"] == "fork_stand" for o in scene.world()["obstacles"]), "the stand not kept in the world"
    assert g_at(arm, scene.captured("home")), "the put-back did not end home"
    if precheck:
        assert any(e["kind"] == "precheck" and e["outcome"] == "clear" and e.get("obstacle") == "fork_stand"
                   for e in events()), "no precheck against the stand"
    if outline:                                      # (the world's stand the outline's, never the block's)
        box = next(o for o in scene.world()["obstacles"] if o["name"] == "fork_stand")
        assert box["dims"][1] > float(P.block_m[0]) + 0.03 and box["dims"][2] == 0.117, box
        ways = [e for e in events() if e.get("kind") == "grip_way"]
        assert not notch or (ways and ways[0]["notch_side"] == "-y"), ways
    print("THE FORK GOES THROUGH (picked up at %s, %d moves; a bite, %d moves; hung back, %d moves; %.1f s%s%s%s%s%s)"
          % (out["opening_m"], picked, fed, len(robot.moves) - picked - fed, time.time() - t0,
             "; fakes" if faked else "", "; a top holder" if top else "", "; every force switch on" if forced else "",
             "; both motion switches on" if motion else "",
             ("; blue" + (", the holder moved %s" % move if top else "")) if blue else "") +
          ("; the hold checked" if held else "") + ("; a %.2f m rise" % rise if rise else "") +
          ("; %s looks at the holder" % arg("--looks", "1") if "--looks" in sys.argv else "") +
          ("; the wrist checked off the stand before the plunge" if precheck else "") +
          ("; the holder's outline (%s), grip_notch_side -y%s" % (
              "turned by the notch" if notch else "the notch not seen: its envelope",
              (" (%s)" % ("that way round" if ways[0]["preferred"] else "no way in that way: the other")) if notch else
              " (no notch seen: as without it)") if outline else ""))
    return 0


def events() -> list[dict]:
    """This run's events (record.event), as the record keeps them."""
    s = record._dir["session"] if record.on() else None
    f = None if s is None else s / "events.jsonl"
    return [] if f is None or not f.exists() else [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def arg(name: str, default: str) -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def g_at(arm, q) -> bool:
    from rammp_feeding.geometry import max_step
    return max_step(arm.q(), q) < 0.5


if __name__ == "__main__":
    sys.exit(main())
