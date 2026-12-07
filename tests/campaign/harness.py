"""The trajectory campaign's planner-only harness: the feeding engine's own actions (Feeding.execute: start_meal,
finish_feeding) run against the REAL planner -- RAMMP-CuRobo's core (as its ROS node calls it: plan_to_joints,
plan_to_pose with the hold, set_world, the node's failure text) with a robot's own curobo/ folder -- on
tests/fake_robot.py's kinematic arm (it plays each trajectory it is sent), with object poses injected through the
module's own fakes (fakes.holder, fakes.food, fakes.mouth) instead of the cameras. No physics, no perception, no ROS.

One layout per process (the config is the module's global): python3 tests/campaign/harness.py LAYOUT.json OUT.json

LAYOUT.json: {"state": <a copy of a robot's state folder: poses, local.yaml, kit.yaml, wrist_mount.json>,
              "curobo": <the robot's curobo/planner.yaml>, "table_z": m, "bowl": [x, y], "holder": [x, y],
              "holder_long_deg": a, "holder_rim_above_table_m": h, "mouth": [x, y, z], "bites": n,
              "set": "RAMMP_SET keys on top", "flow": "meal" | "finish_after_fail"}
OUT.json: every planner call (start, goal, status, error, seconds), the engine's events, the action's outcome, the
screen's messages, and the classified refusals (tests/campaign/classify.py).

Run inside an image with cuRobo (an x86 sm86 build of RAMMP-CuRobo 2.1.0 / cuRobo 0.7.8) with RAMMP-CuRobo's core on PYTHONPATH.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.setdefault("RAMMP_TEST_SITE", "snorlax")          # fake_robot: Snorlax's arm (30 deg lean, puck), OAK-D

LAYOUT = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(sys.argv[2])
WORK = Path(tempfile.mkdtemp(prefix="campaign_"))
STATE = WORK / "state"
AS_IS = bool(LAYOUT.get("state_as_is"))           # (chain.py: the state as the last step left it, utensil and all)
shutil.copytree(LAYOUT["state"], STATE, ignore=shutil.ignore_patterns(
    *(("dev", "dev_staged", "*.bak*", "kit", "runs") if AS_IS else
      ("dev", "dev_staged", "*.bak*", "kit", "runs", "utensil_state.json", "scene_state.json", "fakes_state.json",
       "drink_session.json", "drink_state.json", "pick_hole_now.json"))))
for extra in LAYOUT.get("drop_state", []):
    (STATE / extra).unlink(missing_ok=True)

T = float(LAYOUT["table_z"])
BOWL = [float(v) for v in LAYOUT["bowl"]]
HOLDER = [float(v) for v in LAYOUT["holder"]]
RIM = T + float(LAYOUT.get("holder_rim_above_table_m", 0.123))
LONG = float(LAYOUT.get("holder_long_deg", 90.0))
MOUTH = [float(v) for v in LAYOUT["mouth"]]
R = float(LAYOUT.get("bowl_radius", 0.055))
PIECES = LAYOUT.get("pieces") or [[BOWL[0] + dx, BOWL[1] + dy] for dx, dy in
                                  ((0.0, -0.004), (0.02, 0.012), (-0.018, 0.015), (0.01, -0.025), (-0.022, -0.012))]
LAYER = {                               # the layout, on top of the robot's kit layer (kit.yaml beats local.yaml)
    "deployment": {"runs_dir": str(WORK / "runs")},
    "record": {"enabled": True},
    "planner": {"world_file": str(STATE / "feeding_world.yaml"), "world_file_in_planner": ""},
    "workspace": {"table_height_m": T, "bowl_centre_m": BOWL},
    "perception": {"scene": {"use": False}, "fork_look_bowl": {"use": False}, "bowl_from_selection": {"use": False}},
    "fakes": {"food": {"pieces_m": PIECES}, "mouth": {"at_m": MOUTH}, "open_after_s": 0.2, "bite_after_s": 0.3,
              "holder": {"centre_m": [HOLDER[0], HOLDER[1], RIM], "long_deg": LONG}},
    "food_check": {"nn": {"use": False}},     # the wiggle's motion kept (it moves the arm before the scoop); its
                                              # verdict faked: food (main(), below)
    "node": {"wrist_view": {"use": False}, "warm_face": False},
    "delivery": {"label": {"use": False}},
}


def _merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        a[k] = _merge(a.get(k) or {}, v) if isinstance(v, dict) and isinstance(a.get(k), (dict, type(None))) else v
    return a


import yaml  # noqa: E402
_kit = STATE / "kit.yaml"
_layer = yaml.safe_load(_kit.read_text()) if _kit.exists() else {}
if LAYOUT.get("bowl_source", "selection") == "selection":     # the tapped container, the tracker's (faked: main())
    LAYER["perception"]["bowl_from_selection"] = {"use": True}
_merge(_layer, LAYER)
_merge(_layer, LAYOUT.get("layer") or {})
_kit.write_text(yaml.safe_dump(_layer))
SET = LAYOUT.get("set", "")
os.environ.update(RAMMP_STATE_DIR=str(STATE), RAMMP_SET=SET)
os.environ.pop("RAMMP_NO_LOCAL", None)

# --- the engine library, its UI and the orchestrator's messages: stand-ins (harness_stubs.py)
sys.path.insert(0, str(HERE))
from harness_stubs import Ctx, Planner, ROBOT, install, install_stop, record_events, screen  # noqa: E402,F401

EVENTS: list = []


def answer(text, ids):
    """Feed, then New until `bites` bites are done, then Done eating; every other question left unanswered."""
    if "feed" in ids:
        return "feed"
    if "new" in ids:
        done = sum(1 for e in EVENTS if e.get("kind") == "bite_choice")
        return "new" if done < int(LAYOUT.get("bites", 3)) else "finish"
    return None


install(answer)

import numpy as np  # noqa: E402

from fake_robot import FakeRobot, Scene  # noqa: E402
from rammp_feeding import engine, record, scene, scene_camera  # noqa: E402
from rammp_feeding.config import cfg  # noqa: E402

EVENTS = record_events(record)

STOP = LAYOUT.get("stop")          # (Stop pressed mid-meal: harness_stubs.install_stop; then the flow's next action)


def main() -> int:
    t_start = time.time()
    planner = Planner(LAYOUT["curobo"], str(ROOT / "tests" / "arm_flatbot.urdf"))
    t_loaded = time.time()
    sc = Scene(table_z=T, bowl_xy=tuple(BOWL), bowl_radius=R, rim_height=float(cfg.bowl.height_m),
               piece_xy=tuple(PIECES[0]), mouth=tuple(MOUTH), hole_at=(HOLDER[0], HOLDER[1], RIM),
               hole_yaw_deg=LONG, blue=True,
               hole_size=(0.024, 0.085 * (1.0 - float(LAYOUT.get("held_at", 0.58)))))   # the fingers held at 0.58 (Snorlax)
    q0 = np.asarray(LAYOUT.get("start_q") or scene.captured(LAYOUT.get("start", "home")), float)
    q0 = q0 + np.random.default_rng(int(LAYOUT.get("seed", 0))).normal(0.0, float(LAYOUT.get("start_jitter_deg", 0.0)), 7)
    if LAYOUT.get("start_offset_deg"):                 # every joint off by exactly this, each its own sign (seeded)
        sign = np.random.default_rng(int(LAYOUT.get("seed", 0)) + 7).choice([-1.0, 1.0], 7)
        q0 = q0 + float(LAYOUT["start_offset_deg"]) * sign
    robot = FakeRobot(sc, q0)
    ROBOT.append(robot)
    for k in ("plan_joints", "plan_pose", "set_world", "set_obstacles", "reset_world"):
        setattr(robot, k, getattr(planner, k))
    robot.state_valid = planner.state_valid
    robot.cameras["scene_camera"] = robot.cameras["camera"]
    robot.close = lambda: None

    # the bowl as the wrist look reads it: the layout's own (perception is not under test)
    def refine(robot_, arm_):
        seen = LAYOUT.get("seen") or {}        # (what the wrist camera read on the robot, where a run is replayed)
        st = dict(bowl_xy=list(BOWL), table_z=seen.get("table_z", T),
                  bowl_top_z=seen.get("bowl_top_z", T + float(cfg.bowl.height_m)),
                  rim_radius_m=seen.get("rim_radius_m", R),
                  t=time.time(), extrinsic="the site (no scene camera)", source=LAYOUT.get("bowl_source", "selection"),
                  refined_by="wrist")
        from rammp_feeding.config import state_dir
        (state_dir() / "scene_state.json").write_text(json.dumps(st))
        return st
    scene_camera.refine = refine

    # the tapped food container as the tracker places it: the layout's bowl (the orchestrator is not under test)
    def from_selection(robot_):
        return dict(bowl_xy=list(BOWL), rim_radius_m=R, table_z=T, bowl_top_z=T + float(cfg.bowl.height_m),
                    t=time.time(), selected={"instance_id": "food_container_fake", "tapped": True})
    scene_camera.from_selection = from_selection
    # the food checks: the motions run, the frames are not judged (perception is not under test): food on the fork
    from rammp_feeding import food_check, fork_wiggle
    fork_wiggle.analyse = lambda *a, **k: dict(px=[5.0] * 12, n_moving=12, rigid=np.ones((2, 2), bool), excess=900,
                                               roi=None, conf=None, src=None, pairs=list(range(12)))
    food_check.take_reference = lambda *a, **k: True
    food_check.food_on_fork = lambda *a, **k: None
    food_check.crops.start = lambda *a, **k: None
    import rammp_feeding.cli as cli_mod
    if hasattr(cli_mod, "refine"):
        cli_mod.refine = refine

    class Harnessed(engine.Feeding):
        def _robot(self, roles, check):
            robot.check = check
            return robot

        def _gripper(self):
            from rammp_feeding import fork
            return fork.Gripper(lambda p, s, f: robot.gripper(p, s, f), robot.gripper_position)

    e = Harnessed.__new__(Harnessed)
    e.mock, e.orchestrated, e._assigned_token = False, False, bytes(16)
    e._meal, e._holding, e._fork_id, e._held_seen, e._run_ui = False, False, None, None, None
    ctx = install_stop(robot, STOP, held=lambda: bool(robot.on_fingers))
    record.setup_logging()
    out = dict(layout=LAYOUT, load_s=round(t_loaded - t_start, 1), actions=[])
    flows = LAYOUT.get("flow", "meal").split("+")
    for n_action, action in enumerate(flows):
        action_id = {"meal": "start_meal", "finish": "finish_feeding"}.get(action, action)
        ctx.armed = n_action == 0 and bool(STOP)          # (Stop: in the first action only)
        t0 = time.time()
        n_calls, n_events = len(planner.calls), len(EVENTS)
        try:
            result, err = e.execute(action_id, {}, ctx), None
        except BaseException as ex:  # noqa: BLE001
            result, err = None, dict(type=type(ex).__name__, code=getattr(ex, "error_code", None),
                                     message=str(ex)[:800], trace=traceback.format_exc()[-1500:])
        q_end = robot.joints()
        valid, why = planner.state_valid(q_end)
        out["actions"].append(dict(action=action_id, result=result, error=err, seconds=round(time.time() - t0, 1),
                                   end_joints=[round(v, 2) for v in q_end], end_valid=bool(valid), end_why=why,
                                   held=bool(robot.on_fingers), planner_calls=planner.calls[n_calls:],
                                   events=EVENTS[n_events:], stop=ctx.fired if ctx.armed else None))
        ctx.armed = False
    out["screen"] = screen()
    out["wall_s"] = round(time.time() - t_start, 1)
    OUT.write_text(json.dumps(out, default=str))
    logs = sorted((WORK / "runs").glob("*/log.txt"))
    OUT.with_suffix(".runlog.txt").write_text("".join("=== %s\n%s" % (p.parent.name, p.read_text()) for p in logs))
    if LAYOUT.get("state_out"):                              # (chain.py: the next step starts from this state)
        shutil.copytree(STATE, LAYOUT["state_out"], dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("runs"))
    shutil.rmtree(WORK, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
