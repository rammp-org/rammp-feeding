"""The trajectory campaign's planner-only harness for drinking: rammp_drinking's own engine actions (Drinking.execute:
pick_up_drink, give_sip, put_down_drink) against the real planner (RAMMP-CuRobo's core, the robot's curobo/ folder) on
tests/fake_robot.py's kinematic arm, the handle's pose injected (handle.find returns the layout's), the mouth the
fake face's, the fingers stopping in the handle. No physics, no perception, no ROS.

    DRINKING_SRC=... python3 tests/campaign/harness_drink.py LAYOUT.json OUT.json

LAYOUT.json: state, curobo, table_z, holder [x, y], holder_long_deg, holder_rim_above_table_m, handle_p [x, y, z],
handle_yaw_deg (the handle's face turned about z from facing the arm, -x), mouth, flow ("pick+sip+down",
"pick+sipfail+down", "pick+sip+sip+down", ...), set/layer as harness.py.
Every carried path is measured against the standing fork's shaft (the cup's own spheres, Mug.spheres, against a
vertical segment over the opening: drinking.stand.fork_radius_m, fork_above_rim_m), grown or not (event carry_ungrown).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEEDING = HERE.parent.parent
DRINKING = Path(os.environ["DRINKING_SRC"])
sys.path[:0] = [str(DRINKING), str(FEEDING), str(FEEDING / "tests"), str(HERE)]
os.environ.setdefault("RAMMP_TEST_SITE", "snorlax")

LAYOUT = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(sys.argv[2])
WORK = Path(tempfile.mkdtemp(prefix="campaign_drink_"))
STATE = WORK / "state"
AS_IS = bool(LAYOUT.get("state_as_is"))           # (chain.py: the state as the last step left it, utensil and all)
shutil.copytree(LAYOUT["state"], STATE, ignore=shutil.ignore_patterns(
    *(("dev", "dev_staged", "*.bak*", "kit", "runs") if AS_IS else
      ("dev", "dev_staged", "*.bak*", "kit", "runs", "utensil_state.json", "scene_state.json", "fakes_state.json",
       "drink_session.json", "drink_state.json", "pick_hole_now.json"))))
T = float(LAYOUT["table_z"])
HOLDER = [float(v) for v in LAYOUT["holder"]]
RIM = T + float(LAYOUT.get("holder_rim_above_table_m", 0.1228))
LONG = math.radians(float(LAYOUT.get("holder_long_deg", 90.0)))
MOUTH = [float(v) for v in LAYOUT["mouth"]]
if not (AS_IS and (STATE / "utensil_state.json").exists()):
  (STATE / "utensil_state.json").write_text(json.dumps(dict(
    holding=False, stand=dict(centre=[HOLDER[0], HOLDER[1], RIM], long_axis=[math.cos(LONG), math.sin(LONG), 0.0],
                              size_m=[0.0311, 0.0578], depth_m=0.046), t=time.time())))
if not (AS_IS and (STATE / "last_mouth.json").exists()):
  (STATE / "last_mouth.json").write_text(json.dumps(dict(mouth=MOUTH, t=time.time())))

import yaml  # noqa: E402

LAYER = {"deployment": {"runs_dir": str(WORK / "runs")}, "record": {"enabled": True},
         "planner": {"world_file": str(STATE / "drink_world.yaml"), "world_file_in_planner": ""},
         "workspace": {"table_height_m": T},
         "drinking": {"grasp": {"centre_check": {"use": False}, "seat": {"use": False}},
                      "delivery": {"wait_open": False, "pre_approach_wait_s": 0.0}, "sip_s": 0.2,
                      "gaze_from_selection": {"use": False}},
         "fakes": {"mouth": {"at_m": MOUTH}, "open_after_s": 0.1}}


def _merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        a[k] = _merge(a.get(k) or {}, v) if isinstance(v, dict) and isinstance(a.get(k), (dict, type(None))) else v
    return a


_kit = STATE / "kit.yaml"
_layer = yaml.safe_load(_kit.read_text()) if _kit.exists() else {}
_merge(_layer, LAYER)
_merge(_layer, LAYOUT.get("layer") or {})
_kit.write_text(yaml.safe_dump(_layer))
os.environ.update(RAMMP_STATE_DIR=str(STATE), RAMMP_SET=LAYOUT.get("set", ""))
os.environ.pop("RAMMP_NO_LOCAL", None)

from harness_stubs import Cancelled, Ctx, install, install_stop, screen  # noqa: E402,F401

ASKED: list = []
PLAN = [s for s in LAYOUT.get("flow", "pick+sip+down").split("+")]


def answer(text, ids):
    """give_sip's panel: the flow's next sip/put-down; anything else unanswered."""
    ASKED.append(text)
    if "put_down" in ids and ("sip" in ids or "retry" in ids or "another" in ids):
        want = PLAN_SIPS.pop(0) if PLAN_SIPS else "put_down"
        return want if want == "put_down" else [i for i in ids if i != "put_down"][0]
    return None


PLAN_SIPS: list = []
install(answer)

import numpy as np  # noqa: E402

from rammp_drinking import config  # noqa: E402,I001  (first: rammp_feeding loads with drinking's defaults)
from fake_robot import FakeFace, FakeRobot, Scene  # noqa: E402
from harness_stubs import Planner, ROBOT, record_events  # noqa: E402
from rammp_drinking import actions, config, engine  # noqa: E402
from rammp_drinking.handle import Handle  # noqa: E402
from rammp_feeding import record  # noqa: E402

EVENTS = record_events(record)


def handle_now() -> Handle:
    p = np.array(LAYOUT["handle_p"], float)
    a = math.radians(float(LAYOUT.get("handle_yaw_deg", 0.0)))
    out = np.array([-math.cos(a), -math.sin(a), 0.0])               # the handle's z: out of its face (toward the arm)
    x = np.array([0.0, 0.0, 1.0])                                    # its x: up
    y = np.cross(out, x)
    return Handle(p, np.column_stack([x, y, out]))


def shaft_gap(arm, mug, qs) -> float:
    """The carried cup's spheres (Mug.spheres, tool frame) along joints qs against the standing fork's shaft: a vertical
    segment over the opening, fork_radius_m round, fork_above_rim_m tall (m; < 0 inside)."""
    S = config.D().get("stand", None) or {}
    r, up = float(S.get("fork_radius_m", 0.012)), float(S.get("fork_above_rim_m", 0.2))
    sp = np.asarray(mug.spheres(arm, True), float)
    if not len(sp):
        return math.inf
    best = math.inf
    for q in qs:
        Tt, Rt = arm.tool(q)
        c = Tt + sp[:, :3] @ Rt.T
        z = np.clip(c[:, 2], RIM, RIM + up)
        d = np.hypot(c[:, 0] - HOLDER[0], c[:, 1] - HOLDER[1])
        dz = np.abs(c[:, 2] - z)
        best = min(best, float((np.hypot(d, dz) - sp[:, 3] - r).min()))
    return best


def main() -> int:
    t_start = time.time()
    planner = Planner(LAYOUT["curobo"], str(FEEDING / "tests" / "arm_flatbot.urdf"))
    sc = Scene(table_z=T, mouth=tuple(MOUTH), hole_at=(HOLDER[0], HOLDER[1], RIM), hole_yaw_deg=math.degrees(LONG))
    q0 = np.asarray(LAYOUT.get("start_q") or config.captured(LAYOUT.get("start", "home")), float)
    q0 = q0 + np.random.default_rng(int(LAYOUT.get("seed", 0))).normal(0.0, float(LAYOUT.get("start_jitter_deg", 0.0)), 7)
    if LAYOUT.get("start_offset_deg"):                 # every joint off by exactly this, each its own sign (seeded)
        sign = np.random.default_rng(int(LAYOUT.get("seed", 0)) + 7).choice([-1.0, 1.0], 7)
        q0 = q0 + float(LAYOUT["start_offset_deg"]) * sign
    robot = FakeRobot(sc, q0)
    ROBOT.append(robot)
    for k in ("plan_joints", "plan_pose", "set_world", "set_obstacles", "reset_world"):
        setattr(robot, k, getattr(planner, k))
    robot.close = lambda: None
    held_at = float(LAYOUT.get("held_at", 0.5))
    fingers = {"at": 0.0}
    try:                                                      # (a chain's step after a pick: the cup still held)
        if LAYOUT.get("state_as_is") and json.loads((STATE / "drink_state.json").read_text()).get("holding"):
            fingers["at"] = held_at
    except (OSError, ValueError):
        pass

    def grip(position, speed=None, force=None):              # the fingers opened in the handle stop at held_at
        fingers["at"] = held_at if float(position) <= 0.01 and fingers.get("in_handle", True) else float(position)
        return fingers["at"]
    def find(*a, **k):                                    # the cup where the last put-down left it (a second pick)
        put = [e_ for e_ in EVENTS if e_.get("kind") == "put_down" and e_.get("handle")]
        if put:
            return Handle.from_json(put[-1]["handle"])
        last = STATE / "last_put_down.json"
        if last.exists():
            return Handle.from_json(json.loads(last.read_text()))
        return handle_now()
    actions.find = find
    import rammp_drinking.handle as handle_mod
    handle_mod.find = actions.find
    actions.fingers = lambda a=None: fingers["at"]

    carried: list = []                                        # every carried travel (main has no actions.carry)
    from rammp_feeding.arm import Arm
    real_travel = Arm.travel

    def travel(self, goal, label, *a, **kw):
        if not kw.get("carrying"):
            return real_travel(self, goal, label, *a, **kw)
        n_ev, n_goal = len(EVENTS), len(robot.goals)
        ok = False
        try:
            r = real_travel(self, goal, label, *a, **kw)
            ok = True
            return r
        finally:
            grow = getattr(self.held, "grow", True)
            qs = [np.degrees(p) for g in robot.goals[n_goal:] for p in g["positions"]]
            gap = shaft_gap(self, self.held, qs) if qs and hasattr(self.held, "spheres") else None
            carried.append(dict(label=label, grown=bool(grow), planned=ok, moved=bool(qs), shaft_gap_m=gap))
    Arm.travel = travel

    class Harnessed(engine.Drinking):
        def _robot(self, check):
            robot.check = check
            return robot

        def _grip(self, position, speed=None, force=None):
            return grip(position, speed, force)

    e = Harnessed.__new__(Harnessed)
    e.mock, e.orchestrated, e._assigned_token = False, False, bytes(16)
    e._face = FakeFace(robot)
    e._said_holding = False
    e.arm = types.SimpleNamespace(gripper=lambda *a, **k: True, last_error=None)
    record.setup_logging()
    STOP = LAYOUT.get("stop")                             # (Stop pressed mid-pick or mid-sip, then put_down_drink)
    ctx = install_stop(robot, STOP, held=lambda: bool(config.session().get("holding")))
    out = dict(layout=LAYOUT, actions=[], carried=carried)
    # the flow: actions, give_sip's answers queued per action
    seq, k = [], 0
    while k < len(PLAN):
        s = PLAN[k]
        if s == "pick":
            seq.append(("pick_up_drink", []))
        elif s in ("sip", "sipfail"):
            sips = []
            while k < len(PLAN) and PLAN[k] in ("sip", "sipfail"):
                sips.append("sip")
                k += 1
            down = k < len(PLAN) and PLAN[k] == "down"
            seq.append(("give_sip", sips + (["put_down"] if down else [])))
            if down:
                k += 1
            continue
        elif s == "down":
            seq.append(("put_down_drink", []))
        elif s == "putdown_from_hold":
            seq.append(("put_down_drink", []))
        k += 1
    if "sipfail" in PLAN:                                    # the mouth beyond reach for the first sip
        e._face = FakeFace(robot)
        sc.mouth = tuple(np.array(MOUTH) + np.array([-0.6, 0.0, 0.0]))
    stopped = False
    for action_id, answers in seq:
        if stopped and action_id != "put_down_drink":
            continue                                          # (after a Stop: only the put-down)
        ctx.armed = bool(STOP) and not stopped and action_id != "put_down_drink"
        PLAN_SIPS[:] = answers
        t0 = time.time()
        n_calls, n_events = len(planner.calls), len(EVENTS)
        try:
            result, err = e.execute(action_id, {}, ctx), None
        except BaseException as ex:  # noqa: BLE001
            result, err = None, dict(type=type(ex).__name__, code=getattr(ex, "error_code", None),
                                     message=str(ex)[:800], trace=traceback.format_exc()[-1500:])
        if "sipfail" in PLAN:
            sc.mouth = tuple(MOUTH)
        q_end = robot.joints()
        valid, why = planner.state_valid(q_end)
        out["actions"].append(dict(action=action_id, result=result, error=err, seconds=round(time.time() - t0, 1),
                                   end_joints=[round(v, 2) for v in q_end], end_valid=bool(valid), end_why=why,
                                   held=bool(config.session().get("holding")), planner_calls=planner.calls[n_calls:],
                                   events=EVENTS[n_events:], stop=ctx.fired if ctx.armed else None))
        stopped = stopped or (ctx.armed and ctx.fired is not None)
        ctx.armed = False
    put = [e_ for e_ in EVENTS if e_.get("kind") == "put_down" and e_.get("handle")]
    if put:                                                  # (chain.py: the cup where it was put down)
        (STATE / "last_put_down.json").write_text(json.dumps(put[-1]["handle"]))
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
