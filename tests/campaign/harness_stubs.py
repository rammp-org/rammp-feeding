"""The campaign harnesses' shared pieces: the engine library, its UI and the orchestrator's messages as stand-ins (as
tests/unit_engine.py stubs them), every recorded event kept, and the real planner -- RAMMP-CuRobo's core, called as its
ROS node calls it (plan_to_joints, plan_to_pose with the hold, update_world/update_scene), its failures worded as the
node words them and raised as rammp_feeding.ros raises them."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path


class _Error(Exception):
    def __init__(self, code="", message="", recoverable=False):
        super().__init__(message)
        self.code = self.error_code = code
        self.recoverable = recoverable


class Cancelled(Exception):
    pass


SCREEN: list = []                       # (t, kind, text, buttons)
ANSWER = {"fn": lambda text, ids: None, "n": 0}


def screen() -> list:
    return SCREEN


class FakeUI:
    """The touchscreen: every panel recorded; a question answered by install()'s answer(text, button ids) (None:
    left unanswered, as nobody tapping)."""
    connected = True
    user_stopped = False

    def __init__(self, ctx, label, cancel=None, logger=None):
        self.label = label

    def _say(self, kind, text, buttons=None):
        SCREEN.append(dict(t=time.time(), kind=kind, text=str(text)[:400],
                           buttons=[b.get("button_id") for b in (buttons or [])]))

    def motion(self, text, fn, stopped_note=None):
        return fn()

    def ask(self, text, buttons, timeout_s=None):
        self._say("ask", text, buttons)
        ANSWER["n"] += 1
        if ANSWER["n"] > 40:
            raise Cancelled("the harness: 40 questions")
        return ANSWER["fn"](text, [b["button_id"] for b in buttons])

    def error(self, text):
        self._say("error", text)

    def done(self, text):
        self._say("done", text)

    def moving(self, text, *a, **k):
        self._say("moving", text)

    def send(self, text, buttons=None, *a, **k):
        self._say("send", text, buttons)

    def __getattr__(self, name):          # quiet, show_overlay, hide_overlay, publish_overlay_image, ...
        return lambda *a, **k: None


class Ctx:
    def cancelled(self):
        return False

    def poll_ui_event(self):
        return None

    def __getattr__(self, name):          # checkpoint, progress, write_world_state, update_object
        return lambda *a, **k: None


def install(answer) -> None:
    """The stand-in modules, before an engine is imported; answer(text, ids) taps the screen's questions."""
    ANSWER["fn"] = answer
    for name, attrs in (("capability_engine", dict(
            Action=lambda *a, **k: types.SimpleNamespace(action_id=a[0], label=a[1]), Cancelled=Cancelled,
            CapabilityEngine=object, EngineError=_Error, run=None)),
                        ("capability_ui", dict(RunUI=FakeUI, cancel_own_run=lambda *a: None)),
                        ("rammp_orchestrator_interfaces", {}),
                        ("rammp_orchestrator_interfaces.msg", dict(ActionAvailability=None))):
        sys.modules.setdefault(name, types.ModuleType(name)).__dict__.update(attrs)
    wording = os.environ.get("CAPABILITY_UI_WORDING")   # capability_ui/wording.py (no ROS): the screen's own words
    if wording:
        import importlib.util
        spec = importlib.util.spec_from_file_location("capability_ui.wording", wording)
        sys.modules["capability_ui.wording"] = w = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(w)
        sys.modules["capability_ui"].wording = w


ROBOT: list = []


def _jsonable(v):
    try:
        json.dumps(v)
        return True
    except (TypeError, ValueError):
        return False


def record_events(record) -> list:
    """Every event the engine records, kept (a move: with the joints it ended at)."""
    events: list = []
    real = record.event

    def event(kind, **kw):
        if kind == "move" and ROBOT:
            kw = dict(kw, q_end=[round(v, 2) for v in ROBOT[0].joints()])
        events.append({"t": time.time(), **{k: v for k, v in kw.items() if _jsonable(v)}, "kind": kind})
        return real(kind, **kw)
    record.event = event
    return events


class Planner:
    def __init__(self, config: str, urdf_path: str):
        from rammp_curobo import CuRoboPlanner
        from rammp_curobo.config import load_planner_config
        from rammp_curobo.contract import check_robot_dir
        from rammp_curobo.urdf_model import write_urdf
        c = load_planner_config(config)
        xml = check_robot_dir(*c, open(urdf_path).read())
        self._dir = tempfile.TemporaryDirectory(prefix="rammp_curobo_")
        self._world = str(Path(config).parent / "world.yaml")
        self.p = CuRoboPlanner(*c, urdf_path=write_urdf(xml, self._dir.name))
        self.calls: list = []

    def _done(self, kind, start, goal, res, t0):
        import numpy as np
        from rammp_feeding.ros import RobotError
        rec = dict(kind=kind, start=[round(float(v), 3) for v in start], goal=goal, success=bool(res.success),
                   status=str(res.status), error=str(res.error or "")[:600], seconds=round(time.time() - t0, 3),
                   t=t0)
        self.calls.append(rec)
        if not res.success:                  # as the node words it, as rammp_feeding.ros raises it
            raise RobotError("cuRobo found no collision-free path: %s: %s" % (res.status, res.error))
        q = np.degrees(np.unwrap(np.vstack([np.radians(start), res.joint_traj.positions]), axis=0))
        return q, np.concatenate([[0.0], res.joint_traj.times()])

    def plan_joints(self, start_deg, goal_deg, timeout_s):
        import numpy as np
        from rammp_feeding.geometry import joint_delta
        s = np.asarray(start_deg, float)
        g = s + joint_delta(s, goal_deg)
        t0 = time.time()
        res = self.p.plan_to_joints(list(np.radians(g)), start=list(np.radians(s)))
        return self._done("joints", s, [round(float(v), 3) for v in g], res, t0)

    def plan_pose(self, start_deg, T, R, timeout_s, hold=1):
        import numpy as np
        from rammp_curobo.constraints import PoseConstraint
        from rammp_feeding.geometry import matrix_quat
        s = np.asarray(start_deg, float)
        t0 = time.time()
        res = self.p.plan_to_pose([float(v) for v in T], list(matrix_quat(R)), start=list(np.radians(s)),
                                  constraint=PoseConstraint(hold=int(hold)) if int(hold) else None)
        return self._done("pose", s, dict(T=[round(float(v), 4) for v in T], hold=int(hold)), res, t0)

    def set_world(self, path):
        self.p.update_world(path)

    def set_obstacles(self, boxes):
        self.p.update_scene(boxes, replace=True)

    def reset_world(self):
        self.p.update_world(self._world)

    def state_valid(self, q_deg):
        import numpy as np
        return self.p.check_state_valid(list(np.radians(np.asarray(q_deg, float))))


# --- Stop pressed mid-action (LAYOUT stop: {"label": regex, "nth": n, "frac": f}): the n-th move whose label matches,
# that fraction along it (1.0: just after it ends, e.g. waiting at the mouth, before the next move starts) -- the
# action cancelled there as the screen's Stop does: the engine's check() raises Cancelled, the move in flight halts
RUNS: list = []


class StopCtx(Ctx):
    def __init__(self, robot, stop, held):
        self.robot, self.stop, self.held, self.armed, self.fired = robot, stop, held, False, None

    def ended(self) -> bool:
        """A Stop at frac 1.0 of the last move, which has ended: fired now (the next move not started)."""
        if not self.armed or self.fired is not None or not self.stop or float(self.stop.get("frac", 0.5)) < 1.0:
            return False
        tr = self.robot.traj
        if not RUNS or tr is None or getattr(tr, "run_n", None) != len(RUNS) or not tr.done():
            return False
        return self.cancelled()

    def cancelled(self):
        import re
        if not self.armed or not self.stop:
            return False
        if self.fired is not None:
            return True
        lab = self.stop["label"]
        if not RUNS or not re.search(lab, RUNS[-1]) or sum(1 for x in RUNS if re.search(lab, x)) != int(
                self.stop.get("nth", 1)):
            return False
        tr = self.robot.traj
        if tr is None or getattr(tr, "run_n", None) != len(RUNS):
            return False                                  # (this move's trajectory not sent yet)
        frac = 1.0 if tr.done() else tr.k / tr.n
        if frac + 1e-9 < float(self.stop.get("frac", 0.5)):
            return False
        self.fired = dict(label=RUNS[-1], frac=round(frac, 3), joints=[round(v, 3) for v in self.robot.joints()],
                          held=bool(self.held()))
        return True


def install_stop(robot, stop, held=lambda: False) -> StopCtx:
    """The Stop's context (ctx.armed: in the actions it may fire in), Arm.run tracked by label, the fake arm's reads
    polling the action's check() as ros.Robot's do, each trajectory tagged with the move that sent it."""
    from rammp_feeding import arm as arm_mod
    ctx = StopCtx(robot, stop, held)
    run = arm_mod.Arm.run

    def tracked_run(self, path, label, *a, **k):
        if ctx.ended():                                  # (Stop just after the last move ended: before the next)
            raise Cancelled()
        RUNS.append(str(label))
        return run(self, path, label, *a, **k)
    arm_mod.Arm.run = tracked_run
    sample, execute = robot.joint_sample, robot.execute

    def joint_sample(wait_s: float = 2.0):
        if getattr(robot, "check", None) is not None:
            robot.check()
        return sample(wait_s)

    def tagged(*a, **k):
        tr = execute(*a, **k)
        tr.run_n = len(RUNS)
        return tr
    robot.joint_sample, robot.execute = joint_sample, tagged
    return ctx
