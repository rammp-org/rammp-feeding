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
