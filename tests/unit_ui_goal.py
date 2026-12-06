"""The line-up's panel reaching the screen, offline: the real Feeding class (its _line_up, and its two UI goal
callbacks) on the engine library's own UI goal code, against a stand-in UI bridge that does what rammp-ui-bridge's
ui_bridge_node does (c4c6d01): one RequestUserInput goal at a time (a second is rejected, "another engine's goal is
already active"), the goal's accept answered before its execute callback has made it the active one, and an update in
that window refused "no active RequestUserInput goal" -- the race of 2026-12-06 19:55 on sheppy, where the meal's
first goal was accepted, its first update refused, the library's reopen rejected, and "Move closer, about 5 cm" never
reached the screen.
  - with the engine's retry: one goal, never a rejection; the line-up's panels (each with Stop) shown and updated in
    place on that goal: "Move closer", "Hold still, checking", "Ready. Start eating?" with Start; Start ends it
  - with the library's callbacks alone (no retry): the screen keeps the first panel, every panel after it is rejected,
    and the line-up ends after 2 rejected panels with the failure bowl_out_of_reach, recoverable
The library's UI goal code below is capability_engine/engine.py at rammp-kitchen-capability-engines 6bf729f (the
Dockerfile's ENGINES_SHA), _ui_update_panel to _ui_poll_event, its ROS calls on the stand-in bridge; RunUI's send, ask
and its wait are capability_ui/panels.py's at the same commit, cut down (no wrapping, no Stop watcher).
(python3 tests/unit_ui_goal.py)"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
import types
import unittest
from unittest import mock

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)

STOP = {"button_id": "stop", "label": "Stop"}


class Future:
    def __init__(self):
        self._done, self._value, self._callbacks, self._lock = False, None, [], threading.Lock()

    def set(self, value):
        with self._lock:
            self._done, self._value, callbacks = True, value, list(self._callbacks)
        for cb in callbacks:
            cb(self)

    def result(self):
        return self._value

    def add_done_callback(self, cb):
        with self._lock:
            done = self._done
            if not done:
                self._callbacks.append(cb)
        if done:
            cb(self)


def later(s, fn, *args):
    t = threading.Timer(s, fn, args)
    t.daemon = True
    t.start()


class Bridge:
    """ui_bridge_node's RequestUserInput server and UpdateUserInputPanel service, as they decide: the accept answered
    at once (_on_request_user_input_goal), the goal made active EXECUTE_S later (_on_request_user_input_execute), an
    update with no active goal refused, a second goal while one is active rejected; `screen` every panel pushed to UE.
    A goal arriving between another's accept and its execute is rejected here too: on the robot the engine's reopen
    came after the first goal's execute (3 ms after the refusal), and this keeps the test from depending on timers."""
    LATENCY_S, EXECUTE_S = 0.005, 0.05

    def __init__(self):
        self.lock = threading.Lock()
        self.active, self.pending, self.screen, self.accepted, self.rejected = None, None, [], 0, 0
        self.request_client = types.SimpleNamespace(server_is_ready=lambda: True, send_goal_async=self._goal)
        self.update_client = types.SimpleNamespace(service_is_ready=lambda: True, call_async=self._update)

    def _goal(self, goal, feedback_callback=None):
        f = Future()
        later(self.LATENCY_S, self._decide, goal, f)
        return f

    def _decide(self, goal, f):
        with self.lock:
            busy = self.active is not None or self.pending is not None
            self.rejected += busy
            self.accepted += not busy
            if busy:                                         # "another engine's goal is already active"
                handle = None
            else:
                handle = self.pending = types.SimpleNamespace(accepted=True, result=Future(),
                                                              panel=json.loads(goal.request_json))
        if handle is None:
            f.set(types.SimpleNamespace(accepted=False))
            return
        handle.get_result_async = lambda: handle.result
        handle.cancel_goal_async = lambda: self._end(handle, {"status": "cancelled"})
        f.set(handle)
        later(self.EXECUTE_S, self._execute, handle)

    def _execute(self, handle):
        with self.lock:
            self.active, self.pending = handle, None
        self._show(handle.panel)

    def _update(self, request):
        f = Future()
        later(self.LATENCY_S, self._apply, request, f)
        return f

    def _apply(self, request, f):
        with self.lock:
            active = self.active
        if active is None:
            f.set(types.SimpleNamespace(accepted=False, message="no active RequestUserInput goal"))
            return
        update = json.loads(request.request_json)
        active.panel.update(update)
        self._show(update)
        f.set(types.SimpleNamespace(accepted=True, message=""))

    def _show(self, request):
        if "panel_json" in request:
            panel = json.loads(request["panel_json"])
            with self.lock:
                self.screen.append((panel["message"], [b["button_id"] for b in panel["buttons"]]))

    def press(self, button_id) -> bool:
        with self.lock:
            handle = self.active
            if handle is None or button_id not in [b for b in self.shown()[1]]:
                return False
            self.active = None
        self._end(handle, {"status": "button", "button_id": button_id})
        return True

    def _end(self, handle, result):
        with self.lock:
            if self.active is handle:
                self.active = None
        handle.result.set(types.SimpleNamespace(result=types.SimpleNamespace(result_json=json.dumps(result))))

    def shown(self):
        return self.screen[-1] if self.screen else ("", [])


class Library:
    """capability_engine.CapabilityEngine's UI goal code (6bf729f, engine.py 573-776), its ROS clients the bridge's."""

    def get_logger(self):
        return logging.getLogger("library")

    def _ui_update_panel(self, ctx, *, panel_json, objects, selected_instance_id):
        run, token = ctx._run, self._assigned_token
        request_payload = {}
        if panel_json is not None:
            request_payload["panel_json"] = json.dumps(panel_json)
        if objects is not None:
            request_payload["objects"] = objects
        if selected_instance_id is not None:
            request_payload["selected_instance_id"] = selected_instance_id
        with run.ui_lock:
            if run.ui_closed:
                return False
            if panel_json is not None:
                run.ui_desired_state["panel_json"] = request_payload["panel_json"]
            if objects is not None:
                run.ui_desired_state["objects"] = objects
            if selected_instance_id is not None:
                run.ui_desired_state["selected_instance_id"] = selected_instance_id
            has_content = "panel_json" in run.ui_desired_state or "objects" in run.ui_desired_state
            goal_handle, opening = run.ui_goal_handle, run.ui_opening
            if goal_handle is None and not opening and has_content:
                run.ui_opening = True
        if goal_handle is not None:
            future = self._ui_update_client.call_async(
                types.SimpleNamespace(token=list(token), request_json=json.dumps(request_payload)))
            future.add_done_callback(lambda f: self._ui_on_update_response(run, token, goal_handle, f))
            return True
        if opening:
            return has_content
        if not has_content:
            return False
        return self._ui_open_goal(run, token)

    def _ui_on_update_response(self, run, token, goal_handle, future):
        response = future.result()
        if response.accepted:
            return
        with run.ui_lock:
            if run.ui_closed or run.ui_goal_handle is not goal_handle:
                return
            run.ui_goal_handle = None
        self.get_logger().info(f"update_user_panel update refused, reopening: {response.message}")
        self._ui_open_goal(run, token)

    def _ui_open_goal(self, run, token):
        with run.ui_lock:
            if run.ui_closed:
                run.ui_opening = False
                return False
            request_payload = dict(run.ui_desired_state)
            run.ui_opening = True
        goal = types.SimpleNamespace(engine_id="feeding", token=list(token), request_json=json.dumps(request_payload))
        send_future = self._ui_request_client.send_goal_async(goal, feedback_callback=None)
        send_future.add_done_callback(lambda f: self._ui_on_goal_response(run, f))
        return True

    def _ui_on_goal_response(self, run, send_future):
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            with run.ui_lock:
                run.ui_opening = False
            self.get_logger().warning("RequestUserInput goal rejected")
            return
        with run.ui_lock:
            run.ui_opening = False
            run.ui_goal_handle = goal_handle
        goal_handle.get_result_async().add_done_callback(lambda rf: self._ui_on_result(run, goal_handle, rf))
        with run.ui_lock:
            payload = dict(run.ui_desired_state)
        future = self._ui_update_client.call_async(
            types.SimpleNamespace(token=list(self._assigned_token), request_json=json.dumps(payload)))
        future.add_done_callback(lambda f: self._ui_on_update_response(run, self._assigned_token, goal_handle, f))

    def _ui_on_result(self, run, goal_handle, result_future):
        payload = json.loads(result_future.result().result.result_json)
        with run.ui_lock:
            if run.ui_goal_handle is goal_handle:
                run.ui_goal_handle = None
            if payload.get("status") == "button":
                run.ui_pending_event = {"type": "button", "button_id": payload.get("button_id", "")}

    def _ui_poll_event(self, ctx):
        with ctx._run.ui_lock:
            event, ctx._run.ui_pending_event = ctx._run.ui_pending_event, None
            return event


class _Error(Exception):
    def __init__(self, code="", message="", recoverable=False):
        super().__init__(message)
        self.code = self.error_code = code
        self.recoverable = recoverable


for name, attrs in (("capability_engine", dict(Action=lambda *a, **k: types.SimpleNamespace(action_id=a[0]),
                                                 Cancelled=type("Cancelled", (Exception,), {}),
                                                 CapabilityEngine=Library, EngineError=_Error, run=None)),
                    ("capability_ui", dict(RunUI=None, cancel_own_run=None)),
                    ("rammp_orchestrator_interfaces", {}),
                    ("rammp_orchestrator_interfaces.msg", dict(ActionAvailability=None))):
    sys.modules.setdefault(name, types.ModuleType(name)).__dict__.update(attrs)

from rammp_feeding import engine, reach  # noqa: E402
from unit_motion import setting  # noqa: E402


class Ctx:
    """capability_engine.Context's UI and progress calls on a run (its _Run's UI fields)."""

    def __init__(self, eng):
        self._engine = eng
        self._run = types.SimpleNamespace(ui_lock=threading.Lock(), ui_goal_handle=None, ui_pending_event=None,
                                          ui_desired_state={}, ui_opening=False, ui_closed=False)
        self.progressed = []

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        return self._engine._ui_update_panel(self, panel_json=panel_json, objects=objects,
                                             selected_instance_id=selected_instance_id)

    def poll_ui_event(self):
        return self._engine._ui_poll_event(self)

    def progress(self, phase, pct, message="", pausable=True):
        self.progressed.append(message)

    def checkpoint(self):
        pass

    def cancelled(self):
        return False


class Panels:
    """capability_ui.RunUI (6bf729f) cut down: send, moving, ask and its wait with the re-send of a dropped panel."""
    REFRESH_S, POLL_S = 1.0, 0.02

    def __init__(self, ctx):
        self.ctx, self.connected, self._panel = ctx, None, None

    def _open(self):
        run = self.ctx._run
        with run.ui_lock:
            return run.ui_goal_handle is not None or run.ui_opening

    def send(self, message, buttons=()):
        self._panel = {"title": "Eating", "message": message, "buttons": list(buttons)}
        ok = bool(self.ctx.update_user_panel(panel_json=self._panel))
        if self.connected is None or ok:
            self.connected = ok
        return ok

    def moving(self, message, pct=None, phase=""):
        self.send(message, [STOP])

    def ask(self, message, buttons, timeout_s=600.0):
        buttons = [b for b in buttons if b["button_id"] != "stop"] + [STOP]
        if not self.send(message, buttons):
            return None
        wanted = {b["button_id"] for b in buttons} - {"stop"}
        deadline = refresh_at = time.monotonic()
        deadline += timeout_s
        refresh_at += self.REFRESH_S
        while True:
            event = self.ctx.poll_ui_event()
            if event and event.get("type") == "button" and event.get("button_id") in wanted:
                return event["button_id"]
            now = time.monotonic()
            if now >= deadline:
                return None
            if now >= refresh_at:
                if not self._open():
                    self.ctx.update_user_panel(panel_json=self._panel)
                refresh_at = now + self.REFRESH_S
            time.sleep(self.POLL_S)


def short_at(dx):
    return reach.advise((0.674, -0.192), "joint 6", (dx, 0.0))


class LineUpPanel(unittest.TestCase):
    def meal(self, bridge):
        """start_meal's first panels as _execute sends them (ui.motion's, then step()'s while the goal is still
        opening), then the line-up: one look still out of reach, two in reach; Start tapped when it is offered."""
        e = engine.Feeding.__new__(engine.Feeding)
        e._ui_request_client, e._ui_update_client, e._assigned_token = bridge.request_client, bridge.update_client, \
            bytes(range(16))
        ctx = Ctx(e)
        ui = Panels(ctx)
        e._run_ui = (ui, ctx)
        ui.moving("Start the meal: the arm is moving.")
        ui.moving("Getting the arm ready")
        time.sleep(0.3)
        ui.moving("Looking at the bowl")
        time.sleep(0.3)
        looks = iter([short_at(-0.01), None, None])
        stop_tapper = threading.Event()

        def tapper():                                        # the user: Start once the screen offers it
            while not stop_tapper.is_set():
                if bridge.shown()[0] == reach.ASK and bridge.press("start"):
                    return
                time.sleep(0.02)
        threading.Thread(target=tapper, daemon=True).start()
        try:
            with setting({"reach.look_s": 0.3}), \
                    mock.patch("rammp_feeding.scene_camera.refine", lambda robot, arm: {"bowl_xy": [0.62, -0.19]}), \
                    mock.patch.object(reach, "judge", lambda arm: next(looks)):
                e._line_up("robot", "arm", short_at(-0.05), 0.4)
        finally:
            stop_tapper.set()
        return ctx

    def test_the_panel_is_shown_and_updated_on_one_goal(self):
        bridge = Bridge()
        self.meal(bridge)
        said = [m for m, _ in bridge.screen]
        self.assertEqual(bridge.rejected, 0, bridge.screen)
        for m in ("Looking at the bowl", "Move closer, about 10 cm", "Move closer, about 5 cm", reach.HOLD, reach.ASK):
            self.assertIn(m, said)
        self.assertLess(said.index("Move closer, about 10 cm"), said.index(reach.HOLD))
        self.assertLess(said.index(reach.HOLD), said.index(reach.ASK))
        line_up = [b for m, b in bridge.screen if m in ("Move closer, about 10 cm", reach.HOLD, reach.ASK)]
        self.assertTrue(all("stop" in b for b in line_up), line_up)
        self.assertIn("start", dict(bridge.screen)[reach.ASK])
        time.sleep(0.3)
        self.assertEqual(bridge.accepted, 2)                 # (the meal's goal, ended by Start; then "Moving over")
        self.assertEqual(bridge.shown()[0], "Moving over the bowl")

    def test_without_the_retry_the_panel_is_lost_and_the_line_up_ends_bowl_out_of_reach(self):
        """The library's callbacks alone (0.8.16): the first update refused, the reopen rejected, every panel after
        it rejected; the line-up ends after 2 rejected panels as bowl_out_of_reach, recoverable."""
        bridge = Bridge()
        with mock.patch.object(engine.Feeding, "_ui_on_update_response", Library._ui_on_update_response):
            t0 = time.monotonic()
            with self.assertRaises(reach.NoWayOver) as e:
                self.meal(bridge)
        self.assertLess(time.monotonic() - t0, 5.0)
        self.assertNotIn("Move closer, about 10 cm", [m for m, _ in bridge.screen])
        self.assertEqual(bridge.shown()[0], "Start the meal: the arm is moving.")
        self.assertGreaterEqual(bridge.rejected, 2)
        self.assertIn(e.exception.told, ("Move closer, about 10 cm", "Move closer, about 5 cm"))   # (the last said)
        self.assertIn("rejected by the UI bridge", str(e.exception))
        self.assertEqual(engine.error_code("detect", e.exception), ("bowl_out_of_reach", True))


if __name__ == "__main__":
    logging.getLogger("library").setLevel(logging.ERROR)
    unittest.main()
