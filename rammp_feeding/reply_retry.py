"""The action server's goal and result responses re-sent until the client's reply reader is matched (node.reply_retry).

Why: rmw_send_response waits 100 ms for the server's reply writer to match the client's reply reader, then returns
RMW_RET_TIMEOUT having written nothing (Fast DDS: rmw_fastrtps_shared_cpp src/rmw_response.cpp:141-156; Cyclone:
rmw_cyclonedds_cpp src/rmw_node.cpp:4430-4450). rcl passes the TIMEOUT up (rcl service.c rcl_send_response,
rcl_action action_server.c:299-306) and Humble's rclpy turns it into a RuntimeWarning, not an exception (rclpy
src/rclpy/action_server.cpp:142-148). ActionServer._execute_goal_request (rclpy/action/server.py:309-329) therefore
goes on as if the accept had been sent: the goal executes, feedback and status flow, and the client never hears it was
accepted -- ros2cli's send_goal and any client that waits on the accept wait forever. A client started just before it
sends (a fresh `ros2 action send_goal`, a client sending right after the server restarted) meets it: about 3 % of
goals in the twin (Fast DDS), every one with the warning. capability_engine's START_WAIT_S guard covers a send that
raises; this one does not raise.

install() (install_from(cfg), from Feeding.__init__ and rammp_drinking's node) replaces two methods of rclpy's ActionServer class, process-wide:
  _execute_goal_request  rclpy 3.3.x (Humble) server.py:265-329, line for line, except that the goal response is
                         sent by send_until_matched, and the accept is logged with the goal's id
  _send_result_response  rclpy 3.3.x server.py:433-443, the same way
send_until_matched() sends again while rclpy reports the TIMEOUT (each attempt waits up to 100 ms in the rmw), up to
node.reply_retry_s. A retried send logs a warning (attempts, seconds); one that never went out logs an error naming the
goal. The goal then still executes, as without the retry: behaviour is never worse than before, the server's status
topic shows the goal, and a client that falls back to it can still fetch the result.
install() checks first that the installed rclpy has these two methods with the signatures and the lines this copy was
written against; if not, it logs one warning and leaves rclpy as it is."""

from __future__ import annotations

import inspect
import logging
import sys
import time
import warnings

log = logging.getLogger("rammp")

TIMEOUT_TEXT = "failed to send response (timeout)"   # rclpy action_server.cpp:146
PAUSE_S = 0.01                                       # between attempts (the rmw itself waits 100 ms in each)

# What the copies below replace: each method's parameters and lines its body must contain (rclpy 3.3.x, Humble).
EXPECTED = {
    "_execute_goal_request": (
        ["self", "request_header_and_message"],
        ("self._handle.goal_exists(goal_info)",
         "await await_or_execute(self._goal_callback, goal_request.goal)",
         "goal_handle = ServerGoalHandle(self, goal_info, goal_request.goal)",
         "self._result_futures[bytes(goal_uuid.uuid)] = Future()",
         "self._handle.send_goal_response(request_header, response_msg)",
         "self._handle.publish_status()",
         "await await_or_execute(self._handle_accepted_callback, goal_handle)")),
    "_send_result_response": (
        ["self", "request_header", "future"],
        ("result = future.result()",
         "self._handle.send_result_response(request_header, result)")),
}

_retry_s = 10.0
_installed = False


def send_until_matched(send, header, msg, *, what: str, goal_id: str, retry_s: float, lock,
                       clock=time.monotonic, sleep=time.sleep) -> bool:
    """send(header, msg) under `lock`, again while rclpy reports the rmw's TIMEOUT, for up to retry_s seconds. True once
    it went out (or the rmw dropped it as the client's being gone, which it reports as sent); False if every attempt
    timed out. Other warnings pass through unchanged; RCLError propagates as from rclpy."""
    t0 = clock()
    attempts = 0
    while True:
        attempts += 1
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with lock:
                send(header, msg)
        timed_out = False
        for w in caught:
            if TIMEOUT_TEXT in str(w.message):
                timed_out = True
            else:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        if not timed_out:
            if attempts > 1:
                log.warning("reply retry: the %s response for goal %s went out after %d attempts (%.2f s): the "
                            "client's reply reader was not matched yet", what, goal_id, attempts, clock() - t0)
            else:
                log.info("reply retry: %s response for goal %s sent", what, goal_id)
            return True
        if clock() - t0 >= retry_s:
            log.error("reply retry: the %s response for goal %s was NOT sent: the client's reply reader was still not "
                      "matched after %d attempts (%.1f s); the goal runs on as without the retry, its status on the "
                      "status topic", what, goal_id, attempts, clock() - t0)
            return False
        sleep(PAUSE_S)


async def _execute_goal_request(self, request_header_and_message):
    # rclpy 3.3.x (Humble) rclpy/action/server.py ActionServer._execute_goal_request (lines 265-329), unchanged but for
    # the send (send_until_matched instead of one send_goal_response) and the debug lines (dropped).
    s = sys.modules["rclpy.action.server"]
    request_header, goal_request = request_header_and_message
    goal_uuid = goal_request.goal_id
    goal_info = s.GoalInfo()
    goal_info.goal_id = goal_uuid

    with self._lock:
        goal_id_exists = self._handle.goal_exists(goal_info)

    accepted = False
    if not goal_id_exists:
        response = await s.await_or_execute(self._goal_callback, goal_request.goal)
        if not isinstance(response, s.GoalResponse):
            self._node.get_logger().warning(
                'Goal request callback did not return a GoalResponse type. Rejecting goal.')
        else:
            accepted = s.GoalResponse.ACCEPT == response

    if accepted:
        goal_info.stamp = self._node.get_clock().now().to_msg()
        try:
            with self._lock:
                goal_handle = s.ServerGoalHandle(self, goal_info, goal_request.goal)
        except RuntimeError as e:
            self._node.get_logger().error(
                'Failed to accept new goal with ID {0}: {1}'.format(goal_uuid.uuid, e))
            accepted = False
        else:
            self._goal_handles[bytes(goal_uuid.uuid)] = goal_handle
            self._result_futures[bytes(goal_uuid.uuid)] = s.Future()
            self.add_future(self._result_futures[bytes(goal_uuid.uuid)])

    response_msg = self._action_type.Impl.SendGoalService.Response()
    response_msg.accepted = accepted
    response_msg.stamp = goal_info.stamp

    try:
        send_until_matched(self._handle.send_goal_response, request_header, response_msg,
                           what="accept" if accepted else "reject", goal_id=bytes(goal_uuid.uuid).hex(),
                           retry_s=_retry_s, lock=self._lock)
    except s._rclpy.RCLError:
        self._node.get_logger().warn(
            'Failed to send goal response (the client may have gone away)')
        return

    if not accepted:
        return

    self._handle.publish_status()
    await s.await_or_execute(self._handle_accepted_callback, goal_handle)


def _send_result_response(self, request_header, future):
    # rclpy 3.3.x (Humble) rclpy/action/server.py ActionServer._send_result_response (lines 433-443), its send by
    # send_until_matched; the goal's id looked up from its result future.
    s = sys.modules["rclpy.action.server"]
    try:
        result = future.result()
        if result:
            goal_id = next((uuid.hex() for uuid, f in self._result_futures.items() if f is future), "?")
            send_until_matched(self._handle.send_result_response, request_header, result, what="result",
                               goal_id=goal_id, retry_s=_retry_s, lock=self._lock)
    except s._rclpy.RCLError:
        self._node.get_logger().warn(
            'Failed to send result response (the client may have gone away)')


def mismatch(server_cls) -> str | None:
    """Why the installed ActionServer is not the one the copies above mirror, or None when it is."""
    for name, (params, lines) in EXPECTED.items():
        fn = getattr(server_cls, name, None)
        if fn is None:
            return "ActionServer.%s is missing" % name
        if name == "_execute_goal_request" and not inspect.iscoroutinefunction(fn):
            return "ActionServer.%s is not a coroutine" % name
        try:
            got = list(inspect.signature(fn).parameters)
            source = inspect.getsource(fn)
        except (TypeError, OSError, ValueError) as e:
            return "ActionServer.%s cannot be read (%s)" % (name, e)
        if got != params:
            return "ActionServer.%s takes %s, not %s" % (name, got, params)
        missing = [line for line in lines if line not in source]
        if missing:
            return "ActionServer.%s has no %r" % (name, missing[0])
    module = sys.modules.get(server_cls.__module__)
    for name in ("GoalInfo", "GoalResponse", "ServerGoalHandle", "Future", "await_or_execute", "_rclpy"):
        if not hasattr(module, name):
            return "%s has no %s" % (server_cls.__module__, name)
    return None


def install_from(cfg) -> bool:
    """install() as the loaded configuration says: node.reply_retry (true), node.reply_retry_s (10.0). For any node built
    on rammp_feeding's configuration (feeding_node, rammp_drinking's)."""
    if not bool(cfg.get("node.reply_retry", True)):
        log.info("reply retry off (node.reply_retry false): goal and result responses are sent once, as rclpy does")
        return False
    return install(float(cfg.get("node.reply_retry_s", 10.0)))


def install(retry_s: float = 10.0) -> bool:
    """Patch rclpy's ActionServer (once per process) when node.reply_retry is on and the installed rclpy matches.
    True when the retry is in place."""
    global _retry_s, _installed
    _retry_s = float(retry_s)
    if _installed:
        return True
    from rclpy.action.server import ActionServer
    why = mismatch(ActionServer)
    if why is not None:
        log.warning("reply retry NOT installed: the installed rclpy is not the Humble rclpy it was written against "
                    "(%s); goal and result responses are sent once, as rclpy does", why)
        return False
    ActionServer._execute_goal_request = _execute_goal_request
    ActionServer._send_result_response = _send_result_response
    _installed = True
    log.info("reply retry installed: goal and result responses re-sent for up to %.1f s until the client's reply "
             "reader is matched (node.reply_retry)", _retry_s)
    return True
