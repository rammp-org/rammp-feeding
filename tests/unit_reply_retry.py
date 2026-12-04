"""node.reply_retry offline (rammp_feeding/reply_retry.py): a goal or result response that rclpy reports as timed out
(the rmw's 100 ms wait for the client's reply reader) is sent again until it goes out, and logged; one that never goes
out is logged as an error naming the goal, and the goal still executes as without the retry; the patch installs only
over the rclpy it mirrors. rclpy is faked here (the image's real one: the CI smoke test's "reply retry installed").
(python3 tests/unit_reply_retry.py)"""

from __future__ import annotations

import asyncio
import enum
import sys
import threading
import types
import unittest
import warnings

import fixture  # noqa: F401  (the test site: before rammp_feeding is imported)

from rammp_feeding import reply_retry  # noqa: E402

TIMEOUT = "failed to send response (timeout): client will not receive response"


class FakeSend:
    """A send that rclpy reports as timed out `fails` times (None: always), then goes out."""

    def __init__(self, fails):
        self.fails, self.calls = fails, 0

    def __call__(self, header, msg):
        self.calls += 1
        if self.fails is None or self.calls <= self.fails:
            warnings.warn(TIMEOUT, RuntimeWarning)


class Clock:
    def __init__(self, step):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


class SendUntilMatched(unittest.TestCase):
    def send(self, fake, retry_s=10.0, clock=None):
        return reply_retry.send_until_matched(fake, "header", "msg", what="accept", goal_id="ab12", retry_s=retry_s,
                                              lock=threading.Lock(), clock=clock or Clock(0.1), sleep=lambda s: None)

    def test_a_timed_out_send_is_sent_again_until_it_goes_out_and_logged_as_a_warning(self):
        fake = FakeSend(3)
        with self.assertLogs("rammp", "INFO") as logs:
            self.assertTrue(self.send(fake))
        self.assertEqual(fake.calls, 4)
        warned = [m for m in logs.output if m.startswith("WARNING")]
        self.assertEqual(len(warned), 1, logs.output)
        self.assertIn("goal ab12", warned[0])
        self.assertIn("after 4 attempts", warned[0])

    def test_a_send_that_goes_out_at_once_is_logged_at_info_only(self):
        fake = FakeSend(0)
        with self.assertLogs("rammp", "INFO") as logs:
            self.assertTrue(self.send(fake))
        self.assertEqual(fake.calls, 1)
        self.assertEqual([m.split(":")[0] for m in logs.output], ["INFO"])
        self.assertIn("accept response for goal ab12 sent", logs.output[0])

    def test_the_cap_gives_up_with_an_error_naming_the_goal(self):
        fake = FakeSend(None)
        with self.assertLogs("rammp", "INFO") as logs:
            self.assertFalse(self.send(fake, retry_s=1.0, clock=Clock(0.25)))
        self.assertEqual(fake.calls, 4)                  # (one clock read per attempt, 0.25 s each: the 1 s cap)
        err = [m for m in logs.output if m.startswith("ERROR")]
        self.assertEqual(len(err), 1, logs.output)
        self.assertIn("goal ab12 was NOT sent", err[0])

    def test_other_warnings_pass_through_and_do_not_count_as_a_timeout(self):
        def send(header, msg):
            warnings.warn("something else", UserWarning)
        with warnings.catch_warnings(record=True) as caught, self.assertLogs("rammp", "INFO"):
            warnings.simplefilter("always")
            self.assertTrue(self.send(send))
        self.assertEqual([str(w.message) for w in caught], ["something else"])


# -- the patched ActionServer._execute_goal_request, on a faked rclpy.action.server ---------------------------------

class _RCLError(Exception):
    pass


class _GoalResponse(enum.Enum):
    REJECT, ACCEPT = 1, 2


class _GoalInfo:
    def __init__(self):
        self.goal_id, self.stamp = None, None


async def _await_or_execute(callback, *args):
    return callback(*args)


class _Future:
    pass


def fake_rclpy_server(server_cls=None):
    m = types.ModuleType("rclpy.action.server")
    m.GoalInfo, m.GoalResponse, m.Future, m.await_or_execute = _GoalInfo, _GoalResponse, _Future, _await_or_execute
    m.ServerGoalHandle = lambda server, info, goal: types.SimpleNamespace(info=info, goal=goal)
    m._rclpy = types.SimpleNamespace(RCLError=_RCLError)
    if server_cls is not None:
        server_cls.__module__ = "rclpy.action.server"
        m.ActionServer = server_cls
    return m


class FakeServer:
    """What _execute_goal_request touches on an rclpy ActionServer."""

    def __init__(self, send, accept=True):
        self._lock = threading.Lock()
        self.events = []
        self._handle = types.SimpleNamespace(
            goal_exists=lambda info: False,
            send_goal_response=lambda header, msg: (self.events.append(("send", msg.accepted)), send(header, msg)),
            publish_status=lambda: self.events.append(("status",)))
        self._goal_callback = lambda goal: _GoalResponse.ACCEPT if accept else _GoalResponse.REJECT
        self._handle_accepted_callback = lambda handle: self.events.append(("accepted", handle.goal))
        self._goal_handles, self._result_futures = {}, {}
        self.add_future = lambda f: None
        clock = types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: "stamp"))
        self._node = types.SimpleNamespace(get_clock=lambda: clock, get_logger=lambda: types.SimpleNamespace(
            warning=self.events.append, warn=self.events.append, error=self.events.append))
        response = type("Response", (), {"accepted": False, "stamp": None})
        self._action_type = types.SimpleNamespace(
            Impl=types.SimpleNamespace(SendGoalService=types.SimpleNamespace(Response=response)))


def goal_request(uuid=b"\x01" * 16):
    return types.SimpleNamespace(goal_id=types.SimpleNamespace(uuid=uuid), goal="the goal")


class ExecuteGoalRequest(unittest.TestCase):
    def setUp(self):
        self.saved = sys.modules.get("rclpy.action.server")
        sys.modules["rclpy.action.server"] = fake_rclpy_server()
        self.addCleanup(self.restore)
        self.retry_s, self.pause = reply_retry._retry_s, reply_retry.PAUSE_S
        reply_retry.PAUSE_S = 0.0

    def restore(self):
        reply_retry._retry_s, reply_retry.PAUSE_S = self.retry_s, self.pause
        if self.saved is None:
            sys.modules.pop("rclpy.action.server", None)
        else:
            sys.modules["rclpy.action.server"] = self.saved

    def run_goal(self, server):
        asyncio.run(reply_retry._execute_goal_request(server, ("header", goal_request())))

    def test_the_accept_is_retried_then_the_goal_executes_once(self):
        server = FakeServer(FakeSend(2))
        with self.assertLogs("rammp", "INFO") as logs:
            self.run_goal(server)
        self.assertEqual(server.events, [("send", True)] * 3 + [("status",), ("accepted", "the goal")])
        self.assertTrue(any("WARNING" in m and "goal " + "01" * 16 in m and "after 3 attempts" in m
                            for m in logs.output), logs.output)
        self.assertIn(b"\x01" * 16, server._result_futures)

    def test_given_up_the_goal_still_executes_as_without_the_retry(self):
        reply_retry._retry_s = 0.05
        server = FakeServer(FakeSend(None))
        with self.assertLogs("rammp", "INFO") as logs:
            self.run_goal(server)
        self.assertGreater(server.events.count(("send", True)), 1)
        self.assertEqual(server.events[-2:], [("status",), ("accepted", "the goal")])
        self.assertTrue(any("ERROR" in m and "goal " + "01" * 16 + " was NOT sent" in m for m in logs.output))

    def test_a_rejected_goal_is_answered_and_not_executed(self):
        server = FakeServer(FakeSend(0), accept=False)
        with self.assertLogs("rammp", "INFO") as logs:
            self.run_goal(server)
        self.assertEqual(server.events, [("send", False)])
        self.assertIn("reject response for goal", logs.output[0])

    def test_an_rcl_error_is_handled_as_rclpy_does(self):
        def send(header, msg):
            raise _RCLError("gone")
        server = FakeServer(send)
        self.run_goal(server)
        self.assertEqual(server.events[-1], "Failed to send goal response (the client may have gone away)")
        self.assertNotIn(("status",), server.events)


# -- the guard: installed only over the rclpy it mirrors --------------------------------------------------------------

class HumbleLike:
    """The lines and signatures reply_retry.EXPECTED looks for, as rclpy 3.3.x has them."""

    async def _execute_goal_request(self, request_header_and_message):
        self._handle.goal_exists(goal_info)  # noqa: F821
        await await_or_execute(self._goal_callback, goal_request.goal)  # noqa: F821
        goal_handle = ServerGoalHandle(self, goal_info, goal_request.goal)  # noqa: F821
        self._result_futures[bytes(goal_uuid.uuid)] = Future()  # noqa: F821
        self._handle.send_goal_response(request_header, response_msg)  # noqa: F821
        self._handle.publish_status()
        await await_or_execute(self._handle_accepted_callback, goal_handle)  # noqa: F821

    def _send_result_response(self, request_header, future):
        result = future.result()
        self._handle.send_result_response(request_header, result)


class Changed(HumbleLike):
    async def _execute_goal_request(self, request_header_and_message):
        self._handle.send_goal_response(request_header, response_msg)  # noqa: F821


class Install(unittest.TestCase):
    def setUp(self):
        self.saved = {k: sys.modules.get(k) for k in ("rclpy", "rclpy.action", "rclpy.action.server")}
        self.addCleanup(self.restore)
        self.addCleanup(setattr, reply_retry, "_installed", reply_retry._installed)
        reply_retry._installed = False

    def restore(self):
        for k, v in self.saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def with_server(self, cls):
        sys.modules["rclpy"] = types.ModuleType("rclpy")
        sys.modules["rclpy.action"] = types.ModuleType("rclpy.action")
        sys.modules["rclpy.action.server"] = fake_rclpy_server(cls)

    def test_it_installs_over_the_rclpy_it_mirrors(self):
        cls = type("ActionServer", (HumbleLike,), {})
        cls._execute_goal_request, cls._send_result_response = (HumbleLike._execute_goal_request,
                                                                HumbleLike._send_result_response)
        self.with_server(cls)
        self.assertIsNone(reply_retry.mismatch(cls))
        with self.assertLogs("rammp", "INFO") as logs:
            self.assertTrue(reply_retry.install(7.0))
        self.assertIs(cls._execute_goal_request, reply_retry._execute_goal_request)
        self.assertIs(cls._send_result_response, reply_retry._send_result_response)
        self.assertIn("reply retry installed", logs.output[0])
        self.assertIn("7.0 s", logs.output[0])

    def test_a_different_rclpy_is_left_alone_with_one_warning(self):
        cls = type("ActionServer", (Changed,), {})
        cls._execute_goal_request = Changed._execute_goal_request
        self.with_server(cls)
        before = cls.__dict__["_execute_goal_request"]
        with self.assertLogs("rammp", "INFO") as logs:
            self.assertFalse(reply_retry.install())
        self.assertIs(cls.__dict__["_execute_goal_request"], before)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("reply retry NOT installed", logs.output[0])
        self.assertIn("goal_exists", logs.output[0])

    def test_the_switch_reads_the_configuration(self):
        calls = []
        self.addCleanup(setattr, reply_retry, "install", reply_retry.install)
        reply_retry.install = lambda retry_s=10.0: calls.append(retry_s) or True
        cfg = {"node.reply_retry": True, "node.reply_retry_s": 4.0}
        self.assertTrue(reply_retry.install_from(types.SimpleNamespace(get=lambda k, d=None: cfg.get(k, d))))
        self.assertEqual(calls, [4.0])
        with self.assertLogs("rammp", "INFO") as logs:
            self.assertFalse(reply_retry.install_from(types.SimpleNamespace(
                get=lambda k, d=None: {"node.reply_retry": False}.get(k, d))))
        self.assertIn("reply retry off", logs.output[0])
        self.assertEqual(calls, [4.0])
        self.assertTrue(reply_retry.install_from(types.SimpleNamespace(get=lambda k, d=None: d)))  # keys absent: on
        self.assertEqual(calls, [4.0, 10.0])

    def test_the_shipped_defaults_are_on_for_10_s(self):
        from rammp_feeding.config import cfg
        self.assertIs(cfg.get("node.reply_retry", None), True)
        self.assertEqual(cfg.get("node.reply_retry_s", None), 10.0)

    def test_a_changed_signature_is_refused(self):
        class Sig(HumbleLike):
            def _send_result_response(self, request_header, future, extra=None):
                result = future.result()
                self._handle.send_result_response(request_header, result)
        self.assertIn("takes", reply_retry.mismatch(Sig))


if __name__ == "__main__":
    unittest.main()
