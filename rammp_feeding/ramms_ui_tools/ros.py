"""ROS 2 helpers. Importing this module does not import rclpy or sensor_msgs: each function that
needs them imports them when called, so the package (and its tests) run without ROS.

    image_array(msg)               sensor_msgs/Image (rgb8, bgr8, mono8) -> (numpy array, bgr)
    image_data(arr)                a numpy frame as Image.data, fast (see its docstring)
    image_msg(arr, bgr, header)    a numpy frame as a new sensor_msgs/Image
    overlay_feed(ctx, ...)         a Feed that takes Image messages and publishes with
                                   ctx.publish_overlay_image
    subscribe_camera(engine, feed, topic)  the camera's Image topic into feed.set_source
    Heartbeat(ctx, period_s)       re-sends the last progress so a long wait is not "silent"
    tap_of(event)                  (tap_point, image_size) of a ctx.poll_ui_event() image tap
"""

from __future__ import annotations

import array
import threading
import time

import numpy as np

from .feed import Feed

OVERLAY_STREAM_ID = "engine/overlay"  # RammpUI's stream_id for a tap on the engine's overlay


def image_array(msg):
    """(H x W x 3 uint8, bgr) of an rgb8 / bgr8 Image, (H x W uint8, False) of mono8, else
    (None, False). A view on a copy of msg.data: safe to keep."""
    enc = msg.encoding.lower()
    h, w = int(msg.height), int(msg.width)
    if enc in ("rgb8", "bgr8"):
        a = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, msg.step)[:, : w * 3]
        return a.reshape(h, w, 3), enc == "bgr8"
    if enc == "mono8":
        return np.frombuffer(bytes(msg.data), np.uint8).reshape(h, msg.step)[:, :w], False
    return None, False


def image_data(arr: np.ndarray) -> array.array:
    """An Image's data for `arr`: an array.array('B'), which rclpy's uint8[] setter takes as it
    is. Given bytes (or a list) the setter checks every byte in Python: ~60 ms for a 720 x 720
    frame on a laptop (64 ms measured), ~380 ms on the Jetson (the 12-08 chair run's 2.5 fps
    feed); array.array: 0.05 ms. Keep it this way."""
    data = array.array("B")
    data.frombytes(np.ascontiguousarray(arr).data)
    return data


def image_msg(arr: np.ndarray, bgr: bool, header=None):
    """`arr` (H x W x 3 uint8) as a new sensor_msgs/Image, bgr8 or rgb8, with `header` (e.g. the
    source frame's, so the stamp and frame_id carry over)."""
    from sensor_msgs.msg import Image

    msg = Image()
    if header is not None:
        msg.header = header
    msg.height, msg.width = int(arr.shape[0]), int(arr.shape[1])
    msg.encoding = "bgr8" if bgr else "rgb8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = image_data(arr)
    return msg


def _encode_like_source(frame, bgr, source):
    return image_msg(frame, bgr, getattr(source, "header", None))


def overlay_feed(ctx, *, hz=24.0, aspect=1.0, height=720, renderer=None, logger=None, **kw) -> Feed:
    """A Feed for a capability engine's action: sources are sensor_msgs/Image (decoded on the
    feed's thread), frames are published with ctx.publish_overlay_image, the source's header
    kept. Drawn in a worker process unless you pass a renderer (renderer=None: the feed's own,
    closed at feed.stop()). `logger`: an rclpy logger (engine.get_logger()). Showing the panel
    is separate: ctx.set_overlay_visible(True) (or RunUI.overlay_shown()). For a feed that keeps
    going whatever the engine's threads do, see feedproc.FeedProcess."""
    if logger is not None:
        kw.setdefault("log", logger.info)
        kw.setdefault("warn", logger.warning)
    return Feed(
        ctx.publish_overlay_image,
        hz=hz,
        aspect=aspect,
        height=height,
        renderer=renderer,
        decode=image_array,
        encode=_encode_like_source,
        **kw,
    )


def subscribe_camera(engine, feed: Feed, topic: str):
    """Subscribe the action to the camera's Image `topic` (best effort, as cameras publish) into
    feed.set_source, through CapabilityEngine.create_action_subscription (removed when the action
    ends)."""
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    return engine.create_action_subscription(Image, topic, feed.set_source, qos_profile_sensor_data)


def tap_of(event):
    """(tap_point, image_size) of a ctx.poll_ui_event() dict that is a tap on a camera image
    ({"type": "image_tapped", "tap_point": [x, y], "image_size": [w, h], "stream_id": ...}),
    else None. Map it with feed.to_source(*tap) or layout.to_source(*tap)."""
    if not event or event.get("type") != "image_tapped":
        return None
    point, size = event.get("tap_point"), event.get("image_size")
    if point is None:
        return None
    return (float(point[0]), float(point[1])), (None if size is None else tuple(size))


class Heartbeat:
    """The action's ctx, with its last progress() re-sent every period_s while nothing else is:
    the orchestrator cancels a run that has been silent for 120 s, and a planned move, a long
    wait for the user or a final notice can block the run's own loop longer than that. Use it in
    place of ctx (other attributes pass through). start() once, stop() in a finally."""

    def __init__(self, ctx, period_s: float = 20.0):
        self._ctx, self._period = ctx, float(period_s)
        self._lock = threading.Lock()
        self._last, self._at = None, time.monotonic()
        self._stop = threading.Event()
        self._thread = None

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def progress(self, phase, pct, message="", pausable=True):
        with self._lock:
            self._last, self._at = (phase, pct, message, pausable), time.monotonic()
        self._ctx.progress(phase, pct, message, pausable)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def _run(self) -> None:
        while not self._stop.wait(min(0.5, self._period)):
            with self._lock:
                last, due = self._last, time.monotonic() - self._at >= self._period
            if last is not None and due:
                try:
                    self.progress(*last)
                except Exception:  # noqa: BLE001 -- the goal may have ended under us
                    return
