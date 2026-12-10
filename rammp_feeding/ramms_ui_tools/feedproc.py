"""The overlay feed in its own process: it subscribes to the camera, draws and publishes the
overlay image itself, so nothing on the hot path runs in the engine's process.

    engine process                                  feed process (spawned once)
    --------------                                  ---------------------------
    fp = FeedProcess(RosTransport(camera))          camera Image -> Feed (24 Hz) -> render()
    fp.set_overlay(overlay or program)  --pipe-->   -> EngineOverlayImage(image, token)
    fp.to_source(tap, size)             <--pipe--      on /engine_overlay/image_raw
                                                    (the last frame's Layout comes back)

Why: a Feed in the engine (even with ProcessRenderer) still decodes, hands frames to the worker
and builds the Image message in the engine's process, and each of those steps waits for the GIL
behind the engine's busy threads (rclpy executor, planning, perception callbacks): on abra a
frame went from 5 ms to 40 ms that way. Here the engine only sends the overlay state when it
changes (pickled over a pipe; no reply awaited) and reads back the last Layout when a tap needs
mapping. docs/performance.md has the numbers.

What the engine sends, set_overlay(x):
  - an Overlay: drawn as it is on every new camera frame;
  - a program: a picklable object (a module-level frozen dataclass) with at(now) -> Overlay,
    called every tick in the feed process (now: time.monotonic(), the same clock in both
    processes on Linux). For anything that moves by itself: Scanning(overlay, period_s, t0)
    moves the scan line; write your own for a countdown or a pan. A program with
    `uses_frame = True` gets at(now, frame): frame.header (the camera Image's header: stamp,
    frame_id) and frame.tf (a tf2_ros.Buffer when the transport was made with tf=True, else
    None), to place boxes that follow the camera from 3D poses in the feed process itself.
    Otherwise boxes are camera pixels, as the engine last sent them.

Transports (picklable configs; opened in the feed process, ROS imported only there):
  - RosTransport(camera_topic, ...): rclpy node of its own; subscribes to the camera
    (sensor-data QoS), publishes rammp_ui_bridge_interfaces/EngineOverlayImage(image, token) on
    /engine_overlay/image_raw, as capability_engine's ctx.publish_overlay_image does;
  - FakeTransport(camera, ...): frames from a generator at a set rate, published into a list the
    feed process keeps (stats() returns their timings). For tests and benchmarks without ROS.

The token: a run's session token (the orchestrator's, the one capability_engine stamps on every
overlay frame). Send it per run: fp.begin(token) at the start of execute(), fp.end() in its
finally (the feed stops drawing and publishing; the process stays up for the next run). A token
of 16 zero bytes (standalone, no orchestrator) publishes nothing, as capability_engine does.

The process is started with 'spawn' (never fork a process running rclpy threads): keep a
script's top-level work under `if __name__ == "__main__":`. It exits when the engine closes it,
or when the engine's process goes away (the pipe closes).
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

from .feed import Feed
from .frame import Layout
from .process import InProcessRenderer
from .render import Overlay

_log = logging.getLogger(__name__)

NO_TOKEN = bytes(16)


# ---------------------------------------------------------------- programs


@dataclass(frozen=True)
class Scanning:
    """A program: `overlay` with its scan line moving, one sweep per period_s from t0
    (time.monotonic())."""

    overlay: Overlay
    period_s: float = 1.5
    t0: float = 0.0

    def at(self, now: float) -> Overlay:
        return replace(self.overlay, scanning=((now - self.t0) % self.period_s) / self.period_s)


@dataclass(frozen=True)
class FrameInfo:
    """What a program with uses_frame = True gets besides the time: the camera frame's header
    (None for a fake camera without one) and the tf2 buffer (None unless tf=True)."""

    header: object = None
    tf: object = None


# ---------------------------------------------------------------- the engine's side


class FeedProcess:
    """The feed process, from the engine's side. Make it once (in the engine's __init__: the
    process takes 1 to 3 s to import numpy, cv2 and rclpy), begin(token) / end() per run,
    close() when the engine shuts down. Every call returns at once; none waits for a frame."""

    def __init__(
        self,
        transport,
        *,
        hz: float = 24.0,
        aspect: float | None = 1.0,
        height: int | None = 720,
        name: str = "overlay feed",
        log_every_s: float = 10.0,
        start_timeout_s: float = 30.0,
        logger=None,
    ):
        self._log = logger
        self._layout: Layout | None = None
        self._stats: dict = {}
        self._got_stats = threading.Event()
        self._last = None
        self._lock = threading.Lock()  # one sender at a time
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        config = {
            "hz": hz,
            "aspect": aspect,
            "height": height,
            "name": name,
            "log_every_s": log_every_s,
        }
        self._proc = ctx.Process(
            target=_main, args=(child, transport, config), name="ramms-ui-feed", daemon=True
        )
        self._proc.start()
        child.close()
        deadline = time.monotonic() + start_timeout_s
        while True:  # log lines may come before "ready" (the transport's own, as it opens)
            if not self._conn.poll(max(0.0, deadline - time.monotonic())):
                self.close()
                raise TimeoutError(f"the feed process did not start within {start_timeout_s:g} s")
            try:
                kind, value = self._conn.recv()
            except EOFError:
                kind, value = "error", "it exited"
            if kind == "ready":
                break
            if kind == "log":
                self._emit(*value)
                continue
            self.close()
            raise RuntimeError(f"the feed process failed to start: {value}")
        # everything the process sends (layouts, stats, log lines) is read as it comes, so its
        # sends never block on a full pipe; this thread sleeps in recv() otherwise
        self._reader = threading.Thread(target=self._read, name="feed process", daemon=True)
        self._reader.start()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    # ------------------------------------------------------------ per run

    def begin(self, token: bytes, overlay=None) -> None:
        """Start drawing and publishing for a run with session token `token` (16 bytes)."""
        self._last = overlay
        self._send(("begin", bytes(token), overlay))

    def end(self) -> None:
        """Stop drawing and publishing (the run ended). The process stays up."""
        self._send(("end",))

    def set_overlay(self, overlay) -> None:
        """What to draw: an Overlay or a program (module docstring). Sent only when it is a
        different object from the last one sent: build a new one when something changes."""
        if overlay is self._last:
            return
        self._last = overlay
        self._send(("overlay", overlay))

    # ------------------------------------------------------------ what comes back

    @property
    def layout(self) -> Layout | None:
        """The Layout of the last published frame (None before the first)."""
        return self._layout

    def to_source(self, tap_point, image_size=None):
        """A RammpUI tap on the feed in camera pixels, or None (a band, the letterbox, no frame
        yet): the last published frame's layout.to_source."""
        layout = self.layout
        return None if layout is None else layout.to_source(tap_point, image_size)

    def stats(self, timeout_s: float = 2.0) -> dict:
        """The feed process's numbers: {"stages": Feed.stats() (median ms, max ms, n) per stage,
        "samples_ms": the last frames' times per stage, "frames": published, "transport": the
        transport's own (FakeTransport: publish times and latencies)}.
        Waits for the reply (up to timeout_s): for logs and benchmarks, not the hot path."""
        self._got_stats.clear()
        self._send(("stats",))
        return self._stats if self._got_stats.wait(timeout_s) else {}

    def close(self) -> None:
        """Stop the process. Safe to call twice."""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            self._send(("close",))
        except Exception:  # noqa: BLE001 -- already gone
            pass
        proc.join(timeout=3.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ internals

    def _send(self, msg) -> None:
        with self._lock:
            if self._proc is not None:
                self._conn.send(msg)

    def _read(self) -> None:
        while True:
            try:
                kind, value = self._conn.recv()
            except (EOFError, OSError, TypeError):
                return
            if kind == "layout":
                self._layout = value
            elif kind == "stats":
                self._stats = value
                self._got_stats.set()
            elif kind == "log":
                self._emit(*value)

    def _emit(self, level: str, text: str) -> None:
        log = self._log if self._log is not None else _log
        (log.warning if level == "warn" else log.info)(text)


# ---------------------------------------------------------------- the feed process


def _main(conn, transport, config) -> None:
    """The feed process: the transport, a Feed drawing in this process, and a reader thread for
    the engine's messages. Ends on ("close",) or when the engine's end of the pipe closes."""
    from .malloc import tune_malloc

    tune_malloc()  # this process draws every frame: keep its temporaries' pages (malloc.py)
    send_lock = threading.Lock()

    def send(kind, value) -> None:
        with send_lock:
            try:
                conn.send((kind, value))
            except (BrokenPipeError, OSError):
                pass

    try:
        link = transport.open(
            lambda m: send("log", ("info", m)), lambda m: send("log", ("warn", m))
        )
    except Exception as exc:  # noqa: BLE001 -- reported to the engine
        conn.send(("error", repr(exc)))
        return
    token = {"value": None}

    def publish(msg) -> None:
        if token["value"] is not None:
            link.publish(msg, token["value"])

    feed = Feed(
        publish,
        hz=config["hz"],
        aspect=config["aspect"],
        height=config["height"],
        renderer=InProcessRenderer(),  # this process is the worker
        decode=link.decode,
        encode=link.encode,
        log=lambda m: send("log", ("info", m)),
        warn=lambda m: send("log", ("warn", m)),
        log_every_s=config["log_every_s"],
        name=config["name"],
    )
    tf = getattr(link, "tf", None)

    def as_overlay(x):
        if x is None or isinstance(x, Overlay):
            return x if x is not None else Overlay()
        if getattr(x, "uses_frame", False):
            return lambda now: x.at(now, FrameInfo(getattr(feed.source, "header", None), tf))
        return x.at

    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            kind = msg[0]
            if kind == "close":
                break
            if kind == "overlay":
                feed.set_overlay(as_overlay(msg[1]))
            elif kind == "begin":
                tok = msg[1]
                if tok == NO_TOKEN:
                    send("log", ("warn", "standalone/no session token: the feed publishes nothing"))
                token["value"] = None if tok == NO_TOKEN else tok
                feed.set_overlay(as_overlay(msg[2]))
                feed.start()
            elif kind == "end":
                token["value"] = None
                feed.stop()
            elif kind == "stats":
                samples = {k: [1000.0 * v for v in q] for k, q in feed.stage_s.items()}
                send(
                    "stats",
                    {
                        "stages": feed.stats(),
                        "samples_ms": samples,
                        "frames": feed.frames,
                        "transport": link.stats(),
                    },
                )
        stop.set()

    link.start(feed.set_source)
    send("ready", None)
    th = threading.Thread(target=reader, name="engine messages", daemon=True)
    th.start()
    last_layout = None
    try:
        while not stop.wait(0.02):
            layout = feed.layout
            if layout is not None and layout != last_layout:
                last_layout = layout
                send("layout", layout)
    finally:
        feed.stop()
        link.close()


# ---------------------------------------------------------------- transports


@dataclass(frozen=True)
class RosTransport:
    """The camera and the overlay topic over ROS 2, from the feed process's own rclpy node.

    camera_topic   sensor_msgs/Image (rgb8, bgr8, mono8), subscribed with sensor-data QoS
    out_topic      where EngineOverlayImage goes (capability_engine's shared topic)
    node_name      the feed process's node
    tf             True: a tf2 listener in the feed process, for programs with uses_frame
    image_only     True: publish a plain sensor_msgs/Image on out_topic instead of
                   EngineOverlayImage (no token): only for a stack without
                   rammp_ui_bridge_interfaces; RammpUI's bridge won't show it
    """

    camera_topic: str
    out_topic: str = "/engine_overlay/image_raw"
    node_name: str = "ramms_ui_feed"
    tf: bool = False
    image_only: bool = False

    def open(self, info, warn):
        return _RosLink(self, info, warn)


class _RosLink:
    def __init__(self, cfg: RosTransport, info, warn):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image

        from .ros import image_array, image_msg

        self._cfg, self._info, self._warn = cfg, info, warn
        self._ctx = rclpy.Context()
        rclpy.init(context=self._ctx)
        self.node = rclpy.create_node(cfg.node_name, context=self._ctx)
        if cfg.image_only:
            self._wrap, msg_type = (lambda img, token: img), Image
        else:
            from rammp_ui_bridge_interfaces.msg import EngineOverlayImage

            def wrap(img, token):
                return EngineOverlayImage(image=img, token=list(token))

            self._wrap, msg_type = wrap, EngineOverlayImage
        self._pub = self.node.create_publisher(msg_type, cfg.out_topic, 10)
        self._image, self._qos = Image, qos_profile_sensor_data
        self.decode = image_array
        self.encode = lambda frame, bgr, source: image_msg(
            frame, bgr, getattr(source, "header", None)
        )
        self.tf = None
        if cfg.tf:
            from tf2_ros import Buffer, TransformListener

            self.tf = Buffer()
            self._tf_listener = TransformListener(self.tf, self.node)
        self._exec = SingleThreadedExecutor(context=self._ctx)
        self._exec.add_node(self.node)
        self._spin = threading.Thread(target=self._exec.spin, name="feed rclpy", daemon=True)
        self._published = 0

    def start(self, on_frame) -> None:
        self.node.create_subscription(self._image, self._cfg.camera_topic, on_frame, self._qos)
        self._spin.start()
        self._info(
            f"feed process: {self._cfg.camera_topic} -> {self._cfg.out_topic} "
            f"({'Image' if self._cfg.image_only else 'EngineOverlayImage'})"
        )

    def publish(self, msg, token) -> None:
        self._pub.publish(self._wrap(msg, token))
        self._published += 1

    def stats(self) -> dict:
        return {"published": self._published}

    def close(self) -> None:
        try:
            self._exec.shutdown(timeout_sec=1.0)
            self.node.destroy_node()
            self._ctx.try_shutdown()
        except Exception:  # noqa: BLE001 -- shutting down anyway
            pass


@dataclass(frozen=True)
class FakeCamera:
    """A stand-in camera: the package's drawn shelf (width x height, RGB) with fresh sensor noise
    (sigma `noise` grey levels) on each of `distinct` frames, repeated in turn."""

    width: int = 640
    height: int = 400
    noise: float = 2.5
    distinct: int = 8

    def frames(self):
        from .preview import stand_in

        base = stand_in(self.width, self.height)[0].astype(np.float32)
        imgs = []
        for k in range(self.distinct):
            rng = np.random.default_rng(k)
            n = rng.normal(0.0, self.noise, base.shape[:2])[..., None]
            imgs.append(np.clip(base + n, 0, 255).astype(np.uint8))
        k = 0
        while True:
            yield imgs[k % len(imgs)]
            k += 1


@dataclass(frozen=True)
class FakeFrame:
    """A fake camera frame: the image, its channel order and when it was 'captured'."""

    image: np.ndarray
    bgr: bool
    stamp: float


@dataclass(frozen=True)
class FakeTransport:
    """Frames from `camera` (an object with frames() -> iterator of RGB arrays) at `hz`;
    published frames go to a list in the feed process (stats() reports their timing: the
    publish times, and the latency from capture to publish). keep: how many to remember."""

    camera: object = FakeCamera()
    hz: float = 30.0
    keep: int = 2000

    def open(self, info, warn):
        return _FakeLink(self, info, warn)


class _FakeLink:
    def __init__(self, cfg: FakeTransport, info, warn):
        self._cfg, self._info = cfg, info
        self._stop = threading.Event()
        self._thread = None
        self._published: list = []  # (t_published, latency_s)
        self._captured = 0
        self.tf = None

    @staticmethod
    def decode(source):
        return source.image, source.bgr

    @staticmethod
    def encode(frame, bgr, source):
        return frame, source.stamp

    def start(self, on_frame) -> None:
        def run():
            period = 1.0 / self._cfg.hz
            due = time.monotonic()
            for img in self._cfg.camera.frames():
                due += period
                if self._stop.wait(max(0.0, due - time.monotonic())):
                    return
                on_frame(FakeFrame(img, False, time.monotonic()))
                self._captured += 1

        self._thread = threading.Thread(target=run, name="fake camera", daemon=True)
        self._thread.start()

    def publish(self, msg, token) -> None:
        now = time.monotonic()
        self._published.append((now, now - msg[1]))
        if len(self._published) > self._cfg.keep:
            del self._published[: len(self._published) - self._cfg.keep]

    def stats(self) -> dict:
        return {"captured": self._captured, "published": list(self._published)}

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
