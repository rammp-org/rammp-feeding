"""The overlay feed: a thread that draws the newest camera frame with the newest Overlay at a set
rate and publishes it.

    camera callback --set_source(msg)-->  Feed  <--set_overlay(overlay or fn)-- engine's loop
                                           |
        every 1/hz s:  decode -> overlay -> draw -> encode -> publish
                       (array)  (fn(now))  (renderer) (Image)  (ctx.publish_overlay_image)

A frame is drawn when there is a new source, a new overlay, or the overlay is a function (an
animation: a scan line, a countdown, a pan, drawn every tick). A source is decoded once, however
many ticks draw it. The callbacks only store a
reference, so they never block the executor; all the work is on the feed's thread. Ticks that
fall behind (a slow frame) are dropped, not bunched. Each stage is timed; the median and max over
the last frames are logged every log_every_s and at stop().

Frames are drawn in a worker process by default (ProcessRenderer, started with the feed and
closed at stop()): drawn in the engine's process, each of render()'s native calls waits for the
GIL behind the engine's busy threads, and a 3 ms frame takes hundreds (docs/performance.md).
Pass renderer=InProcessRenderer() to draw in this thread (offline previews, tests). For a feed
that does not depend on the engine's process at all, see feedproc.FeedProcess.

No ROS here: decode, encode and publish are callables. ros.overlay_feed() makes one that takes
sensor_msgs/Image in and publishes with ctx.publish_overlay_image.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable

from .frame import Layout
from .process import ProcessRenderer
from .render import Overlay, layout_for

STAGES = ("decode", "overlay", "draw", "encode", "publish", "total")

_log = logging.getLogger(__name__)


def _decode_default(source):
    """(array, bgr) for a source that is an (array, bgr) pair or an RGB array."""
    if isinstance(source, tuple):
        return source
    return source, False


def _encode_default(frame, bgr, source):
    return frame


class Feed:
    """Draws and publishes at `hz` from its own thread. start() once, stop() in a finally.

    publish(msg)                   sends one encoded frame (e.g. ctx.publish_overlay_image)
    decode(source) -> (arr, bgr)   a stored source as an image (None arr: skip); default: the
                                   source is (array, bgr) or an RGB array
    encode(frame, bgr, source)     the drawn frame as what publish takes; default: the array
    renderer                       None (default): a ProcessRenderer the feed starts (at start(),
                                   or at the first tick) and closes at stop(); or a renderer you
                                   own (InProcessRenderer, ProcessRenderer), not closed here
    aspect, height                 the frame's shape (RammpUI's panel is square: aspect 1.0)
    log, warn                      str -> None (e.g. engine.get_logger().info / .warning)
    """

    def __init__(
        self,
        publish: Callable,
        *,
        hz: float = 24.0,
        aspect: float | None = 1.0,
        height: int | None = 720,
        renderer=None,
        decode: Callable = _decode_default,
        encode: Callable = _encode_default,
        log: Callable[[str], None] | None = None,
        warn: Callable[[str], None] | None = None,
        log_every_s: float = 10.0,
        name: str = "overlay feed",
        clock: Callable[[], float] = time.monotonic,
        keep: int = 240,
    ):
        self._publish, self._decode, self._encode = publish, decode, encode
        self.hz = float(hz)
        self.aspect, self.height = aspect, height
        self._own_renderer = renderer is None
        self._renderer = renderer
        self._info = log or _log.info
        self._warn = warn or _log.warning
        self._log_every = float(log_every_s)
        self.name = name
        self._clock = clock
        self._lock = threading.Lock()
        self._source = None
        self._overlay = Overlay()
        self._drawn = (None, None)  # the (source, overlay) last drawn: compared by identity
        self._decoded = (None, None)  # (source, decode(source)): a source is decoded once
        self._layout: Layout | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stage_s = {k: deque(maxlen=keep) for k in STAGES}
        self.frames = 0  # frames published
        self._logged = clock()

    # ------------------------------------------------------------ inputs (any thread)

    def set_source(self, source) -> None:
        """The newest camera frame (anything `decode` takes). Cheap: safe in a ROS callback."""
        with self._lock:
            self._source = source

    def set_overlay(self, overlay) -> None:
        """What to draw: an Overlay, or a function now -> Overlay called every tick (`now`: the
        feed's clock, s) for anything that moves by itself."""
        with self._lock:
            self._overlay = overlay

    # ------------------------------------------------------------ the thread

    @property
    def renderer(self):
        """The renderer: the one passed in, or the feed's own worker (started when first used)."""
        if self._renderer is None:
            self._renderer = ProcessRenderer()
        return self._renderer

    @property
    def source(self):
        """The newest source set (None before the first)."""
        return self._source

    def start(self) -> None:
        if self.hz <= 0 or self._thread is not None:
            return
        self.renderer  # noqa: B018 -- start the worker now, not on the first frame
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()
        r = self.renderer
        mode = "in a worker process" if not r.in_process and r.alive else "in-process"
        if getattr(r, "fallback_reason", ""):
            mode += f" (worker failed: {r.fallback_reason})"
        self._info(
            f"{self.name}: {self.hz:g} Hz, frames {self.height or 'source'} px tall, aspect "
            f"{self.aspect or 'source'}, drawn {mode}"
        )

    def stop(self) -> None:
        """Stop the thread (and the feed's own worker). Safe to call twice."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
            if self.stage_s["total"]:
                self._info(self.stages_line())
        if self._own_renderer and self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def _run(self) -> None:
        period = 1.0 / self.hz
        due = self._clock()
        while not self._stop.wait(max(0.0, (due := due + period) - self._clock())):
            if self._clock() - due > period:  # fell behind (a slow frame): no burst after it
                due = self._clock()
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 -- a picture only: never the run's problem
                self._warn(f"{self.name}: {exc!r}")
            now = self._clock()
            if now - self._logged >= self._log_every and self.stage_s["total"]:
                self._logged = now
                self._info(self.stages_line())

    def tick(self) -> bool:
        """Draw and publish one frame now if there is anything new (the thread calls this every
        period; call it directly in a test or an offline preview). True when one was published."""
        with self._lock:
            source, overlay = self._source, self._overlay
        animated = callable(overlay)
        last_source, last_overlay = self._drawn
        if source is None or (not animated and source is last_source and overlay is last_overlay):
            return False
        t0 = t = self._clock()
        times = {}
        if self._decoded[0] is not source:
            self._decoded = (source, self._decode(source))
        arr, bgr = self._decoded[1]
        if arr is None:
            return False
        times["decode"], t = self._lap(t)
        ov = overlay(t) if animated else overlay
        times["overlay"], t = self._lap(t)
        frame = self.renderer.render(arr, ov, bgr=bgr, aspect=self.aspect, height=self.height)
        times["draw"], t = self._lap(t)
        msg = self._encode(frame, bgr, source)
        times["encode"], t = self._lap(t)
        self._publish(msg)
        times["publish"], t = self._lap(t)
        times["total"] = t - t0
        self._drawn = (source, overlay)
        self._layout = layout_for(arr.shape, ov, aspect=self.aspect, height=self.height)
        self.frames += 1
        for k, v in times.items():
            self.stage_s[k].append(v)
        return True

    def _lap(self, t0: float):
        t = self._clock()
        return t - t0, t

    # ------------------------------------------------------------ outputs

    @property
    def layout(self) -> Layout | None:
        """The Layout of the frame last published (None before the first)."""
        return self._layout

    def to_source(self, tap_point, image_size=None):
        """A RammpUI tap on the feed in source pixels, or None (a band, the letterbox, or no frame
        yet): the last published frame's layout.to_source."""
        layout = self._layout
        return None if layout is None else layout.to_source(tap_point, image_size)

    def stats(self) -> dict:
        """{stage: (median ms, max ms, frames)} over the last frames."""
        out = {}
        for k, v in self.stage_s.items():
            if v:
                ms = sorted(1000.0 * x for x in v)
                out[k] = (ms[len(ms) // 2], ms[-1], len(ms))
        return out

    def stages_line(self) -> str:
        """The stats as one log line, with the frame budget."""
        st = self.stats()
        n = st.get("total", (0.0, 0.0, 0))[2]
        parts = ", ".join(f"{k} {a:.1f}/{b:.1f}" for k, (a, b, _) in st.items())
        return (
            f"{self.name} per stage, median/max ms over {n} frames (budget "
            f"{1000.0 / self.hz:.0f} ms at {self.hz:g} Hz): {parts}"
        )
