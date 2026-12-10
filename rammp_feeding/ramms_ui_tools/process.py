"""Rendering off the GIL: a worker process that draws the frames, and an in-process stand-in with
the same interface.

Why: render() is a chain of short native calls (cv2, PIL, numpy). Each releases the GIL and must
get it back afterwards; with another Python thread busy (an engine's executor, its own loop), the
waiting thread gets the GIL back only when the busy one is forced to switch, every
sys.getswitchinterval() (5 ms). A frame that costs 3 ms idle took 650-790 ms on the Jetson with
one busy thread. In a worker process the frame's native calls contend with nobody: ~20 ms under
the same load. docs/performance.md has the numbers.

    renderer = make_renderer(process=True)   # ProcessRenderer, or InProcessRenderer
    frame = renderer.render(image, overlay, bgr=True, aspect=1.0, height=720)
    ...
    renderer.close()                         # or `with make_renderer() as renderer:`

ProcessRenderer: a child started with the 'spawn' method (never fork a process that runs rclpy
threads). The source and the output frame travel through shared memory (no pickling of pixels);
the Overlay is pickled over a Pipe, which is also the sync (one request, one reply). So an
Overlay and its layers must be picklable: module-level dataclasses, no lambdas. If the worker
cannot start, dies, or does not answer within timeout_s, the renderer falls back to drawing
in-process (with fallback=True; `fallback_reason` says why) rather than stopping the feed.

'spawn' re-imports the parent's __main__ module in the child: a script that makes a
ProcessRenderer must keep its top-level work under `if __name__ == "__main__":`. A ROS 2 entry
point (console script) already does.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import pickle
import threading
import traceback

import numpy as np

from .render import Overlay, layout_for, render

_log = logging.getLogger(__name__)


class InProcessRenderer:
    """render() in the calling thread. The same interface as ProcessRenderer."""

    in_process = True
    alive = False
    fallback_reason = ""

    def render(self, image, overlay: Overlay, *, bgr: bool, aspect=None, height=None) -> np.ndarray:
        return render(image, overlay, bgr=bgr, aspect=aspect, height=height)

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _worker(conn) -> None:
    """The worker's loop: ("buffers", src_name, out_name) attaches the shared memory; ("render",
    src_shape, bgr, overlay, aspect, height, out_shape) draws into the output buffer; ("close",)
    or the parent going away ends it. Every request gets one reply."""
    from multiprocessing import shared_memory

    from .malloc import tune_malloc

    tune_malloc()  # this process only draws: keep its temporaries' pages (malloc.py)
    src_shm = out_shm = None
    conn.send(("ready",))
    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                return
            kind = msg[0]
            if kind == "close":
                return
            try:
                if kind == "buffers":
                    for shm in (src_shm, out_shm):
                        if shm is not None:
                            shm.close()
                    src_shm = shared_memory.SharedMemory(name=msg[1])
                    out_shm = shared_memory.SharedMemory(name=msg[2])
                    conn.send(("ok",))
                elif kind == "render":
                    _, src_shape, bgr, overlay, aspect, height, out_shape = msg
                    src = np.ndarray(src_shape, np.uint8, buffer=src_shm.buf)
                    out = np.ndarray(out_shape, np.uint8, buffer=out_shm.buf)
                    render(src, overlay, bgr=bgr, aspect=aspect, height=height, out=out)
                    del src, out  # no views left on the buffers when they are swapped
                    conn.send(("ok",))
                else:
                    conn.send(("error", f"unknown request {kind!r}"))
            except Exception:  # noqa: BLE001 -- reported to the parent, which raises it
                conn.send(("error", traceback.format_exc()))
    finally:
        for shm in (src_shm, out_shm):
            if shm is not None:
                shm.close()


class ProcessRenderer:
    """render() in a worker process. Make it once (starting the worker takes ~0.2-2 s: it imports
    numpy, cv2 and PIL), call render() from one thread at a time, close() at the end."""

    in_process = False

    def __init__(
        self,
        *,
        timeout_s: float = 2.0,
        start_timeout_s: float = 30.0,
        fallback: bool = True,
        start_method: str = "spawn",
    ):
        self.timeout_s = float(timeout_s)
        self._fallback_ok = bool(fallback)
        self.fallback_reason = ""
        self._lock = threading.Lock()
        self._src = self._out = None  # SharedMemory
        self._proc = self._conn = None
        self._local = InProcessRenderer()
        ctx = mp.get_context(start_method)
        try:
            self._conn, child = ctx.Pipe()
            self._proc = ctx.Process(target=_worker, args=(child,), name="ramms-ui-render")
            self._proc.daemon = True
            self._proc.start()
            child.close()
            if not self._conn.poll(start_timeout_s) or self._conn.recv()[0] != "ready":
                raise TimeoutError(f"the worker did not start within {start_timeout_s:g} s")
        except Exception as exc:  # noqa: BLE001
            self._fail(f"worker start: {exc!r}")

    @property
    def alive(self) -> bool:
        """Whether frames are drawn in the worker (False: in-process, after a fallback)."""
        return self._proc is not None and self._proc.is_alive()

    def render(self, image, overlay: Overlay, *, bgr: bool, aspect=None, height=None) -> np.ndarray:
        """The frame render() makes (a new array), drawn in the worker."""
        with self._lock:
            if self._proc is None:
                return self._local.render(image, overlay, bgr=bgr, aspect=aspect, height=height)
            image = np.asarray(image)
            if image.dtype != np.uint8:
                raise ValueError(f"the source must be uint8, not {image.dtype}")
            layout = layout_for(image.shape, overlay, aspect=aspect, height=height)
            out_shape = (layout.height, layout.width, 3)
            # pickled here, so an overlay that can't be (a lambda layer) raises to the caller
            # instead of being taken for a dead worker
            request = pickle.dumps(
                ("render", image.shape, bool(bgr), overlay, aspect, height, out_shape)
            )
            try:
                self._ensure(image.nbytes, int(np.prod(out_shape)))
                np.ndarray(image.shape, np.uint8, buffer=self._src.buf)[...] = image
                self._call(request)
                return np.ndarray(out_shape, np.uint8, buffer=self._out.buf).copy()
            except _WorkerError:
                raise
            except Exception as exc:  # noqa: BLE001 -- the worker is gone or stuck
                self._fail(f"render: {exc!r}")
                return self._local.render(image, overlay, bgr=bgr, aspect=aspect, height=height)

    def close(self) -> None:
        """Stop the worker and free the shared memory. Safe to call twice."""
        with self._lock:
            self._stop_worker()
            self._free()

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

    def _call(self, msg) -> None:
        """Send a request (a tuple, or one already pickled) and wait for its reply."""
        self._conn.send_bytes(msg if isinstance(msg, bytes) else pickle.dumps(msg))
        if not self._conn.poll(self.timeout_s):
            raise TimeoutError(f"no answer from the worker within {self.timeout_s:g} s")
        reply = self._conn.recv()
        if reply[0] == "error":
            raise _WorkerError(reply[1])

    def _ensure(self, src_bytes: int, out_bytes: int) -> None:
        """Shared memory at least this big for the source and the frame (grown, never shrunk)."""
        from multiprocessing import shared_memory

        have = (self._src.size if self._src else 0, self._out.size if self._out else 0)
        if have[0] >= src_bytes and have[1] >= out_bytes:
            return
        src = shared_memory.SharedMemory(create=True, size=max(src_bytes, have[0], 1))
        out = shared_memory.SharedMemory(create=True, size=max(out_bytes, have[1], 1))
        try:
            self._call(("buffers", src.name, out.name))
        except BaseException:
            for shm in (src, out):
                shm.close()
                shm.unlink()
            raise
        self._free()
        self._src, self._out = src, out

    def _free(self) -> None:
        for shm in (self._src, self._out):
            if shm is not None:
                shm.close()
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        self._src = self._out = None

    def _stop_worker(self) -> None:
        proc, conn, self._proc, self._conn = self._proc, self._conn, None, None
        if conn is not None:
            try:
                conn.send(("close",))
            except Exception:  # noqa: BLE001 -- already gone
                pass
        if proc is not None:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
        if conn is not None:
            conn.close()

    def _fail(self, why: str) -> None:
        self._stop_worker()
        self._free()
        if not self._fallback_ok:
            raise RuntimeError(f"ProcessRenderer: {why}")
        self.fallback_reason = why
        _log.warning("ProcessRenderer: %s; drawing in-process from now on", why)


class _WorkerError(RuntimeError):
    """render() raised in the worker (a bug in a layer, a bad overlay): the traceback's text."""


def make_renderer(process: bool = True, **kwargs):
    """A ProcessRenderer (process=True; it falls back to in-process if its worker fails) or an
    InProcessRenderer."""
    return ProcessRenderer(**kwargs) if process else InProcessRenderer()
