"""The wrist camera on the touchscreen while a bite is found and picked up (node.wrist_view): what the fork goes for.

Through the UI bridge's engine overlay, the path place_container uses on the same stack: frames as sensor_msgs/Image
(rgb8) published with the run's session token (RunUI.publish_overlay_image -> /engine_overlay/image_raw, forwarded by
the bridge's camera_stream_node to the screen's "Engine overlay camera"), and the feed opened and closed with
RunUI.show_overlay / hide_overlay (SetEngineOverlayVisible -> UE's OpenCameraFeed / CloseCameraFeed). The bridge has no
drawing primitives: the outlines and words are drawn into the frame here. Neither call touches the panel's
RequestUserInput goal (the accept/execute race of 0.8.18's retry), and the orchestrator closes the feed itself when
the action ends.

Drawn as place_container's picker draws on the same screen (capabilities/place_container/table_view.py, the only
engine that burns graphics into an overlay frame): no words in the picture -- they go on the panel, as its own do --
the pieces SAM3 found tinted its green (RGB 40, 220, 90 at 0.45 over the image: "where it can go"), and where the
fork will go ringed in its yellow (RGB 255, 230, 60, 3 px: "where it will go"), a circle on the piece's top in the
world, projected, as its container outline is; 800 x 500 rgb8, framed on the bowl (node.wrist_view.crop) as its picker
is framed on the table. The panel says what is happening:
  Looking for the food    the live view (the bite's step text)
  Going for this piece    the pieces tinted while the camera is where perceive saw them, the ring on the chosen one
  Over the piece          the tines within over_xy_m of the target, level (the ring re-projected from the arm's pose)
  Picking it up           then gone down to its top (kept as it rises)
The first two are the engine's own step texts; the last two are sent from this view's thread with RunUI.moving (the
step texts' own call), never after close().
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
from PIL import Image, ImageDraw

from rammp_feeding import scene
from rammp_feeding.config import cfg

log = logging.getLogger("rammp")

GREEN = np.array([40.0, 220.0, 90.0])   # place_container table_view.GREEN, blended 0.55 image + 0.45 colour
RING = (255, 230, 60)                     # place_container table_view.RING, its with_ring width 3
RING_W = 3
SIZE = (800, 500)                         # place_container table_view.fuse's size (w, h)
# [joints, (centre px, half width px)]: the bowl framed at food_detect_start, from perceive's own bowl mask (kept for
# the next bite's first look: food_detect_start is the same pose each bite)
_STILL: list = []

LOOKING, AIMING, OVER, DOWN = "Looking for the food", "Going for this piece", "Over the piece", "Picking it up"


def on() -> bool:
    return bool(cfg.get("node.wrist_view.use", True))


def image_msg(rgb: np.ndarray):
    """HxWx3 uint8 RGB -> sensor_msgs/Image, rgb8 (as place_container sends it)."""
    from sensor_msgs.msg import Image as ImageMsg
    h, w = rgb.shape[:2]
    return ImageMsg(height=int(h), width=int(w), encoding="rgb8", is_bigendian=0, step=int(w) * 3,
                    data=np.ascontiguousarray(rgb, np.uint8).tobytes())


class WristView:
    def __init__(self, ui, robot, arm, rate_hz: float | None = None, start: bool = True):
        V = cfg.get("node.wrist_view", {}) or {}
        self.ui, self.robot, self.arm = ui, robot, arm
        self.period = 1.0 / max(0.2, float(rate_hz if rate_hz is not None else V.get("rate_hz", 4.0)))
        self.over_m = float(V.get("over_xy_m", 0.008))
        self.crop = bool(V.get("crop", True))
        self.margin = float(V.get("crop_margin", 0.35))
        self.ring_m = float(V.get("ring_radius_m", 0.012))
        try:
            self.rim_m = float(scene.workspace()["bowl_radius"])
        except Exception:  # noqa: BLE001  (no bowl read yet: the profile's)
            self.rim_m = float(cfg.get("bowl.rim_radius_m", 0.05) or 0.05)
        self._said = None                                      # (the last caption put on the panel from here)
        self._panel = threading.Lock()                         # (close() waits for a panel text in flight)
        self._lock = threading.Lock()
        self._state = dict(caption=LOOKING, target=None, q0=None, pieces=None, down=False)
        self._want_shown, self._is_shown = False, False
        self._quit = threading.Event()
        self._wake = threading.Event()
        self._failed = False
        self.frames = 0
        self.caption = None                                    # (the last frame's caption: the tests, the log)
        self._thread = threading.Thread(target=self._run, name="wrist_view", daemon=True)
        if start:                                              # (False: draw() alone, the tests)
            self._thread.start()

    # ---- the engine's side: state only, never waits, never raises
    def look(self) -> None:
        """Finding the food: the live view, shown."""
        with self._lock:
            self._state.update(caption=LOOKING, target=None, pieces=None, q0=None, down=False)
            self._said = LOOKING
            self._want_shown = True
        self._wake.set()

    def aim(self, target: dict | None, ring: bool = True) -> None:
        """The piece chosen (perceive's target, with its _view when perception.perceive made it): drawn from now.
        ring False (the poke's plan before the press): the pieces tinted, no ring yet -- the press rings it (aim)."""
        if not target:
            return
        v = target.get("_view")
        try:
            g = target["piece"]
            pt = np.array([g["xy"][0], g["xy"][1], g.get("height_z", g["top_z"])], float)
            masks = list(getattr(v, "masks", None) or [])
            pieces = np.logical_or.reduce(masks) if masks else None
            bowl = getattr(v, "bowl", None)
            if bowl is not None and bowl.any() and getattr(v, "q", None) is not None:
                vv, uu = np.nonzero(bowl)                      # (the camera at food_detect_start: the same each bite)
                c, half = np.array([uu.mean(), vv.mean()]), max(np.ptp(uu), np.ptp(vv)) / 2 * (1 + self.margin)
                _STILL[:] = [list(v.q), (c, half)]
            with self._lock:
                self._state.update(caption=AIMING if ring else LOOKING, target=pt, q0=getattr(v, "q", None),
                                   pieces=pieces, down=False, ring=bool(ring))
                self._said = AIMING if ring else LOOKING
                self._want_shown = True
        except Exception as e:  # noqa: BLE001  (a view that cannot be drawn: never the meal's problem)
            self._fail("aim", e)
        self._wake.set()

    def hide(self) -> None:
        """The arm leaves the bowl (the swing to the user): the feed closed."""
        with self._lock:
            self._want_shown = False
        self._wake.set()

    def close(self) -> None:
        """Before the swing: hidden, and no panel text from here after this returns (the delivery's own follow)."""
        with self._panel:
            self._quit.set()
        self.hide()

    # ---- the thread
    def _fail(self, what: str, e: Exception) -> None:
        if not self._failed:
            log.warning("  wrist view: %s failed (%s: %s) -- the view stops, the meal goes on", what,
                        type(e).__name__, e)
        self._failed = True

    def _run(self) -> None:
        while not self._quit.is_set() or self._is_shown:
            t0 = time.time()
            with self._lock:
                want = self._want_shown and not self._failed
            try:
                if want:
                    rgb = self._frame()
                    self._say()
                    if rgb is not None and self.ui.publish_overlay_image(image_msg(rgb)):
                        self.frames += 1
                        if not self._is_shown:                  # (a frame first: the feed has one when it opens)
                            self.ui.show_overlay()
                            self._is_shown = True
                            log.info("  wrist view: shown on the screen (node.wrist_view)")
                elif self._is_shown:
                    self.ui.hide_overlay()
                    self._is_shown = False
                    log.info("  wrist view: hidden (%d frames sent)", self.frames)
            except Exception as e:  # noqa: BLE001
                self._fail("a frame", e)
                if self._is_shown:
                    try:
                        self.ui.hide_overlay()
                    except Exception:  # noqa: BLE001
                        pass
                    self._is_shown = False
            if self._quit.is_set() and not self._is_shown:
                break
            self._wake.wait(max(0.0, self.period - (time.time() - t0)))
            self._wake.clear()

    def _say(self) -> None:
        """Over the piece / Picking it up on the panel, as the step texts are put there (RunUI.moving), once each."""
        cap = self.caption
        if cap not in (OVER, DOWN) or cap == self._said:
            return
        with self._panel:
            if self._quit.is_set():
                return
            self._said = cap
            self.ui.moving(cap, 0.25, "acquire")
        log.info("  wrist view: %s", cap)

    def _frame(self) -> np.ndarray | None:
        cam = self.robot.cameras["camera"]
        c = getattr(cam, "colour", None)
        if isinstance(c, tuple):                               # (the ROS camera: its newest frame, never waited for)
            from rammp_feeding.ros import image_array
            rgb = image_array(c[1])
        elif c is None and hasattr(cam, "cv"):
            return None
        else:
            rgb = cam.frame(after=0.0, wait_s=0.2)[1]
        q = self.robot.joints()
        with self._lock:
            s = dict(self._state)
        return self.draw(rgb, q, s)

    def draw(self, rgb: np.ndarray, q, s: dict) -> np.ndarray:
        """The frame as the screen gets it (SIZE): the pieces tinted while the camera is where perceive saw them, the
        ring where the fork goes, framed on the bowl; self.caption what the panel should say."""
        im = np.array(rgb, np.uint8, copy=True)
        H, W = im.shape[:2]
        caption = s["caption"]
        tgt = s["target"]
        o, Rc = scene.camera_pose(self.arm, q)
        if tgt is not None:
            still = s["q0"] is not None and np.max(np.abs(np.subtract(q, s["q0"]))) < 0.5
            m = s.get("pieces")
            if still and m is not None and m.shape == im.shape[:2]:  # (the camera where perceive saw the pieces)
                im[m] = (0.55 * im[m] + 0.45 * GREEN).astype(np.uint8)
            if not still:
                tip = self.arm.tip(q)
                near = np.hypot(*(tip[:2] - tgt[:2])) < self.over_m
                if near and tip[2] < tgt[2] + 0.015:
                    s["down"] = True
                    with self._lock:
                        self._state["down"] = True
                caption = DOWN if s["down"] else OVER if near else AIMING
        self.caption = caption
        box = self._frame_box(q, o, Rc, W, H, tgt) if self.crop else (0.0, 0.0, float(W), float(H))
        x0, y0, x1, y1 = box
        out = Image.fromarray(im).resize(SIZE, Image.BILINEAR, box=box)
        if tgt is not None and s.get("ring", True):            # the ring: a circle on the piece's top, projected
            a = np.linspace(0.0, 2 * np.pi, 72)
            P = np.stack([tgt[0] + self.ring_m * np.cos(a), tgt[1] + self.ring_m * np.sin(a), np.full_like(a, tgt[2])])
            pc = Rc.T @ (P - o[:, None])
            if (pc[2] > 0.02).all():
                u, v = self.arm.cam.pixel(pc)
                sx, sy = SIZE[0] / (x1 - x0), SIZE[1] / (y1 - y0)
                pts = [(float((uu - x0) * sx), float((vv - y0) * sy)) for uu, vv in zip(u, v)]
                ImageDraw.Draw(out).line(pts, fill=RING, width=RING_W, joint="curve")
        return np.asarray(out)

    def _frame_box(self, q, o, Rc, W, H, tgt) -> tuple[float, float, float, float]:
        """The part of the frame shown (SIZE's shape, inside the frame), place_container's picker framed on its table:
        at food_detect_start the bowl as perceive's SAM3 mask had it (this bite's or the last), grown by crop_margin;
        moved off it, a circle of the bowl's rim radius (grown the same) round where the fork goes, projected from the
        pose now (the meal's reading of the bowl's place is too rough to frame on: 1-4 cm on 2026-12-06); else, and
        where that would fill the frame anyway, the whole frame."""
        full = (0.0, 0.0, float(W), float(H))
        ar = SIZE[0] / SIZE[1]
        if _STILL and np.max(np.abs(np.subtract(q, _STILL[0]))) < 0.5:
            (cx, cy), half = _STILL[1]
            bw, bh = 2 * half, 2 * half
        elif tgt is not None:
            a = np.linspace(0.0, 2 * np.pi, 36, endpoint=False)
            R = self.rim_m * (1.0 + self.margin)
            P = np.stack([tgt[0] + R * np.cos(a), tgt[1] + R * np.sin(a), np.full_like(a, tgt[2])])
            pc = Rc.T @ (P - o[:, None])
            if not (pc[2] > 0.02).all():
                return full
            u, v = self.arm.cam.pixel(pc)
            cx, cy, bw, bh = float(u.mean()), float(v.mean()), float(np.ptp(u)), float(np.ptp(v))
        else:
            return full
        bw, bh = max(bw, bh * ar), max(bh, bw / ar)
        if bw >= W or bh >= H:
            return full
        cx = min(max(float(cx), bw / 2), W - bw / 2)
        cy = min(max(float(cy), bh / 2), H - bh / 2)
        return (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
