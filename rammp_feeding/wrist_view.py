"""The wrist camera on the touchscreen while a bite is found and picked up (node.wrist_view): what the fork is going for.

Through the UI bridge's engine overlay, the path place_container uses on the same stack: frames as sensor_msgs/Image
(rgb8) published with the run's session token (RunUI.publish_overlay_image -> /engine_overlay/image_raw, forwarded by
the bridge's camera_stream_node to the screen's "Engine overlay camera"), and the feed opened and closed with
RunUI.show_overlay / hide_overlay (SetEngineOverlayVisible -> UE's OpenCameraFeed / CloseCameraFeed). The bridge has no
drawing primitives: the outlines and words are drawn into the frame here. Neither call touches the panel's
RequestUserInput goal (the accept/execute race of 0.8.18's retry), and the orchestrator closes the feed itself when
the action ends.

What the frame shows:
  looking   the live wrist view, "Looking for the food"
  aiming    at food_detect_start (the camera where perceive saw it): every piece outlined, the chosen one filled and
            ringed, "Going for this piece"
  any pose  where the tines will land (the target's point, projected from the arm's pose now) ringed, the tines' tip
            (utensil.tip_px) marked, a line between them; over the piece: "Over the piece", then going down:
            "Picking it up"
The engine only sets the state (WristView.look / aim / hide: no ROS call, no wait, nothing that can raise). One daemon
thread does the rest at node.wrist_view.rate_hz: the newest colour frame (never waited for), the arm's joints, the
drawing, the publish, the show and hide calls (the library's, fire and forget). Any failure there is logged once and
the view stops; the meal goes on."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rammp_feeding import scene
from rammp_feeding.config import cfg

log = logging.getLogger("rammp")

PIECE = (148, 163, 184)       # the other pieces' outlines
CHOSEN = (34, 197, 94)        # the chosen piece, the landing ring
TIP = (250, 204, 21)          # the tines' tip
BAR = (17, 24, 39)

LOOKING, AIMING, OVER, DOWN = "Looking for the food", "Going for this piece", "Over the piece", "Picking it up"


def on() -> bool:
    return bool(cfg.get("node.wrist_view.use", True))


def _font(px: int):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=px)
    except TypeError:                                    # (Pillow < 10.1)
        return ImageFont.load_default()


def image_msg(rgb: np.ndarray):
    """HxWx3 uint8 RGB -> sensor_msgs/Image, rgb8 (as place_container sends it)."""
    from sensor_msgs.msg import Image as ImageMsg
    h, w = rgb.shape[:2]
    return ImageMsg(height=int(h), width=int(w), encoding="rgb8", is_bigendian=0, step=int(w) * 3,
                    data=np.ascontiguousarray(rgb, np.uint8).tobytes())


def outlines(masks: list[np.ndarray]) -> np.ndarray:
    """Each mask's edge pixels (2 px wide), as one bool image."""
    out = None
    for m in masks:
        e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        e |= np.roll(e, 1, 0) | np.roll(e, 1, 1)
        out = e if out is None else out | e
    return out


class WristView:
    def __init__(self, ui, robot, arm, rate_hz: float | None = None, start: bool = True):
        V = cfg.get("node.wrist_view", {}) or {}
        self.ui, self.robot, self.arm = ui, robot, arm
        self.period = 1.0 / max(0.2, float(rate_hz if rate_hz is not None else V.get("rate_hz", 4.0)))
        self.over_m = float(V.get("over_xy_m", 0.008))
        self._lock = threading.Lock()
        self._state = dict(shown=False, caption=LOOKING, target=None, q0=None, pieces=None, chosen=None, down=False)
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
            self._state.update(caption=LOOKING, target=None, pieces=None, chosen=None, q0=None, down=False)
            self._want_shown = True
        self._wake.set()

    def aim(self, target: dict | None) -> None:
        """The piece chosen (perceive's target, with its _view when perception.perceive made it): drawn from now."""
        if not target:
            return
        v = target.get("_view")
        try:
            g = target["piece"]
            pt = np.array([g["xy"][0], g["xy"][1], g.get("height_z", g["top_z"])], float)
            masks = list(getattr(v, "masks", None) or [])
            ch = getattr(v, "chosen", None)
            others = outlines([m for i, m in enumerate(masks) if i != ch]) if masks else None
            chosen = masks[ch] if masks and ch is not None else None
            with self._lock:
                self._state.update(caption=AIMING, target=pt, q0=getattr(v, "q", None), pieces=others, chosen=chosen,
                                   chosen_edge=outlines([chosen]) if chosen is not None else None, down=False)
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
        self.hide()
        self._quit.set()
        self._wake.set()

    # ---- the thread
    def _fail(self, what: str, e: Exception) -> None:
        if not self._failed:
            log.warning("  wrist view: %s failed (%s: %s) -- the view stops, the meal goes on", what, type(e).__name__, e)
        self._failed = True

    def _run(self) -> None:
        while not self._quit.is_set() or self._is_shown:
            t0 = time.time()
            with self._lock:
                want = self._want_shown and not self._failed
            try:
                if want:
                    rgb = self._frame()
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
        im = np.array(rgb, np.uint8, copy=True)
        H, W = im.shape[:2]
        caption = s["caption"]
        tgt = s["target"]
        if tgt is not None:
            still = s["q0"] is not None and np.max(np.abs(np.subtract(q, s["q0"]))) < 0.5
            if still:                                          # the camera where perceive saw the pieces
                for m, col in ((s.get("pieces"), PIECE), (s.get("chosen_edge"), CHOSEN)):
                    if m is not None and m.shape == im.shape[:2]:
                        im[m] = col
                ch = s.get("chosen")
                if ch is not None and ch.shape == im.shape[:2]:
                    im[ch] = (0.65 * im[ch] + 0.35 * np.array(CHOSEN)).astype(np.uint8)
            else:
                tip = self.arm.tip(q)
                near = np.hypot(*(tip[:2] - tgt[:2])) < self.over_m
                if near and tip[2] < tgt[2] + 0.015:
                    s["down"] = True
                    with self._lock:
                        self._state["down"] = True
                caption = DOWN if s["down"] else OVER if near else AIMING
        self.caption = caption
        pil = Image.fromarray(im)
        dr = ImageDraw.Draw(pil)
        tu, tv = (float(v) for v in cfg.utensil.tip_px)
        if tgt is not None:
            o, Rc = scene.camera_pose(self.arm, q)
            p = Rc.T @ (tgt - o)
            if p[2] > 0.02:
                u, v = (float(x) for x in self.arm.cam.pixel(p))
                r = max(8.0, 0.012 * float(self.arm.cam.colour.fx) / float(p[2]))   # a 12 mm ring at the piece
                dr.line([(tu, tv), (u, v)], fill=CHOSEN, width=2)
                dr.ellipse([u - r, v - r, u + r, v + r], outline=CHOSEN, width=4)
                dr.line([(u - r - 6, v), (u + r + 6, v)], fill=CHOSEN, width=2)
                dr.line([(u, v - r - 6), (u, v + r + 6)], fill=CHOSEN, width=2)
        dr.ellipse([tu - 6, tv - 6, tu + 6, tv + 6], outline=TIP, width=3)
        bar = max(30, H // 10)
        dr.rectangle([0, 0, W, bar], fill=BAR)
        dr.text((12, bar // 2), caption, fill=(255, 255, 255), font=_font(int(bar * 0.6)), anchor="lm")
        return np.asarray(pil)
