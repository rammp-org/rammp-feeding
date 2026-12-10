"""The wrist camera on the touchscreen while a bite is found and picked up (node.wrist_view): what the fork goes for.

Through the UI bridge's engine overlay, the path place_container uses on the same stack: frames as sensor_msgs/Image
(rgb8) published with the run's session token (RunUI.publish_overlay_image -> /engine_overlay/image_raw, forwarded by
the bridge's camera_stream_node to the screen's "Engine overlay camera"), and the feed opened and closed with
RunUI.show_overlay / hide_overlay (SetEngineOverlayVisible -> UE's OpenCameraFeed / CloseCameraFeed). The bridge has no
drawing primitives: the outlines and words are drawn into the frame here. Neither call touches the panel's
RequestUserInput goal (the accept/execute race of 0.8.18's retry), and the orchestrator closes the feed itself when
the action ends.

Drawn in RAMMS's look (meal_view.Outlines, the demo's UI toolkit): while the camera is where perceive saw them, every
piece SAM3 found outlined in blue (its texture and colour left as the camera sees them), the one the fork goes for
outlined in gold with a soft glow; once the camera moves (the masks no longer fit the picture), where the fork lands
ringed in gold, a circle on the piece's top in the world, projected. No words in the picture -- they go on the panel --
but for the piece choice's countdown (node.wrist_view.choose_s; piece_choice.py: a slim bar at the picture's foot and
its pill). 800 x 500 rgb8, framed on the bowl (node.wrist_view.crop) as place_container's picker is framed on the
table. The panel says what is happening:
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

GREEN = np.array([40.0, 220.0, 90.0])   # (before 0.8.72: the pieces tinted place_container's green)
RING = (0xF4, 0xB2, 0x31)                 # the toolkit's ROLE_SELECTED (ACCENT_YELLOW): where the fork lands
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
        self._state = dict(caption=LOOKING, target=None, q0=None, pieces=None, down=False, shapes=None, masks=None,
                           chosen=None, choose=None, foot=None)
        self._box = None                                       # (the last frame's source box: piece_at's mapping)
        self._t0 = time.monotonic()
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
            self._state.update(caption=LOOKING, target=None, pieces=None, q0=None, down=False, shapes=None, masks=None,
                               chosen=None, choose=None, foot=None)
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
            shapes = _shapes(v, masks)                         # (each piece's outline, made once a look)
            bowl = getattr(v, "bowl", None)
            if bowl is not None and bowl.any() and getattr(v, "q", None) is not None:
                vv, uu = np.nonzero(bowl)                      # (the camera at food_detect_start: the same each bite)
                c, half = np.array([uu.mean(), vv.mean()]), max(np.ptp(uu), np.ptp(vv)) / 2 * (1 + self.margin)
                _STILL[:] = [list(v.q), (c, half)]
            with self._lock:
                self._state.update(caption=AIMING if ring else LOOKING, target=pt, q0=getattr(v, "q", None),
                                   pieces=pieces, down=False, ring=bool(ring), shapes=shapes, masks=masks,
                                   chosen=getattr(v, "chosen", None) if ring else None)
                self._said = AIMING if ring else LOOKING
                self._want_shown = True
        except Exception as e:  # noqa: BLE001  (a view that cannot be drawn: never the meal's problem)
            self._fail("aim", e)
        self._wake.set()

    def choosing(self, fraction: float | None, text: str = "") -> None:
        """The piece choice's countdown on the picture (piece_choice.py): fraction of choose_s gone, its words; None:
        no countdown."""
        with self._lock:
            self._state["choose"] = None if fraction is None else (float(fraction), str(text))
        self._wake.set()

    def foot(self, hints=(), countdown=None) -> None:
        """The stick's hints (or a hold's countdown: (text, fraction)) in a band at the picture's foot, while the bite's
        question takes the stick (bite_choice.py); () and None: none."""
        with self._lock:
            self._state["foot"] = (tuple(hints), countdown) if hints or countdown is not None else None
        self._wake.set()

    def piece_at(self, tap_point, image_size) -> int | None:
        """The piece (its index in the look's ranked pieces) under a tap on the last frame sent (tap_point in the
        pixels of image_size, as the bridge sends an image_tapped): the smallest mask holding it, else the nearest
        within a fingertip; None on nothing, or with no pieces shown."""
        from rammp_feeding.ramms_ui_tools.taps import TAP_RADIUS_PX, pick_mask
        with self._lock:
            masks, box = self._state.get("masks"), self._box
        if not masks or box is None:
            return None
        x0, y0, x1, y1 = box
        sx = SIZE[0] / float(image_size[0]) if image_size and image_size[0] else 1.0
        sy = SIZE[1] / float(image_size[1]) if image_size and image_size[1] else 1.0
        u = x0 + float(tap_point[0]) * sx * (x1 - x0) / SIZE[0]
        v = y0 + float(tap_point[1]) * sy * (y1 - y0) / SIZE[1]
        radius = TAP_RADIUS_PX * (SIZE[1] / 720.0) * (x1 - x0) / SIZE[0]
        got = pick_mask([_M(m) for m in masks], (u, v), radius)
        return got.index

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
        still = False
        if tgt is not None:
            still = s["q0"] is not None and np.max(np.abs(np.subtract(q, s["q0"]))) < 0.5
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
        with self._lock:
            self._box = box
        out = Image.fromarray(im).resize(SIZE, Image.BILINEAR, box=box)
        shapes = s.get("shapes")
        drawn = False
        if still and shapes and s.get("masks") and s["masks"][0].shape == im.shape[:2]:
            out = np.array(out)                                # (the camera where perceive saw the pieces: outlines)
            drawn = self._outlines(out, box, (W, H), shapes, s.get("chosen"), s.get("choose"), s.get("foot"))
            out = Image.fromarray(out)
        if tgt is not None and s.get("ring", True) and not drawn:   # the ring: a circle on the piece's top, projected
            a = np.linspace(0.0, 2 * np.pi, 72)
            P = np.stack([tgt[0] + self.ring_m * np.cos(a), tgt[1] + self.ring_m * np.sin(a), np.full_like(a, tgt[2])])
            pc = Rc.T @ (P - o[:, None])
            if (pc[2] > 0.02).all():
                u, v = self.arm.cam.pixel(pc)
                sx, sy = SIZE[0] / (x1 - x0), SIZE[1] / (y1 - y0)
                pts = [(float((uu - x0) * sx), float((vv - y0) * sy)) for uu, vv in zip(u, v)]
                ImageDraw.Draw(out).line(pts, fill=RING, width=RING_W, joint="curve")
        return np.asarray(out)

    def _outlines(self, out: np.ndarray, box, src, shapes, chosen, choose, foot=None) -> bool:
        """The pieces outlined on the frame (meal_view.Outlines: blue, the chosen one gold), the choice's countdown
        under them. True when drawn."""
        from rammp_feeding import meal_view
        from rammp_feeding.ramms_ui_tools.canvas import Canvas
        from rammp_feeding.ramms_ui_tools.frame import Layout
        from rammp_feeding.ramms_ui_tools.progress import IMAGE, ProgressBar
        W, H = SIZE
        layout = Layout(width=W, height=H, title_h=0, info_h=0, area=(0, 0, W, H), shown=(0, 0, W, H),
                        region=tuple(float(v) for v in box), src_size=(int(src[0]), int(src[1])))
        k = chosen if chosen is not None and 0 <= int(chosen) < len(shapes) else None
        c = Canvas(out, False)
        meal_view.Outlines(shapes=tuple(shapes), selected=k, t=time.monotonic() - self._t0, width=4.0,
                           show_labels=False, sparkle=choose is not None or foot is not None).draw(c, layout)
        if foot is not None:
            meal_view.FootBand(foot[0], foot[1]).draw(c, layout)
        elif choose is not None:
            ProgressBar(float(choose[0]), str(choose[1]), place=IMAGE).draw(c, layout)
        return True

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


class _M:
    """A mask as taps.pick_mask reads one."""

    def __init__(self, m):
        self.mask, self.area = m, int(np.count_nonzero(m))


def _shapes(v, masks) -> list | None:
    """The look's pieces as outlines (taps.Shape), made once per look and kept on its View."""
    if not masks:
        return None
    got = getattr(v, "_shapes", None)
    if got is not None and len(got) == len(masks):
        return got
    from rammp_feeding.meal_view import shape_for
    got = []
    for m in masks:
        vv, uu = np.nonzero(m)
        box = (float(uu.min()), float(vv.min()), float(uu.max() + 1), float(vv.max() + 1)) if len(uu) else None
        got.append(shape_for(m, box) if box is not None else shape_for(None, (0, 0, 1, 1)))
    try:
        v._shapes = got
    except AttributeError:
        pass
    return got
