"""Is there food on the fork? The bite loop's one call site for it (engine.Feeding._feed): after an approach stopped on
contact near the mouth (a bite taken early), after a presentation refused, and after no bite was felt in time -- the
arm back over the bowl (the retract done, at food_detect_start). Nothing else in the engine senses food on the fork
(force.py: a piece is far under the observer's noise).

    food_on_fork(robot, arm, after) -> True | False | None
        after   "early_bite" | "presentation_refused" | "no_bite": what just ended
        True    food seen on the fork: not a bite; the next Feed presents it again
        False   none on it: early_bite / no_bite counted as a bite taken; presentation_refused: the next Feed picks a
                new piece
        None    the check off (food_check.use), or unsure: as before (early_bite counted; presentation_refused: the
                user asked, Try again / New bite; no_bite: presented again)

It never moves the arm and never raises for a reason of its own. The check: one wrist-camera frame against this
meal's own frame of the empty fork, both at food_detect_start -- no SAM3, ~0.01 s of arithmetic on one frame.

The fork sits rigidly in the fingers and the wrist camera sees its tines at the same pixels from any pose; at
food_detect_start (the same joints every bite, within 0.04 deg on Snorlax) the table and bowl behind them are the same
too. So the empty reference is taken where the meal's bowl is found -- the arm at food_detect_start right after the
fork pick, the fork empty by definition (take_reference, engine._find_bowl) -- and check compares a box round the
tine tips (utensil.tip_px, food_check.box_px) in a fresh frame to it: the fraction of pixels whose colour moved more
than pixel_delta (CIELAB, the box's overall lightness change taken out, the best of small shifts for jitter) is the
score.

  score >= food_min    -> food (True)
  score <= empty_max   -> empty (False)
  otherwise, or no reference this meal, the arm more than pose_tol_deg off the reference's joints, the camera not
  answering -> unsure (None)

Each check logs one line (score, verdict, time), writes the event fork_food and saves fork_food_<n>.jpg (the
reference's crop | this frame's | the changed pixels in magenta, x3) and the whole frame into the run record
(fork_food_reference.jpg: the reference's), for tuning from real runs.

Measured on Snorlax's wrist frames, 2026-12-05 (20 mm cheese cubes; the same pose and grip as the reference):
empty 0.000-0.001, a cube on the tines 0.17-0.21, a torn scrap left on one tine 0.023 (unsure). Against a frame from
another pose the background alone scores 0.03-0.76: hence the joints check. Food moved about in the bowl behind the
tines would score too (not seen in the frames so far: the box sees the table in front of the bowl).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

log = logging.getLogger("rammp")

FOOD, EMPTY, UNSURE = "food", "empty", "unsure"


class ForkFood(NamedTuple):
    verdict: str                 # FOOD, EMPTY or UNSURE
    score: float | None          # the fraction of the tine box changed (None: not measured)
    why: str                     # one line, for the log and the panel's record


_ref: dict = {}                  # this meal's empty fork: rgb, q (joints, deg), t
_n = [0]


def _cfg():
    from rammp_feeding.config import cfg
    return cfg.food_check


def on() -> bool:
    """food_check.use: the check runs at all."""
    from rammp_feeding.config import cfg
    return bool(cfg.get("food_check.use", False))


def food_on_fork(robot, arm, after: str) -> bool | None:
    """Whether food is on the fork now (see the module's doc): check's verdict as True / False / None."""
    r = check(robot, arm, after=after)
    return {FOOD: True, EMPTY: False}.get(r.verdict)


def _box(shape, tip_px, box_px) -> tuple[int, int, int, int]:
    """The box round the tine tips: box_px = (left, up, right, down) px from tip_px, clipped to the image."""
    (u, v), (le, up, ri, dn) = tip_px, box_px
    H, W = shape[:2]
    return max(0, int(u - le)), max(0, int(v - up)), min(W, int(u + ri)), min(H, int(v + dn))


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB (D65) in 8-bit scale -- L 0-255, a and b in their own units -- blurred (sigma 1.5 px)."""
    from scipy.ndimage import gaussian_filter
    c = np.asarray(rgb[..., :3], dtype=np.float32) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169],
                        [0.019334, 0.119193, 0.950227]], np.float32).T / np.array([0.950456, 1.0, 1.088754], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    lab = np.stack([(116.0 * f[..., 1] - 16.0) * 2.55, 500.0 * (f[..., 0] - f[..., 1]),
                    200.0 * (f[..., 1] - f[..., 2])], -1)
    return np.stack([gaussian_filter(lab[..., i], 1.5) for i in range(3)], -1)


def changed(rgb: np.ndarray, ref: np.ndarray, tip_px, box_px, pixel_delta: float, shift_px: int
            ) -> tuple[float, np.ndarray, tuple[int, int, int, int]]:
    """(score, changed-pixel mask of the box, the box): the fraction of the box round the tips whose colour moved more
    than pixel_delta from the reference (CIELAB distance, lightness weighted 0.5, the box's median lightness change
    taken out), the least over shifts of the reference up to shift_px each way."""
    x1, y1, x2, y2 = _box(rgb.shape, tip_px, box_px)
    m = shift_px + 6                                    # (only the box and a margin converted: ~10 ms a check)
    X1, Y1 = max(0, x1 - m), max(0, y1 - m)
    a = _lab(rgb[Y1:y2 + m, X1:x2 + m])
    b = _lab(ref[Y1:y2 + m, X1:x2 + m])
    A = a[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
    H, W = b.shape[:2]
    x1, y1, x2, y2 = x1 - X1, y1 - Y1, x2 - X1, y2 - Y1
    best, mask = None, None
    for dy in range(-shift_px, shift_px + 1):
        for dx in range(-shift_px, shift_px + 1):
            if y1 + dy < 0 or x1 + dx < 0 or y2 + dy > H or x2 + dx > W:
                continue
            d = A - b[y1 + dy:y2 + dy, x1 + dx:x2 + dx]
            d[..., 0] -= np.median(d[..., 0])
            m = np.sqrt(0.5 * d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2) > pixel_delta
            s = float(m.mean())
            if best is None or s < best:
                best, mask = s, m
    return float(best), mask, (x1 + X1, y1 + Y1, x2 + X1, y2 + Y1)


def judge(score: float | None, food_min: float | None = None, empty_max: float | None = None) -> str:
    """The verdict for a score (the config's thresholds unless given)."""
    if score is None:
        return UNSURE
    F = _cfg() if food_min is None or empty_max is None else None
    food_min = float(F.food_min) if food_min is None else food_min
    empty_max = float(F.empty_max) if empty_max is None else empty_max
    return FOOD if score >= food_min else EMPTY if score <= empty_max else UNSURE


def _tip_px():
    from rammp_feeding.config import cfg
    return [float(v) for v in cfg.utensil.tip_px]


def _grab(robot) -> np.ndarray:
    _, rgb = robot.cameras["camera"].frame(after=time.time())
    return rgb


def forget() -> None:
    """No reference (the fork put back, or a new pick: the grip moves a few mm, the tines with it)."""
    _ref.clear()


def has_reference() -> bool:
    return "rgb" in _ref


def take_reference(robot, arm, out: Path | None = None) -> bool:
    """This meal's empty fork: one frame now, with the arm's joints. Call it with the fork known empty and the arm at
    food_detect_start, still (the engine: where the meal's bowl is found, right after the fork pick). Never moves;
    False (logged) when it could not."""
    forget()
    if not on():
        return False
    from rammp_feeding import record
    try:
        rgb = _grab(robot)
        q = [float(v) for v in arm.q()]
        x1, y1, x2, y2 = _box(rgb.shape, _tip_px(), [int(v) for v in _cfg().box_px])
    except Exception as e:  # noqa: BLE001     (a camera that does not answer: no reference, every check unsure)
        log.info("  fork food: no empty reference (%s: %s) -- every check this meal says not known",
                 type(e).__name__, e)
        return False
    _ref.update(rgb=np.array(rgb), q=q, t=time.time())
    try:
        record.save_image(out if out is not None else record.here(), "fork_food_reference.jpg", rgb)
        record.event("fork_food_reference", q=q, box=[x1, y1, x2, y2])
    except Exception:  # noqa: BLE001          (the record is never in the way)
        pass
    log.info("  fork food: the empty fork's reference taken (the tine box %d,%d-%d,%d)", x1, y1, x2, y2)
    return True


def check(robot, arm, out: Path | None = None, after: str | None = None) -> ForkFood:
    """Food on the fork, from one wrist frame against this meal's empty reference (take_reference). Never moves the
    arm; call it with the arm at food_detect_start and still. ForkFood(verdict FOOD / EMPTY / UNSURE, score, why);
    UNSURE whenever it cannot tell (see the module's doc) -- the caller keeps its old behaviour then."""
    t0 = time.time()
    if not on():
        return _done(ForkFood(UNSURE, None, "the check is off (food_check.use)"), None, None, out, t0, after)
    if not has_reference():
        return _done(ForkFood(UNSURE, None, "no empty reference this meal"), None, None, out, t0, after)
    F = _cfg()
    try:
        q = [float(v) for v in arm.q()]
        off = float(np.max(np.abs(np.subtract(q, _ref["q"]))))
        if off > float(F.pose_tol_deg):
            return _done(ForkFood(UNSURE, None, "the arm is %.2f deg off the reference's joints (at most %.2f): not "
                                  "at food_detect_start" % (off, float(F.pose_tol_deg))), None, None, out, t0, after)
        rgb = _grab(robot)
    except Exception as e:
        return _done(ForkFood(UNSURE, None, "no frame (%s)" % e), None, None, out, t0, after)
    try:
        s, mask, box = changed(rgb, _ref["rgb"], _tip_px(), [int(v) for v in F.box_px], float(F.pixel_delta),
                               int(F.shift_px))
    except Exception as e:  # noqa: BLE001
        return _done(ForkFood(UNSURE, None, "the comparison failed (%s: %s)" % (type(e).__name__, e)), None, None,
                     out, t0, after)
    v = judge(s)
    why = {FOOD: "the tines' box changed", EMPTY: "the tines' box as the empty fork's",
           UNSURE: "between empty_max and food_min"}[v]
    return _done(ForkFood(v, s, why), rgb, (mask, box), out, t0, after)


def _done(r: ForkFood, rgb, shown, out: Path | None, t0: float, after: str | None = None) -> ForkFood:
    from rammp_feeding import record
    F = _cfg()
    log.info("  fork food%s: %s (score %s; food >= %.3f, empty <= %.3f; %s) %.2f s", " after " + after if after else "",
             r.verdict.upper(), "%.3f" % r.score if r.score is not None else "-", float(F.food_min),
             float(F.empty_max), r.why, time.time() - t0)
    record.event("fork_food", after=after, verdict=r.verdict, score=r.score, why=r.why, food_min=float(F.food_min),
                 empty_max=float(F.empty_max))
    if rgb is not None and shown is not None:
        _n[0] += 1
        d = out if out is not None else record.here()
        try:
            _save(d, "fork_food_%d.jpg" % _n[0], rgb, *shown)
            record.save_image(d, "fork_food_%d_frame.jpg" % _n[0], rgb)
        except Exception:  # noqa: BLE001      (the record is never in the way)
            pass
    return r


def _save(d: Path | None, name: str, rgb, mask, box) -> None:
    """The reference's crop | this frame's | this frame's with the changed pixels in magenta (x3)."""
    if d is None:
        return
    from PIL import Image
    from rammp_feeding import record
    x1, y1, x2, y2 = box
    now = np.array(rgb[y1:y2, x1:x2, :3])
    hit = now.copy()
    hit[mask] = (0.4 * hit[mask] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
    ref = np.array(_ref["rgb"][y1:y2, x1:x2, :3])
    strip = np.concatenate([ref, now, hit], 1)
    record.save_image(d, name, Image.fromarray(strip).resize((3 * strip.shape[1], 3 * strip.shape[0])))
