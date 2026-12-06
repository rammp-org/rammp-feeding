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

With food_check.mask (on by default) the score is read only on the tines and round them: the tines are found in the
reference (tine_mask: darker than the table beside them, joined to the fingers' block), grown by ring_px, and a pixel
there has changed when no reference pixel within shift_px of it matches its colour (changed_in) -- the bowl and the
food moving in it farther out are left out, and a fork that turned a little in the fingers still matches. No tines
found: the box, as above. The thresholds are mask.food_min / mask.empty_max then.

  score >= food_min    -> food (True)
  score <= empty_max   -> empty (False)
  otherwise, or no reference this meal, the arm more than pose_tol_deg off the reference's joints, the camera not
  answering -> unsure (None)

Each check logs one line (score, verdict, time), writes the event fork_food and saves fork_food_<n>.jpg (the
reference's crop | this frame's | the changed pixels in magenta, x3) and the whole frame into the run record
(fork_food_reference.jpg: the reference's), for tuning from real runs.

Measured on Snorlax's wrist frames, 2026-12-05 (20 mm cheese cubes; the same pose as the reference), mask / box:
empty 0.000-0.021 / 0.000-0.001 (0.021: the fork slid in the fingers after two stabs; one shift for all scored it
0.12), a cube on the tines 0.52-0.64 / 0.17-0.21, a scrap left on a tine 0.18 / 0.023 (not known), a loose cube
20-35 px past the tips 0.000-0.021 / 0.025-0.106. Still the same pose only: the tines themselves stay as the
reference's on an empty fork almost anywhere (85-100 % of their pixels, at the delivery look too), but food often
sits past them without hiding them, and round them the background changes with the pose -- at the delivery look an
empty fork scored 0.40 and forks with a cube 0.17-0.54.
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
LAST: dict = {}                  # the last check's verdict and score (the label mode's event: engine bite_label)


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


def tine_mask(ref: np.ndarray, tip_px, blackhat: float, min_px: int, ring_px: int
              ) -> tuple[np.ndarray, np.ndarray, int] | None:
    """The fork's tines in the reference frame (at food_detect_start: the bright table behind them) and the region
    the score reads: (tines, region, block_row) as full-image masks, or None when the tines are not found (fewer than
    two, or under min_px pixels: the box's score is used instead). A tine: darker by blackhat (8-bit CIELAB L) than
    the brightest pixels along its row within 5 px each side, joined to the fingers' block (the first dark rows under
    the tips), at least 15 px. The region: the tines grown by ring_px each way, above the block -- the tines
    themselves (food over them hides them) and where food stabbed on them stands; the background farther out is
    left out (food moving in the bowl behind the fork)."""
    from scipy import ndimage as ndi
    H, W = ref.shape[:2]
    u, v = int(round(tip_px[0])), int(round(tip_px[1]))
    x1, y1, x2, y2 = max(0, u - 80), max(0, v - 50), min(W, u + 80), min(H, v + 35)
    L = _lab(ref[y1:y2, x1:x2])[..., 0]
    dark = np.median(L, 1) < 60.0                             # the block: whole rows dark
    below = np.where(dark & (np.arange(len(dark)) > v - y1 - 10))[0]
    block = int(below[0]) if len(below) else L.shape[0]
    m = (ndi.grey_closing(L, size=(1, 11)) - L) > blackhat
    m[max(0, block - 1):] = False
    m = ndi.binary_opening(m, structure=np.ones((3, 1)))
    lab_, n = ndi.label(m)
    tines = np.zeros_like(m)
    count = 0
    for i in range(1, n + 1):
        c = lab_ == i
        if c.sum() >= 15 and np.where(c)[0].max() >= block - 4:
            tines |= c
            count += 1
    if count < 2 or tines.sum() < min_px:
        return None
    T = np.zeros((H, W), bool)
    T[y1:y2, x1:x2] = tines
    yy, xx = np.mgrid[-ring_px:ring_px + 1, -ring_px:ring_px + 1]
    R = ndi.binary_dilation(T, structure=xx ** 2 + yy ** 2 <= ring_px ** 2)
    R[y1 + block:] = False
    return T, R, y1 + block


def changed_in(rgb: np.ndarray, ref: np.ndarray, region: np.ndarray, pixel_delta: float, shift_px: int
               ) -> tuple[float, np.ndarray, tuple[int, int, int, int]]:
    """As changed, over the region's pixels only (tine_mask): (score, changed mask of the region's bounding box, the
    box). A pixel changed: no reference pixel within shift_px of it (each way) within pixel_delta of its colour -- a
    match per pixel, not one shift for all, so a fork that turned or slid a few px in the fingers over a meal's stabs
    still matches (one shift for all: 0.12 on such an empty fork; per pixel: 0.02). The region's median lightness
    change taken out first."""
    ys, xs = np.where(region)
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    m = shift_px + 6
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
    a, b, Rg = _lab(rgb[Y1:Y2, X1:X2]), _lab(ref[Y1:Y2, X1:X2]), region[Y1:Y2, X1:X2]
    a[..., 0] -= np.median(a[Rg][:, 0] - b[Rg][:, 0])
    best = np.full(Rg.shape, np.inf, np.float32)
    for dy in range(-shift_px, shift_px + 1):
        for dx in range(-shift_px, shift_px + 1):
            d = a - np.roll(np.roll(b, dy, 0), dx, 1)
            np.minimum(best, np.sqrt(0.5 * d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2), out=best)
    hit = (best > pixel_delta) & Rg
    bx = (x1 - X1, y1 - Y1, x2 - X1, y2 - Y1)
    return float(hit[Rg].mean()), hit[bx[1]:bx[3], bx[0]:bx[2]], (x1, y1, x2, y2)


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
    """No reference (the fork put back, or a new pick: the grip moves a few mm, the tines with it); the wiggle's too."""
    _ref.clear()
    from rammp_feeding import fork_wiggle
    fork_wiggle.forget()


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
    tm = None
    if _mask_on():
        M = _cfg().mask
        try:
            tm = tine_mask(rgb, _tip_px(), float(M.blackhat), int(M.min_px), int(M.ring_px))
        except Exception as e:  # noqa: BLE001  (no mask: the box's score)
            log.info("  fork food: the tines' mask failed (%s: %s)", type(e).__name__, e)
        if tm is not None:
            _ref.update(tines=tm[0], region=tm[1], block_row=tm[2])
    d = out if out is not None else record.here()
    try:
        record.save_image(d, "fork_food_reference.jpg", rgb)
        if tm is not None:
            record.save_image(d, "fork_food_mask.png", (tm[0] * 255).astype(np.uint8))
        record.event("fork_food_reference", q=q, box=[x1, y1, x2, y2],
                     tine_px=int(tm[0].sum()) if tm is not None else None,
                     region_px=int(tm[1].sum()) if tm is not None else None)
    except Exception:  # noqa: BLE001          (the record is never in the way)
        pass
    log.info("  fork food: the empty fork's reference taken (%s)", "the tines' mask %d px, the region round them %d px"
             % (tm[0].sum(), tm[1].sum()) if tm is not None else "no tines' mask: the tine box %d,%d-%d,%d"
             % (x1, y1, x2, y2))
    return True


def wiggle_reference(robot, arm) -> bool:
    """This meal's empty fork wiggled (rammp_feeding/fork_wiggle.py): call it with the fork known empty at the kind of
    pose the checks will run at (the engine: food_detect_start right after the fork pick, the fork pointing down over
    the bowl). False (logged): every wiggle check this meal says unsure. Moves the arm (the turn, a few degrees)."""
    from rammp_feeding import fork_wiggle
    return fork_wiggle.take_reference(robot, arm)


def wiggle_check(robot, arm, where: str = "lift") -> tuple[str, int | None, str]:
    """Food on the fork by the wiggle, at any pose (the turn about a level axis through the camera): (verdict --
    fork_wiggle.FOOD / SMALL / EMPTY / UNSURE --, excess rigid px or None, why). where: a name for the log and the
    record. What to do with it: fork_wiggle.Tries (stabbed(), decide(verdict, xy))."""
    from rammp_feeding import fork_wiggle
    return fork_wiggle.check(robot, arm, where)


def _mask_on() -> bool:
    from rammp_feeding.config import cfg
    return bool(cfg.get("food_check.mask.use", False))


def check(robot, arm, out: Path | None = None, after: str | None = None) -> ForkFood:
    """Food on the fork. With food_check.nn.use: the learned check on one wrist frame, at any pose (_nn_check);
    otherwise, or with no model: one frame against this meal's empty reference (take_reference), the arm at
    food_detect_start. Never moves the arm. ForkFood(verdict FOOD / EMPTY / UNSURE, score, why); UNSURE whenever it
    cannot tell (see the module's doc) -- the caller keeps its old behaviour then."""
    t0 = time.time()
    if not on():
        return _done(ForkFood(UNSURE, None, "the check is off (food_check.use)"), None, None, out, t0, after)
    if _nn_on():
        return _nn_check(robot, arm, out, after, t0)
    return _done(*_mask_check(robot, arm), out, t0, after)


def _mask_check(robot, arm, rgb=None) -> tuple[ForkFood, np.ndarray | None, tuple | None]:
    """The reference's check (#49/#50): (ForkFood, the frame, (changed mask, box)) -- the frame and the mask None
    where it did not get that far. rgb: a frame already taken (else one is grabbed)."""
    if not has_reference():
        return ForkFood(UNSURE, None, "no empty reference this meal"), None, None
    F = _cfg()
    try:
        q = [float(v) for v in arm.q()]
        off = float(np.max(np.abs(np.subtract(q, _ref["q"]))))
        if off > float(F.pose_tol_deg):
            return ForkFood(UNSURE, None, "the arm is %.2f deg off the reference's joints (at most %.2f): not "
                            "at food_detect_start" % (off, float(F.pose_tol_deg))), None, None
        rgb = _grab(robot) if rgb is None else rgb
    except Exception as e:
        return ForkFood(UNSURE, None, "no frame (%s)" % e), None, None
    ringed = "region" in _ref and _mask_on()
    try:
        if ringed:
            M = F.mask
            s, mask, box = changed_in(rgb, _ref["rgb"], _ref["region"], float(F.pixel_delta), int(M.shift_px))
            v = judge(s, float(M.food_min), float(M.empty_max))
        else:
            s, mask, box = changed(rgb, _ref["rgb"], _tip_px(), [int(v) for v in F.box_px], float(F.pixel_delta),
                                   int(F.shift_px))
            v = judge(s)
    except Exception as e:  # noqa: BLE001
        return ForkFood(UNSURE, None, "the comparison failed (%s: %s)" % (type(e).__name__, e)), None, None
    what = "the tines and round them" if ringed else "the tines' box"
    why = {FOOD: what + " changed", EMPTY: what + " as the empty fork's", UNSURE: "between empty_max and food_min"}[v]
    return ForkFood(v, s, why + (" (mask)" if ringed else " (box)")), rgb, (mask, box)


# ---------------------------------------------------------------- the learned check (food_check.nn)
# A small classifier (MobileNetV3-small, ImageNet-initialised, trained on Blender renders of the fjork's tines with
# food composited over real wrist frames; tools/forkfood/) reads the crop round utensil.tip_px the crop log saves
# (food_check.nn.box_px, 160 x 160) resized to nn.input_px, through OpenCV's DNN module (no new runtime), and gives
# p(food). It does not need the meal's reference or a fixed pose. At food_detect_start with a reference the mask's
# verdict is the cross-check: the two disagreeing (both sure) is UNSURE; the net unsure and the mask sure is the mask's.
_nn: dict = {}


def _nn_on() -> bool:
    from rammp_feeding.config import cfg
    return bool(cfg.get("food_check.nn.use", False))


def _nn_path() -> Path:
    from rammp_feeding.config import cfg
    p = Path(str(cfg.get("food_check.nn.model", "models/forkfood.onnx")))
    return p if p.is_absolute() else Path(__file__).resolve().parent / p


def nn_net():
    """The ONNX model through cv2.dnn, loaded once (its path as configured)."""
    p = _nn_path()
    if _nn.get("path") != p:
        import cv2
        _nn.update(net=cv2.dnn.readNetFromONNX(str(p)), path=p)
    return _nn["net"]


def nn_crop(rgb: np.ndarray, tip_px=None, box_px=None) -> np.ndarray:
    """The crop the net reads: box_px (left, up, right, down) round tip_px, padded by edge pixels to its full size."""
    from rammp_feeding.config import cfg
    tip = _tip_px() if tip_px is None else tip_px
    le, up, ri, dn = [int(v) for v in (box_px or cfg.get("food_check.nn.box_px", [80, 110, 80, 50]))]
    u, v = int(tip[0]), int(tip[1])
    pad = max(le, up, ri, dn)
    big = np.pad(np.asarray(rgb)[..., :3], ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    return big[v - up + pad:v + dn + pad, u - le + pad:u + ri + pad]


_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def nn_score(rgb: np.ndarray, tip_px=None) -> tuple[float, np.ndarray]:
    """(p(food), the crop) for one RGB frame."""
    import cv2
    from rammp_feeding.config import cfg
    c = nn_crop(rgb, tip_px)
    n = int(cfg.get("food_check.nn.input_px", 128))
    x = cv2.resize(c, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
    net = nn_net()
    net.setInput(np.ascontiguousarray(x))
    p = float(np.asarray(net.forward()).ravel()[0])
    return p, c


def _nn_check(robot, arm, out: Path | None, after: str | None, t0: float) -> ForkFood:
    from rammp_feeding.config import cfg
    N = cfg.food_check.nn
    try:
        rgb = _grab(robot)
    except Exception as e:  # noqa: BLE001
        return _done(ForkFood(UNSURE, None, "no frame (%s) (nn)" % e), None, None, out, t0, after)
    try:
        p, crop = nn_score(rgb)
    except Exception as e:  # noqa: BLE001          (no model, no cv2: the reference's check, as without the net)
        log.info("  fork food: the net failed (%s: %s) -- the reference's check", type(e).__name__, e)
        return _done(*_mask_check(robot, arm, rgb), out, t0, after)
    v = judge(p, float(N.food_min), float(N.empty_max))
    m, _, shown = _mask_check(robot, arm, rgb) if has_reference() else (None, None, None)
    why = "p(food) %.3f" % p
    if m is not None and m.verdict != UNSURE:
        if v == UNSURE:
            v, why = m.verdict, why + ", unsure; the mask's %s (%.3f)" % (m.verdict, m.score)
        elif v != m.verdict:
            v, why = UNSURE, why + " says %s, the mask %s (%.3f): they disagree" % (v, m.verdict, m.score)
        else:
            why += ", the mask agrees (%.3f)" % m.score
    elif m is not None:
        why += " (the mask: %s)" % m.why
    r = _done(ForkFood(v, p, why + " (nn)"), rgb, shown, out, t0, after)
    from rammp_feeding import record
    d = out if out is not None else record.here()
    try:
        record.save_image(d, "fork_food_%d_nn.jpg" % (_n[0] + (0 if shown is not None else 1)), crop)
        if shown is None:
            _n[0] += 1
            record.save_image(d, "fork_food_%d_frame.jpg" % _n[0], rgb)
    except Exception:  # noqa: BLE001
        pass
    return r


def _done(r: ForkFood, rgb, shown, out: Path | None, t0: float, after: str | None = None) -> ForkFood:
    from rammp_feeding import record
    F = _cfg()
    T = F.nn if r.why.endswith("(nn)") else F.mask if r.why.endswith("(mask)") else F
    log.info("  fork food%s: %s (score %s; food >= %.3f, empty <= %.3f; %s) %.2f s", " after " + after if after else "",
             r.verdict.upper(), "%.3f" % r.score if r.score is not None else "-", float(T.food_min),
             float(T.empty_max), r.why, time.time() - t0)
    LAST.clear()
    LAST.update(after=after, verdict=r.verdict, score=r.score, why=r.why, t=time.time())
    record.event("fork_food", after=after, verdict=r.verdict, score=r.score, why=r.why, food_min=float(T.food_min),
                 empty_max=float(T.empty_max), mask=r.why.endswith("(mask)"), nn=r.why.endswith("(nn)"))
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
    if "region" in _ref and mask.shape == now.shape[:2]:   # (the masked crop: outside the region greyed, tines outlined)
        from scipy import ndimage as ndi
        R = _ref["region"][y1:y2, x1:x2]
        hit[~R] = (0.3 * hit[~R] + 0.7 * 128).astype(np.uint8)
        T = _ref["tines"][y1:y2, x1:x2]
        hit[T & ~ndi.binary_erosion(T)] = (47, 98, 232)
    hit[mask] = (0.4 * hit[mask] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
    ref = np.array(_ref["rgb"][y1:y2, x1:x2, :3])
    strip = np.concatenate([ref, now, hit], 1)
    record.save_image(d, name, Image.fromarray(strip).resize((3 * strip.shape[1], 3 * strip.shape[0])))


# ---------------------------------------------------------------- the tines' crops through a meal (food_check.log_crops)
# Real data for a learned check that works at any pose (the delivery look too): a crop round utensil.tip_px saved
# about twice a second through every meal into the run record (<session>/fork_crops/<n>.jpg) with one line each in
# fork_crops.jsonl -- the time, the arm's joints (deg), the engine's step and its message, and whether the engine
# thinks a piece is on the fork (holding: True from the stab, False after a bite felt, None not known) -- so the crops
# label themselves afterwards: empty from the fork pick to the stab, food from the stab to a felt bite, empty after it,
# not known round stops. A background thread, one frame it reads off the camera's latest (no waiting on the bus beyond
# a second), ~2 ms a crop; at most log_crops_max a meal; never in the way of the meal (every error swallowed, the
# record off: nothing at all).
import threading                                         # noqa: E402

_phase = {"step": None, "message": None}


def note_phase(step: str, message: str | None = None) -> None:
    """The engine's step now (engine.Feeding's step(), and deliver's sub-steps), for the crops' lines."""
    _phase.update(step=step, message=message)


def _crops_on() -> bool:
    from rammp_feeding.config import cfg
    return bool(cfg.get("food_check.log_crops", False))


class CropLog:
    """The meal's crop thread: start(robot, arm, holding, d) once the meal's session exists, stop() at the action's
    end. holding() -> the engine's belief (True / False / None)."""

    def __init__(self):
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.n = 0
        self.dir: Path | None = None

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, robot, arm, holding, d: Path | None) -> bool:
        try:
            return self._start(robot, arm, holding, d)
        except Exception as e:  # noqa: BLE001          (never in the way of the meal)
            log.info("  fork food: no tines' crops this meal (%s: %s)", type(e).__name__, e)
            return False

    def _start(self, robot, arm, holding, d: Path | None) -> bool:
        self.stop()
        if d is None or not _crops_on():
            return False
        from rammp_feeding.config import cfg
        try:
            self.dir = Path(d) / "fork_crops"
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False
        self.n = len(list(self.dir.glob("*.jpg")))      # (a meal's second start in one session: on from there)
        hz = max(0.1, float(cfg.get("food_check.log_crops_hz", 2.0)))
        box = [int(v) for v in cfg.get("food_check.log_crops_box", [80, 110, 80, 50])]
        cap = int(cfg.get("food_check.log_crops_max", 2400))
        q = int(cfg.get("food_check.log_crops_quality", 85))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(robot, arm, holding, 1.0 / hz, box, cap, q,
                                                                _tip_px()), name="fork_crops", daemon=True)
        self._thread.start()
        log.info("  fork food: the tines' crops logged at %.1f Hz (at most %d) to %s", hz, cap, self.dir)
        return True

    def stop(self) -> None:
        t = self._thread
        if t is not None:
            self._stop.set()
            t.join(timeout=2.0)
        self._thread = None

    def _run(self, robot, arm, holding, period, box, cap, quality, tip) -> None:
        import json
        from PIL import Image
        last = 0.0
        while not self._stop.is_set() and self.n < cap:
            t0 = time.time()
            try:
                t, rgb = robot.cameras["camera"].frame(after=last, wait_s=1.0)
                last = t
                try:
                    q = [round(float(v), 3) for v in arm.q()]
                except Exception:  # noqa: BLE001
                    q = None
                x1, y1, x2, y2 = _box(rgb.shape, tip, box)
                name = "%05d.jpg" % self.n
                Image.fromarray(np.ascontiguousarray(rgb[y1:y2, x1:x2, :3])).save(self.dir / name, quality=quality)
                try:
                    h = holding()
                except Exception:  # noqa: BLE001
                    h = None
                line = dict(file=name, t=round(t, 3), q=q, step=_phase["step"], message=_phase["message"],
                            holding=h, box=[x1, y1, x2, y2])
                with open(self.dir.parent / "fork_crops.jsonl", "a") as f:
                    f.write(json.dumps(line) + "\n")
                self.n += 1
            except Exception:  # noqa: BLE001          (a camera gap, a cancel, a full disk: the next tick)
                pass
            self._stop.wait(max(0.0, period - (time.time() - t0)))


crops = CropLog()
