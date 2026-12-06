"""Is there food on the fork, right after the pick-up (food_check.wiggle): the wrist turned a few degrees and back, the
wrist camera's frames taken at its full rate meanwhile, and what stayed put in the image past the tine tips compared
with the same on this meal's empty fork.

The wrist camera is fixed to the wrist and looks along the fork: the tines and anything stuck on them sit at the same
pixels whatever the arm does, while everything behind them moves when the wrist turns. So, in the frames of a small
turn, an edge past the tips that does not move is on the fork: food, or the tines themselves. The tines' own edges
are known from this meal's empty fork, wiggled the same way right after the fork pick (take_reference: the arm at
food_detect_start, the fork empty by definition); edges that stay put beyond those are food.

    the turn   about an axis through the camera's optical centre (not the tines: the bowl's pieces just behind the
               tips would barely move; not the camera's own axis: the background near the tips would barely move),
               perpendicular to the camera's axis: the world's vertical where the camera looks within 45 deg of level
               (after the scoop's turn the fork is level and stays level), else the level axis across the camera's
               view (the fork pointing down: it tips by the amplitude). amplitude_deg out and back as a raised cosine,
               at frequency_hz as asked -- the arm's own speed and acceleration caps (motion.joint_speed_cap_dps,
               motion.joint_accel_dps2: 45 deg/s^2) stretch it, and they do: 4 deg out and back takes ~1.3 s on
               Snorlax, not 0.5 s (2 Hz at 4 deg would need ~630 deg/s^2). Checked before it moves: continuous IK,
               every limited joint at least joint_margin_deg from its limit, the arm's own world checks; refused (the
               verdict unsure, nothing moved) otherwise. Guarded by the torque step at guards.torque_step_nm.free_space
               (every planned move's: the recorded transits of 2026-12-05 stepped at most 3.5 N.m)
    capture    a thread reading the camera's newest frame after the last one it got (Camera.frame(after=...)), from
               just before the turn to just after it: every frame the camera delivers (15 fps); a late or dropped
               frame shows as a gap in the arrival times (counted, logged) and only makes that pair's motion bigger
    motion     per consecutive pair, how far the background moved (px): phase correlation over the frame with the tines'
               region and the fingers' block masked out; where the background has too little texture to read, the
               turn's own angle between the frames' arrival times times the focal length. Pairs that moved at least
               gate_px are the ones scored; fewer than min_pairs of them: unsure
    score      per pixel and moving pair, |frame difference| / gradient: about how many px the edge there moved; an edge
               (median gradient over gmin) that moved under rigid_px_per_frame (median over the moving pairs) is
               rigid. Excess: rigid pixels in the box past the tips (box_px round utensil.tip_px) that are not within
               ref_dilate_px of the empty reference's rigid pixels (the grip moves the tines a few px between picks)
    verdict    excess <= empty_max_px: empty; under small_max_px: small (a scrap, or a piece low on the tines);
               else food. No reference, too little motion, the turn refused or the camera failing: unsure (the
               caller carries on as before). The engine (Feeding._pick_checked): empty -> another piece stabbed,
               small -> one more stabbed onto it

Every call saves into the run record (wiggle_<n>_<kind>/): the frames (frame_<k>.jpg), the rigid map, the excess map,
a contact strip (the mean | rigid | the reference's | excess), and wiggle.json (verdict, score, the per-pair motion,
the frames' arrival gaps, the turn's timing); one log line; the events fork_wiggle, and the engine's food_check (after
"lift").

Measured offline on 2026-12-05/06 frames (tests/unit_fork_wiggle.py; the analysis with the robot evidence): with the
background moving >= 2 px/frame over >= 7 pairs, an empty fork 0 excess px (both bags' approaches, three empty
stabs of a seated meal), a cube 389-1139 (bags' transits), a piece sitting low on the tines 9-154 (2 Hz crops of a
meal's lift, the weakest case; firm pieces there 86-154). Hence empty_max_px 3 (that piece never reads empty)
and small_max_px 60 (it reads small, the firm pieces food). No full-rate frames exist yet at the lift's end with the
level fork: tune both from the run record's wiggle_<n>_check/wiggle.json.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("rammp")

FOOD, SMALL, EMPTY, UNSURE = "food", "small", "empty", "unsure"


class Refused(Exception):
    """The turn cannot run from here (no continuous IK, a joint near its limit, the arm's world checks): nothing
    moved."""


_ref: dict = {}                  # this meal's empty fork, wiggled: rigid (bool, full image), tip_px, t
_n = [0]


def _W():
    from rammp_feeding.config import cfg
    return cfg.food_check.wiggle


def on() -> bool:
    """food_check.use and food_check.wiggle.use: the check after the pick-up runs."""
    from rammp_feeding.config import cfg
    return bool(cfg.get("food_check.use", False)) and bool(cfg.get("food_check.wiggle.use", False))


def forget() -> None:
    _ref.clear()


def has_reference() -> bool:
    return "rigid" in _ref


# ------------------------------------------------------------------ the image side (pure: tests/unit_fork_wiggle.py)
def gray(rgb) -> np.ndarray:
    a = np.asarray(rgb)
    if a.ndim == 2:
        return a.astype(np.float32)
    a = a[..., :3].astype(np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def roi_box(shape, tip_px, box_px) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2): box_px = (left, up, right, down) px round tip_px, clipped to the image."""
    (u, v), (le, up, ri, dn) = tip_px, box_px
    H, W = shape[:2]
    return max(0, int(u - le)), max(0, int(v - up)), min(W, int(u + ri)), min(H, int(v + dn))


def shift(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """(px moved from a to b, confidence) by phase correlation over mask's pixels (the rest set to their mean),
    a Hann window, half resolution. Confidence: the peak over the correlation surface's spread (~>8: textured)."""
    a, b, m = a[::2, ::2], b[::2, ::2], mask[::2, ::2]
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32) * m
    fa = np.fft.rfft2((a - a[m].mean()) * win)
    fb = np.fft.rfft2((b - b[m].mean()) * win)
    x = fa.conj() * fb
    r = np.fft.irfft2(x / (np.abs(x) + 1e-6), s=a.shape)
    k = int(np.argmax(r))
    dy, dx = np.unravel_index(k, r.shape)
    dy = dy - r.shape[0] if dy > r.shape[0] // 2 else dy
    dx = dx - r.shape[1] if dx > r.shape[1] // 2 else dx
    conf = float((r.max() - r.mean()) / (r.std() + 1e-9))
    return 2.0 * math.hypot(float(dx), float(dy)), conf


def bg_mask(shape, roi) -> np.ndarray:
    """The background: the frame without the box past the tips (grown 30 px) and the fingers' block (every row from
    the box's bottom down)."""
    H, W = shape[:2]
    x1, y1, x2, y2 = roi
    m = np.ones((H, W), bool)
    m[max(0, y1 - 30):, max(0, x1 - 30):min(W, x2 + 30)] = False
    m[y2:, :] = False
    return m


def motion(grays: list, roi, conf_min: float) -> tuple[list, list]:
    """Per consecutive pair: (px the background moved, or None where it could not be read; the confidences)."""
    m = bg_mask(grays[0].shape, roi)
    px, cf = [], []
    for a, b in zip(grays, grays[1:]):
        d, c = shift(a, b, m)
        px.append(d if c >= conf_min else None)
        cf.append(c)
    return px, cf


def _grad(g: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi
    return np.hypot(ndi.sobel(g, 1), ndi.sobel(g, 0))      # (8 x the per-pixel slope)


def rigid_map(grays: list, pairs: list, roi, gmin: float, vmax: float) -> np.ndarray:
    """Rigid edges in and round the box (full-image bool): blurred 1.5 px; per moving pair (i, i+1), |difference| /
    (gradient / 8 + 0.5) ~ px moved; median over the pairs < vmax, and the median gradient > gmin."""
    from scipy import ndimage as ndi
    H, W = grays[0].shape
    x1, y1, x2, y2 = roi
    pad = 12
    X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    use = sorted({i for p in pairs for i in p})
    g = {i: ndi.gaussian_filter(grays[i][Y1:Y2, X1:X2], 1.5) for i in use}
    G = {i: _grad(g[i]) for i in use}
    v = np.median(np.stack([np.abs(g[j] - g[i]) / (0.5 * (G[i] + G[j]) / 8.0 + 0.5) for i, j in pairs]), 0)
    Gm = np.median(np.stack([G[i] for i in use]), 0)
    out = np.zeros((H, W), bool)
    out[Y1:Y2, X1:X2] = (v < vmax) & (Gm > gmin)
    return out


def excess(rigid: np.ndarray, ref_rigid: np.ndarray, roi, dilate_px: int) -> tuple[int, np.ndarray]:
    """(count, map): rigid pixels in the box not within dilate_px of the reference's (a 3 x 3 opening drops single
    pixels)."""
    from scipy import ndimage as ndi
    near = ndi.binary_dilation(ref_rigid, structure=np.ones((2 * dilate_px + 1,) * 2, bool))
    ex = ndi.binary_opening(rigid & ~near, structure=np.ones((3, 3), bool))
    x1, y1, x2, y2 = roi
    box = np.zeros_like(ex)
    box[y1:y2, x1:x2] = True
    ex &= box
    return int(ex.sum()), ex


def judge(n_excess: int | None, n_moving: int, has_ref: bool, W=None) -> tuple[str, str]:
    W = W or _W()
    if not has_ref:
        return UNSURE, "no wiggled reference of the empty fork this meal"
    if n_moving < int(W.min_pairs):
        return UNSURE, "the background moved >= %.1f px on %d frame pairs (at least %d): too little to tell" % (
            float(W.gate_px), n_moving, int(W.min_pairs))
    if n_excess <= int(W.empty_max_px):
        return EMPTY, "nothing past the tips stayed put beyond the empty fork's (%d px)" % n_excess
    if n_excess < int(W.small_max_px):
        return SMALL, "%d px past the tips stayed put: a small piece (under small_max_px %d)" % (
            n_excess, int(W.small_max_px))
    return FOOD, "%d px past the tips stayed put beyond the empty fork's" % n_excess


def analyse(frames: list, times: list, predicted_px=None, W=None, tip_px=None, ref_rigid=None) -> dict:
    """The frames of one wiggle -> {rigid, pairs (scored), px (per pair, measured or predicted), excess, ...}. Pure:
    the same on the robot and on recorded frames. predicted_px(t0, t1): the turn's own px between two times (or
    None)."""
    W = W or _W()
    tip = tip_px if tip_px is not None else _tip_px()
    grays = [gray(f) for f in frames]
    roi = roi_box(grays[0].shape, tip, [int(v) for v in W.box_px])
    px, cf = motion(grays, roi, float(W.conf_min)) if len(grays) > 1 else ([], [])
    src = []
    for k, d in enumerate(px):
        if d is None and predicted_px is not None:
            px[k] = predicted_px(times[k], times[k + 1])
            src.append("turn")
        else:
            src.append("image" if d is not None else "none")
    pairs = [(k, k + 1) for k, d in enumerate(px) if d is not None and d >= float(W.gate_px)]
    out = dict(roi=roi, px=px, conf=cf, src=src, pairs=pairs, n_moving=len(pairs), rigid=None, excess=None,
               excess_map=None)
    if pairs:
        out["rigid"] = rigid_map(grays, pairs, roi, float(W.gmin), float(W.rigid_px_per_frame))
        if ref_rigid is not None:
            out["excess"], out["excess_map"] = excess(out["rigid"], ref_rigid, roi, int(W.ref_dilate_px))
    return out


def _tip_px():
    from rammp_feeding.config import cfg
    return [float(v) for v in cfg.utensil.tip_px]


# ------------------------------------------------------------------ the turn
def axis_for(Rc: np.ndarray, mode: str) -> np.ndarray:
    """The turn's axis (base frame, unit) for the camera's orientation Rc (base <- optical): see the module's doc."""
    z = Rc[:, 2]
    up = np.array([0.0, 0.0, 1.0])
    level = abs(math.degrees(math.asin(max(-1.0, min(1.0, float(z @ up)))))) < 45.0
    if mode == "vertical" or (mode == "auto" and level):
        return up
    if mode not in ("auto", "horizontal"):
        raise ValueError("food_check.wiggle.axis is auto, vertical or horizontal, not %r" % mode)
    a = np.cross(up, z)
    if np.linalg.norm(a) < 1e-6:                          # (straight down: the image's own x, made level)
        a = Rc[:, 0] - (Rc[:, 0] @ up) * up
    return a / np.linalg.norm(a)


def _rot(axis, deg: float) -> np.ndarray:
    a = math.radians(deg)
    k = np.asarray(axis, float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def angle_at(t: float, amp: float, period: float, cycles: int) -> float:
    """The turn's angle (deg) at t: amp/2 (1 - cos 2 pi t / period), out and back `cycles` times."""
    if t <= 0 or t >= period * cycles:
        return 0.0
    return 0.5 * amp * (1.0 - math.cos(2.0 * math.pi * t / period))


def plan(arm, q0=None, W=None) -> dict:
    """The turn from joints q0 (the arm's now): {path, durations, period, cycles, axis, centre, stretch, joints_moved,
    tip_accel_g}. Refused (nothing moved) where it cannot run: no continuous IK, a limited joint inside
    joint_margin_deg, the arm's world checks."""
    from rammp_feeding import scene
    from rammp_feeding.arm import MoveError
    from rammp_feeding.config import cfg
    from rammp_feeding.geometry import joint_delta
    W = W or _W()
    M = cfg.motion
    q0 = [float(v) for v in (arm.q() if q0 is None else q0)]
    T0, R0 = arm.tool(q0)
    o, Rc = scene.camera_pose(arm, q0)
    ax = axis_for(Rc, str(W.axis))
    amp = float(W.amplitude_deg)
    f = max(0.05, float(W.frequency_hz))
    cycles = max(1, int(math.ceil(float(W.duration_s) * f - 1e-9)))
    period = 1.0 / f
    dt = float(M.trajectory_sample_s)
    n = max(8, int(math.ceil(period * cycles / dt)))

    def at(s):
        Rw = _rot(ax, angle_at(s * period * cycles, amp, period, cycles))
        return o + Rw @ (T0 - o), Rw @ R0
    path, why = arm.homotopy(q0, at, n)
    if path is None:
        raise Refused("the wiggle: %s -- nothing moved" % why)
    lo = min(arm.margin(q) for q in path)
    if lo < float(W.joint_margin_deg):
        raise Refused("the wiggle: a limited joint %.1f deg from its limit (at least %.1f) -- nothing moved"
                      % (lo, float(W.joint_margin_deg)))
    P = [np.asarray(q0, float)]                           # (unwrapped: the derivatives)
    for q in path[1:]:
        P.append(P[-1] + joint_delta(P[-1], q))
    P = np.array(P)
    h = period * cycles / n
    V = np.diff(P, axis=0) / h
    A = np.diff(np.vstack([np.zeros(7), V, np.zeros(7)]), axis=0) / h
    vcap = min(float(M.joint_speed_cap_dps), float(W.max_dps))
    k = max(1.0, float(np.abs(V).max()) / vcap, math.sqrt(float(np.abs(A).max()) / float(M.joint_accel_dps2)))
    period *= k
    h *= k
    tips = np.array([arm.tip(q) for q in P])
    acc = np.diff(tips, 2, axis=0) / h ** 2
    try:
        arm.check_world(path, "the wiggle", carrying=True, inside=("bowl",))   # (over the bowl: a tip floor of
        #                                                     its own there; food_detect_start's dips 4 mm under ours)
    except MoveError as e:
        raise Refused(str(e)) from e
    moved = np.abs(P - P[0]).max(0)
    return dict(path=[[float(v) for v in q] for q in path], durations=[h] * (len(P) - 1), period=period, cycles=cycles,
                axis=[float(v) for v in ax], centre=[float(v) for v in o], stretch=k, amp=amp, f_px=float(
                    arm.cam.colour.fx) if getattr(arm, "cam", None) is not None else 400.0,
                joints_moved_deg=[round(float(v), 2) for v in moved], margin_deg=lo,
                tip_accel_g=float(np.linalg.norm(acc, axis=1).max() / 9.81) if len(acc) else 0.0)


# ------------------------------------------------------------------ the frames meanwhile
class Capture:
    """Every colour frame the camera delivers from start() to stop(): (arrival, RGB), in a thread."""

    def __init__(self, cam):
        self.cam, self.frames, self._stop, self.error = cam, [], threading.Event(), None
        self._t = threading.Thread(target=self._run, name="wiggle_frames", daemon=True)

    def start(self) -> "Capture":
        self._t.start()
        return self

    def _run(self) -> None:
        last = time.time()
        while not self._stop.is_set():
            try:
                t, rgb = self.cam.frame(after=last, wait_s=0.5)
            except Exception as e:  # noqa: BLE001        (a gap: kept going; said in the record)
                self.error = "%s: %s" % (type(e).__name__, e)
                self._stop.wait(0.05)
                continue
            last = t
            self.frames.append((t, np.asarray(rgb)))

    def stop(self) -> list:
        self._stop.set()
        self._t.join(timeout=1.0)
        return list(self.frames)


def run(robot, arm, label: str) -> dict:
    """The turn with the frames taken meanwhile: {frames, times, plan, t0, error}. Refused before anything moved;
    MoveError from the turn itself (a guard, the e-stop)."""
    from rammp_feeding.config import cfg
    W = _W()
    p = plan(arm, W=W)
    cap = Capture(robot.cameras["camera"]).start()
    time.sleep(float(W.lead_s))
    t0 = time.time()
    try:
        arm.run(p["path"], label, durations=p["durations"],
                torque_limit=float(W.get("torque_step_nm", None) or cfg.guards.torque_step_nm.free_space))
        time.sleep(float(W.lead_s))
    finally:
        got = cap.stop()
    return dict(frames=[f for _, f in got], times=[t for t, _ in got], plan=p, t0=t0, error=cap.error)


def _predict(p: dict, t0: float):
    """The turn's own px between two arrival times: the angle's change there times the focal length."""
    def px(ta, tb):
        a = angle_at(ta - t0, p["amp"], p["period"], p["cycles"])
        b = angle_at(tb - t0, p["amp"], p["period"], p["cycles"])
        return p["f_px"] * abs(math.radians(b - a))
    return px


def _refused(e: Exception) -> bool:
    """An error that leaves the check unsure (the arm never moved, or the frames not read): the turn refused before it
    started (Refused), or anything but a stop of the arm's own run (MoveError from arm.run: a guard, the e-stop) and a
    cancel, which go through."""
    from rammp_feeding.arm import MoveError
    if isinstance(e, Refused):
        return True
    return not isinstance(e, MoveError) and type(e).__name__ not in ("Cancelled", "KeyboardInterrupt")


def _gaps(times, fps: float) -> int:
    return int(sum(1 for a, b in zip(times, times[1:]) if b - a > 1.5 / fps))


def take_reference(robot, arm) -> bool:
    """This meal's empty fork, wiggled (the engine: at food_detect_start right after the fork pick, the fork empty by
    definition). False (logged) when it could not: every check this meal says unsure."""
    forget()
    if not on():
        return False
    t = time.time()
    try:
        got = run(robot, arm, "the wiggle, the empty fork")
        a = analyse(got["frames"], got["times"], _predict(got["plan"], got["t0"]))
    except Exception as e:  # noqa: BLE001    (refused before moving, or the camera: no reference; a stop: raised)
        if not _refused(e):
            raise
        log.info("  fork food (wiggle): no reference of the empty fork (%s: %s) -- every check this meal unsure",
                 type(e).__name__, e)
        _save("reference", None, None, dict(verdict="no reference", why=str(e)))
        return False
    W = _W()
    ok = a["n_moving"] >= int(W.min_pairs)
    if ok:
        _ref.update(rigid=a["rigid"], tip_px=_tip_px(), t=time.time())
    why = ("the tines' rigid edges %d px, from %d moving pairs" % (int(a["rigid"].sum()), a["n_moving"]) if ok else
           "the background moved >= %.1f px on %d pairs only" % (float(W.gate_px), a["n_moving"]))
    log.info("  fork food (wiggle): the empty fork's reference %s (%s; %d frames, %d late) %.1f s",
             "taken" if ok else "NOT taken", why, len(got["frames"]), _gaps(got["times"], float(W.fps)),
             time.time() - t)
    _save("reference", got, a, dict(verdict="reference" if ok else "no reference", why=why))
    return ok


def check(robot, arm) -> tuple[str, int | None, str]:
    """(verdict FOOD / SMALL / EMPTY / UNSURE, excess px or None, why): the wiggle now, against this meal's reference.
    Unsure, nothing raised, where the turn is refused before it moves or the frames cannot be read; a stop of the
    turn itself (a guard, the e-stop: MoveError) and a cancel go through."""
    t = time.time()
    W = _W()
    if not has_reference():
        v, why, got, a = UNSURE, "no wiggled reference of the empty fork this meal", None, None
    else:
        try:
            got = run(robot, arm, "the wiggle, food on the fork?")
            a = analyse(got["frames"], got["times"], _predict(got["plan"], got["t0"]), ref_rigid=_ref["rigid"])
            v, why = judge(a["excess"] if a["excess"] is not None else 0, a["n_moving"], True, W)
        except Exception as e:  # noqa: BLE001
            if not _refused(e):
                raise
            v, why = UNSURE, "the wiggle did not run or was not read (%s: %s)" % (type(e).__name__, e)
            got = a = None
    n = a["excess"] if a is not None else None
    moving = a["n_moving"] if a is not None else 0
    med = float(np.median([d for d in a["px"] if d is not None])) if a is not None and any(
        d is not None for d in a["px"]) else None
    log.info("  fork food after the lift (wiggle): %s (excess %s px; empty <= %d, small < %d; background %s px/frame "
             "median, %d pairs >= %.1f; %d frames, %d late; %s) %.1f s", v.upper(), "-" if n is None else n,
             int(W.empty_max_px), int(W.small_max_px), "-" if med is None else "%.1f" % med, moving, float(W.gate_px),
             len(got["frames"]) if got else 0, _gaps(got["times"], float(W.fps)) if got else 0, why, time.time() - t)
    _save("check", got, a, dict(verdict=v, why=why, excess_px=n, seconds=round(time.time() - t, 2)))
    from rammp_feeding import food_check                # (the label mode's event reads the last check)
    food_check.LAST.clear()
    food_check.LAST.update(after="lift", verdict=v, score=n, why=why + " (wiggle)", t=time.time())
    return v, n, why


# ------------------------------------------------------------------ the run record
def _save(kind: str, got: dict | None, a: dict | None, info: dict) -> None:
    """wiggle_<n>_<kind>/: frame_<k>.jpg, rigid.png, excess.png, strip.jpg, wiggle.json; and the event fork_wiggle."""
    from rammp_feeding import record
    try:
        _n[0] += 1
        W = _W()
        info = dict(info, what=kind, n=_n[0])
        if got is not None:
            p = got["plan"]
            info.update(frames=len(got["frames"]), late=_gaps(got["times"], float(W.fps)), camera_error=got["error"],
                        arrival_s=[round(t - got["t0"], 4) for t in got["times"]],
                        turn=dict(axis=p["axis"], amplitude_deg=p["amp"], period_s=round(p["period"], 3),
                                  cycles=p["cycles"], stretch=round(p["stretch"], 2),
                                  margin_deg=round(p["margin_deg"], 1),
                                  joints_moved_deg=p["joints_moved_deg"], tip_accel_g=round(p["tip_accel_g"], 4)))
        if a is not None:
            info.update(px_per_pair=[None if d is None else round(float(d), 2) for d in a["px"]],
                        px_source=a["src"], conf=[round(float(c), 1) for c in a["conf"]], moving_pairs=a["n_moving"],
                        roi=list(a["roi"]), rigid_px=int(a["rigid"].sum()) if a["rigid"] is not None else None)
        record.event("fork_wiggle", **{k: v for k, v in info.items() if k not in ("arrival_s", "conf", "px_source")})
        d = record.here()
        if d is None:
            return
        d = Path(d) / ("wiggle_%d_%s" % (_n[0], kind))
        d.mkdir(parents=True, exist_ok=True)
        (d / "wiggle.json").write_text(json.dumps(info, indent=1, default=str))
        if got is None:
            return
        for k, f in enumerate(got["frames"]):
            record.save_image(d, "frame_%02d.jpg" % k, f)
        if a is not None and a["rigid"] is not None:
            _strip(d, got["frames"], a)
    except Exception as e:  # noqa: BLE001          (the record is never in the way)
        log.info("  fork food (wiggle): not saved (%s: %s)", type(e).__name__, e)


def _strip(d: Path, frames: list, a: dict) -> None:
    from PIL import Image
    from rammp_feeding import record
    x1, y1, x2, y2 = a["roi"]
    pad = 40
    H, W = a["rigid"].shape
    X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    mean = np.mean([gray(f) for f in frames], 0)[Y1:Y2, X1:X2].astype(np.uint8)
    rig = (a["rigid"][Y1:Y2, X1:X2] * 255).astype(np.uint8)
    ref = (_ref["rigid"][Y1:Y2, X1:X2] * 255).astype(np.uint8) if has_reference() else np.zeros_like(rig)
    ex = (a["excess_map"][Y1:Y2, X1:X2] * 255).astype(np.uint8) if a["excess_map"] is not None else np.zeros_like(rig)
    record.save_image(d, "rigid.png", (a["rigid"] * 255).astype(np.uint8))
    if a["excess_map"] is not None:
        record.save_image(d, "excess.png", (a["excess_map"] * 255).astype(np.uint8))
    s = np.concatenate([mean, rig, ref, ex], 1)
    record.save_image(d, "strip.jpg", Image.fromarray(s).resize((2 * s.shape[1], 2 * s.shape[0])))
