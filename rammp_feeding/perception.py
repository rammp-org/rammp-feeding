"""The wrist camera: at food_detect_start, which piece to pick and where the tool goes; from any hover, what is straight
under the utensil tip. Everything is placed in the base frame: each depth pixel through the camera's model (its
driver's camera_info and /tf_static) and the camera's pose from the arm.

perceive: one colour frame and a depth median from frames after the arm stopped; SAM3, one call, for the bowl and the
food (boxes and masks); the bowl the mask round the bowl's centre as rammp detect measured it (the smallest such);
the food filtered (slivers, the utensil's own pixels, outside or too big for the bowl, overlaps); the pieces ranked
(rank: the one standing highest by the median of its depth, with room from the bowl's wall and the size of one piece;
perception.rank.use false: the piece nearest the bowl's centre, as before 0.8.20), each logged with its score, and the
best aimed at the centroid of its points; the tool's goal the level slide that puts the utensil tip right above it.
When SAM3 finds no bowl at all, the bowl's rim from this meal's reading is its mask; refused when a bowl is seen but
none covers that centre (it has moved). Exit 3: the bowl is empty; 5: food is left but no piece is pickable.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rammp_feeding import record, scene
from rammp_feeding.config import cfg
from rammp_feeding.ros import Detection

log = logging.getLogger("rammp")
P = cfg.perception


class NoTarget(Exception):
    def __init__(self, why: str, rc: int):
        super().__init__(why)
        self.rc = rc


def world_points(cam, arm, D: np.ndarray, q=None):
    """Every valid depth pixel in the base frame: (points N x 3, their colour pixels N x 2 (int, may fall outside), their
    depth from the camera N)."""
    o, Rc = scene.camera_pose(arm, q)
    p = cam.depth_points(D)
    return o + p @ Rc.T, np.round(np.stack(cam.pixel(p.T), 1)).astype(int), p[:, 2]


def _in(mask: np.ndarray, uv: np.ndarray) -> np.ndarray:
    H, W = mask.shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    out = np.zeros(len(uv), bool)
    out[ok] = mask[uv[ok, 1], uv[ok, 0]]
    return out


REJECTS = ("size", "aspect", "utensil", "bowl_inside", "bowl_frac", "overlap")


def food(rgb: np.ndarray, dets, bowl: np.ndarray, counts: dict | None = None,
         fates: dict | None = None) -> list[Detection]:
    """The food detections worth aiming at, best first. counts (given): how many each filter dropped (REJECTS);
    fates (given): id(detection) -> "kept" or the filter that dropped it."""
    ute = np.zeros(rgb.shape[:2], bool)
    x1, y1, x2, y2 = cfg.utensil.image_region_px
    ute[y1:y2, x1:x2] = True
    out, masks = [], []
    c = {k: 0 for k in REJECTS}
    area = int(bowl.sum())
    for d in sorted(dets, key=lambda d: -d.score):
        w, h = d.box[2] - d.box[0], d.box[3] - d.box[1]
        m = d.mask
        n = max(1, int(m.sum()))
        why = ("size" if min(w, h) < float(P.min_box_side_px) else
               "aspect" if max(w, h) / max(1.0, min(w, h)) > float(P.max_box_aspect) else
               "utensil" if (m & ute).sum() / n >= float(P.inside_utensil_max) else
               "bowl_inside" if (m & bowl).sum() / n <= float(P.food_inside_bowl_min) else
               "bowl_frac" if n >= float(P.food_max_frac_of_bowl) * area else
               "overlap" if any((m & o).sum() / max(1, (m | o).sum()) > float(P.overlap_iou) for o in masks) else "")
        if fates is not None:
            fates[id(d)] = why or "kept"
        if why:
            c[why] += 1
            continue
        out.append(d)
        masks.append(m)
    if counts is not None:
        counts.update(c)
    return out


def choose_bowl(hits: list[np.ndarray], rim: np.ndarray) -> tuple[np.ndarray, str]:
    """The bowl's mask among SAM3's bowl masks covering its centre: the one most like the bowl as this meal measured
    it (rim: its rim circle projected, rim_mask) -- the highest IoU with it, of those whose area is within
    perception.bowl_mask.area_ratio of the rim disc's -- else the rim disc itself. (Before 0.8.23 the smallest hit:
    on Snorlax 2026-12-06 22:31 a patch of bare tub floor between the pieces, every piece then "outside the bowl".)
    -> (mask, what was used and why)."""
    lo, hi = (float(v) for v in cfg.get("perception.bowl_mask.area_ratio", [0.4, 2.5]))
    ra = max(1, int(rim.sum()))
    best, why = None, []
    for m in hits:
        r = float(m.sum()) / ra
        if not lo <= r <= hi:
            why.append("%.2f x the rim disc" % r)
            continue
        iou = float((m & rim).sum()) / max(1, int((m | rim).sum()))
        if best is None or iou > best[0]:
            best = (iou, m, r)
    if best is not None:
        return best[1], "SAM3's (%.2f x the rim disc, IoU %.2f with it; %d covering the centre)" % (best[2], best[0],
                                                                                                    len(hits))
    return rim, "this meal's rim reading (SAM3's %s: not the bowl's size)" % ", ".join(why)


def piece_geometry(W: np.ndarray, uv: np.ndarray, mask: np.ndarray, zc: np.ndarray | None = None,
                   top_band_m: float | None = None) -> dict | None:
    """A piece from its mask: where to aim (the centroid of its points), its top (their 95th percentile: logged, as
    before), its height for the ranking (their median: a stray high reading moves it little) and, with the points'
    depth from the camera (zc), that depth's median (for metres per pixel); or None with too little depth on it.
    top_band_m (a tilted look, workspace.overlook_tilt_deg: the camera sees the piece's sides too): the aim and the
    ranking's height from its top face alone -- the points within top_band_m of its top, the aim the middle of their
    extent (5th to 95th percentile each way: the side's strip just under the top edge lies on that edge and moves it
    nothing) -- not from the sides' points, that pull the centroid toward the camera and the median down; its points as
    before where too few are that high."""
    inside = _in(mask, uv)
    if inside.sum() < 20:
        return None
    pts = W[inside]
    top = float(np.percentile(pts[:, 2], 95))
    face = pts[pts[:, 2] >= top - float(top_band_m)] if top_band_m else pts
    if len(face) < 8:
        face = pts
    xy = (face[:, :2].mean(0) if not top_band_m else          # (the top face's middle: the middle of its extent, so the
          (np.percentile(face[:, :2], 5, axis=0) + np.percentile(face[:, :2], 95, axis=0)) / 2)   # side's top edge
    g = dict(xy=[float(v) for v in xy], top_z=top, height_z=float(np.median(face[:, 2])))     # adds no weight)
    if top_band_m:
        g["top_face_pts"] = int(len(face))
    if zc is not None:
        g["range_m"] = float(np.median(zc[inside]))
    return g


def rim_outline(bowl: np.ndarray, arm, q, ws: dict) -> np.ndarray | None:
    """The bowl mask's outline as the camera sees it now, on the rim's plane in the base frame (N x 2: each outline
    pixel's ray met with z = the bowl's top): where the ranking measures a piece's room to the wall on a tilted look --
    in the image a tilted look foreshortens it, and the far wall's inside stands within the mask. None: no outline."""
    from scipy.ndimage import binary_erosion
    edge = bowl & ~binary_erosion(bowl)
    v, u = np.nonzero(edge)
    if len(u) < 8:
        return None
    o, Rc = scene.camera_pose(arm, q)
    d = (Rc @ arm.cam.ray(u.astype(float), v.astype(float), np.ones(len(u)))).T   # the rays, base frame
    t = (float(ws["bowl_top_z"]) - o[2]) / np.where(np.abs(d[:, 2]) > 1e-9, d[:, 2], np.nan)
    pts = o[:2] + d[:, :2] * t[:, None]
    pts = pts[np.isfinite(pts).all(1) & (t > 0)]
    return pts if len(pts) >= 8 else None


# ---------------------------------------------------------------- spots where a stab came up empty (food_check.wiggle)
# Where a stab came up empty this meal (base-frame xy, when): the next looks keep away from them (rank: perception.
# avoid_radius_m round each; a piece there is ranked after every other while any other is pickable, and loses
# avoid_penalty after that). A spot is forgotten once a piece comes up from near it, after avoid_stabs stabs (the food
# moves), and at a new meal (avoid_clear).
_AVOID: list = []


def avoid(xy) -> None:
    """A stab aimed at xy came up empty."""
    _AVOID.append(dict(xy=[float(xy[0]), float(xy[1])], t=time.time(), stabs=0))
    record.event("avoid", xy=[round(float(v), 4) for v in xy], spots=len(_AVOID))
    log.info("  the stab at (%.3f, %.3f) came up empty: the next looks keep %.0f mm away from it (%d spot(s))",
             float(xy[0]), float(xy[1]), 1000 * _avoid_r(), len(_AVOID))


def picked_near(xy) -> None:
    """A piece came up from xy: spots near it are clear again."""
    r = _avoid_r()
    _AVOID[:] = [a for a in _AVOID if math.hypot(a["xy"][0] - xy[0], a["xy"][1] - xy[1]) >= r]


def picked_bite() -> None:
    """One more stab this meal: spots older than avoid_stabs stabs are forgotten."""
    n = int(cfg.perception.get("avoid_stabs", 4))
    for a in _AVOID:
        a["stabs"] += 1
    _AVOID[:] = [a for a in _AVOID if a["stabs"] <= n]


def avoid_clear() -> None:
    _AVOID.clear()


def _avoid_r() -> float:
    return float(cfg.perception.get("avoid_radius_m", 0.020))


def _tried(xy) -> dict | None:
    r = _avoid_r()
    near = [a for a in _AVOID if math.hypot(a["xy"][0] - xy[0], a["xy"][1] - xy[1]) < r]
    return max(near, key=lambda a: a["t"]) if near else None


def rank(geo: list, bowl: np.ndarray, fx: float, ws: dict, outline: np.ndarray | None = None) -> list[dict]:
    """The pieces (detection, geometry) best first, each a dict: d, g, score and its parts. perception.rank:

      height  + height_per_mm for each mm its median height stands above the lowest piece's: the piece on top of
              the pile is unobstructed, and the fork goes into it square
      wall    the piece's centre (the centroid of its mask) from the edge of the bowl's mask (SAM3's, as the camera
              sees it now; its pixels to metres at the piece's depth; with outline -- a tilted look -- the piece's aim
              point from that edge on the rim's plane, rim_outline, in metres): under wall_soft_m, - wall_per_mm per mm short;
              under wall_min_m it is not taken while any piece clears it (the fork's block needs room)
      size    the square root of its mask's area at its depth: outside size_m, - size_per_mm per mm outside (a sliver,
              or several pieces in one mask)

    rank.use false: the piece nearest the bowl's centre (ws bowl_xy) first, as before 0.8.20."""
    from scipy.ndimage import distance_transform_edt
    R = cfg.perception.get("rank", {}) or {}
    if not bool(R.get("use", True)):
        near = lambda dg: math.hypot(dg[1]["xy"][0] - ws["bowl_xy"][0], dg[1]["xy"][1] - ws["bowl_xy"][1])  # noqa: E731
        return _kept_clear([dict(d=d, g=g, score=-1000.0 * near((d, g)), height_mm=0.0, wall_m=None, size_m=None,
                                 why="") for d, g in sorted(geo, key=near)])
    edt = distance_transform_edt(bowl)
    lo = min(g["height_z"] for _, g in geo)
    wmin, wsoft = float(R.get("wall_min_m", 0.012)), float(R.get("wall_soft_m", 0.022))
    smin, smax = (float(v) for v in R.get("size_m", [0.012, 0.040]))
    out = []
    for d, g in geo:
        mpp = g.get("range_m", 0.3) / float(fx)                  # metres per pixel at the piece
        v, u = np.nonzero(d.mask)
        cu, cv = int(round(float(u.mean()))), int(round(float(v.mean())))
        wall = float(edt[min(max(cv, 0), edt.shape[0] - 1), min(max(cu, 0), edt.shape[1] - 1)]) * mpp
        if outline is not None:
            wall = float(np.hypot(*(outline - np.asarray(g["xy"])).T).min())
        size = math.sqrt(float(d.mask.sum())) * mpp
        h = 1000.0 * (g["height_z"] - lo)
        s_h = float(R.get("height_per_mm", 1.0)) * h
        s_w = -float(R.get("wall_per_mm", 1.0)) * 1000.0 * max(0.0, wsoft - wall)
        s_s = -float(R.get("size_per_mm", 0.5)) * 1000.0 * max(0.0, smin - size, size - smax)
        out.append(dict(d=d, g=g, score=s_h + s_w + s_s, height_mm=h, wall_m=wall, size_m=size, centre_px=[cu, cv],
                        parts=dict(height=round(s_h, 1), wall=round(s_w, 1), size=round(s_s, 1)),
                        why="" if wall >= wmin else "too near the wall"))
    clear = [r for r in out if not r["why"]]
    key = lambda r: -r["score"]                                  # noqa: E731
    return _kept_clear(sorted(clear, key=key) + sorted([r for r in out if r["why"]], key=key) if clear else
                       sorted(out, key=key))


def _kept_clear(ranked: list[dict]) -> list[dict]:
    """ranked with the pieces near a spot where a stab came up empty (avoid) moved after all the others, each losing
    perception.avoid_penalty and saying when it was tried."""
    if not _AVOID:
        return ranked
    pen = float(cfg.perception.get("avoid_penalty", 50.0))
    tried, rest = [], []
    for r in ranked:
        a = _tried(r["g"]["xy"])
        if a is None:
            rest.append(r)
            continue
        if r["wall_m"] is not None:                              # (the nearest rule's score is its distance: its
            r["score"] -= pen                                    # order alone moves it)
        r["why"] = "; ".join(w for w in (r["why"], "tried at %s, skipped" % time.strftime(
            "%H:%M", time.localtime(a["t"]))) if w)
        tried.append(r)
    return rest + sorted(tried, key=lambda r: -r["score"])


def log_ranked(ranked: list[dict], ws: dict, n: int = 8) -> None:
    """The ranked pieces, best first: the target line's reasons, readable from the log."""
    log.info("  pieces ranked (perception.rank; best first, score = height + wall + size):")
    for i, r in enumerate(ranked[:n]):
        g, d = r["g"], r["d"]
        if r["wall_m"] is None:
            log.info("    %d. (%.3f, %.3f) %.0f mm from the bowl's centre, its top z %.3f, SAM3 %.2f%s", i + 1,
                     *g["xy"], -r["score"], g["top_z"], d.score, "  (%s)" % r["why"] if r["why"] else "")
            continue
        log.info("    %d. (%.3f, %.3f) median z %.3f (+%.0f mm), wall %.0f mm, size %.0f mm, SAM3 %.2f: %+.1f%s", i + 1,
                 *g["xy"], g["height_z"], r["height_mm"], 1000 * r["wall_m"], 1000 * r["size_m"], d.score, r["score"],
                 "  (%s)" % r["why"] if r["why"] else "")
    if len(ranked) > n:
        log.info("    ... and %d more", len(ranked) - n)
    record.event("ranked", rule="nearest" if ranked and ranked[0]["wall_m"] is None else "rank",
                 pieces=[dict(xy=[round(v, 4) for v in r["g"]["xy"]], top_z=round(r["g"]["top_z"], 4),
                              height_z=round(r["g"].get("height_z", r["g"]["top_z"]), 4),
                              box=[round(float(v), 1) for v in r["d"].box],
                              score=round(r["score"], 1), sam3=round(float(r["d"].score), 3),
                              wall_m=None if r["wall_m"] is None else round(r["wall_m"], 4),
                              size_m=None if r["size_m"] is None else round(r["size_m"], 4), why=r["why"])
                         for r in ranked])


def food_left(W: np.ndarray, uv: np.ndarray, bowl: np.ndarray, ws: dict) -> float:
    """The fraction of the bowl's inner floor -- within food_left_inner_frac of its rim radius, nothing above its rim
    (the utensil hangs over the bowl) -- standing more than food_left_above_floor_mm above its lowest part."""
    d = np.hypot(W[:, 0] - ws["bowl_xy"][0], W[:, 1] - ws["bowl_xy"][1])
    z = W[_in(bowl, uv) & (d < float(P.food_left_inner_frac) * ws["bowl_radius"]) & (W[:, 2] < ws["bowl_top_z"]), 2]
    if len(z) < 50:
        raise ValueError("too little depth inside the bowl to tell whether food is left")
    return float((z > np.percentile(z, 10) + float(P.food_left_above_floor_mm) / 1000.0).mean())


def perceive(robot, arm, out: Path | None) -> dict:
    """At food_detect_start: the target (tool_goal, the piece in the base frame; also out/target.json), or NoTarget."""
    from rammp_feeding.arm import MoveError
    q = arm.q()
    scene.at_food_detect_start(arm, q)
    since = time.time()
    cam = robot.cameras["camera"]
    _, rgb = cam.frame(after=since)
    D = cam.depth_median(int(P.depth_frames), since, wait_s=float(P.depth_wait_s))
    record.save_image(out, "colour.jpg", rgb, quality=95)
    record.save_npy(out, "depth.npy", D)
    t0 = time.time()
    dets = robot.detect("camera", list(P.bowl_prompts) + [str(cfg.food.prompt)], float(P.bowl_score_threshold))
    from scipy.ndimage import binary_fill_holes                  # its mask stops at the food on it: the food is inside
    ws = scene.workspace()                                       # the bowl: the mask round the centre rammp detect
    o, Rc = scene.camera_pose(arm, q)                            # measured (the smallest such: not the table round it)
    c = Rc.T @ (np.array([*ws["bowl_xy"], ws["table_z"] + float(cfg.bowl.floor_above_table_m)]) - o)
    u, v = (int(round(float(x))) for x in arm.cam.pixel(c))
    bowl_mask_of = {id(d): binary_fill_holes(d.mask) for d in dets if d.label in P.bowl_prompts}
    bowls = list(bowl_mask_of.values())
    hits = [m for m in bowls if 0 <= v < m.shape[0] and 0 <= u < m.shape[1] and m[v, u]]
    rim = rim_mask(arm, q, ws, rgb.shape[:2]) if hits else None
    if hits:
        bowl, bowl_why = choose_bowl(hits, rim)
        log.info("  the bowl's mask: %s", bowl_why)
        record.event("bowl_mask", source="sam3" if bowl is not rim else "reading", why=bowl_why)
    elif not bowls and 0 <= v < rgb.shape[0] and 0 <= u < rgb.shape[1]:   # not seen at all: this meal's reading of it
        bowl = rim = rim_mask(arm, q, ws, rgb.shape[:2])
        log.info("  SAM3 found no bowl: its rim from this meal's reading, (%.3f, %.3f) r %.3f",
                 *ws["bowl_xy"], ws["bowl_radius"])
        record.event("bowl_from_reading", bowl_xy=ws["bowl_xy"], bowl_radius=ws["bowl_radius"])
    else:                                    # a bowl seen elsewhere (it has moved), or this meal's reading out of view
        _draw(rgb, None, [], out)
        save_detections(out, rgb, dets, {}, None, bowl_mask_of, None)
        raise MoveError("no SAM3 bowl mask covers the bowl's centre, (%.3f, %.3f) at pixel (%d, %d)%s"
                        % (*ws["bowl_xy"], u, v, " -- a bowl is seen elsewhere: find the bowl again" if bowls else ""))
    fd = [d for d in dets if d.label == str(cfg.food.prompt) and d.score >= float(P.score_threshold)]
    chosen_bowl = next((k for k, m in bowl_mask_of.items() if m is bowl), None)
    counts: dict = {}
    fates: dict = {}
    pieces = food(rgb, fd, bowl, counts, fates)
    if not pieces and counts["bowl_inside"] + counts["bowl_frac"] and bowl is not rim:
        retry: dict = {}                                         # food seen, all "outside the bowl": the bowl's mask
        fates2: dict = {}                                        # is suspect -- once more with the rim reading's
        again = food(rgb, fd, rim, retry, fates2)
        log.info("  none of %d food detection(s) inside SAM3's bowl mask: with this meal's rim reading, %d piece(s)",
                 len(fd), len(again))
        record.event("bowl_retry", pieces=len(again), rejected=retry)
        if again:
            pieces, counts, bowl, fates, chosen_bowl = again, retry, rim, fates2, None
    log.info("  SAM3 %.2f s: the bowl, %d piece(s) of %d detections (%d food over %.2f; dropped: %s)", time.time() - t0,
             len(pieces), len(dets), len(fd), float(P.score_threshold),
             ", ".join("%s %d" % (k, counts[k]) for k in REJECTS))
    save_detections(out, rgb, dets, fates, bowl, bowl_mask_of, chosen_bowl)
    side = lambda d: float(min(d.box[2] - d.box[0], d.box[3] - d.box[1]))  # noqa: E731  (a box's short side, px)
    record.event("food_boxes", detections=len(fd), min_box_side_px=float(P.min_box_side_px),   # (rammp kit eval)
                 too_small=sum(side(d) < float(P.min_box_side_px) for d in fd), rejected=counts,
                 kept_side_px=[round(side(d), 1) for d in pieces])
    W, uv, zc = world_points(arm.cam, arm, D, q)
    tilted = scene.tilt_deg() > 0.0                            # (a tilted look: the pieces' top faces, the wall in 3D)
    band = float(cfg.get("perception.top_face_band_m", 0.006)) if tilted else None
    geo = [(d, piece_geometry(W, uv, d.mask, zc, band)) for d in pieces]
    geo = [(d, g) for d, g in geo if g is not None]
    outline = rim_outline(bowl, arm, q, ws) if tilted and geo else None
    ranked = rank(geo, bowl, float(arm.cam.colour.fx), ws, outline) if geo else []
    _draw(rgb, bowl, pieces, out, ranked[0]["d"] if ranked else None)
    if out is not None and pieces:                               # the masks themselves (rammp kit / offline replays)
        np.savez_compressed(out / "pieces.npz", masks=np.packbits(np.stack([d.mask for d in pieces]), axis=-1),
                            shape=np.array(pieces[0].mask.shape), boxes=np.array([d.box for d in pieces], float),
                            scores=np.array([d.score for d in pieces], float), bowl=np.packbits(bowl, axis=-1))
    if not geo:                                                  # (SAM3's mask, or the rim reading's where that is
        left = food_left(W, uv, bowl | rim if rim is not None else bowl, ws)   # bigger: never a floor patch alone)
        if left > float(P.food_left_min_frac):
            record.save_text(out, "food_left", "food left, no pickable piece detected\n")
            raise NoTarget("food is left in the bowl (%.0f%% stands above its floor) but no piece is pickable" % (100 * left), 5)
        record.save_text(out, "no_food", "no food detected\n")
        raise NoTarget("no food in the bowl (%d food detection(s); dropped: %s)" % (
            len(fd), ", ".join("%s %d" % (k, counts[k]) for k in REJECTS)), 3)
    log_ranked(ranked, ws)
    d, g = ranked[0]["d"], ranked[0]["g"]
    T, _ = arm.tool(q)
    tg = scene.target_goal(arm, q, g["xy"])
    goal = tg["tool_goal"]
    tgt = dict(piece=dict(g, box=d.box, score=d.score), tool_now=[float(v) for v in T], **tg, t=time.time())
    record.save_json(out, "target.json", tgt)
    log.info("  target: the piece at (%.3f, %.3f), its top z %.3f (median %.3f); the tool slides %+.1f, %+.1f mm",
             *g["xy"], g["top_z"], g["height_z"], 1000 * (goal[0] - T[0]), 1000 * (goal[1] - T[1]))
    record.event("perceived", target=tgt, pieces=len(geo))
    tgt["_view"] = View([float(v) for v in q], [r["d"].mask for r in ranked], 0, bowl)  # (the wrist view's
    return tgt                                                   # outlines: in memory only, never in target.json)


class View:
    """The pieces as perceive saw them, for the wrist view (rammp_feeding/wrist_view.py): the arm's joints then, the
    ranked pieces' masks, the chosen one's index, the bowl's mask. Written as "<wrist view>" wherever the target is
    logged (record's JSON: str()), never its masks."""

    def __init__(self, q, masks, chosen, bowl=None):
        self.q, self.masks, self.chosen, self.bowl = q, masks, chosen, bowl

    def __str__(self):
        return "<wrist view>"

    __repr__ = __str__


def rim_mask(arm, q, ws: dict, shape: tuple[int, int]) -> np.ndarray:
    """The bowl's rim from this meal's reading (its centre, rim radius and top), projected into the wrist camera's image
    at q and filled: the bowl's mask when SAM3 does not find it."""
    o, Rc = scene.camera_pose(arm, q)
    a = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)
    rim = np.stack([ws["bowl_xy"][0] + ws["bowl_radius"] * np.cos(a), ws["bowl_xy"][1] + ws["bowl_radius"] * np.sin(a),
                    np.full_like(a, ws["bowl_top_z"])])
    u, v = arm.cam.pixel(Rc.T @ (rim - o[:, None]))
    im = Image.new("1", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in zip(u, v)], fill=1)
    return np.asarray(im, dtype=bool)


TAGS = dict(score="sc", size="sm", aspect="asp", utensil="ut", bowl_inside="out", bowl_frac="big", overlap="ov")


def save_detections(out: Path | None, rgb, dets, fates: dict, bowl, bowl_mask_of: dict, chosen_bowl) -> None:
    """Every SAM3 detection of this look, kept or not -> out/detections.npz (label, score, box, mask, fate: "kept", the
    filter that dropped it (food), "score" (under perception.score_threshold), "bowl" / "bowl_chosen") and
    out/detections_all.jpg: the bowl's mask used tinted, bowl masks outlined with label and score, kept pieces green,
    dropped food thin with their fate's tag (TAGS). Never raises: the record only."""
    if out is None:
        return
    try:
        food_label = str(cfg.food.prompt)
        fate = []
        for d in dets:
            if d.label == food_label:
                fate.append(fates.get(id(d), "score"))
            else:
                fate.append("bowl_chosen" if id(d) == chosen_bowl else "bowl")
        if dets:
            np.savez_compressed(out / "detections.npz", labels=np.array([d.label for d in dets]),
                                scores=np.array([d.score for d in dets], float),
                                boxes=np.array([d.box for d in dets], float), fates=np.array(fate),
                                masks=np.packbits(np.stack([d.mask for d in dets]), axis=-1),
                                shape=np.array(dets[0].mask.shape))
        im = rgb.copy()
        if bowl is not None:
            im[bowl] = (0.6 * im[bowl] + 0.4 * np.array([234, 179, 8])).astype(np.uint8)
        pil = Image.fromarray(im)
        dr = ImageDraw.Draw(pil)
        for d, f in zip(dets, fate):
            x1, y1 = d.box[0], d.box[1]
            if f.startswith("bowl"):
                m = bowl_mask_of.get(id(d), d.mask)
                e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
                v, u = np.nonzero(e)
                dr.point(list(zip(u.tolist(), v.tolist())), fill=(59, 130, 246) if f == "bowl" else (234, 179, 8))
                dr.text((x1 + 2, y1 + 2), "%s %.2f" % (d.label, d.score), fill=(59, 130, 246))
            elif f == "kept":
                dr.rectangle(d.box, outline=(34, 197, 94), width=3)
            else:
                dr.rectangle(d.box, outline=(239, 68, 68), width=1)
                dr.text((x1 + 2, y1 + 1), TAGS.get(f, f[:3]), fill=(239, 68, 68))
        record.save_image(out, "detections_all.jpg", pil)
    except Exception as e:  # noqa: BLE001
        log.warning("  the detections' record not saved: %s", e)


def _draw(rgb, bowl: np.ndarray | None, pieces, out: Path | None, chosen=None) -> None:
    """The detections drawn on the frame -> out/detection.jpg (the record): the chosen piece's box red."""
    if out is None:
        return
    im = rgb.copy()
    if bowl is not None:
        im[bowl] = (0.6 * im[bowl] + 0.4 * np.array([234, 179, 8])).astype(np.uint8)
    pil = Image.fromarray(im)
    dr = ImageDraw.Draw(pil)
    for d in pieces:
        dr.rectangle(d.box, outline=(34, 197, 94), width=3)
    if chosen is not None:
        dr.rectangle(chosen.box, outline=(239, 68, 68), width=3)
    dr.rectangle(list(cfg.utensil.image_region_px), outline=(148, 163, 184), width=1)
    record.save_image(out, "detection.jpg", pil)


# ------------------------------------------------------------------ under the tip
def under_tip(D: np.ndarray, arm) -> dict:
    """Straight under the utensil tip (the arm's pose now): the highest surface on its vertical line (the food's top)
    and the lowest round it (the floor) -- gap_top / gap_floor: how far straight down from the tip. The utensil itself
    (depth no farther than the tip's, and a border of pixels round it) is dropped first."""
    tip = arm.tip()
    o, Rc = scene.camera_pose(arm)
    zt = float(Rc[:, 2] @ (tip - o))                    # the tip's own depth from the camera
    D = D.astype(float)
    ute = (D > 0) & (D / 1000.0 <= zt + float(P.utensil_depth_margin_m))
    n = int(P.utensil_depth_border_px)
    grown = ute.copy()
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1):
            grown |= np.roll(np.roll(ute, dy, 0), dx, 1)
    W, _, _ = world_points(arm.cam, arm, np.where(grown, 0, D).astype(np.uint16))
    W = W[W[:, 2] < tip[2]]
    d = np.hypot(W[:, 0] - tip[0], W[:, 1] - tip[1])
    line = W[d < float(P.tip_line_radius_m), 2]
    if len(line) < 10:
        raise ValueError("no depth return straight under the tip")
    top = float(np.percentile(line, 90))
    half = float(P.food_half_width_m)
    ring = W[(d > 1.3 * half) & (d < 2.6 * half), 2]
    out = dict(top_z=top, gap_top=float(tip[2] - top), tip=[float(v) for v in tip])
    if len(ring) > 10:
        f = float(np.percentile(ring, 15))
        out.update(floor_z=f, gap_floor=float(tip[2] - f), height=top - f)
    return out
