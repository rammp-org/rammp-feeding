"""Pre-start wheelchair alignment & cushioned feeding reachability map + live scene-camera overlay (rammp_feeding.align).

Computes a URDF-derived 2D reachability map on the table plane in arm_mount frame using vectorized BatchKinematics
(zero hardcoded site zones):
  1. food_detect_start hover across vertical-axis yaws (0, +-45, +-90 deg) at workspace.overlook_camera_height_m
  2. Full straight-line OVER -> plunge (to bowl floor) -> vertical rise (to >= min_tip_above_table_m)
  3. Static chair/person/table link clearance

3-tier cushioned classification:
  - green  (comfortable): cell margin >= comfortable_margin_deg (default 6 deg, above cuRobo's 5.7 deg limit margin)
                          AND >= 3 of 4 adjacent neighbors (~5-6 cm cushion) are reachable -> high confidence
  - amber  (works):       cell itself has a valid full-cycle in-limit chain (margin >= 0 deg) -> proceeds smoothly
  - red    (out of reach): genuinely outside kinematic reach or collides with chair/table -> opens live alignment UI

AlignView projects the exact non-convex green/amber zone, BASE centerline, sweet-spot target, live bowl marker, optional
cup marker, and yellow move arrow onto /scene_camera/color/image_raw (800x500) via RunUI (/engine_overlay/image_raw).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from rammp_feeding import batch_ik, reach, scene
from rammp_feeding.config import cfg
from rammp_feeding.geometry import rot
from rammp_feeding.wrist_view import SIZE, image_msg

log = logging.getLogger("rammp")

GREEN_FILL = np.array([40.0, 215.0, 80.0])
GREEN_EDGE = (40, 240, 85)
AMBER_FILL = np.array([255, 190, 35.0])
AMBER_EDGE = (255, 195, 25)
RED_MARK = (240, 65, 65)
ARROW_COL = (255, 230, 50)
CYAN_MARK = (40, 225, 255)
BASE_MARK = (255, 70, 220)
ARM_AXIS = (225, 235, 245)

START_BUTTON = {"button_id": "start", "label": "Start", "default": True}
START_ANYWAY_BUTTON = {"button_id": "start_anyway", "label": "Start anyway"}


class BowlPrePickOutOfReach(reach.NoWayOver):
    """Raised at fork_look (empty gripper, before picking up the fork) when the real wrist-measured bowl is RED."""

    def __init__(self, xy: tuple[float, float], told: str):
        super().__init__("bowl at (%.3f, %.3f) is out of reach before pick: %s" % (float(xy[0]), float(xy[1]), told), told)
        self.xy = (float(xy[0]), float(xy[1]))


def _static_boxes() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract static seat/person boxes (centre, half_extents, R) from config when present."""
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    try:
        layers = cfg.get("world.static", None) or {}
        if not isinstance(layers, dict):
            return out
        for name, items in layers.items():
            if name not in ("seat", "person"):
                continue
            for b in (items or []):
                if not isinstance(b, dict):
                    continue
                pos = b.get("position") or b.get("pose", {}).get("position")
                dims = b.get("dims") or b.get("size")
                if pos is None or dims is None or len(pos) != 3 or len(dims) != 3:
                    continue
                rpy = b.get("rpy_deg") or [0.0, 0.0, 0.0]
                Rb = Rotation.from_euler("xyz", np.radians(np.asarray(rpy, float))).as_matrix()
                out.append((np.asarray(pos, float), 0.5 * np.asarray(dims, float), Rb))
    except Exception:  # noqa: BLE001
        return []
    return out


EXTRA_FEED_SEEDS: tuple[list[float], ...] = (
    [-48.0, -21.0, -95.0, -52.0, 2.0, -106.0, 87.0],    # right-side elbow-up (chair-center / right bowls)
    [-70.0, -35.0, -90.0, -70.0, 10.0, -95.0, 90.0],    # deep right-side
    [30.0, -30.0, 100.0, -65.0, 0.0, -100.0, -90.0],    # left mirror
    [0.0, 40.0, 0.0, 110.0, 0.0, -60.0, 90.0],          # front high-elbow
)


def _feeding_seeds() -> list[list[float]]:
    """Deterministic seed bank covering fork_look, overlook, home, right/left elbow branches, and teacher seeds."""
    raw: list[list[float]] = []
    for name in ("fork_look", "overlook", "home"):
        try:
            raw.append([float(v) for v in scene.captured(name)])
        except Exception:  # noqa: BLE001
            pass
    for s in EXTRA_FEED_SEEDS:
        raw.append(list(s))
    try:
        from rammp_feeding import seeds as teacher_seeds
        bank = teacher_seeds.load_bank() or {}
        for entry in (bank.get("feeding_bowl_seeds") or [])[:6]:
            q_ov = (entry.get("seeds") or {}).get("bowl_over")
            if q_ov and len(q_ov) == 7:
                raw.append([float(v) for v in q_ov])
    except Exception:  # noqa: BLE001
        pass
    uniq: list[list[float]] = []
    for s in raw:
        if len(s) != 7:
            continue
        if not any(float(np.max(np.abs(((np.array(s) - np.array(u) + 180.0) % 360.0) - 180.0))) < 5.0 for u in uniq):
            uniq.append(s)
    return uniq


@dataclass
class FeedingReachMap:
    xs: np.ndarray                 # (Nx,) x coordinates in arm_mount frame (m)
    ys: np.ndarray                 # (Ny,) y coordinates in arm_mount frame (m)
    table_z: float                 # table height in arm_mount frame (m)
    margin: np.ndarray             # (Nx, Ny) best full-cycle joint margin (deg); -1 if unreachable
    comfortable_deg: float         # green high-confidence margin threshold (deg)
    green_grid: np.ndarray         # (Nx, Ny) bool: comfortable_deg + >= 3/4 reachable neighbors (cushion!)
    amber_grid: np.ndarray         # (Nx, Ny) bool: reachable (>= 0 deg), tighter cushion
    sweet_xy: np.ndarray | None    # (2,) margin-weighted centroid of green zone
    compute_s: float

    def check_point(self, xy) -> tuple[str, float]:
        """Fast (< 1 ms) lookup: ('green'|'amber'|'red', margin_deg)."""
        x, y = float(xy[0]), float(xy[1])
        dx = float(self.xs[1] - self.xs[0]) if len(self.xs) > 1 else 0.06
        dy = float(self.ys[1] - self.ys[0]) if len(self.ys) > 1 else 0.06
        if x < self.xs[0] - dx or x > self.xs[-1] + dx or y < self.ys[0] - dy or y > self.ys[-1] + dy:
            return "red", -1.0
        ix = int(np.argmin(np.abs(self.xs - x)))
        iy = int(np.argmin(np.abs(self.ys - y)))
        m = float(self.margin[ix, iy])
        if self.green_grid[ix, iy]:
            return "green", m
        if self.amber_grid[ix, iy]:
            return "amber", m
        return "red", -1.0

    def nearest_target(self, xy) -> tuple[np.ndarray | None, float]:
        """Nearest comfortable green cell (else nearest amber cell) to xy -> (target_xy, dist_m)."""
        p = np.asarray(xy, float)[:2]
        mask = self.green_grid if np.any(self.green_grid) else self.amber_grid
        if not np.any(mask):
            return None, float("inf")
        ixs, iys = np.nonzero(mask)
        cand = np.stack([self.xs[ixs], self.ys[iys]], axis=1)
        dists = np.linalg.norm(cand - p[None, :], axis=1)
        k = int(np.argmin(dists))
        return cand[k].copy(), float(dists[k])

    def direction_for(self, xy, prev_axis=None) -> tuple[str, np.ndarray | None, str | None]:
        """Plain-English wheelchair driving guidance for a bowl at xy -> (message, target_xy, axis)."""
        st, _ = self.check_point(xy)
        if st in ("green", "amber"):
            return "Good position. Ready to start?", None, prev_axis
        tgt, _ = self.nearest_target(xy)
        if tgt is None:
            return reach.NO_ZONE, None, prev_axis
        to_zone = (float(tgt[0] - xy[0]), float(tgt[1] - xy[1]))
        word, metres, axis = reach.instruction(to_zone, prev_axis)
        return reach.words(word, metres), tgt, axis


def compute_reach_map(arm, nx: int = 8, ny: int = 11) -> FeedingReachMap | None:
    """Compute a URDF-derived full-cycle feeding reachability map in ~1-2 s using BatchKinematics."""
    bk = batch_ik.for_arm(arm)
    if bk is None:
        return None
    t0 = time.time()
    tz_cfg = cfg.workspace.get("table_height_m", None)
    if tz_cfg is None:
        try:
            tz_cfg = scene.workspace()["table_z"]
        except Exception:  # noqa: BLE001
            return None
    table_z = float(tz_cfg)
    ov_h = float(cfg.workspace.get("overlook_camera_height_m", 0.38) or 0.38)
    comfortable_deg = float(cfg.get("reach.comfortable_margin_deg", 6.0) or 6.0)

    # Derive grid extents from configured table_extent_m, bounded to Kinova Gen3 safe feeding reach (0.35..0.74 m)
    # Near bound 0.35 m keeps the chair clear of the table/shoulder cramp zone so "too close" triggers Move back!
    ext = cfg.workspace.get("table_extent_m", None)
    x_lo, x_hi = (0.35, 0.74)
    y_lo, y_hi = (-0.65, 0.35)
    if ext is not None:
        ex, ey = ext.get("x"), ext.get("y")
        if ex and len(ex) == 2:
            x_lo = max(0.35, min(float(ex[0]) + 0.08, 0.38))
            x_hi = min(0.74, max(float(ex[1]) - 0.15, 0.72))
        if ey and len(ey) == 2:
            y_lo = max(-0.68, float(ey[0]) - 0.05)
            y_hi = min(0.45, float(ey[1]) + 0.05)

    xs = np.linspace(x_lo, x_hi, int(nx))
    ys = np.linspace(y_lo, y_hi, int(ny))
    pts_xy = np.array([(x, y) for x in xs for y in ys], float)
    N = len(pts_xy)

    try:
        _, R_ov = arm.tool(scene.captured("overlook"))
    except Exception:  # noqa: BLE001
        return None

    cam_in_t = scene.cam_in_tool()
    cam_rot_z = scene.cam_rot()[:, 2]
    if cam_in_t is None:
        return None
    tip_tool = getattr(arm, "tip_tool", None)
    if tip_tool is None:
        d_tip = float(cfg.utensil.glass_to_tip_m) + float(cfg.camera.get("glass_to_optical_m", 0.0))
        tip_tool = np.array([0.0, 0.0, (d_tip + float(cam_in_t @ cam_rot_z)) / cam_rot_z[2]])
    floor_z = table_z + float(cfg.bowl.floor_above_table_m) + float(cfg.utensil.punch_floor_margin_m)

    seeds = _feeding_seeds()[:8]
    if not seeds:
        return None
    yaws = (0.0, -45.0, 45.0, -90.0, 90.0, -135.0, 135.0)

    T_ov_list, T_over_list, T_bot_list, R_list, S_list, meta = [], [], [], [], [], []
    for yd in yaws:
        Ry = R_ov if yd == 0.0 else rot("z", yd) @ R_ov
        cam = Ry @ cam_in_t
        ax = Ry @ cam_rot_z
        if -ax[2] < 0.5:
            continue
        off = cam[:2] + ax[:2] * ov_h / -ax[2]
        tz_tool = table_z + ov_h - cam[2]
        tip_off = Ry @ tip_tool
        tip_z = tz_tool + float(tip_off[2])
        down = max(0.02, tip_z - floor_z)
        for i, (x, y) in enumerate(pts_xy):
            T_ov = np.array([x - off[0], y - off[1], tz_tool], float)
            T_over = np.array([x - tip_off[0], y - tip_off[1], tz_tool], float)
            T_bot = np.array([T_over[0], T_over[1], T_over[2] - down], float)
            for sd in seeds:
                T_ov_list.append(T_ov)
                T_over_list.append(T_over)
                T_bot_list.append(T_bot)
                R_list.append(Ry)
                S_list.append(sd)
                meta.append(i)

    best_m = np.full(N, -1.0)
    if meta:
        T_ov_arr = np.array(T_ov_list, float)
        T_over_arr = np.array(T_over_list, float)
        T_bot_arr = np.array(T_bot_list, float)
        R_arr = np.array(R_list, float)
        S_arr = np.array(S_list, float)
        q_ov, ok = bk.ik_batch(T_ov_arr, R_arr, S_arr, iters=45)
        ok &= bk.margins(q_ov) >= 0.0
        idx_live = np.nonzero(ok)[0]
        if len(idx_live):
            q_end, ok_c, m_c = bk.chain_batch(
                q_ov[idx_live],
                [T_ov_arr[idx_live], T_over_arr[idx_live], T_bot_arr[idx_live]],
                [R_arr[idx_live], R_arr[idx_live], R_arr[idx_live]],
                step_m=0.030,
                floor_deg=0.0,
                max_jump_deg=25.0,
                iters=22,
            )
            boxes = _static_boxes()
            surv = np.nonzero(ok_c)[0]
            if len(surv):
                clr_top = bk.link_clear(q_ov[idx_live[surv]], boxes, table_z=table_z)
                clr_bot = bk.link_clear(q_end[surv], boxes, table_z=table_z)
                ok_c[surv] &= clr_top & clr_bot
            for k_live, is_ok in enumerate(ok_c):
                if not is_ok:
                    continue
                pt_i = meta[idx_live[k_live]]
                mg = float(m_c[k_live])
                if mg > best_m[pt_i]:
                    best_m[pt_i] = mg

    m_grid = best_m.reshape(len(xs), len(ys))
    reach_ok = m_grid >= 0.0
    # Cushion check: green requires comfortable_deg AND >= 3 of 4 adjacent cells reachable (~5-6 cm bowl cushion)
    green_grid = np.zeros_like(reach_ok)
    for ix in range(len(xs)):
        for iy in range(len(ys)):
            if m_grid[ix, iy] < comfortable_deg:
                continue
            nbrs = 0
            for dx_, dy_ in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx_, ny_ = ix + dx_, iy + dy_
                if 0 <= nx_ < len(xs) and 0 <= ny_ < len(ys) and reach_ok[nx_, ny_]:
                    nbrs += 1
            if nbrs >= 3:
                green_grid[ix, iy] = True
    amber_grid = reach_ok & ~green_grid

    sweet_xy = None
    if np.any(green_grid):
        ixs, iys = np.nonzero(green_grid)
        w = np.maximum(1.0, m_grid[ixs, iys] - comfortable_deg + 1.0)
        sweet_xy = np.array([float(np.average(xs[ixs], weights=w)), float(np.average(ys[iys], weights=w))], float)
    elif np.any(amber_grid):
        ixs, iys = np.nonzero(amber_grid)
        sweet_xy = np.array([float(np.mean(xs[ixs])), float(np.mean(ys[iys]))], float)

    rmap = FeedingReachMap(
        xs=xs, ys=ys, table_z=table_z, margin=m_grid, comfortable_deg=comfortable_deg,
        green_grid=green_grid, amber_grid=amber_grid, sweet_xy=sweet_xy, compute_s=time.time() - t0,
    )
    log.info("  feeding reachability map: %d/%d green (+%d cushion/amber) in %.2f s (sweet spot %s)",
             int(green_grid.sum()), int(green_grid.size), int(amber_grid.sum()), rmap.compute_s,
             "none" if sweet_xy is None else "(%.2f, %+.2f)" % tuple(sweet_xy))
    return rmap


# ------------------------------------------------------------------ process-wide cache
_MAP_LOCK = threading.Lock()
_COMPUTE_LOCK = threading.Lock()
_MAP_CACHE: tuple[tuple, FeedingReachMap] | None = None


def _cache_key(arm) -> tuple:
    tz = cfg.workspace.get("table_height_m", None)
    ov_h = float(cfg.workspace.get("overlook_camera_height_m", 0.38) or 0.38)
    tff = tuple(np.round(arm.kin.tool_from_flange_m, 4).tolist()) if getattr(arm, "kin", None) is not None else ()
    return (tff, None if tz is None else round(float(tz), 3), round(ov_h, 3),
            round(float(cfg.get("reach.comfortable_margin_deg", 6.0) or 6.0), 1))


def get_reach_map(arm, force: bool = False) -> FeedingReachMap | None:
    """Return cached FeedingReachMap for this robot & table height (computed once in ~1.5 s)."""
    global _MAP_CACHE
    key = _cache_key(arm)
    with _MAP_LOCK:
        if not force and _MAP_CACHE is not None and _MAP_CACHE[0] == key:
            return _MAP_CACHE[1]
    with _COMPUTE_LOCK:
        with _MAP_LOCK:
            if not force and _MAP_CACHE is not None and _MAP_CACHE[0] == key:
                return _MAP_CACHE[1]
        rmap = compute_reach_map(arm)
        if rmap is not None:
            with _MAP_LOCK:
                _MAP_CACHE = (key, rmap)
        return rmap


# ------------------------------------------------------------------ scene camera rendering
def render_overlay(
    rgb: np.ndarray,
    rmap: FeedingReachMap,
    T_sc_arm: np.ndarray,
    intr,
    bowl_xy=None,
    cup_xy=None,
    base_xy=None,
) -> np.ndarray:
    """Render 800x500 RGB live alignment overlay onto a scene-camera frame."""
    H, W = rgb.shape[:2]
    im = np.array(rgb, np.float32, copy=True)
    R_sc, t_sc = T_sc_arm[:3, :3], T_sc_arm[:3, 3]
    fx, fy, cx, cy = float(intr.fx), float(intr.fy), float(intr.cx), float(intr.cy)

    def proj(pts_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_sc = (R_sc @ pts_arm.T).T + t_sc
        valid = p_sc[:, 2] > 0.05
        z = np.where(valid, p_sc[:, 2], 1.0)
        return np.stack([fx * p_sc[:, 0] / z + cx, fy * p_sc[:, 1] / z + cy], axis=1), valid

    nx, ny = len(rmap.xs), len(rmap.ys)
    xx, yy = np.meshgrid(rmap.xs, rmap.ys, indexing="ij")
    grid3 = np.stack([xx, yy, np.full_like(xx, rmap.table_z)], axis=-1).reshape(-1, 3)
    uv_flat, val_flat = proj(grid3)
    uv_grid = uv_flat.reshape(nx, ny, 2)
    val_grid = val_flat.reshape(nx, ny)
    any_ok = rmap.green_grid | rmap.amber_grid

    mask_g_im = Image.new("L", (W, H), 0)
    mask_a_im = Image.new("L", (W, H), 0)
    mg_draw, ma_draw = ImageDraw.Draw(mask_g_im), ImageDraw.Draw(mask_a_im)
    cell_g = np.zeros((nx - 1, ny - 1), dtype=bool)
    cell_a = np.zeros((nx - 1, ny - 1), dtype=bool)
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            if not (val_grid[ix, iy] and val_grid[ix + 1, iy] and val_grid[ix + 1, iy + 1] and val_grid[ix, iy + 1]):
                continue
            quad = [tuple(uv_grid[ix, iy]), tuple(uv_grid[ix + 1, iy]),
                    tuple(uv_grid[ix + 1, iy + 1]), tuple(uv_grid[ix, iy + 1])]
            cg = int(rmap.green_grid[ix, iy]) + int(rmap.green_grid[ix + 1, iy]) + \
                int(rmap.green_grid[ix + 1, iy + 1]) + int(rmap.green_grid[ix, iy + 1])
            ca = int(any_ok[ix, iy]) + int(any_ok[ix + 1, iy]) + int(any_ok[ix + 1, iy + 1]) + int(any_ok[ix, iy + 1])
            if cg >= 3:
                cell_g[ix, iy] = True
                mg_draw.polygon(quad, fill=255)
            elif ca >= 3:
                cell_a[ix, iy] = True
                ma_draw.polygon(quad, fill=255)

    edge_g: list[tuple[tuple[float, float], tuple[float, float]]] = []
    edge_a: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def _edges(grid_bool, out_segs):
        for ix in range(nx - 1):
            for iy in range(ny - 1):
                if not grid_bool[ix, iy]:
                    continue
                if ix == 0 or not grid_bool[ix - 1, iy]:
                    out_segs.append((tuple(uv_grid[ix, iy]), tuple(uv_grid[ix, iy + 1])))
                if ix == nx - 2 or not grid_bool[ix + 1, iy]:
                    out_segs.append((tuple(uv_grid[ix + 1, iy]), tuple(uv_grid[ix + 1, iy + 1])))
                if iy == 0 or not grid_bool[ix, iy - 1]:
                    out_segs.append((tuple(uv_grid[ix, iy]), tuple(uv_grid[ix + 1, iy])))
                if iy == ny - 2 or not grid_bool[ix, iy + 1]:
                    out_segs.append((tuple(uv_grid[ix, iy + 1]), tuple(uv_grid[ix + 1, iy + 1])))

    _edges(cell_g, edge_g)
    _edges(cell_a, edge_a)

    mask_g_np = np.asarray(mask_g_im) > 0
    mask_a_np = (np.asarray(mask_a_im) > 0) & ~mask_g_np
    if np.any(mask_a_np):
        im[mask_a_np] = 0.78 * im[mask_a_np] + 0.22 * AMBER_FILL
    if np.any(mask_g_np):
        im[mask_g_np] = 0.70 * im[mask_g_np] + 0.30 * GREEN_FILL

    out = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).resize(SIZE, Image.BILINEAR)
    sx, sy = SIZE[0] / float(W), SIZE[1] / float(H)
    draw = ImageDraw.Draw(out)

    def sc(pt):
        return (float(pt[0]) * sx, float(pt[1]) * sy)

    for a, b in edge_a:
        draw.line([sc(a), sc(b)], fill=AMBER_EDGE, width=2)
    for a, b in edge_g:
        draw.line([sc(a), sc(b)], fill=GREEN_EDGE, width=3)

    # Dashed arm base centerline (y=0, arm_mount) and wheelchair center (base_link)
    x0, x1 = float(rmap.xs[0]), float(rmap.xs[-1])
    _draw_dashed_ray(draw, proj, sc, 0.0, max(0.25, x0), x1, rmap.table_z, ARM_AXIS, width=2)
    uv_a, val_a = proj(np.array([[max(x0 + 0.14, 0.50), 0.0, rmap.table_z]], float))
    if val_a[0]:
        pa = sc(uv_a[0])
        if 10 <= pa[0] <= SIZE[0] - 10 and 10 <= pa[1] <= SIZE[1] - 10:
            _draw_pill(draw, pa, "ARM", fg=ARM_AXIS)
    if base_xy is not None:
        by = float(base_xy[1])
        _draw_dashed_ray(draw, proj, sc, by, max(0.25, x0), x1, rmap.table_z, BASE_MARK, width=3)
        uv_b, val_b = proj(np.array([[max(x0 + 0.10, 0.45), by, rmap.table_z]], float))
        if val_b[0]:
            px, py = sc(uv_b[0])
            if 10 <= px <= SIZE[0] - 10 and 10 <= py <= SIZE[1] - 10:
                _draw_pill(draw, (px, py), "CHAIR", fg=BASE_MARK)

    # Sweet-spot crosshair
    if rmap.sweet_xy is not None:
        uv_s, val_s = proj(np.array([[rmap.sweet_xy[0], rmap.sweet_xy[1], rmap.table_z]], float))
        if val_s[0]:
            px, py = sc(uv_s[0])
            r = 11.0
            draw.ellipse([px - r, py - r, px + r, py + r], outline=CYAN_MARK, width=2)
            draw.line([(px - r - 4, py), (px + r + 4, py)], fill=CYAN_MARK, width=2)
            draw.line([(px, py - r - 4), (px, py + r + 4)], fill=CYAN_MARK, width=2)
            _draw_pill(draw, (px, py - 20), "FEED ZONE", fg=GREEN_EDGE)

    # Optional tracked cup context badge
    if cup_xy is not None:
        uv_c, val_c = proj(np.array([[float(cup_xy[0]), float(cup_xy[1]), rmap.table_z + 0.05]], float))
        if val_c[0]:
            pc = sc(uv_c[0])
            if 10 <= pc[0] <= SIZE[0] - 10 and 10 <= pc[1] <= SIZE[1] - 10:
                r = 12.0
                draw.ellipse([pc[0] - r, pc[1] - r, pc[0] + r, pc[1] + r], outline=CYAN_MARK, width=3)
                _draw_pill(draw, (pc[0], pc[1] - 20), "CUP", fg=CYAN_MARK)

    # Live bowl marker + bold yellow arrow to green zone
    if bowl_xy is not None:
        bx, by = float(bowl_xy[0]), float(bowl_xy[1])
        st, _ = rmap.check_point((bx, by))
        uv_m, val_m = proj(np.array([[bx, by, rmap.table_z + 0.04]], float))
        if val_m[0]:
            p0 = sc(uv_m[0])
            ring = GREEN_EDGE if st == "green" else AMBER_EDGE if st == "amber" else RED_MARK
            r = 16.0
            draw.ellipse([p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r], outline=ring, width=4)
            _draw_pill(draw, (p0[0], p0[1] + 24), "BOWL", fg=ring)
            if st == "red":
                near_xy, _ = rmap.nearest_target((bx, by))
                if near_xy is not None:
                    uv_n, val_n = proj(np.array([[near_xy[0], near_xy[1], rmap.table_z + 0.04]], float))
                    if val_n[0]:
                        p1 = sc(uv_n[0])
                        _draw_arrow(draw, p0, p1, ARROW_COL, width=4)
                        r2 = 10.0
                        draw.ellipse([p1[0] - r2, p1[1] - r2, p1[0] + r2, p1[1] + r2], outline=ARROW_COL, width=3)

    # Compact top-down mini-map inset (top-right): shows full near/far/left/right reach zone uncropped!
    _draw_topdown_inset(draw, rmap, bowl_xy=bowl_xy, cup_xy=cup_xy, base_xy=base_xy)

    # 1-line status banner across top-left when a live bowl is evaluated
    if bowl_xy is not None:
        st, _ = rmap.check_point(bowl_xy)
        msg, _, _ = rmap.direction_for(bowl_xy)
        banner_fg = GREEN_EDGE if st == "green" else AMBER_EDGE if st == "amber" else RED_MARK
        banner_txt = "ALIGNED -- READY TO START" if st in ("green", "amber") else msg.upper()
        _draw_pill(draw, (170, 22), banner_txt, fg=banner_fg, bg=(14, 18, 22))

    return np.asarray(out)


def _draw_topdown_inset(draw: ImageDraw.ImageDraw, rmap: FeedingReachMap, bowl_xy=None, cup_xy=None, base_xy=None):
    """Draw a 156x156 top-down radar inset in the top-right corner so too-close / too-far / left / right are unmistakable."""
    box_w, box_h = 156, 156
    x0, y0 = SIZE[0] - box_w - 10, 10
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=8, fill=(14, 18, 24), outline=(90, 105, 120), width=2)
    # World bounds in arm_mount frame: x in [0.05, 0.85] (up on map), y in [-0.75, +0.45] (+y left on map)
    wx_lo, wx_hi = 0.05, 0.85
    wy_lo, wy_hi = -0.75, 0.45

    def mpt(wx: float, wy: float) -> tuple[float, float]:
        # +y is LEFT (smaller pixel x), +x is FORWARD (smaller pixel y)
        u = x0 + 10 + (wy_hi - float(wy)) / (wy_hi - wy_lo) * (box_w - 20)
        v = y0 + box_h - 14 - (float(wx) - wx_lo) / (wx_hi - wx_lo) * (box_h - 28)
        return (max(x0 + 6, min(x0 + box_w - 6, u)), max(y0 + 16, min(y0 + box_h - 6, v)))

    # Grid cells (green & amber)
    nx, ny = len(rmap.xs), len(rmap.ys)
    dx = float(rmap.xs[1] - rmap.xs[0]) if nx > 1 else 0.06
    dy = float(rmap.ys[1] - rmap.ys[0]) if ny > 1 else 0.09
    for ix in range(nx):
        for iy in range(ny):
            col = (35, 175, 65) if rmap.green_grid[ix, iy] else (210, 155, 25) if rmap.amber_grid[ix, iy] else None
            if col is None:
                continue
            p_tl = mpt(rmap.xs[ix] + 0.5 * dx, rmap.ys[iy] + 0.5 * dy)
            p_br = mpt(rmap.xs[ix] - 0.5 * dx, rmap.ys[iy] - 0.5 * dy)
            draw.rectangle([min(p_tl[0], p_br[0]), min(p_tl[1], p_br[1]),
                            max(p_tl[0], p_br[0]), max(p_tl[1], p_br[1])], fill=col)

    # Near limit line (TOO CLOSE below this)
    nl_l, nl_r = mpt(float(rmap.xs[0]), wy_hi), mpt(float(rmap.xs[0]), wy_lo)
    draw.line([nl_l, nl_r], fill=(220, 70, 70), width=1)
    # Arm mount (white dot) and chair center (magenta dot)
    pa = mpt(0.08, 0.0)
    draw.ellipse([pa[0] - 4, pa[1] - 4, pa[0] + 4, pa[1] + 4], fill=ARM_AXIS)
    if base_xy is not None:
        pc = mpt(0.08, float(base_xy[1]))
        draw.rectangle([pc[0] - 8, pc[1] - 4, pc[0] + 8, pc[1] + 4], outline=BASE_MARK, width=2)
    # Cup & Bowl dots + arrow
    if cup_xy is not None:
        cp = mpt(cup_xy[0], cup_xy[1])
        draw.ellipse([cp[0] - 4, cp[1] - 4, cp[0] + 4, cp[1] + 4], outline=CYAN_MARK, width=2)
    if bowl_xy is not None:
        st, _ = rmap.check_point(bowl_xy)
        bp = mpt(bowl_xy[0], bowl_xy[1])
        col = GREEN_EDGE if st == "green" else AMBER_EDGE if st == "amber" else RED_MARK
        if st == "red":
            tgt, _ = rmap.nearest_target(bowl_xy)
            if tgt is not None:
                _draw_arrow(draw, bp, mpt(tgt[0], tgt[1]), ARROW_COL, width=2)
        draw.ellipse([bp[0] - 5, bp[1] - 5, bp[0] + 5, bp[1] + 5], fill=col, outline=(255, 255, 255), width=1)
    draw.text((x0 + 8, y0 + 3), "TOP VIEW", fill=(190, 205, 220))


def _draw_pill(draw: ImageDraw.ImageDraw, center: tuple[float, float], text: str, fg, bg=(18, 22, 26)):
    try:
        bb = draw.textbbox((0, 0), text)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
    except Exception:  # noqa: BLE001
        tw, th = 6 * len(text), 10
    px = max(tw / 2.0 + 8.0, min(SIZE[0] - tw / 2.0 - 8.0, float(center[0])))
    py = max(th / 2.0 + 6.0, min(SIZE[1] - th / 2.0 - 6.0, float(center[1])))
    draw.rounded_rectangle([px - tw / 2 - 5, py - th / 2 - 3, px + tw / 2 + 5, py + th / 2 + 3],
                           radius=4, fill=bg, outline=fg, width=2)
    draw.text((px - tw / 2, py - th / 2 - 1), text, fill=fg)


def _draw_dashed_ray(draw, proj, sc, y_m: float, x0: float, x1: float, z_m: float, color, width: int = 2, dashes: int = 9):
    xs = np.linspace(float(x0), float(x1), int(dashes) * 2 + 1)
    pts = np.stack([xs, np.full_like(xs, float(y_m)), np.full_like(xs, float(z_m))], axis=1)
    uv, val = proj(pts)
    for k in range(0, len(xs) - 1, 2):
        if val[k] and val[k + 1]:
            draw.line([sc(uv[k]), sc(uv[k + 1])], fill=color, width=width)


def _draw_arrow(draw, p0: tuple[float, float], p1: tuple[float, float], color, width: int = 4):
    draw.line([p0, p1], fill=color, width=width)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 8.0:
        return
    ux, uy = dx / L, dy / L
    head = min(18.0, 0.35 * L)
    ang = math.radians(28.0)
    ca, sa = math.cos(ang), math.sin(ang)
    left = (p1[0] - head * (ux * ca - uy * sa), p1[1] - head * (ux * sa + uy * ca))
    right = (p1[0] - head * (ux * ca + uy * sa), p1[1] - head * (-ux * sa + uy * ca))
    draw.polygon([p1, left, right], fill=color)


def _lookup_tf(edges: dict[tuple[str, str], np.ndarray], src: str, dst: str) -> np.ndarray | None:
    adj: dict[str, list[tuple[str, np.ndarray]]] = {}
    for (a, b), T in edges.items():
        adj.setdefault(a, []).append((b, T))
        adj.setdefault(b, []).append((a, np.linalg.inv(T)))
    q = deque([(src, np.eye(4))])
    seen = {src}
    while q:
        u, Tu = q.popleft()
        if u == dst:
            return Tu
        for v, Tuv in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                q.append((v, Tu @ Tuv))
    return None


class AlignView:
    """Live scene-camera alignment overlay published via RunUI (/engine_overlay/image_raw) while aligning the chair."""

    def __init__(self, ui, node, arm, bowl_xy=None, cup_xy=None, rate_hz: float = 3.0):
        self.ui, self.node, self.arm = ui, node, arm
        self.period = 1.0 / max(0.5, float(rate_hz))
        self._lock = threading.Lock()
        self._bowl_xy = None if bowl_xy is None else np.asarray(bowl_xy, float)[:2]
        self._cup_xy = None if cup_xy is None else np.asarray(cup_xy, float)[:2]
        self._rgb: np.ndarray | None = None
        self._intr = None
        self._frame_id: str | None = None
        self._tf_edges: dict[tuple[str, str], np.ndarray] = {}
        self._T_sc_arm: np.ndarray | None = None
        self._rmap: FeedingReachMap | None = None
        self._subs = []
        self._quit = threading.Event()
        self._is_shown = False
        self._failed = False
        self.frames = 0
        self._thread: threading.Thread | None = None

    def set_targets(self, bowl_xy=None, cup_xy=None) -> None:
        with self._lock:
            if bowl_xy is not None:
                self._bowl_xy = np.asarray(bowl_xy, float)[:2]
            if cup_xy is not None:
                self._cup_xy = np.asarray(cup_xy, float)[:2]

    def start(self) -> None:
        try:
            self._rmap = get_reach_map(self.arm)
            if self._rmap is None or self.node is None:
                return
            self._subscribe()
            self._thread = threading.Thread(target=self._run, name="feed_align_view", daemon=True)
            self._thread.start()
        except Exception as e:  # noqa: BLE001
            log.warning("  alignment overlay: start failed (%s: %s) -- continuing without overlay", type(e).__name__, e)

    def _subscribe(self) -> None:
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import CameraInfo, Image as ImageMsg
        from tf2_msgs.msg import TFMessage

        cbg = ReentrantCallbackGroup()
        sc = cfg.get("scene_camera.streams", None) or {}
        img_topic = str(sc.get("colour_topic", "/scene_camera/color/image_raw"))
        info_topic = str(sc.get("colour_info_topic", "/scene_camera/color/camera_info"))
        tf_qos = QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        def on_img(m):
            arr = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            rgb = arr[:, :, ::-1].copy() if m.encoding == "bgr8" else arr.copy()
            with self._lock:
                self._rgb = rgb

        def on_info(m):
            from rammp_feeding.camera import Intrinsics
            with self._lock:
                self._intr = Intrinsics.from_camera_info(m)
                self._frame_id = m.header.frame_id

        def on_tf(m):
            with self._lock:
                for tr in m.transforms:
                    t, r = tr.transform.translation, tr.transform.rotation
                    T = np.eye(4)
                    T[:3, :3] = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
                    T[:3, 3] = [t.x, t.y, t.z]
                    self._tf_edges[(tr.header.frame_id, tr.child_frame_id)] = T
                self._T_sc_arm = None

        self._subs.append(self.node.create_subscription(ImageMsg, img_topic, on_img, 1, callback_group=cbg))
        self._subs.append(self.node.create_subscription(CameraInfo, info_topic, on_info, 1, callback_group=cbg))
        self._subs.append(self.node.create_subscription(TFMessage, "/tf_static", on_tf, tf_qos, callback_group=cbg))

    def _run(self) -> None:
        while not self._quit.is_set():
            t0 = time.time()
            try:
                with self._lock:
                    rgb = None if self._rgb is None else self._rgb.copy()
                    intr, fid, T_sc_arm = self._intr, self._frame_id, self._T_sc_arm
                    bowl_xy = None if self._bowl_xy is None else self._bowl_xy.copy()
                    cup_xy = None if self._cup_xy is None else self._cup_xy.copy()
                    base_xy = None
                    base = getattr(getattr(self.arm, "kin", None), "base", "arm_mount")
                    if T_sc_arm is None and fid and self._tf_edges:
                        T_arm_sc = _lookup_tf(self._tf_edges, base, fid)
                        if T_arm_sc is not None:
                            T_sc_arm = np.linalg.inv(T_arm_sc)
                            self._T_sc_arm = T_sc_arm
                    if self._tf_edges:
                        T_ab = _lookup_tf(self._tf_edges, base, "base_link")
                        if T_ab is not None:
                            base_xy = T_ab[:2, 3].copy()
                if rgb is not None and intr is not None and T_sc_arm is not None and self._rmap is not None:
                    frame = render_overlay(rgb, self._rmap, T_sc_arm, intr,
                                           bowl_xy=bowl_xy, cup_xy=cup_xy, base_xy=base_xy)
                    if self.ui.publish_overlay_image(image_msg(frame)):
                        self.frames += 1
                        if not self._is_shown:
                            self.ui.show_overlay()
                            self._is_shown = True
                            log.info("  alignment overlay: shown on screen (green feeding zone on scene camera)")
            except Exception as e:  # noqa: BLE001
                if not self._failed:
                    log.warning("  alignment overlay: frame failed (%s: %s) -- stopping", type(e).__name__, e)
                    self._failed = True
                break
            self._quit.wait(max(0.05, self.period - (time.time() - t0)))

    def close(self) -> None:
        self._quit.set()
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)
        for s in self._subs:
            try:
                self.node.destroy_subscription(s)
            except Exception:  # noqa: BLE001
                pass
        self._subs.clear()
        if self._is_shown:
            try:
                self.ui.hide_overlay()
                log.info("  alignment overlay: hidden (%d frames sent)", self.frames)
            except Exception:  # noqa: BLE001
                pass
            self._is_shown = False


class LiveTopicOverlay:
    """Lazy 1-Hz publisher on /feeding/reachability_overlay + boot-time reachability map warmer."""

    def __init__(self, node, topic: str = "/feeding/reachability_overlay", rate_hz: float = 1.0):
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import CameraInfo, Image as ImageMsg
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage

        self.node = node
        self.pub = node.create_publisher(ImageMsg, topic, 1)
        self._lock = threading.Lock()
        self._rgb: np.ndarray | None = None
        self._intr = None
        self._frame_id: str | None = None
        self._tf_edges: dict[tuple[str, str], np.ndarray] = {}
        self._T_sc_arm: np.ndarray | None = None
        self._urdf: str | None = None
        self._arm_stub = None
        self._busy = False

        cbg = ReentrantCallbackGroup()
        sc = cfg.get("scene_camera.streams", None) or {}
        img_topic = str(sc.get("colour_topic", "/scene_camera/color/image_raw"))
        info_topic = str(sc.get("colour_info_topic", "/scene_camera/color/camera_info"))
        urdf_topic = str(cfg.get("ros.robot_description", "/arm/robot_description"))
        tl_qos = QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        def on_img(m):
            if self.pub.get_subscription_count() == 0:
                return
            arr = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            rgb = arr[:, :, ::-1].copy() if m.encoding == "bgr8" else arr.copy()
            with self._lock:
                self._rgb = rgb

        def on_info(m):
            from rammp_feeding.camera import Intrinsics
            with self._lock:
                self._intr = Intrinsics.from_camera_info(m)
                self._frame_id = m.header.frame_id

        def on_tf(m):
            with self._lock:
                for tr in m.transforms:
                    t, r = tr.transform.translation, tr.transform.rotation
                    T = np.eye(4)
                    T[:3, :3] = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
                    T[:3, 3] = [t.x, t.y, t.z]
                    self._tf_edges[(tr.header.frame_id, tr.child_frame_id)] = T
                self._T_sc_arm = None

        def on_urdf(m):
            start_warm = False
            with self._lock:
                if m.data and self._urdf is None:
                    self._urdf = m.data
                    start_warm = True
            if start_warm:
                threading.Thread(target=self._warm_once, name="feed_reach_boot_warm", daemon=True).start()

        self._cbg = cbg
        self._img_topic = img_topic
        self._info_topic = info_topic
        self._img_cls = ImageMsg
        self._info_cls = CameraInfo
        self._on_img = on_img
        self._on_info = on_info
        self._cam_subs: list = []
        # Only subscribe to latched metadata at boot; high-bandwidth 30 Hz scene camera image/info subscriptions are
        # created lazily in _sync_camera_subs() only while a viewer subscribes to /feeding/reachability_overlay.
        self._subs = [
            node.create_subscription(TFMessage, "/tf_static", on_tf, tl_qos, callback_group=cbg),
            node.create_subscription(String, urdf_topic, on_urdf, tl_qos, callback_group=cbg),
        ]
        self._timer = node.create_timer(1.0 / max(0.2, float(rate_hz)), self._tick, callback_group=cbg)

    def _sync_camera_subs(self, want: bool) -> None:
        """Create scene-camera image/info subscriptions only when a viewer is subscribed, and destroy them as soon as
        the last viewer disconnects so CycloneDDS/rclpy does not deserialize 30 Hz RGB frames while idle."""
        if want and not self._cam_subs:
            self._cam_subs = [
                self.node.create_subscription(self._img_cls, self._img_topic, self._on_img, 1, callback_group=self._cbg),
                self.node.create_subscription(self._info_cls, self._info_topic, self._on_info, 1, callback_group=self._cbg),
            ]
        elif not want and self._cam_subs:
            subs, self._cam_subs = self._cam_subs, []
            for s in subs:
                try:
                    self.node.destroy_subscription(s)
                except Exception:  # noqa: BLE001
                    pass
            with self._lock:
                self._rgb = None

    def close(self) -> None:
        self._sync_camera_subs(False)
        for s in self._subs:
            try:
                self.node.destroy_subscription(s)
            except Exception:  # noqa: BLE001
                pass
        self._subs = []
        try:
            self.node.destroy_timer(self._timer)
        except Exception:  # noqa: BLE001
            pass

    def _ensure_arm(self):
        if self._arm_stub is not None:
            return self._arm_stub
        with self._lock:
            urdf = self._urdf
        if not urdf:
            return None
        from types import SimpleNamespace
        from rammp_feeding.kinematics import Chain
        kin = Chain(urdf, cfg.arm.get("tool_from_flange_m", None))
        self._arm_stub = SimpleNamespace(kin=kin, tool=kin.fk)
        return self._arm_stub

    def _warm_once(self) -> None:
        try:
            arm = self._ensure_arm()
            if arm is not None:
                get_reach_map(arm)
        except Exception as e:  # noqa: BLE001
            log.debug("feeding reach boot warm skipped: %s", e)

    def _tick(self) -> None:
        has_viewer = self.pub.get_subscription_count() > 0
        self._sync_camera_subs(has_viewer)
        if self._busy or not has_viewer:
            return
        self._busy = True
        try:
            arm = self._ensure_arm()
            rmap = None if arm is None else get_reach_map(arm)
            if rmap is None:
                return
            with self._lock:
                rgb = None if self._rgb is None else self._rgb.copy()
                intr, fid, T_sc_arm = self._intr, self._frame_id, self._T_sc_arm
                base_xy = None
                base = getattr(getattr(arm, "kin", None), "base", "arm_mount")
                if T_sc_arm is None and fid and self._tf_edges:
                    T_arm_sc = _lookup_tf(self._tf_edges, base, fid)
                    if T_arm_sc is not None:
                        T_sc_arm = np.linalg.inv(T_arm_sc)
                        self._T_sc_arm = T_sc_arm
                if self._tf_edges:
                    T_ab = _lookup_tf(self._tf_edges, base, "base_link")
                    if T_ab is not None:
                        base_xy = T_ab[:2, 3].copy()
            if rgb is None or intr is None or T_sc_arm is None:
                return
            bowl_xy = None
            try:
                from rammp_feeding.config import read_json, state_dir
                st_f = state_dir() / "scene_state.json"
                if st_f.exists():
                    d = read_json(st_f)
                    if d.get("bowl_xy") and (time.time() - float(d.get("t", 0.0))) < 300.0:
                        bowl_xy = d["bowl_xy"]
            except Exception:  # noqa: BLE001
                pass
            frame = render_overlay(rgb, rmap, T_sc_arm, intr, bowl_xy=bowl_xy, base_xy=base_xy)
            self.pub.publish(image_msg(frame))
        except Exception as e:  # noqa: BLE001
            log.debug("feeding reach topic overlay tick skipped: %s", e)
        finally:
            self._busy = False


def guide_alignment(
    node,
    arm,
    ui,
    ctx,
    read_xy,
    initial_xy,
    cup_xy=None,
    read_cup_xy=None,
    budget_s: float = 120.0,
) -> str:
    """Interactive pre-start wheelchair alignment with live scene-camera overlay.

    Only called when initial_xy is RED (out of reach). Updates at ~1 Hz as the user drives the chair:
      - Shows green high-confidence zone + yellow arrow on the live scene camera
      - Plain-English direction ("Move closer, about 10 cm" / "Good position. Ready to start?")
      - Always offers Start (when green/amber) or Start anyway (escape hatch if tracker is noisy) + Stop.
    Returns tapped button id ('start' or 'start_anyway'), raises OutOfReach on timeout or no UI.
    """
    rmap = get_reach_map(arm)
    if rmap is None:
        return "start"
    if getattr(ui, "connected", None) is False:
        msg, _, _ = rmap.direction_for(initial_xy)
        raise reach.OutOfReach("bowl at (%.3f, %.3f) is out of reach: %s" % (*initial_xy, msg), msg)

    view = AlignView(ui, node, arm, bowl_xy=initial_xy, cup_xy=cup_xy)
    view.start()
    end = time.monotonic() + max(15.0, float(budget_s))
    cur_xy = None if initial_xy is None else tuple(float(v) for v in initial_xy[:2])
    axis = None
    last_msg = ""
    try:
        while True:
            ctx.checkpoint()
            if cur_xy is not None:
                st, _ = rmap.check_point(cur_xy)
                msg, _, axis = rmap.direction_for(cur_xy, axis)
                ready = st in ("green", "amber")
            else:
                st, ready = "amber", True
                msg = "Line up the bowl inside the green zone, then tap Start."
            if msg != last_msg:
                log.info("  align: (%s at %s) -> %s", st,
                         "none" if cur_xy is None else "%.3f, %.3f" % cur_xy, msg)
                last_msg = msg
            ctx.progress("align", 0.02, msg, pausable=False)
            buttons = [START_BUTTON] if ready else [START_ANYWAY_BUTTON]
            tapped = ui.ask(msg, buttons, timeout_s=1.2)
            if tapped in ("start", "start_anyway"):
                log.info("  align: user tapped %s (bowl %s) -- proceeding", tapped, st)
                return tapped
            if getattr(ui, "connected", None) is False:
                raise reach.OutOfReach("alignment panel disconnected (last told: %s)" % msg, msg)
            if time.monotonic() >= end:
                raise reach.OutOfReach("not aligned within %.0f s (last told: %s)" % (budget_s, msg), msg)
            fresh = read_xy()
            fresh_cup = None if read_cup_xy is None else read_cup_xy()
            if fresh is not None:
                cur_xy = (float(fresh[0]), float(fresh[1]))
            if fresh is not None or fresh_cup is not None:
                view.set_targets(bowl_xy=cur_xy if fresh is not None else None, cup_xy=fresh_cup)
    finally:
        view.close()
