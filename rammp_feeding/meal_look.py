"""Meal mode's look (meal.look in config/rammp.yaml): the wrist camera, from one high pose over the table, finds the
meal's items -- the food's container, the fork's holder and the drinks -- where the scene camera sees them in a line and
loses the ones behind (the drink behind the bowl and the holder, 2026-12-10).

  look()    at the captured pose `meal_look` (rammp capture meal_look; not captured: fork_look, the pick's own look,
            said in the log): one colour frame, the depth's median, one SAM3 call with every role's words, and each
            detection measured in the arm's base frame from the depth inside its mask (as rammp_drinking's
            gaze.cup_body_xy and perception.perceive measure theirs)
  items()   the detections as items, each with a role (food, fork, drink): detections of one object (several words fire
            on it; "cup" fires on a food cup) are merged by where they stand, the role the best score's, the fork's
            holder the one beside where the last pick found it, one food container (the one nearest the tapped or laid
            bowl)
  world()   the items as the orchestrator's world state has its tracked objects (rammp_feeding.selection's records:
            perception_class, last_pose, pose_frame_id, last_size, last_seen), so the meal's bowl
            (scene_camera.from_selection) and the drink's first look (rammp_drinking's gaze, through its activate) are
            aimed from this look by the code that aims them from the tracker today. Coarse, as the tracker's is: each
            routine measures its own object from its own close look
  frame()   the look's picture for the screen, in wrist_view's style (place_container's picker's: the items tinted its
            green, its yellow ring round the one the default button is for, no words in the picture), and item_at() the
            item under a tap on it

A measurement: the points inside the mask higher than above_table_m over the table; the top the 95th percentile of
their heights; the centre the middle of the top band's extent (a rim or a lid is seen all round from above, where the
side is seen only on the camera's side: a median leans that way, the extent does not); the radius half that extent. Too few
points (a can's sheen, a glass): the mask's foot -- of its pixels laid on the table along their rays, the nearest the
camera -- moved the role's nominal radius further from the camera, said as "by its foot". Sizes outside the role's size_m are
dropped, each with its why in the log and the run record (event meal_look).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rammp_feeding.config import cfg

log = logging.getLogger("rammp")

ROLES = ("food", "fork", "drink")
CLASS = {"food": "food container", "fork": "fork holder", "drink": "drink cup"}     # the world records' perception_class
DEFAULTS = dict(
    pose="meal_look", fallback_pose="fork_look",
    prompts=dict(food=["bowl", "food container", "dish"], fork=["fork holder", "utensil holder"],
                 drink=["cup", "mug", "soda can", "tumbler"]),
    score=0.3, depth_frames=10, depth_wait_s=3.0, min_points=80, above_table_m=0.012, top_band_m=0.015,
    merge_m=0.05, holder_near_m=0.08, food_near_m=0.15, max_range_m=0.95,
    size_m=dict(food=dict(height=[0.025, 0.16], radius=[0.03, 0.13], nominal_radius=0.05, nominal_height=0.08),
                fork=dict(height=[0.02, 0.30], radius=[0.01, 0.12], nominal_radius=0.04, nominal_height=0.19),
                drink=dict(height=[0.05, 0.30], radius=[0.02, 0.08], nominal_radius=0.035, nominal_height=0.12)),
)


def L() -> dict:
    """meal.look, read afresh, over DEFAULTS (a site file names only what it changes)."""
    d = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in dict(cfg.get("meal.look", {}) or {}).items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            for kk, vv in dict(v).items():
                d[k][kk] = dict(d[k].get(kk) or {}, **dict(vv)) if isinstance(vv, dict) else vv
        else:
            d[k] = v
    return d


@dataclass
class Item:
    role: str                         # food, fork or drink
    label: str                        # SAM3's word for it (the best score's)
    score: float
    xyz: list                         # the centre x, y and the top's z, the arm's base frame
    radius_m: float
    height_m: float                   # its top over the table
    box: list                         # x1 y1 x2 y2, the colour image's pixels
    points: int                       # depth points it was measured from (0: placed by its foot)
    how: str = "depth"                # depth, or foot (no depth on it: its foot on the table)
    mask: np.ndarray | None = field(default=None, repr=False)
    instance_id: str = ""             # its id in world()'s objects

    def brief(self) -> dict:
        return dict(role=self.role, label=self.label, score=round(self.score, 2), xyz=[round(float(v), 3) for v in self.xyz],
                    radius_m=round(self.radius_m, 3), height_m=round(self.height_m, 3), points=self.points, how=self.how,
                    instance_id=self.instance_id)


# ------------------------------------------------------------------ the geometry (no robot)
def table_height(W: np.ndarray, site: float | None) -> float:
    """The table's top: the site's (workspace.table_height_m), else the height most of the look's points share (1 cm
    bins: the table fills a high look's image)."""
    if site is not None:
        return float(site)
    z = W[:, 2][np.isfinite(W[:, 2])]
    if not len(z):
        raise ValueError("no depth in the look: the table's height is not known (workspace.table_height_m unset)")
    lo, hi = np.percentile(z, [1, 99])
    edges = np.arange(lo - 0.005, hi + 0.015, 0.01)
    if len(edges) < 2:
        return float(np.median(z))
    n, _ = np.histogram(z, edges)
    i = int(np.argmax(n))
    return float(np.median(z[(z >= edges[i]) & (z < edges[i + 1])]))


def measure(pts: np.ndarray, tz: float, P: dict) -> dict | str:
    """An object from the base-frame points inside its mask -> dict(xy, top_z, radius_m, height_m, points), or why not."""
    up = pts[pts[:, 2] > tz + float(P["above_table_m"])] if len(pts) else pts
    if len(up) < int(P["min_points"]):
        return "%d points over the table (needs %d)" % (len(up), int(P["min_points"]))
    top = float(np.percentile(up[:, 2], 95))
    band = up[up[:, 2] >= top - max(float(P["top_band_m"]), 0.25 * (top - tz))]
    lo, hi = np.percentile(band[:, :2], [2, 98], axis=0)   # the band's extent: the side seen below the top lies on
    c = 0.5 * (lo + hi)                                     # the same outline, so it moves neither edge
    r = float(0.25 * ((hi - lo)[0] + (hi - lo)[1]))
    return dict(xy=[float(c[0]), float(c[1])], top_z=top, radius_m=r, height_m=top - tz, points=int(len(up)))


def by_foot(mask: np.ndarray, o: np.ndarray, Rc: np.ndarray, cam, tz: float, radius_m: float) -> dict | str:
    """No depth on it: its foot -- of the mask's pixels laid on the table along their rays, the ones nearest the camera
    (level): the near edge of its base, whichever way up the image is; a pixel higher on it lands further off -- moved
    radius_m further from the camera. o, Rc: the camera in the base frame (scene.camera_pose)."""
    vv, uu = np.nonzero(mask)
    if not len(vv):
        return "an empty mask"
    k = max(1, len(vv) // 4000)
    u, v = uu[::k].astype(float), vv[::k].astype(float)
    d = cam.ray(u, v, np.ones_like(u)).T @ Rc.T             # the pixels' rays, base frame
    down = d[:, 2] < -1e-6
    if not down.any():
        return "none of its rays meets the table (the camera looks up there)"
    p = o + d[down] * ((tz - o[2]) / d[down, 2])[:, None]
    dist = np.linalg.norm(p[:, :2] - o[:2], axis=1)
    foot = np.median(p[dist <= np.percentile(dist, 3)][:, :2], 0)
    away = foot - o[:2]
    n = float(np.linalg.norm(away))
    xy = foot + (radius_m * away / n if n > 1e-6 else 0.0)
    return dict(xy=[float(xy[0]), float(xy[1])], top_z=float("nan"), radius_m=float(radius_m), height_m=float("nan"),
                points=0)


def _role_of(label: str, P: dict) -> str | None:
    return next((r for r in ROLES if label in [str(p) for p in P["prompts"].get(r, [])]), None)


def _fits(role: str, m: dict, P: dict) -> str:
    S = P["size_m"][role]
    if m["points"] == 0:                                    # (by its foot: no size to judge)
        return ""
    for key, name in (("height_m", "height"), ("radius_m", "radius")):
        lo, hi = (float(v) for v in S[name])
        if not lo <= m[key] <= hi:
            return "its %s %.0f mm is not a %s's (%.0f-%.0f mm)" % (name, 1000 * m[key], role, 1000 * lo, 1000 * hi)
    return ""


def items(measured: list, P: dict, holder_xy=None, food_xy=None) -> tuple[list, list]:
    """measured: [(Detection-like with label / score / box / mask, measure()'s or by_foot()'s dict)] -> (the items, one a
    role and an object; the dropped, as words). holder_xy: the fork's opening where the last pick found it (or None);
    food_xy: where the tapped or laid bowl is (or None)."""
    dropped, cands = [], []
    for d, m in measured:
        role = _role_of(d.label, P)
        if role is None:
            dropped.append("%r: not a word of any role" % d.label)
            continue
        cands.append((d, m, role))
    groups: list[list] = []                                 # detections of one object: within merge_m of its best
    for c in sorted(cands, key=lambda c: -c[0].score):
        for g in groups:
            if np.linalg.norm(np.subtract(c[1]["xy"], g[0][1]["xy"])) <= float(P["merge_m"]):
                g.append(c)
                break
        else:
            groups.append([c])
    out: list[Item] = []
    for g in groups:
        g = sorted(g, key=lambda c: (c[1]["points"] == 0, -c[0].score))     # (a depth reading before a foot's)
        xy = g[0][1]["xy"]
        if float(np.linalg.norm(xy)) > float(P["max_range_m"]):              # (the far side of the table, the next
            dropped.append("%r at (%.3f, %.3f): %.2f m from the arm's base, beyond its reach (at most %.2f)" % (
                g[0][0].label, *xy, float(np.linalg.norm(xy)), float(P["max_range_m"])))   # table: not this meal's)
            continue
        at_holder = holder_xy is not None and np.linalg.norm(np.subtract(xy, holder_xy)) <= float(P["holder_near_m"])
        # where the last pick found the holder: the holder, whatever word fired; else the first whose own role's size fits
        pick = next(((c[0], c[1], "fork" if at_holder else c[2]) for c in g
                     if not _fits("fork" if at_holder else c[2], c[1], P)), None)
        if pick is None:
            dropped.append("%r at (%.3f, %.3f): %s" % (g[0][0].label, *xy,
                                                        _fits("fork" if at_holder else g[0][2], g[0][1], P)))
            continue
        d, m, role = pick
        out.append(Item(role=role, label=d.label, score=float(d.score),
                        xyz=[m["xy"][0], m["xy"][1], m["top_z"]], radius_m=float(m["radius_m"]),
                        height_m=float(m["height_m"]), box=[float(v) for v in d.box], points=int(m["points"]),
                        how="foot" if m["points"] == 0 else "depth", mask=getattr(d, "mask", None)))
    foods = [i for i in out if i.role == "food"]
    if len(foods) > 1:                                      # one food container: nearest the known bowl, else the best
        keep = (min(foods, key=lambda i: np.linalg.norm(np.subtract(i.xyz[:2], food_xy))) if food_xy is not None else
                max(foods, key=lambda i: i.score))
        if food_xy is not None and np.linalg.norm(np.subtract(keep.xyz[:2], food_xy)) > float(P["food_near_m"]):
            keep = max(foods, key=lambda i: i.score)
        for i in foods:
            if i is not keep:
                dropped.append("%r at (%.3f, %.3f): a second food container (kept the one at (%.3f, %.3f))" % (
                    i.label, *i.xyz[:2], *keep.xyz[:2]))
                out.remove(i)
    forks = [i for i in out if i.role == "fork"]
    if len(forks) > 1:
        keep = (min(forks, key=lambda i: np.linalg.norm(np.subtract(i.xyz[:2], holder_xy))) if holder_xy is not None
                else max(forks, key=lambda i: i.score))
        for i in forks:
            if i is not keep:
                dropped.append("%r at (%.3f, %.3f): a second fork holder" % (i.label, *i.xyz[:2]))
                out.remove(i)
    # (the drinks left to right in the picture: the menu's "the left can", "the right can")
    out.sort(key=lambda i: (ROLES.index(i.role), 0.5 * (i.box[0] + i.box[2]) if i.role == "drink" else -i.score))
    n = {r: 0 for r in ROLES}
    for i in out:
        n[i.role] += 1
        i.instance_id = "meal_%s_%d" % (i.role, n[i.role])
    return out, dropped


def world(found: list, base_frame: str, live: dict | None = None, t: float | None = None, tz: float | None = None,
          front_bias_frac: float = 0.5, P: dict | None = None) -> dict:
    """The orchestrator's world state as selection reads it (objects[id] = perception_class, last_pose, pose_frame_id,
    last_size, last_seen), the live one's other objects kept, with this look's items in the arm's base frame.

    selection.point() moves a record's centre level away from its frame's origin by front_bias_frac x its radius (the
    scene camera's front-surface bias). These centres are measured, so each is written that much nearer the base's
    origin and comes back out of point() where it was measured. A record's box stands on the table (its centre half
    its height up: what the bowl's and the cup's heights are read from); an item placed by its foot has no height of
    its own and takes its role's nominal_height, on the table tz."""
    P = L() if P is None else P
    t = time.time() if t is None else float(t)
    w = {k: v for k, v in dict(live or {}).items() if k != "objects"}
    objects = dict((live or {}).get("objects") or {})
    for i in found:
        c = np.array(i.xyz[:2], float)
        n = float(np.linalg.norm(c))
        shift = float(front_bias_frac) * float(i.radius_m)
        raw = c - (shift * c / n if n > max(shift, 1e-6) else 0.0)
        h = i.height_m if np.isfinite(i.height_m) else float(P["size_m"][i.role]["nominal_height"])
        top = i.xyz[2] if np.isfinite(i.xyz[2]) else (float(tz) if tz is not None else 0.0) + h
        objects[i.instance_id] = dict(
            perception_class=CLASS[i.role], pose_frame_id=str(base_frame), last_seen=t,
            last_pose=dict(x=float(raw[0]), y=float(raw[1]), z=float(top - 0.5 * h)),
            last_size=dict(x=2.0 * float(i.radius_m), y=2.0 * float(i.radius_m), z=float(h)),
            source="meal_look", label=i.label, score=float(i.score))
    w["objects"] = objects
    return w


# ------------------------------------------------------------------ the picture
GREEN = np.array([40.0, 220.0, 90.0])   # wrist_view's (place_container's): "what it found"
RING = (255, 230, 60)                    # wrist_view's: "the one it will go for"
RING_W = 4
SIZE = (800, 500)                        # wrist_view's frame (w, h)


def frame(rgb: np.ndarray, found: list, chosen: str = "", size=SIZE) -> tuple[np.ndarray, dict]:
    """The look's picture: every item tinted, the chosen one (its instance_id) ringed; the whole image, letterboxed
    into size. -> (H x W x 3 uint8, the mapping item_at() needs)."""
    from PIL import Image, ImageDraw
    a = rgb.astype(np.float32)
    for i in found:
        if i.mask is not None and i.mask.shape == rgb.shape[:2]:
            a[i.mask] = 0.55 * a[i.mask] + 0.45 * GREEN
    im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for i in found:
        if i.instance_id == chosen:
            x1, y1, x2, y2 = i.box
            pad = 6
            dr.ellipse([x1 - pad, y1 - pad, x2 + pad, y2 + pad], outline=RING, width=RING_W)
    h, w = rgb.shape[:2]
    s = min(size[0] / w, size[1] / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    ox, oy = (size[0] - nw) // 2, (size[1] - nh) // 2
    canvas = Image.new("RGB", tuple(size), (0, 0, 0))
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (ox, oy))
    return np.asarray(canvas), dict(scale=s, offset=[ox, oy], size=list(size))


def item_at(tap_point, image_size, mapping: dict, found: list) -> Item | None:
    """The item under a tap on frame()'s picture (tap_point in the pixels of image_size, as the bridge sends an
    image_tapped; the picture may have been resized on its way): the smallest box that holds it, or None."""
    sx = mapping["size"][0] / float(image_size[0]) if image_size and image_size[0] else 1.0
    sy = mapping["size"][1] / float(image_size[1]) if image_size and image_size[1] else 1.0
    u = (float(tap_point[0]) * sx - mapping["offset"][0]) / mapping["scale"]
    v = (float(tap_point[1]) * sy - mapping["offset"][1]) / mapping["scale"]
    hit = [i for i in found if i.box[0] <= u <= i.box[2] and i.box[1] <= v <= i.box[3]]
    return min(hit, key=lambda i: (i.box[2] - i.box[0]) * (i.box[3] - i.box[1])) if hit else None


# ------------------------------------------------------------------ the robot
def joints() -> tuple[list, str]:
    """The look's joints and the pose's name: meal.look.pose as captured, else meal.look.fallback_pose."""
    from rammp_feeding import config, scene
    P = L()
    for name in (str(P["pose"]), str(P["fallback_pose"])):
        if (config.state_dir() / ("%s.json" % name)).exists():
            return scene.captured(name), name
    raise FileNotFoundError("neither %s nor %s is captured (rammp capture %s)" % (P["pose"], P["fallback_pose"],
                                                                                P["pose"]))


def _holder_xy():
    try:
        from rammp_feeding import fork
        c = (fork.state().get("stand") or {}).get("centre")
        return None if c is None else [float(c[0]), float(c[1])]
    except Exception:  # noqa: BLE001
        return None


def look(robot, arm, out: Path | None = None, food_xy=None) -> dict:
    """With the arm still at the look's pose: dict(items, dropped, rgb, q, table_z, t, seconds). Never moves. SAM3 not
    up or no frame: RobotError, as every look's."""
    from rammp_feeding import record, scene
    from rammp_feeding.perception import _in, world_points
    P = L()
    q = arm.q()
    since = time.time()
    cam = robot.cameras["camera"]
    _, rgb = cam.frame(after=since)
    D = cam.depth_median(int(P["depth_frames"]), since, wait_s=float(P["depth_wait_s"]))
    record.save_image(out, "meal_look.jpg", rgb, quality=92)
    record.save_npy(out, "meal_look_depth.npy", D)
    words = [str(p) for r in ROLES for p in P["prompts"].get(r, [])]
    t0 = time.time()
    dets = robot.detect("camera", words, float(P["score"]))
    W, uv, _ = world_points(arm.cam, arm, D, q)
    o, Rc = scene.camera_pose(arm, q)
    tz = table_height(W, cfg.workspace.get("table_height_m", None))
    measured, dropped = [], []
    for d in dets:
        m = measure(W[_in(d.mask, uv)], tz, P)
        if isinstance(m, str):
            role = _role_of(d.label, P)
            foot = by_foot(d.mask, o, Rc, arm.cam, tz, float(P["size_m"][role]["nominal_radius"])) if role else m
            if isinstance(foot, str):
                dropped.append("%r %.2f: %s; %s" % (d.label, d.score, m, foot))
                continue
            log.info("  meal look: %r %.2f has %s: placed by its foot on the table at (%.3f, %.3f)", d.label, d.score, m,
                     *foot["xy"])
            m = foot
        measured.append((d, m))
    found, more = items(measured, P, holder_xy=_holder_xy(), food_xy=food_xy)
    dropped += more
    took = time.time() - t0
    log.info("  meal look: SAM3 %.2f s, %d detection(s) -> %s; the table at z %.3f%s", took, len(dets),
             ", ".join("%s %r at (%.3f, %.3f) r %.0f mm %s" % (i.role, i.label, i.xyz[0], i.xyz[1], 1000 * i.radius_m,
                                                                "by its foot" if i.how == "foot" else
                                                                "h %.0f mm" % (1000 * i.height_m)) for i in found)
             or "nothing", tz, "; dropped: " + "; ".join(dropped) if dropped else "")
    record.event("meal_look", items=[i.brief() for i in found], dropped=dropped, table_z=tz, detections=len(dets),
                 seconds=round(took, 2))
    return dict(items=found, dropped=dropped, rgb=rgb, q=q, table_z=tz, t=time.time(), seconds=took)
