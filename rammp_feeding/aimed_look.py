"""A close look aimed at a place another look measured, checked before and after it is used.

The meal's look (meal_look.py) places the bowl and the fork's holder from far off. Before the arm touches either, the
wrist camera measures it again from close by. Two things have gone wrong with close looks before: the camera went to a
captured pose that no longer faced the item (the chair had moved), and the item was then half out of the picture or
not in it, and what was measured was something else or a part of it. So a close look here is:

  aimed     its pose computed from the place the far look measured (scene.vertical_goal, fork.near_look_pose): the
            item in the middle of the picture, wherever the chair stands;
  checked   before a frame is taken, the place projected into the picture from where the arm really is (in_view): its
            middle outside the picture is a wrong aim, said so, never measured;
  agreed    what is found must be within a set distance of the far look's place (off_m): further is another thing;
  whole     a find whose box touches the picture's edge (clipped) is a part of the item: the camera is re-centred on
            it and it is measured again, and a part is never taken as the whole.

Nothing here moves the arm or reads a camera: the callers (cli.detect for the bowl, fork.hover_step for the holder) do.
"""
from __future__ import annotations

import math

import numpy as np

from rammp_feeding import scene


def in_view(arm, colour, centre, radius_m: float, margin_px: float = 0.0, q=None) -> dict:
    """centre (x, y, z in the arm's base frame) and the circle of radius_m round it, level, as the wrist camera would
    see them from where the arm is (q: from those joints). colour: the camera's colour intrinsics (camera.Intrinsics).
    -> dict(centre_in: its middle inside the picture, whole: all of the circle inside it by margin_px, frac: how much
    of the circle is, centre_px, off_px: the middle's distance from the picture's centre)."""
    o, Rc = scene.camera_pose(arm, q)
    c = np.asarray(centre, float).reshape(3)
    a = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    ring = c + float(radius_m) * np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1)
    pts = (np.vstack([c, ring]) - np.asarray(o, float)) @ np.asarray(Rc, float)   # (rows: Rc.T @ (p - o))
    z = pts[:, 2]
    front = z > 0.02
    zs = np.where(front, z, 1.0)
    u = colour.fx * pts[:, 0] / zs + colour.cx
    v = colour.fy * pts[:, 1] / zs + colour.cy
    m = float(margin_px)
    inside = front & (u >= m) & (u <= colour.width - m) & (v >= m) & (v <= colour.height - m)
    centre_in = bool(front[0] and 0.0 <= u[0] <= colour.width and 0.0 <= v[0] <= colour.height)
    return dict(centre_in=centre_in, whole=bool(inside[1:].all() and centre_in), frac=round(float(inside[1:].mean()), 2),
                centre_px=[round(float(u[0]), 1), round(float(v[0]), 1)] if front[0] else None,
                off_px=round(float(math.hypot(u[0] - colour.cx, v[0] - colour.cy)), 1) if front[0] else None)


def clipped(box, shape, edge_px: float = 6.0) -> bool:
    """A detection's box (x1, y1, x2, y2) within edge_px of the picture's edge (shape: rows, columns): part of the item
    is out of the picture."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    h, w = int(shape[0]), int(shape[1])
    return bool(min(x1, y1, w - x2, h - y2) < float(edge_px))


def off_m(found_xy, placed_xy) -> float:
    """How far (level, metres) a find is from where the far look placed the item."""
    return float(math.hypot(float(found_xy[0]) - float(placed_xy[0]), float(found_xy[1]) - float(placed_xy[1])))
