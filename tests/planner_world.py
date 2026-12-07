"""The planner's collision boxes as RAMMP-CuRobo v2.1.0 makes them, from our world file or from our UpdateScene request
(planner.world_via), for the tests that compare the two (tests/unit_world_via.py; rammp-drinking's unit_test.py). Its
conversions copied from core/rammp_curobo/geometry.py and world.py; no fixture here, so rammp-drinking can import it."""

from __future__ import annotations

import math

import numpy as np

from rammp_feeding import scene

NO_PAD = frozenset({"pedestal"})        # RAMMP-CuRobo 2.1 config.py PLANNER_DEFAULTS planner.no_pad_names
PAD = 0.02                              # its world_padding (Snorlax's planner.yaml: the default)


# RAMMP-CuRobo v2.1.0 core/rammp_curobo/geometry.py, as the planner has them
def euler_deg_to_quat_xyzw(rpy_deg):
    r, p, y = (math.radians(float(a)) for a in rpy_deg)
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def quat_xyzw_to_euler_deg(q):
    n = math.sqrt(sum(float(v) ** 2 for v in q))
    assert math.isfinite(n) and abs(n - 1.0) <= 1e-3, q
    x, y, z, w = (float(v) / n for v in q)
    sp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    if abs(sp) > 1 - 1e-9:
        return [math.degrees(2 * math.atan2(x, w)), math.copysign(90.0, sp), 0.0]
    return [math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))), math.degrees(math.asin(sp)),
            math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))]


def cuboid(o):
    """RAMMP-CuRobo v2.1.0 world.py world_cuboids, one box: (dims padded unless its name is exempt, [x y z qw qx qy qz])."""
    x, y, z, w = euler_deg_to_quat_xyzw(o.get("rpy_deg", [0.0, 0.0, 0.0]))
    p = 0.0 if o["name"] in NO_PAD else 2.0 * PAD
    return [d + p for d in o["dims"]], [*o["position"], w, x, y, z]


def from_file(world: dict) -> dict:
    """The planner's boxes from our world file (its loader: rpy_deg as written)."""
    return {o["name"]: cuboid(o) for o in world["obstacles"]}


def from_update_scene(boxes: list[dict]) -> dict:
    """The planner's boxes from our UpdateScene request: Robot.set_obstacles turns rpy into a quaternion
    (scene.rpy_quat), the node back into rpy (conversions.obstacles_from_msg), the planner pads it as any box."""
    out = {}
    for b in boxes:
        rpy = quat_xyzw_to_euler_deg(scene.rpy_quat(b.get("rpy_deg", [0.0, 0.0, 0.0])))
        out[b["name"]] = cuboid(dict(name=b["name"], position=list(b["position"]), dims=list(b["dims"]), rpy_deg=rpy))
    return out


def rotation(pose):
    w, x, y, z = pose[3:]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
